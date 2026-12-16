//! The pipeline against stand-in models: tiling is exact, sizes and alpha come out as asked, and cancellation,
//! failures and an unready model are reported, never papered over.

use repixel_core::{Dimensions, ScaleRequest, SourceDetail};
use repixel_enhancement::{EnhanceError, Picture, RunningTile, TilePoll, TileRunner, Windows, detail_scale, upscale, workload};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// A model whose output pixel at `scale` is a per-channel sum, wrapped, of the input within `radius` of it, seen
/// only inside the tile it is given: too little context shows at the seams.
fn box_model(rgb: &[u8], w: u32, h: u32, radius: i64, scale: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * scale * h * scale * 3) as usize);
    for oy in 0..h * scale {
        for ox in 0..w * scale {
            let (cx, cy) = (i64::from(ox / scale), i64::from(oy / scale));
            let mut sum = [0u32; 3];
            for y in (cy - radius).max(0)..=(cy + radius).min(i64::from(h) - 1) {
                for x in (cx - radius).max(0)..=(cx + radius).min(i64::from(w) - 1) {
                    let i = ((y * i64::from(w) + x) * 3) as usize;
                    for c in 0..3 {
                        sum[c] += u32::from(rgb[i + c]);
                    }
                }
            }
            out.extend(sum.map(|s| (s % 251) as u8));
        }
    }
    out
}

struct Fake {
    radius: u32,
    scale: u32,
    max_pixels: u64,
    ready: Result<String, String>,
    /// What [`TileRunner::before_run`] answers.
    room: Result<(), String>,
    fail_at: Option<u32>,
    started: AtomicU32,
    /// Polls before a tile reports done.
    polls: u32,
    sizes: Mutex<Vec<(u32, u32)>>,
    /// Whether the pipeline should blend this model's tiles.
    blend: bool,
    /// Fixed windows, for a model that takes one tile size.
    windows: Option<Windows>,
    /// For a model with scales 1, 2 and 4 and one output tile side: that side (its windows are the side over the
    /// scale, and a tile's size says its scale).
    several: Option<u32>,
}

impl Fake {
    fn new(radius: u32, scale: u32, max_edge: u64) -> Self {
        Fake {
            radius,
            scale,
            max_pixels: max_edge * max_edge,
            ready: Ok("Stand-in".into()),
            room: Ok(()),
            fail_at: None,
            started: AtomicU32::new(0),
            polls: 0,
            sizes: Mutex::new(Vec::new()),
            blend: false,
            windows: None,
            several: None,
        }
    }
}

struct FakeTile {
    out: Option<(Vec<u8>, u32, u32)>,
    polls: u32,
    failed: bool,
}

impl RunningTile for FakeTile {
    fn poll(&mut self) -> TilePoll {
        if self.failed {
            return TilePoll::Failed("the stand-in failed".into());
        }
        if self.polls > 0 {
            self.polls -= 1;
            return TilePoll::Running(None);
        }
        match self.out.take() {
            Some((rgb, width, height)) => TilePoll::Done { rgb, width, height },
            None => TilePoll::Failed("polled after done".into()),
        }
    }

    fn cancel(&self) {}
}

impl TileRunner for Fake {
    fn ready(&self) -> Result<String, String> {
        self.ready.clone()
    }

    fn before_run(&self) -> Result<(), String> {
        self.room.clone()
    }

    fn context(&self) -> u32 {
        self.radius
    }

    fn max_tile_pixels(&self) -> u64 {
        self.max_pixels
    }

    fn scale(&self) -> u32 {
        self.scale
    }

    fn blends(&self) -> bool {
        self.blend
    }

    fn windows(&self) -> Option<Windows> {
        self.windows
    }

    fn scales(&self) -> Vec<u32> {
        if self.several.is_some() { vec![1, 2, 4] } else { vec![self.scale] }
    }

    fn windows_at(&self, scale: u32) -> Option<Windows> {
        self.several.map(|side| Windows::quarter_overlap(side / scale)).or(self.windows)
    }

    fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn RunningTile>, String> {
        let n = self.started.fetch_add(1, Ordering::SeqCst);
        self.sizes.lock().unwrap().push((w, h));
        let scale = self.several.map_or(self.scale, |side| side / w.max(1));
        let out = box_model(&rgb, w, h, i64::from(self.radius), scale);
        Ok(Box::new(FakeTile { out: Some((out, w * scale, h * scale)), polls: self.polls, failed: self.fail_at == Some(n) }))
    }
}

fn rgba(w: u32, h: u32, alpha: impl Fn(u32, u32) -> u8) -> Vec<u8> {
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            px.extend([(i.wrapping_mul(2_654_435_761) >> 24) as u8, (x * 7) as u8, (y * 11) as u8, alpha(x, y)]);
        }
    }
    px
}

fn rgb_of(rgba: &[u8]) -> Vec<u8> {
    rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect()
}

fn run(fake: &Fake, w: u32, h: u32, px: &[u8], request: ScaleRequest) -> Result<repixel_enhancement::Enhanced, EnhanceError> {
    let picture = Picture { dimensions: Dimensions::new(w, h).unwrap(), rgba: px };
    upscale(fake, picture, request, SourceDetail::Full, &AtomicBool::new(false), &mut |_, _| {})
}

#[test]
fn a_tiled_run_is_the_whole_picture_run() {
    // Tiles of at most 20 × 20 with 2 pixels of context: 16-pixel cores, so a 70 × 45 picture takes 15 tiles.
    let fake = Fake::new(2, 4, 20);
    let (w, h) = (70, 45);
    let px = rgba(w, h, |_, _| 255);
    let out = run(&fake, w, h, &px, ScaleRequest::Factor { factor: 4.0 }).unwrap();
    assert!(out.tiles > 1, "the picture was tiled");
    assert!(fake.sizes.lock().unwrap().iter().all(|&(tw, th)| u64::from(tw) * u64::from(th) <= fake.max_pixels), "every tile fits the model");
    let whole = box_model(&rgb_of(&px), w, h, 2, 4);
    assert_eq!(rgb_of(&out.rgba), whole);
    assert!(out.rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255), "an opaque picture stays opaque");
}

#[test]
fn the_size_asked_for_is_the_size_made_and_alpha_follows_the_source() {
    let fake = Fake::new(1, 4, 64);
    let (w, h) = (40, 30);
    // Transparent on the left half, opaque on the right.
    let px = rgba(w, h, |x, _| if x < w / 2 { 0 } else { 255 });
    let out = run(&fake, w, h, &px, ScaleRequest::Width { width: 100 }).unwrap();
    assert_eq!(out.dimensions, Dimensions::new(100, 75).unwrap());
    assert_eq!(out.rgba.len(), 100 * 75 * 4);
    let alpha_at = |x: usize, y: usize| out.rgba[(y * 100 + x) * 4 + 3];
    assert!(alpha_at(5, 40) < 16 && alpha_at(95, 40) > 240, "left stays clear, right stays solid");
}

#[test]
fn cancelling_stops_before_the_next_tile() {
    let fake = Fake::new(2, 4, 20);
    let (w, h) = (70, 45);
    let px = rgba(w, h, |_, _| 255);
    let cancel = AtomicBool::new(false);
    let picture = Picture { dimensions: Dimensions::new(w, h).unwrap(), rgba: &px };
    let mut seen = Vec::new();
    let result = upscale(&fake, picture, ScaleRequest::default(), SourceDetail::Full, &cancel, &mut |done, total| {
        seen.push((done, total));
        if done == 1 {
            cancel.store(true, Ordering::Release);
        }
    });
    assert_eq!(result, Err(EnhanceError::Cancelled));
    assert_eq!(fake.started.load(Ordering::SeqCst), 1, "no tile starts after the cancel");
    assert!(seen.last().is_some_and(|&(done, total)| done < total));
}

#[test]
fn an_unready_model_and_a_failing_one_are_reported() {
    let px = rgba(8, 8, |_, _| 255);
    let unready = Fake { ready: Err("No model is installed.".into()), ..Fake::new(1, 4, 64) };
    assert_eq!(run(&unready, 8, 8, &px, ScaleRequest::default()), Err(EnhanceError::NotReady("No model is installed.".into())));
    assert_eq!(unready.started.load(Ordering::SeqCst), 0);
    let failing = Fake { fail_at: Some(0), ..Fake::new(1, 4, 64) };
    assert!(matches!(run(&failing, 8, 8, &px, ScaleRequest::default()), Err(EnhanceError::Model(_))));
}

#[test]
fn a_run_without_room_now_stops_before_its_first_tile_and_says_why() {
    let px = rgba(70, 45, |_, _| 255);
    let short = Fake { room: Err("Not enough of the card is free.".into()), ..Fake::new(2, 4, 20) };
    let mut reported = false;
    let picture = Picture { dimensions: Dimensions::new(70, 45).unwrap(), rgba: &px };
    let result = upscale(&short, picture, ScaleRequest::Factor { factor: 4.0 }, SourceDetail::Full, &AtomicBool::new(false), &mut |_, _| reported = true);
    assert_eq!(result, Err(EnhanceError::NotReady("Not enough of the card is free.".into())));
    assert_eq!(short.started.load(Ordering::SeqCst), 0, "no tile started");
    assert!(!reported, "no progress was reported for a run that never began");
}

#[test]
fn pixels_that_do_not_match_the_size_are_refused() {
    let fake = Fake::new(1, 4, 64);
    let picture = Picture { dimensions: Dimensions::new(8, 8).unwrap(), rgba: &[0; 10] };
    assert!(matches!(
        upscale(&fake, picture, ScaleRequest::default(), SourceDetail::Full, &AtomicBool::new(false), &mut |_, _| {}),
        Err(EnhanceError::Invalid(_))
    ));
}

/// A picture `k` times larger than its detail: a small one enlarged with a smooth filter.
fn enlarged(w: u32, h: u32, k: u32) -> (Vec<u8>, u32, u32) {
    use craft::develop::raster::Image as Plane;
    use craft::develop::raster::resample::{Filter, resize};
    let small = rgba(w, h, |_, _| 255);
    let (bw, bh) = (w * k, h * k);
    let mut out = vec![255u8; (bw * bh * 4) as usize];
    for c in 0..3 {
        let plane = Plane { width: w as usize, height: h as usize, data: small.iter().skip(c).step_by(4).map(|&v| f32::from(v)).collect() };
        for (i, v) in resize(&plane, bw as usize, bh as usize, Filter::Lanczos3).data.into_iter().enumerate() {
            out[i * 4 + c] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    (out, bw, bh)
}

#[test]
fn an_enlarged_picture_is_measured_and_a_sharp_one_is_left_whole() {
    let sharp = rgba(200, 150, |_, _| 255);
    assert_eq!(detail_scale(&sharp, 200, 150), 1, "fine detail: no shrink");
    let (big, w, h) = enlarged(60, 45, 4);
    // Conservative: an enlarged picture reads as enlarged (2 or more), never as sharp.
    assert!(detail_scale(&big, w, h) >= 2, "an enlarged picture reads as enlarged: {}", detail_scale(&big, w, h));
}

#[test]
fn a_shrunk_picture_is_brought_back_up_in_chained_passes() {
    let fake = Fake::new(1, 4, 64);
    let px = rgba(40, 40, |_, _| 255);
    let picture = Picture { dimensions: Dimensions::new(40, 40).unwrap(), rgba: &px };
    let out =
        upscale(&fake, picture, ScaleRequest::Factor { factor: 4.0 }, SourceDetail::Shrink { factor: 4 }, &AtomicBool::new(false), &mut |_, _| {}).unwrap();
    assert_eq!(out.dimensions, Dimensions::new(160, 160).unwrap());
    assert_eq!((out.detail, out.passes), (4, 2));
    let sizes = fake.sizes.lock().unwrap().clone();
    assert_eq!(sizes.first(), Some(&(10, 10)), "the first pass works at the real detail size");
    assert!(sizes.contains(&(40, 40)), "the second pass enlarges the first's output: {sizes:?}");
}

#[test]
fn a_blended_model_runs_a_picture_that_fits_whole() {
    let fake = Fake { blend: true, ..Fake::new(1, 4, 64) };
    let px = rgba(40, 30, |_, _| 255);
    let out = run(&fake, 40, 30, &px, ScaleRequest::Factor { factor: 4.0 }).unwrap();
    assert_eq!(out.tiles, 1, "one tile, so no seams");
    assert_eq!(rgb_of(&out.rgba), box_model(&rgb_of(&px), 40, 30, 1, 4));
}

#[test]
fn a_windowed_model_gets_whole_windows_and_its_blend_is_seamless() {
    // A model that sees each pixel alone (radius 0) agrees with itself in every window, so the blend is exact.
    let fake = Fake { windows: Some(Windows::quarter_overlap(24)), ..Fake::new(0, 2, 24) };
    let px = rgba(70, 50, |_, _| 255);
    let out = run(&fake, 70, 50, &px, ScaleRequest::Factor { factor: 2.0 }).unwrap();
    assert!(out.tiles > 4, "several overlapping windows: {}", out.tiles);
    assert!(fake.sizes.lock().unwrap().iter().all(|&s| s == (24, 24)), "every tile is a whole window");
    assert_eq!(rgb_of(&out.rgba), box_model(&rgb_of(&px), 70, 50, 0, 2));
}

#[test]
fn a_picture_smaller_than_a_window_is_padded_runs_once_and_comes_back_at_its_size() {
    // A model with context (radius 2): one window is the whole padded picture, so the result is that run, cropped.
    let fake = Fake { windows: Some(Windows::quarter_overlap(24)), ..Fake::new(2, 2, 24) };
    let px = rgba(20, 9, |_, _| 255);
    let out = run(&fake, 20, 9, &px, ScaleRequest::Factor { factor: 2.0 }).unwrap();
    assert_eq!(out.tiles, 1);
    assert_eq!(*fake.sizes.lock().unwrap(), vec![(24, 24)]);
    assert_eq!((out.dimensions.width(), out.dimensions.height()), (40, 18));
    let rgb = rgb_of(&px);
    let mut padded = Vec::new();
    for y in 0..24usize {
        let row = &rgb[y.min(8) * 60..y.min(8) * 60 + 60];
        padded.extend_from_slice(row);
        for _ in 20..24 {
            padded.extend_from_slice(&row[57..60]);
        }
    }
    let whole = box_model(&padded, 24, 24, 2, 2);
    let cropped: Vec<u8> = (0..18).flat_map(|y| whole[y * 48 * 3..(y * 48 + 40) * 3].to_vec()).collect();
    assert_eq!(rgb_of(&out.rgba), cropped);
}

#[test]
fn a_model_with_several_scales_runs_the_smallest_that_reaches_the_size() {
    let px = rgba(30, 20, |_, _| 255);
    for (factor, scale) in [(1.0, 1), (2.0, 2), (3.0, 4)] {
        let fake = Fake { several: Some(24), ..Fake::new(0, 4, 24) };
        let request = ScaleRequest::Factor { factor };
        let planned = workload(&fake, Dimensions::new(30, 20).unwrap(), request, 1).unwrap();
        let out = run(&fake, 30, 20, &px, request).unwrap();
        assert_eq!(planned.scale, scale, "{factor}×");
        assert_eq!(planned.tiles, out.tiles, "{factor}×: the estimate counts the tiles the run makes");
        assert!(fake.sizes.lock().unwrap().iter().all(|&s| s == (24 / scale, 24 / scale)), "{factor}×: whole windows at that scale");
        assert_eq!((out.dimensions.width(), out.dimensions.height()), ((30.0 * factor) as u32, (20.0 * factor) as u32));
        if factor == 2.0 {
            assert_eq!(rgb_of(&out.rgba), box_model(&rgb_of(&px), 30, 20, 0, 2), "one pass at its own scale, nothing resampled");
        }
    }
}
