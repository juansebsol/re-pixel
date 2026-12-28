//! The pipeline against stand-in models: tiling is exact, sizes and alpha come out as asked, and cancellation,
//! failures and an unready model are reported, never papered over.

use repixel_core::{Dimensions, ScaleRequest, SourceDetail};
use repixel_enhancement::{
    Cleaned, EnhanceError, Picture, RunningTile, TileOptions, TilePoll, TileRunner, Windows, WithOptions, colorize, detail_scale, remove_dust, upscale,
    workload,
};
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

/// A stand-in for a model that draws detail of its own (Fine detail): each pixel becomes a `scale × scale` block of
/// pixels that differ from one another, except a pixel equal to a neighbour in its row or column. That one it takes
/// for part of a streak and repeats across its block as it is, as the real model continues a run of equal pixels. No
/// two neighbours in [`rgba`]'s pictures are equal, so a flat block in a result is a streak the pipeline made.
fn drawing_model(rgb: &[u8], w: u32, h: u32, scale: u32) -> Vec<u8> {
    let pixel = |x: u32, y: u32| {
        let i = ((y * w + x) * 3) as usize;
        [rgb[i], rgb[i + 1], rgb[i + 2]]
    };
    let mut out = Vec::with_capacity((w * scale * h * scale * 3) as usize);
    for oy in 0..h * scale {
        for ox in 0..w * scale {
            let (x, y) = (ox / scale, oy / scale);
            let p = pixel(x, y);
            let streak = (x > 0 && pixel(x - 1, y) == p)
                || (x + 1 < w && pixel(x + 1, y) == p)
                || (y > 0 && pixel(x, y - 1) == p)
                || (y + 1 < h && pixel(x, y + 1) == p);
            let detail = if streak { 0 } else { (ox % scale + oy % scale * scale) as u8 };
            out.extend(p.map(|v| v.wrapping_add(detail)));
        }
    }
    out
}

/// A stand-in for a model that draws fine detail and tints each tile: every pixel becomes a block of `scale × scale`,
/// with a checkerboard of 12 levels up and down over it, and the whole tile is shifted by `tint`.
fn tinting_model(rgb: &[u8], w: u32, h: u32, scale: u32, tint: impl Fn([u8; 3]) -> [i32; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * scale * h * scale * 3) as usize);
    for oy in 0..h * scale {
        for ox in 0..w * scale {
            let i = ((oy / scale * w + ox / scale) * 3) as usize;
            let pixel = [rgb[i], rgb[i + 1], rgb[i + 2]];
            let detail = if (ox + oy) % 2 == 0 { 12 } else { -12 };
            let tint = tint(pixel);
            out.extend([0, 1, 2].map(|c| (i32::from(pixel[c]) + detail + tint[c]).clamp(0, 255) as u8));
        }
    }
    out
}

/// What a [`Fake`] that tints its tiles does.
#[derive(Clone, Copy, PartialEq)]
enum Tint {
    /// Draws its detail and tints nothing.
    None,
    /// Shifts each tile by its own amount, up to 20 levels.
    EachTile,
    /// Shifts red things, and nothing else.
    Red,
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
    /// A model that draws detail of its own, which takes a measured picture as it is.
    generative: bool,
    /// Runs [`drawing_model`] instead of [`box_model`].
    draws: bool,
    /// Runs [`tinting_model`] instead, and says that it tints its tiles.
    tint: Option<Tint>,
    /// Gives a tile's pixels one byte short.
    short: bool,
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
            generative: false,
            draws: false,
            tint: None,
            short: false,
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

    fn shrinks_to_real_detail(&self) -> bool {
        !self.generative
    }

    fn tints_tiles(&self) -> bool {
        self.tint.is_some()
    }

    fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn RunningTile>, String> {
        let n = self.started.fetch_add(1, Ordering::SeqCst);
        self.sizes.lock().unwrap().push((w, h));
        let scale = self.several.map_or(self.scale, |side| side / w.max(1));
        let each = [37, 53, 71].map(|step| (n as i32 * step + step) % 41 - 20);
        let mut out = match self.tint {
            Some(tint) => tinting_model(&rgb, w, h, scale, |pixel| match tint {
                Tint::None => [0; 3],
                Tint::EachTile => each,
                Tint::Red => {
                    if pixel[0] > 150 {
                        [30, -30, -30]
                    } else {
                        [0; 3]
                    }
                }
            }),
            None if self.draws => drawing_model(&rgb, w, h, scale),
            None => box_model(&rgb, w, h, i64::from(self.radius), scale),
        };
        out.truncate(out.len() - usize::from(self.short));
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
    let (padded, _, _) = repixel_tiling::pad_edges(&rgb_of(&px), 20, 9, 3, 24, 24).unwrap();
    let whole = box_model(&padded, 24, 24, 2, 2);
    let cropped: Vec<u8> = (0..18).flat_map(|y| whole[y * 48 * 3..(y * 48 + 40) * 3].to_vec()).collect();
    assert_eq!(rgb_of(&out.rgba), cropped);
}

/// A smooth green background with a red square, `x` from 130 to 170 and `y` from 80 to 120.
fn red_on_green(w: u32, h: u32) -> Vec<u8> {
    let pixel = |x: u32, y: u32| {
        if (130..170).contains(&x) && (80..120).contains(&y) { [200, 60, 60, 255] } else { [80 + (x / 8) as u8, 130, 60 + (y / 8) as u8, 255] }
    };
    (0..h).flat_map(|y| (0..w).flat_map(move |x| pixel(x, y))).collect()
}

#[test]
fn a_model_that_tints_each_tile_differently_leaves_no_tint_and_keeps_its_detail() {
    let (w, h) = (300, 200);
    let px = red_on_green(w, h);
    let picture = Picture { dimensions: Dimensions::new(w, h).unwrap(), rgba: &px };
    // Every scale, a second pass over the first one's output, and a picture smaller than a window (1× of 400).
    for (factor, detail, side) in [(1.0, 1, 256), (2.0, 1, 256), (4.0, 1, 256), (4.0, 2, 256), (4.0, 3, 256), (1.0, 1, 400)] {
        let draw = |tint| {
            let fake = Fake { several: Some(side), generative: true, tint: Some(tint), ..Fake::new(0, 4, u64::from(side)) };
            let detail = if detail == 1 { SourceDetail::Full } else { SourceDetail::Shrink { factor: detail } };
            // As the app runs a model: with the job's options around it.
            let runner = WithOptions::new(&fake, TileOptions::default());
            upscale(&runner, picture, ScaleRequest::Factor { factor }, detail, &AtomicBool::new(false), &mut |_, _| {}).unwrap()
        };
        let (untinted, tinted) = (draw(Tint::None), draw(Tint::EachTile));
        // The tints are up to 20 levels; the drawn detail stands 24 levels from one pixel to the next.
        let worst = tinted.rgba.iter().zip(&untinted.rgba).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(worst <= 2, "{factor}× from 1/{detail}, tiles of {side}: {worst} levels from the drawing without tints");
        assert!((0..64).all(|x| tinted.rgba[x * 4].abs_diff(tinted.rgba[x * 4 + 4]) > 12), "{factor}× from 1/{detail}: the drawn detail is kept");
    }
}

#[test]
fn taking_the_tint_off_a_subject_leaves_the_background_away_from_it_alone() {
    let (w, h) = (300, 200);
    let px = red_on_green(w, h);
    let draw = |tint| {
        let fake = Fake { several: Some(256), tint: Some(tint), ..Fake::new(0, 4, 256) };
        run(&fake, w, h, &px, ScaleRequest::Factor { factor: 4.0 }).unwrap().rgba
    };
    let (untinted, tinted) = (draw(Tint::None), draw(Tint::Red));
    // Interpolating between cells of 64 output pixels reaches a cell and a half past the subject: 24 source pixels.
    let near = |x: u32, y: u32| (130 - 24..170 + 24).contains(&(x / 4)) && (80 - 24..120 + 24).contains(&(y / 4));
    let away = (0..h * 4).flat_map(|y| (0..w * 4).map(move |x| (x, y))).filter(|(x, y)| !near(*x, *y));
    let bled = away.filter(|(x, y)| (0..3).any(|c| tinted[((y * w * 4 + x) * 4) as usize + c] != untinted[((y * w * 4 + x) * 4) as usize + c])).count();
    assert_eq!(bled, 0, "background pixels away from the subject that took its tint");
}

#[test]
fn a_tile_with_missing_pixels_is_an_error() {
    let px = red_on_green(300, 200);
    let fake = Fake { several: Some(256), tint: Some(Tint::None), short: true, ..Fake::new(0, 4, 256) };
    assert!(run(&fake, 300, 200, &px, ScaleRequest::Factor { factor: 4.0 }).is_err());
}

#[test]
fn a_picture_smaller_than_a_window_is_drawn_up_to_its_right_and_bottom_edges() {
    // Fine detail's shape: scales 1, 2 and 4, with 24-px windows at 4×, wider and taller than the picture, so every
    // pass is padded. Shrunk to ½ or ⅓ first, it runs twice, and the second pass enlarges what the first made.
    let (w, h) = (18, 13);
    let px = rgba(w, h, |_, _| 255);
    for (detail, passes) in [(SourceDetail::Full, 1), (SourceDetail::Shrink { factor: 2 }, 2), (SourceDetail::Shrink { factor: 3 }, 2)] {
        let fake = Fake { several: Some(96), draws: true, ..Fake::new(0, 4, 96) };
        let picture = Picture { dimensions: Dimensions::new(w, h).unwrap(), rgba: &px };
        let out = upscale(&fake, picture, ScaleRequest::Factor { factor: 4.0 }, detail, &AtomicBool::new(false), &mut |_, _| {}).unwrap();
        assert_eq!(out.passes, passes, "{detail:?}");
        let ow = out.dimensions.width();
        assert_eq!((ow, out.dimensions.height()), (4 * w, 4 * h), "{detail:?}");
        let pixel = |x: u32, y: u32| {
            let i = ((y * ow + x) * 4) as usize;
            &out.rgba[i..i + 3]
        };
        // A 4 × 4 block with nothing drawn in it: one pixel repeated.
        let flat = |bx: u32, by: u32| (0..16).all(|i| pixel(bx * 4 + i % 4, by * 4 + i / 4) == pixel(bx * 4, by * 4));
        let right: Vec<u32> = (0..h).filter(|&by| flat(w - 1, by)).collect();
        let bottom: Vec<u32> = (0..w).filter(|&bx| flat(bx, h - 1)).collect();
        assert!(right.is_empty() && bottom.is_empty(), "{detail:?}: flat on the right edge in rows {right:?}, on the bottom edge in columns {bottom:?}");
    }
}

#[test]
fn a_model_with_several_scales_runs_the_smallest_that_reaches_the_size() {
    let px = rgba(30, 20, |_, _| 255);
    for (factor, scale) in [(1.0, 1), (2.0, 2), (3.0, 4)] {
        let fake = Fake { several: Some(24), ..Fake::new(0, 4, 24) };
        let request = ScaleRequest::Factor { factor };
        let planned = workload(&fake, Dimensions::new(30, 20).unwrap(), request, SourceDetail::Full).unwrap();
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

// ------------------------------------------------------------------------------------ outputs larger than the limits

/// An RGB8 picture resampled whole.
fn resized(rgb: &[u8], from: (u32, u32), to: (u32, u32)) -> Vec<u8> {
    use craft::develop::raster::Image as Plane;
    use craft::develop::raster::resample::{Filter, resize};
    let mut out = vec![0u8; (to.0 * to.1 * 3) as usize];
    for c in 0..3 {
        let plane = Plane { width: from.0 as usize, height: from.1 as usize, data: rgb.iter().skip(c).step_by(3).map(|&v| f32::from(v)).collect() };
        for (pixel, v) in out.as_chunks_mut::<3>().0.iter_mut().zip(resize(&plane, to.0 as usize, to.1 as usize, Filter::Lanczos3).data) {
            pixel[c] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Three models that see one pixel around each and tile in the three ways there are: side by side, blended, and in
/// fixed windows of a model that sees each pixel alone.
fn three_ways() -> [(&'static str, Fake); 3] {
    [
        ("side by side", Fake { draws: true, ..Fake::new(4, 4, 48) }),
        ("blended", Fake { draws: true, blend: true, ..Fake::new(4, 4, 48) }),
        ("windows", Fake { windows: Some(Windows::quarter_overlap(48)), ..Fake::new(0, 4, 48) }),
    ]
}

/// What `fake` makes of the whole picture in one tile.
fn whole(fake: &Fake, rgb: &[u8], (w, h): (u32, u32)) -> Vec<u8> {
    if fake.draws { drawing_model(rgb, w, h, 4) } else { box_model(rgb, w, h, 0, 4) }
}

/// Enlarges a `w × h` picture to `request` in the three ways, 4× of it being more than a picture may have, and checks
/// that each gives the picture a run held whole gives.
fn check_over_the_limits((w, h): (u32, u32), request: ScaleRequest) {
    let source = Dimensions::new(w, h).unwrap();
    assert!(Dimensions::new(w * 4, h * 4).is_err());
    for (name, fake) in three_ways() {
        let px = rgba(w, h, |x, y| if x + y < 8_000 { 0 } else { 255 });
        let planned = workload(&fake, source, request, SourceDetail::Full).unwrap();
        let out = run(&fake, w, h, &px, request).unwrap();
        assert_eq!(Ok(out.dimensions), request.target_for(source), "{name}");
        assert_eq!(planned.tiles, out.tiles, "{name}: the estimate counts the tiles the run makes");
        let expected = resized(&whole(&fake, &rgb_of(&px), (w, h)), (w * 4, h * 4), (out.dimensions.width(), out.dimensions.height()));
        assert!(rgb_of(&out.rgba) == expected, "{name}: not the picture a run held whole gives");
        assert!(out.rgba[3] < 16 && out.rgba.last().is_some_and(|a| *a > 240), "{name}: clear and solid parts stay so");
    }
}

#[test]
fn a_wide_picture_is_made_at_an_allowed_size_though_the_model_makes_more_than_the_limits() {
    check_over_the_limits((17_000, 90), ScaleRequest::Factor { factor: 2.0 });
}

#[test]
fn a_tall_picture_is_made_at_an_allowed_size_though_the_model_makes_more_than_the_limits() {
    check_over_the_limits((60, 17_000), ScaleRequest::Factor { factor: 1.5 });
}

#[test]
fn a_picture_changes_shape_though_the_model_makes_more_than_the_limits() {
    // Narrower and four times taller than the source.
    check_over_the_limits((17_000, 60), ScaleRequest::Exact { width: 9_000, height: 240 });
}

#[test]
fn a_pass_over_the_limits_starts_the_next_one() {
    // Six times taller and no wider: the first pass makes 68000 pixels across and goes straight to the second's input.
    let (w, h) = (17_000, 20);
    let between = (17_000 / 4, 120 / 4);
    for (name, fake) in three_ways() {
        let px = rgba(w, h, |_, _| 255);
        let out = run(&fake, w, h, &px, ScaleRequest::Exact { width: 17_000, height: 120 }).unwrap();
        assert_eq!(out.passes, 2, "{name}");
        let first = resized(&whole(&fake, &rgb_of(&px), (w, h)), (w * 4, h * 4), between);
        assert!(rgb_of(&out.rgba) == whole(&fake, &first, between), "{name}: not the picture passes held whole give");
    }
}

#[test]
fn a_size_that_needs_more_memory_than_the_computer_has_is_refused_before_any_tile() {
    // Windows of twenty million pixels a side: more than an address space, so nothing can start filling it either.
    let fake = Fake { windows: Some(Windows::quarter_overlap(20_000_000)), ..Fake::new(0, 4, 48) };
    let refused = run(&fake, 17_000, 10, &rgba(17_000, 10, |_, _| 255), ScaleRequest::Factor { factor: 2.0 });
    assert!(matches!(&refused, Err(EnhanceError::Invalid(why)) if why.contains("34000 × 20")), "names the size asked for: {:?}", refused.err());
    assert_eq!(fake.started.load(Ordering::SeqCst), 0);
}

/// `fake` (a fixed-window model with scales 1, 2 and 4) on a picture four times larger than its detail, at 4×, with
/// `detail`: what was planned before the run, and the run.
fn plan_and_run(fake: &Fake, detail: SourceDetail) -> (repixel_enhancement::Workload, repixel_enhancement::Enhanced) {
    let (big, w, h) = enlarged(60, 45, 4);
    let request = ScaleRequest::Factor { factor: 4.0 };
    let planned = workload(fake, Dimensions::new(w, h).unwrap(), request, detail).unwrap();
    let picture = Picture { dimensions: Dimensions::new(w, h).unwrap(), rgba: &big };
    let out = upscale(fake, picture, request, detail, &AtomicBool::new(false), &mut |_, _| {}).unwrap();
    (planned, out)
}

#[test]
fn the_estimate_of_a_measured_picture_is_never_less_than_its_run() {
    // Shrunk to its real detail, the picture needs a second pass to reach 4×: more passes and tiles than taken whole.
    let fake = Fake { several: Some(96), ..Fake::new(0, 4, 96) };
    let (planned, out) = plan_and_run(&fake, SourceDetail::Auto);
    assert!(out.detail >= 2 && out.passes >= 2, "the run shrinks it and chains passes: shrink {}, {} passes", out.detail, out.passes);
    assert!(planned.passes >= out.passes, "the estimate counts the passes: {planned:?} for {} passes", out.passes);
    assert!(planned.tiles >= out.tiles, "the estimate counts the tiles: {planned:?} for {} tiles", out.tiles);
}

#[test]
fn a_model_that_draws_its_own_detail_takes_a_measured_picture_as_it_is() {
    let fake = Fake { several: Some(96), generative: true, ..Fake::new(0, 4, 96) };
    let (planned, out) = plan_and_run(&fake, SourceDetail::Auto);
    assert_eq!((out.detail, out.passes), (1, 1), "not shrunk, one pass: it would redraw its own drawing");
    assert_eq!((planned.tiles, planned.passes), (out.tiles, out.passes), "the estimate is the run's");
    let fake = Fake { several: Some(96), generative: true, ..Fake::new(0, 4, 96) };
    let (_, out) = plan_and_run(&fake, SourceDetail::Shrink { factor: 2 });
    assert_eq!(out.detail, 2, "a shrink asked for still applies");
}

// ------------------------------------------------------------------------------------------------ dust and scratches

/// A stand-in for the dust model that gives a drawing made beforehand, for a picture of one tile.
struct Drawing(Vec<u8>);

impl TileRunner for Drawing {
    fn ready(&self) -> Result<String, String> {
        Ok("Stand-in".into())
    }

    fn context(&self) -> u32 {
        0
    }

    fn max_tile_pixels(&self) -> u64 {
        256 * 256
    }

    fn scale(&self) -> u32 {
        1
    }

    fn start(&self, _rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn RunningTile>, String> {
        Ok(Box::new(FakeTile { out: Some((self.0.clone(), w, h)), polls: 0, failed: false }))
    }
}

const SCAN: (u32, u32) = (120, 90);

/// A scan without damage, RGBA: soft shading with a dark band across it, a little grain, and an alpha of its own.
fn clean_scan() -> Vec<u8> {
    let mut px = Vec::new();
    for y in 0..SCAN.1 {
        for x in 0..SCAN.0 {
            let grain = (y * SCAN.0 + x).wrapping_mul(2_654_435_761) >> 30;
            let shade = if (40..60).contains(&y) { 50 } else { 90 + x / 2 };
            px.extend([shade + grain, shade + 10 + grain, shade + 20 + grain, 200 + x % 50].map(|v| v as u8));
        }
    }
    px
}

/// Paints the square of `side` at (`left`, `top`) in a picture of `N`-byte pixels.
fn mark<const N: usize>(px: &mut [u8], (left, top): (u32, u32), side: u32, value: u8) {
    for (x, y) in (top..top + side).flat_map(|y| (left..left + side).map(move |x| (x, y))) {
        px[(y * SCAN.0 + x) as usize * N..][..3].fill(value);
    }
}

/// What the model gives for a scan whose undamaged picture is `clean`: every pixel redrawn a little differently, and
/// the whole picture somewhat lighter.
fn redrawn(clean: &[u8]) -> Vec<u8> {
    rgb_of(clean).iter().enumerate().map(|(i, v)| v + 9 + (i % 4) as u8).collect()
}

fn cleaned(source: &[u8], drawing: Vec<u8>) -> Cleaned {
    let picture = Picture { dimensions: Dimensions::new(SCAN.0, SCAN.1).unwrap(), rgba: source };
    remove_dust(&Drawing(drawing), picture, &AtomicBool::new(false), &mut |_, _| {}).unwrap()
}

#[test]
fn only_the_dust_changes_and_every_other_pixel_stays_as_it_was() {
    let clean = clean_scan();
    let mut dusty = clean.clone();
    let specks = [(20, 15), (90, 48), (0, 84)];
    specks.iter().for_each(|at| mark::<4>(&mut dusty, *at, 5, 250));
    let out = cleaned(&dusty, redrawn(&clean));
    let near = |x: u32, y: u32| specks.iter().any(|(l, t)| (l.saturating_sub(4)..l + 9).contains(&x) && (t.saturating_sub(4)..t + 9).contains(&y));
    let mut changed = 0;
    for (i, (now, was)) in out.rgba.as_chunks::<4>().0.iter().zip(dusty.as_chunks::<4>().0).enumerate() {
        let (x, y) = (i as u32 % SCAN.0, i as u32 / SCAN.0);
        assert!(near(x, y) || now == was, "({x}, {y}) is not damaged and changed");
        assert_eq!(now[3], was[3], "alpha is kept");
        changed += u64::from(now != was);
    }
    assert_eq!(out.changed, changed, "it says how many pixels changed");
    for (l, t) in specks {
        let middle = ((t + 2) * SCAN.0 + l + 2) as usize * 4;
        let off = out.rgba[middle..middle + 3].iter().zip(&clean[middle..middle + 3]).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(off < 12, "the speck at ({l}, {t}) takes the tones around it, not the model's lighter ones: {off} levels off");
    }
}

#[test]
fn a_cleaned_place_meets_the_picture_around_it_without_an_edge() {
    // The drawing is lighter just around the speck, by too little to be damage: more than the whole picture's tones say.
    let clean = clean_scan();
    let mut dusty = clean.clone();
    mark::<4>(&mut dusty, (60, 14), 6, 250);
    let mut drawing = redrawn(&clean);
    for (x, y) in (4..28).flat_map(|y| (50..76).map(move |x| (x, y))) {
        drawing[((y * SCAN.0 + x) * 3) as usize..][..3].iter_mut().for_each(|v| *v += 12);
    }
    let out = cleaned(&dusty, drawing);
    assert!(out.changed >= 36, "the speck is removed");
    let off = |(now, was): (&u8, &u8)| now.abs_diff(*was);
    let worst = out.rgba.iter().zip(&clean).map(off).max().unwrap();
    assert!(worst < 9, "the cleaned place stands out by {worst} levels");
}

#[test]
fn a_picture_without_dust_comes_back_as_it_was() {
    let clean = clean_scan();
    let out = cleaned(&clean, redrawn(&clean));
    assert_eq!((out.changed, out.rgba == clean), (0, true));
}

#[test]
fn a_mark_the_model_made_up_is_not_put_into_the_picture() {
    let clean = clean_scan();
    let mut dusty = clean.clone();
    mark::<4>(&mut dusty, (20, 15), 5, 250);
    let mut drawing = redrawn(&clean);
    mark::<3>(&mut drawing, (80, 70), 6, 10);
    let out = cleaned(&dusty, drawing);
    assert!(out.changed > 0, "the real speck is removed");
    let made_up = (73 * SCAN.0 + 83) as usize * 4;
    assert_eq!(out.rgba[made_up..made_up + 4], dusty[made_up..made_up + 4], "nothing was wrong with the picture there");
}

#[test]
fn a_dust_model_that_scales_and_a_cancelled_run_are_errors() {
    let px = rgba(40, 30, |_, _| 255);
    let picture = Picture { dimensions: Dimensions::new(40, 30).unwrap(), rgba: &px };
    let run = |fake: &Fake, cancel: bool| remove_dust(fake, picture, &AtomicBool::new(cancel), &mut |_, _| {});
    assert!(matches!(run(&Fake::new(0, 2, 64), false), Err(EnhanceError::Model(_))));
    assert!(matches!(run(&Fake::new(0, 1, 64), true), Err(EnhanceError::Cancelled)));
}

// ------------------------------------------------------------------------------------------------ colorizing

/// What a colorizing model gives for a 256-pixel square: red on the left and blue on the right, and far lighter than the
/// pictures below.
fn red_and_blue() -> Drawing {
    Drawing((0..256 * 256).flat_map(|i| if i % 256 < 128 { [250, 170, 160] } else { [170, 185, 250] }).collect())
}

fn colorized(runner: &dyn TileRunner, size: (u32, u32), source: &[u8], strength: f32) -> Vec<u8> {
    let picture = Picture { dimensions: Dimensions::new(size.0, size.1).unwrap(), rgba: source };
    colorize(runner, picture, strength, &AtomicBool::new(false), &mut |_, _| {}).unwrap()
}

/// The grey that gives as much light as `p`, by sRGB's own definition.
fn grey_of(p: &[u8]) -> f64 {
    let linear = |v: u8| if v <= 10 { f64::from(v) / 255.0 / 12.92 } else { ((f64::from(v) / 255.0 + 0.055) / 1.055).powf(2.4) };
    let y = 0.2126 * linear(p[0]) + 0.7152 * linear(p[1]) + 0.0722 * linear(p[2]);
    255.0 * if y <= 0.003_130_8 { y * 12.92 } else { 1.055 * y.powf(1.0 / 2.4) - 0.055 }
}

/// How far apart a pixel's largest and smallest numbers are.
fn color_in(p: &[u8]) -> i32 {
    let (low, high) = p[..3].iter().fold((255, 0), |(low, high), v| (low.min(i32::from(*v)), high.max(i32::from(*v))));
    high - low
}

#[test]
fn colorizing_takes_the_drawings_colors_and_keeps_the_pictures_light_size_and_alpha() {
    // Smaller than the model's square, and larger and far from square; every grey from black to white, and alpha.
    for (w, h) in [(120, 90), (900, 260)] {
        let grey: Vec<u8> = rgba(w, h, |x, y| (x + y) as u8).as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[0], p[0], p[3]]).collect();
        let out = colorized(&red_and_blue(), (w, h), &grey, 1.0);
        assert_eq!(out.len(), grey.len());
        for (i, (now, was)) in out.as_chunks::<4>().0.iter().zip(grey.as_chunks::<4>().0).enumerate() {
            let x = i as u32 % w;
            assert_eq!(now[3], was[3], "alpha is kept");
            assert!((grey_of(now) - f64::from(was[0])).abs() < 2.0, "{was:?} became {now:?}, which is not as light");
            // Near black and white no colour shows, and the two meet in the middle.
            if (60..200).contains(&was[0]) && x.abs_diff(w / 2) > w / 20 {
                let (red, blue) = (now[0], now[2]);
                assert!(if x < w / 2 { red > blue + 20 } else { blue > red + 20 }, "at {x} of {w}: {now:?}");
            }
        }
    }
}

#[test]
fn the_strength_runs_from_no_color_to_the_models_own() {
    let (w, h) = (300, 200);
    let grey: Vec<u8> = (0..w * h).flat_map(|i| [(40 + i % 170) as u8; 3].into_iter().chain([255])).collect();
    let [none, some, all] = [0.0, 0.5, 1.0].map(|s| colorized(&red_and_blue(), (w, h), &grey, s));
    assert_eq!(none, grey, "without color a grey picture comes back as it was");
    let total = |px: &[u8]| px.as_chunks::<4>().0.iter().map(|p| i64::from(color_in(p))).sum::<i64>();
    assert!(0 < total(&some) && total(&some) < total(&all));
}

#[test]
fn a_speck_of_color_in_the_drawing_is_left_out() {
    // One green pixel of the drawing, which would cover four pixels each way of this picture.
    let mut drawing = [150, 110, 80].repeat(256 * 256);
    drawing[(100 * 256 + 100) * 3..][..3].copy_from_slice(&[20, 220, 40]);
    let out = colorized(&Drawing(drawing), (1024, 1024), &[120, 120, 120, 255].repeat(1024 * 1024), 1.0);
    let (first, rest) = out.as_chunks::<4>().0.split_first().unwrap();
    assert!(rest.iter().all(|p| p == first), "the same everywhere");
}

#[test]
fn colors_the_picture_had_are_replaced() {
    let green: Vec<u8> = [90, 160, 70, 255].repeat(200 * 100);
    let out = colorized(&Drawing([128; 3].repeat(256 * 256)), (200, 100), &green, 1.0);
    assert!(out.as_chunks::<4>().0.iter().all(|p| color_in(p) <= 1 && (grey_of(p) - grey_of(&green)).abs() < 1.0), "{:?}", &out[..4]);
}

#[test]
fn a_colorizing_model_that_scales_and_a_cancelled_run_are_errors() {
    let px = rgba(40, 30, |_, _| 255);
    let picture = Picture { dimensions: Dimensions::new(40, 30).unwrap(), rgba: &px };
    let run = |fake: &Fake, cancel: bool| colorize(fake, picture, 1.0, &AtomicBool::new(cancel), &mut |_, _| {});
    assert!(matches!(run(&Fake::new(0, 2, 64), false), Err(EnhanceError::Model(_))));
    assert!(matches!(run(&Fake::new(0, 1, 64), true), Err(EnhanceError::Cancelled)));
}
