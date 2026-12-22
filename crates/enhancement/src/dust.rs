//! Removing dust, hairs and scratches: a model draws the picture again without them, and only the places where its
//! drawing still differs from the picture are taken from it. Every other pixel stays exactly as it was.
//!
//! The model redraws every pixel, a little differently, and may shift the tones of a whole area. So its drawing is
//! first brought to the picture's own tones: the difference between the two, without anything as small as dust (a
//! median over a wide window of a reduced copy), is added back. What still differs strongly is damage. The strong
//! places are grown into the weaker ones that touch them (hysteresis thresholding, as edge detectors use it), and those
//! with too few strong pixels are dropped as noise. A piece where the drawing stands out from its surroundings far more
//! than the picture did is a mark the model made up on a plain area, and is dropped too. The rest is widened a little to
//! take in each spot's soft rim, and pasted so that it meets the picture around it without an edge.
//! docs/design/dust-and-scratches.md has the measurements behind the numbers.

use crate::{Counter, EnhanceError, Pass, Picture, TileRunner, plan_pass, run_pass};
use craft::develop::raster::Image;
use craft::develop::raster::resample::{Filter, resize};
use std::sync::atomic::AtomicBool;

/// One number for each pixel.
type Plane = Image<f32>;

/// The grey levels a colour must differ by, in a slightly blurred copy, to be damage; and to belong to damage it
/// touches.
const STRONG: f32 = 25.0;
const WEAK: f32 = 15.0;
/// The blur of the copies compared, in pixels: it takes film grain down and leaves specks.
const COMPARE_SIGMA: f32 = 0.7;
/// The fewest strong pixels in a piece of damage.
const MIN_STRONG: usize = 4;
/// How far each piece is widened: this many pixels each way, on this many rows above and below (a disc of 5 pixels).
const WIDEN: [usize; 3] = [2, 2, 1];
/// How many times more than the picture the drawing may stand out from what is around a piece. Marks the model made up
/// measured 14 times and more, and real damage at most 1.4 (next to an edge, a true repair can stand out too).
const MADE_UP: u64 = 2;
/// Spreading a border's differences over a damaged place: how far each step overshoots, the grey levels below which the
/// steps have settled, and the most sweeps.
const OVER_RELAXATION: f32 = 1.7;
const SETTLED: f32 = 0.05;
const MOST_SWEEPS: usize = 300;
/// The tones are compared on a copy this many times smaller, over a median window of this many of its pixels each way,
/// then smoothed by this deviation.
const TONE_SHRINK: usize = 4;
const TONE_RADIUS: usize = 15;
const TONE_SIGMA: f32 = 6.0;

/// A picture without its dust and scratches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cleaned {
    /// RGBA8, the picture's size.
    pub rgba: Vec<u8>,
    /// How many pixels were changed.
    pub changed: u64,
}

/// Removes dust, hairs and scratches from `picture` with `runner`, a model that draws a picture again without them at
/// its own size. Only the damaged pixels change; alpha is kept. `progress(done, total)` counts tiles, first with none
/// done; `cancel` is read before each tile and while one runs.
pub fn remove_dust(runner: &dyn TileRunner, picture: Picture<'_>, cancel: &AtomicBool, progress: &mut dyn FnMut(u32, u32)) -> Result<Cleaned, EnhanceError> {
    runner.ready().map_err(EnhanceError::NotReady)?;
    let (w, h) = (picture.dimensions.width(), picture.dimensions.height());
    if picture.rgba.len() != repixel_tiling::buffer_len(w, h, 4)? {
        return Err(EnhanceError::Invalid(format!("{} bytes of pixels for a {} picture", picture.rgba.len(), picture.dimensions)));
    }
    if runner.scale() != 1 {
        return Err(EnhanceError::Model(format!("a dust-removal model must keep the size, not scale by {}", runner.scale())));
    }
    let plan = plan_pass(runner, (w, h))?;
    let total = u32::try_from(plan.tiles.len()).map_err(|_| EnhanceError::Invalid("too many tiles".to_owned()))?;
    let mut counter = Counter { done: 0, total, report: progress };
    (counter.report)(0, total);
    let rgb: Vec<u8> = picture.rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
    let mut drawn = run_pass(runner, Pass { rgb: &rgb, size: (w, h), plan: &plan }, &mut counter, cancel)?;
    Ok(keep_damage(picture.rgba, &mut drawn, w as usize, h as usize))
}

/// `source` (RGBA8) with the damage that `drawn` (RGB8, the same size) shows taken from it. `drawn` is brought to the
/// picture's tones on the way, one colour at a time, so that a large scan needs only a few planes of numbers at once.
fn keep_damage(source: &[u8], drawn: &mut [u8], w: usize, h: usize) -> Cleaned {
    let mut difference = vec![0f32; w * h];
    for c in 0..3 {
        let before = plane(source.iter().skip(c).step_by(4), w, h);
        let after = to_tone(&before, plane(drawn.iter().skip(c).step_by(3), w, h));
        drawn.iter_mut().skip(c).step_by(3).zip(&after.data).for_each(|(d, v)| *d = v.round() as u8);
        let (a, b) = (blur(&before, COMPARE_SIGMA), blur(&after, COMPARE_SIGMA));
        difference.iter_mut().zip(a.data.iter().zip(&b.data)).for_each(|(d, (a, b))| *d = d.max((a - b).abs()));
    }
    let damaged = damage(&difference, source, drawn, w, h);
    let mut rgba = source.to_vec();
    paste(&mut rgba, drawn, &damaged, w, h);
    let changed = rgba.as_chunks::<4>().0.iter().zip(source.as_chunks::<4>().0).filter(|(now, was)| now != was).count() as u64;
    Cleaned { rgba, changed }
}

/// Puts the drawing (RGB8) into the damaged places of `rgba` so that it meets the picture around them without an edge of
/// its own: what the two differ by along a place's border is spread evenly over it (the membrane of Pérez, Gangnet and
/// Blake, "Poisson image editing", 2003), by successive over-relaxation.
fn paste(rgba: &mut [u8], drawn: &[u8], damaged: &[bool], w: usize, h: usize) {
    let places: Vec<usize> = (0..w * h).filter(|i| damaged[*i]).collect();
    let around = nearest_outside(damaged, w, h);
    for c in 0..3 {
        // Outside the damage the difference is known, and it starts inside from the nearest one outside.
        let mut offset: Vec<f32> = around.iter().map(|n| *n as usize).map(|n| f32::from(rgba[n * 4 + c]) - f32::from(drawn[n * 3 + c])).collect();
        for _ in 0..MOST_SWEEPS {
            let mut largest = 0f32;
            for &i in &places {
                let (sum, count) = neighbours(i, w, h).fold((0f32, 0f32), |(sum, count), n| (sum + offset[n], count + 1.0));
                let step = OVER_RELAXATION * (sum / count.max(1.0) - offset[i]);
                offset[i] += step;
                largest = largest.max(step.abs());
            }
            if largest < SETTLED {
                break;
            }
        }
        for &i in &places {
            rgba[i * 4 + c] = (f32::from(drawn[i * 3 + c]) + offset[i]).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// The pixels above, below and beside pixel `i`, within the picture.
fn neighbours(i: usize, w: usize, h: usize) -> impl Iterator<Item = usize> {
    let (x, y) = (i % w, i / w);
    [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten()
}

fn plane<'a>(values: impl Iterator<Item = &'a u8>, w: usize, h: usize) -> Plane {
    Plane { width: w, height: h, data: values.map(|v| f32::from(*v)).collect() }
}

/// `after` brought to the tones of `before`: their difference, without anything small, added to it.
fn to_tone(before: &Plane, after: Plane) -> Plane {
    let (w, h) = (before.width, before.height);
    let difference = Plane { width: w, height: h, data: before.data.iter().zip(&after.data).map(|(a, b)| a - b).collect() };
    let (sw, sh) = (w.div_ceil(TONE_SHRINK), h.div_ceil(TONE_SHRINK));
    let small = blur(&median(&resize(&difference, sw, sh, Filter::Box), TONE_RADIUS), TONE_SIGMA);
    let tone = resize(&small, w, h, Filter::Mitchell);
    Plane { data: after.data.iter().zip(&tone.data).map(|(v, t)| (v + t).clamp(0.0, 255.0)).collect(), ..after }
}

/// The median of whole-number differences (−255 to 255) over a square of `radius` pixels each way, repeating the edge
/// pixels: one histogram slid along each row (Huang, Yang and Tang's running median, 1979).
fn median(image: &Plane, radius: usize) -> Plane {
    const LEVELS: usize = 511;
    let (w, h) = (image.width, image.height);
    let levels: Vec<usize> = image.data.iter().map(|v| (v.round() + 255.0).clamp(0.0, 510.0) as usize).collect();
    let half = (2 * radius + 1) * (2 * radius + 1) / 2;
    let mut data = Vec::with_capacity(w * h);
    for y in 0..h {
        let rows: Vec<&[usize]> = (0..=2 * radius).map(|k| (y + k).saturating_sub(radius).min(h - 1)).map(|y| &levels[y * w..(y + 1) * w]).collect();
        let mut histogram = [0usize; LEVELS];
        for x in (0..=2 * radius).map(|k| k.saturating_sub(radius).min(w - 1)) {
            rows.iter().for_each(|row| histogram[row[x]] += 1);
        }
        // The median, and how many of the window's pixels are below it.
        let (mut middle, mut below) = (0, 0);
        for x in 0..w {
            if x > 0 {
                let (leaving, entering) = ((x - 1).saturating_sub(radius), (x + radius).min(w - 1));
                for row in &rows {
                    histogram[row[leaving]] -= 1;
                    below -= usize::from(row[leaving] < middle);
                    histogram[row[entering]] += 1;
                    below += usize::from(row[entering] < middle);
                }
            }
            while below > half {
                middle -= 1;
                below -= histogram[middle];
            }
            while below + histogram[middle] <= half {
                below += histogram[middle];
                middle += 1;
            }
            data.push(middle as f32 - 255.0);
        }
    }
    Plane { width: w, height: h, data }
}

/// `image` blurred by a Gaussian of `sigma`, repeating the edge pixels.
fn blur(image: &Plane, sigma: f32) -> Plane {
    let taps = crate::sharpen::kernel(sigma);
    let radius = taps.len() / 2;
    let (w, h) = (image.width, image.height);
    let mut across = Vec::with_capacity(w * h);
    for row in image.data.chunks_exact(w.max(1)) {
        across.extend((0..w).map(|x| taps.iter().enumerate().map(|(k, t)| t * row[(x + k).saturating_sub(radius).min(w - 1)]).sum::<f32>()));
    }
    let mut data = vec![0f32; w * h];
    for (y, out) in data.chunks_exact_mut(w.max(1)).enumerate() {
        for (k, t) in taps.iter().enumerate() {
            let from = (y + k).saturating_sub(radius).min(h - 1) * w;
            out.iter_mut().zip(&across[from..from + w]).for_each(|(o, v)| *o += t * v);
        }
    }
    Plane { width: w, height: h, data }
}

/// The connected pieces of `difference` above [`WEAK`] that hold at least [`MIN_STRONG`] pixels above [`STRONG`].
fn pieces(difference: &[f32], w: usize, h: usize) -> Vec<Vec<usize>> {
    let mut seen = vec![false; w * h];
    let mut kept = Vec::new();
    for start in 0..w * h {
        if seen[start] || difference[start] <= STRONG {
            continue;
        }
        let mut piece = vec![start];
        seen[start] = true;
        let mut next = 0;
        while let Some(&i) = piece.get(next) {
            next += 1;
            let (x, y) = (i % w, i / w);
            for y in y.saturating_sub(1)..(y + 2).min(h) {
                for x in x.saturating_sub(1)..(x + 2).min(w) {
                    let n = y * w + x;
                    if !seen[n] && difference[n] > WEAK {
                        seen[n] = true;
                        piece.push(n);
                    }
                }
            }
        }
        if piece.iter().filter(|i| difference[**i] > STRONG).count() >= MIN_STRONG {
            kept.push(piece);
        }
    }
    kept
}

/// Where the picture is damaged: the [`pieces`] of `difference`, less those the model made up ([`MADE_UP`]), widened.
fn damage(difference: &[f32], source: &[u8], drawn: &[u8], w: usize, h: usize) -> Vec<bool> {
    let pieces = pieces(difference, w, h);
    let marked = |pieces: &mut dyn Iterator<Item = &Vec<usize>>| {
        let mut marked = vec![false; w * h];
        pieces.flatten().for_each(|i| marked[*i] = true);
        widen(&marked, w, h)
    };
    let around = nearest_outside(&marked(&mut pieces.iter()), w, h);
    // The grey levels between a pixel of either picture and the nearest one of the source outside every piece.
    let apart = |image: &[u8], at: usize, i: usize| {
        let outside = &source[around[i] as usize * 4..][..3];
        image[at..at + 3].iter().zip(outside).map(|(a, b)| u64::from(a.abs_diff(*b))).sum::<u64>()
    };
    let real = |piece: &&Vec<usize>| {
        let before: u64 = piece.iter().map(|i| apart(source, i * 4, *i)).sum();
        let after: u64 = piece.iter().map(|i| apart(drawn, i * 3, *i)).sum();
        after <= MADE_UP * before
    };
    marked(&mut pieces.iter().filter(real))
}

/// For each pixel, the nearest one outside `inside` (itself, for one that is outside), going out from the edges in steps
/// to the four neighbours.
fn nearest_outside(inside: &[bool], w: usize, h: usize) -> Vec<u32> {
    let mut nearest: Vec<u32> = (0..inside.len() as u32).collect();
    let mut reached: Vec<bool> = inside.iter().map(|i| !i).collect();
    let mut edge: Vec<usize> = (0..inside.len()).filter(|i| !inside[*i] && neighbours(*i, w, h).any(|n| inside[n])).collect();
    while !edge.is_empty() {
        let mut next = Vec::new();
        for i in edge {
            for n in neighbours(i, w, h) {
                if !reached[n] {
                    reached[n] = true;
                    nearest[n] = nearest[i];
                    next.push(n);
                }
            }
        }
        edge = next;
    }
    nearest
}

/// `damaged` widened by [`WIDEN`].
fn widen(damaged: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut wide = vec![false; w * h];
    for i in (0..w * h).filter(|i| damaged[*i]) {
        let (x, y) = (i % w, i / w);
        for row in y.saturating_sub(WIDEN.len() - 1)..(y + WIDEN.len()).min(h) {
            let reach = WIDEN[row.abs_diff(y)];
            wide[row * w + x.saturating_sub(reach)..row * w + (x + reach + 1).min(w)].fill(true);
        }
    }
    wide
}
