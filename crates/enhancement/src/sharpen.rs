//! Sharpening the enlarged picture with an unsharp mask: each colour channel plus `gain` times its difference from a
//! Gaussian-blurred copy, the darkroom technique as image-processing textbooks give it (for example Gonzalez and
//! Woods, *Digital Image Processing*, "unsharp masking and highboost filtering"). Alpha is left as it is.
//!
//! The blur is separable and runs over a ring of rows, so a large picture needs only a few rows of extra memory: the
//! rows a result row needs are blurred across before that row is overwritten, and rows already written are never read
//! again.

/// The blur's standard deviation, in output pixels: the scale of detail the mask lifts.
const SIGMA: f32 = 1.0;
/// How much of the detail 100 % adds back.
const MAX_GAIN: f32 = 1.5;

/// A normalised Gaussian of `sigma`, three deviations each side.
pub(crate) fn kernel(sigma: f32) -> Vec<f32> {
    let radius = (3.0 * sigma).ceil() as i32;
    let weights: Vec<f32> = (-radius..=radius).map(|x| (-(x * x) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f32 = weights.iter().sum();
    weights.into_iter().map(|w| w / sum).collect()
}

/// Sharpens the `width × height` RGBA8 `rgba` in place by `amount` (0 to 1; 0 leaves it as it is).
pub fn sharpen(rgba: &mut [u8], width: u32, height: u32, amount: f32) {
    let gain = amount.clamp(0.0, 1.0) * MAX_GAIN;
    let (w, h) = (width as usize, height as usize);
    if gain <= 0.0 || w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return;
    }
    let taps = kernel(SIGMA);
    let radius = taps.len() / 2;
    // Row `y` blurred across, for the rows `y - radius ..= y + radius` (clamped at the edges), in a ring.
    let ring_len = taps.len();
    let mut ring = vec![0f32; ring_len * w * 3];
    let blur_row = |rgba: &[u8], y: usize, out: &mut [f32]| {
        let row = &rgba[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let mut sum = [0f32; 3];
            for (k, weight) in taps.iter().enumerate() {
                let sx = (x + k).saturating_sub(radius).min(w - 1);
                for (c, s) in sum.iter_mut().enumerate() {
                    *s += weight * f32::from(row[sx * 4 + c]);
                }
            }
            out[x * 3..x * 3 + 3].copy_from_slice(&sum);
        }
    };
    let slot = |y: usize| y % ring_len;
    // The rows the first result row needs below it.
    for y in 0..radius.min(h) {
        blur_row(rgba, y, &mut ring[slot(y) * w * 3..(slot(y) + 1) * w * 3]);
    }
    let mut column = vec![0f32; w * 3];
    for y in 0..h {
        // Blur across the row `radius` below, before any row it needs is overwritten.
        let ahead = y + radius;
        if ahead < h {
            blur_row(rgba, ahead, &mut ring[slot(ahead) * w * 3..(slot(ahead) + 1) * w * 3]);
        }
        column.fill(0.0);
        for (k, weight) in taps.iter().enumerate() {
            let sy = (y + k).saturating_sub(radius).min(h - 1);
            let src = &ring[slot(sy) * w * 3..(slot(sy) + 1) * w * 3];
            for (acc, v) in column.iter_mut().zip(src) {
                *acc += weight * v;
            }
        }
        let row = &mut rgba[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            for c in 0..3 {
                let original = f32::from(row[x * 4 + c]);
                let sharp = original + gain * (original - column[x * 3 + c]);
                row[x * 4 + c] = sharp.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `w × 8` picture: dark left of `edge`, light from it on, opaque.
    fn step(w: u32, edge: u32) -> Vec<u8> {
        (0..8).flat_map(|_| (0..w).flat_map(move |x| if x < edge { [60u8, 60, 60, 255] } else { [180, 180, 180, 255] })).collect()
    }

    #[test]
    fn an_edge_gets_steeper_and_flat_areas_stay_as_they_were() {
        let before = step(32, 16);
        let mut after = before.clone();
        sharpen(&mut after, 32, 8, 0.6);
        let at = |px: &[u8], x: usize| px[(4 * 32 + x) * 4];
        assert!(at(&after, 15) < at(&before, 15), "the dark side of the edge darkens");
        assert!(at(&after, 16) > at(&before, 16), "the light side lightens");
        assert_eq!(at(&after, 2), at(&before, 2), "far from the edge nothing changes");
        assert_eq!(at(&after, 29), at(&before, 29));
        assert!(after.chunks(4).all(|p| p[3] == 255), "alpha is untouched");
    }

    #[test]
    fn more_amount_sharpens_more_and_none_changes_nothing() {
        let before = step(32, 16);
        let mut none = before.clone();
        sharpen(&mut none, 32, 8, 0.0);
        assert_eq!(none, before);
        let (mut some, mut more) = (before.clone(), before.clone());
        sharpen(&mut some, 32, 8, 0.3);
        sharpen(&mut more, 32, 8, 0.9);
        let contrast = |px: &[u8]| i32::from(px[(4 * 32 + 16) * 4]) - i32::from(px[(4 * 32 + 15) * 4]);
        assert!(contrast(&more) > contrast(&some) && contrast(&some) > contrast(&before));
    }

    #[test]
    fn tiny_and_mismatched_pictures_are_left_alone() {
        let mut one = vec![10u8, 20, 30, 255];
        sharpen(&mut one, 1, 1, 1.0);
        assert_eq!(one, [10, 20, 30, 255], "a single pixel has no detail to lift");
        let mut short = vec![0u8; 7];
        sharpen(&mut short, 2, 2, 1.0);
        assert_eq!(short, [0; 7]);
    }
}
