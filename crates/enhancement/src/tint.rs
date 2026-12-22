//! Taking a model's tint off its tiles. A diffusion model can shift the colours of a whole tile, by an amount that
//! depends on what the tile shows. Blending only fades one tile's shift into the next, so a smooth background comes out
//! in large rectangles of different tints, and none of them is the picture's own colour.
//!
//! The mean colour of each coarse cell of a tile is read before the model runs ([`Tones::of`]). Afterwards the change
//! in each cell's mean is the tint there; it is interpolated between the cells' centres and taken off
//! ([`Tones::restore`]). What the model drew finer than a cell averages out in the means, so it stays. The cells are not
//! smoothed any further: that would carry the tint of a subject into the background beside it.

use repixel_tiling::TileError;

/// A cell's side, in output pixels, about: a tile is cut into a whole number of cells. Measured on Fine detail with cells
/// of 32, 64 and 128: larger ones leave more of a subject's tint in the background beside it, and smaller ones take off
/// more of what the model drew and bring back more of what it repaired (a JPEG file's colour blotches).
const CELL: u32 = 64;

/// The mean colour of each cell of a tile.
pub(crate) struct Tones {
    /// Where the cells start along each axis, in the tile's pixels, and where the last one ends.
    columns: Vec<usize>,
    rows: Vec<usize>,
    /// In reading order.
    means: Vec<[f32; 3]>,
    scale: usize,
}

impl Tones {
    /// The tones of a `w × h` RGB8 `tile` that a model is about to enlarge `scale` times.
    pub(crate) fn of(tile: &[u8], w: u32, h: u32, scale: u32) -> Tones {
        let (columns, rows) = (cuts(w, scale), cuts(h, scale));
        let means = means(tile, &columns, &rows);
        Tones { columns, rows, means, scale: scale as usize }
    }

    /// Brings `output`, the model's RGB8 result for the tile, back to these tones.
    pub(crate) fn restore(&self, output: &mut [u8]) -> Result<(), TileError> {
        let enlarged = |cuts: &[usize]| cuts.iter().map(|c| c * self.scale).collect::<Vec<_>>();
        let (columns, rows) = (enlarged(&self.columns), enlarged(&self.rows));
        let expected = columns.last().zip(rows.last()).map_or(0, |(w, h)| w * h * 3);
        if output.len() != expected {
            return Err(TileError::BufferSize { expected, got: output.len() });
        }
        let tint: Vec<[f32; 3]> = means(output, &columns, &rows).iter().zip(&self.means).map(|(now, was)| mix(*now, *was, |n, w| n - w)).collect();
        let across = between(&columns);
        let count = columns.len() - 1;
        for (line, (above, below, down)) in output.chunks_exact_mut(across.len().max(1) * 3).zip(between(&rows)) {
            // The tint along this row at each column of cells, then at each pixel.
            let (above, below) = (&tint[above * count..][..count], &tint[below * count..][..count]);
            let along: Vec<[f32; 3]> = above.iter().zip(below).map(|(a, b)| mix(*a, *b, |a, b| a + (b - a) * down)).collect();
            for (pixel, (left, right, part)) in line.as_chunks_mut::<3>().0.iter_mut().zip(&across) {
                let tint = mix(along[*left], along[*right], |l, r| l + (r - l) * part);
                *pixel = std::array::from_fn(|c| (f32::from(pixel[c]) - tint[c]).round().clamp(0.0, 255.0) as u8);
            }
        }
        Ok(())
    }
}

/// `f` of each channel of two colours.
fn mix(a: [f32; 3], b: [f32; 3], f: impl Fn(f32, f32) -> f32) -> [f32; 3] {
    std::array::from_fn(|c| f(a[c], b[c]))
}

/// Where the cells of an axis of `len` pixels start, and its end: as many cells of about [`CELL`] output pixels as fit,
/// one at least. They are cut between the tile's own pixels, so a cell covers the same part of the tile and its output.
fn cuts(len: u32, scale: u32) -> Vec<usize> {
    let cells = (len.saturating_mul(scale) / CELL).clamp(1, len.max(1)) as usize;
    (0..=cells).map(|i| i * len as usize / cells).collect()
}

/// The mean colour of each cell of an RGB8 picture as wide as the last of `columns`.
fn means(rgb: &[u8], columns: &[usize], rows: &[usize]) -> Vec<[f32; 3]> {
    let width = columns.last().copied().unwrap_or(0);
    let mut out = Vec::with_capacity(columns.len() * rows.len());
    for (top, bottom) in rows.iter().zip(rows.iter().skip(1)) {
        for (left, right) in columns.iter().zip(columns.iter().skip(1)) {
            let mut sum = [0u64; 3];
            for y in *top..*bottom {
                for pixel in rgb[(y * width + left) * 3..(y * width + right) * 3].as_chunks::<3>().0 {
                    sum.iter_mut().zip(pixel).for_each(|(s, v)| *s += u64::from(*v));
                }
            }
            let pixels = ((bottom - top) * (right - left)).max(1) as f32;
            out.push(sum.map(|s| s as f32 / pixels));
        }
    }
    out
}

/// For each pixel of an axis cut into cells at `cuts`: the cells whose centres it lies between, and how far it is from
/// the first to the second. Before the first centre and past the last, that cell alone.
fn between(cuts: &[usize]) -> Vec<(usize, usize, f32)> {
    let centres: Vec<f32> = cuts.iter().zip(cuts.iter().skip(1)).map(|(a, b)| (a + b) as f32 / 2.0).collect();
    let mut second = 0;
    (0..cuts.last().copied().unwrap_or(0))
        .map(|i| {
            let at = i as f32 + 0.5;
            while second < centres.len() && centres[second] <= at {
                second += 1;
            }
            match (second.checked_sub(1), centres.get(second)) {
                (Some(first), Some(centre)) => (first, second, (at - centres[first]) / (centre - centres[first])),
                (Some(last), None) => (last, last, 0.0),
                _ => (0, 0, 0.0),
            }
        })
        .collect()
}
