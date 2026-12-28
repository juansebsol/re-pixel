//! A model pass whose output is larger than a picture may be ([`repixel_core::MAX_EDGE`], [`repixel_core::MAX_PIXELS`]),
//! though the size asked for is not: a wide panorama at 2× from a 4× model. The output is never held whole. Tiles run in
//! reading order, and each strip of finished rows is resampled to the size it goes to and dropped. The tiles, their
//! joins and the filter's sums are those of a pass held whole, so the picture is the same.

use crate::{Counter, EnhanceError, Pass, Passes, TileRunner, padded, run_tile};
use craft::develop::raster::par_rows;
use craft::develop::raster::resample::{Filter, weights};
use repixel_core::Dimensions;
use repixel_tiling::{Blend, Rect, Tile, TileError, buffer_len, place};
use std::sync::atomic::AtomicBool;

/// The most rows resampled at once.
const BATCH: usize = 64;

/// Whether a pass over a `size` picture at `scale` makes more than a picture may hold.
pub(crate) fn oversized(size: (u32, u32), scale: u32) -> bool {
    Dimensions::new(size.0.saturating_mul(scale), size.1.saturating_mul(scale)).is_err()
}

/// The memory, in bytes, that the largest of `passes` made in strips holds at least, on the way to `target`: its input,
/// one strip and its result. `None` when none is.
pub(crate) fn memory(runner: &dyn TileRunner, passes: &Passes, target: (u32, u32)) -> Option<u64> {
    let scale = u64::from(runner.scale());
    let pixels = |(w, h): (u32, u32)| u64::from(w) * u64::from(h);
    let next = passes.sizes.iter().skip(1).chain([&target]);
    let strips = passes.sizes.iter().zip(&passes.plans).zip(next).filter(|((size, _), _)| oversized(**size, runner.scale()));
    strips
        .map(|((_, plan), to)| {
            // A blend holds four 32-bit numbers a pixel over the height of a tile; tiles side by side, three bytes over
            // the height each keeps.
            let row = u64::from(plan.padded.0) * scale;
            let strip = plan.tiles.first().map_or(0, |t| if blended(runner) { row * u64::from(t.input.h) * 16 } else { row * u64::from(t.core.h) * 3 });
            pixels(plan.padded) * 3 + strip * scale + pixels(*to) * 3
        })
        .max()
}

/// Whether the model's tiles are blended rather than put side by side.
pub(crate) fn blended(runner: &dyn TileRunner) -> bool {
    runner.windows().is_some() || runner.blends()
}

/// One model pass, strip by strip; returns its output resampled to `to`.
pub(crate) fn run_pass(
    runner: &dyn TileRunner,
    pass: Pass<'_>,
    to: (u32, u32),
    counter: &mut Counter<'_>,
    cancel: &AtomicBool,
) -> Result<Vec<u8>, EnhanceError> {
    let (w, h) = pass.plan.padded;
    let rgb = padded(&pass)?;
    let scale = runner.scale();
    let width = w.checked_mul(scale).ok_or(TileError::TooLarge)?;
    let height = h.checked_mul(scale).ok_or(TileError::TooLarge)?;
    // Every tile of a plan has one input height, so a band of it holds each row of tiles in turn.
    let tall = pass.plan.tiles.first().map_or(0, |t| t.input.h * scale);
    let windowed = runner.windows().is_some();
    let mut blend = if windowed || runner.blends() { Some(Blend::new(width, tall, 3)?) } else { None };
    let mut sized = Resampled::new((pass.size.0 * scale, pass.size.1 * scale), to)?;
    let mut rows = pass.plan.tiles.chunk_by(|a, b| a.core.y == b.core.y).peekable();
    while let Some(row) = rows.next() {
        let Some(first) = row.first() else { continue };
        let strip = match blend.as_mut() {
            Some(blend) => {
                for tile in row {
                    let out = run_tile(runner, &rgb, (w, h), tile, cancel)?;
                    if windowed {
                        blend.add_hann(tile, scale, (w, h), &out)?;
                    } else {
                        blend.add(tile, scale, pass.plan.context, (w, h), &out)?;
                    }
                    counter.tile();
                }
                // Finished down to where the next row of tiles starts.
                let until = rows.peek().and_then(|next| next.first()).map_or(height, |next| next.input.y * scale);
                blend.take_rows(until - first.input.y * scale)?
            }
            None => {
                let mut strip = vec![0u8; buffer_len(width, first.core.h * scale, 3)?];
                for tile in row {
                    let out = run_tile(runner, &rgb, (w, h), tile, cancel)?;
                    // The same tile in a picture that holds only this strip: its core, without the context above.
                    let kept = repixel_tiling::extract(&out, tile.input.w * scale, tile.input.h * scale, 3, tile.core_in_output(scale))?;
                    let core = Rect { y: 0, ..tile.core };
                    place(&mut strip, w, first.core.h, 3, scale, &Tile { core, input: core }, &kept)?;
                    counter.tile();
                }
                strip
            }
        };
        sized.push(&strip, width as usize);
    }
    sized.finish()
}

/// RGB8 rows, given from the top, resampled to another size (Lanczos): what [`crate::resample`] makes of the whole
/// picture, holding only the sums of the rows still open.
struct Resampled {
    from: (usize, usize),
    to: (usize, usize),
    /// For each column and row of the result: the first source pixel it takes, and its weights from there.
    across: Vec<(usize, Vec<f32>)>,
    down: Vec<(usize, Vec<f32>)>,
    /// Source rows taken so far.
    taken: usize,
    /// The sums of the result's rows from `done` on that have started.
    open: Vec<f32>,
    /// The result's rows finished so far.
    done: usize,
    out: Vec<u8>,
}

impl Resampled {
    fn new(from: (u32, u32), to: (u32, u32)) -> Result<Self, TileError> {
        let out = vec![0u8; buffer_len(to.0, to.1, 3)?];
        let (from, to) = ((from.0 as usize, from.1 as usize), (to.0 as usize, to.1 as usize));
        let (across, down) = (weights(from.0, to.0, Filter::Lanczos3), weights(from.1, to.1, Filter::Lanczos3));
        Ok(Resampled { from, to, across, down, taken: 0, open: Vec::new(), done: 0, out })
    }

    /// Takes the next rows, `width` pixels each; what lies past the picture's own width and height (padding) is left out.
    fn push(&mut self, rows: &[u8], width: usize) {
        // Fewer rows at once when the result is taller than the source, so few of its rows are open together.
        let batch = (BATCH * self.from.1 / self.to.1.max(1)).clamp(1, BATCH);
        for rows in rows.chunks(width.max(1) * 3 * batch) {
            let count = (rows.len() / (width.max(1) * 3)).min(self.from.1 - self.taken);
            self.take(rows, width, count);
        }
    }

    fn take(&mut self, rows: &[u8], width: usize, count: usize) {
        let line = self.to.0 * 3;
        let mut wide = vec![0f32; count * line];
        let across = &self.across;
        par_rows(&mut wide, line, |y, row| {
            let source = rows[y * width * 3..].as_chunks::<3>().0;
            for (pixel, (first, weights)) in row.as_chunks_mut::<3>().0.iter_mut().zip(across) {
                for (p, weight) in source[*first..].iter().zip(weights) {
                    for (sum, v) in pixel.iter_mut().zip(p) {
                        *sum += f32::from(*v) * weight;
                    }
                }
            }
        });
        let (start, end) = (self.taken, self.taken + count);
        self.taken = end;
        let opened = self.down.partition_point(|(first, _)| *first < end);
        self.open.resize(opened.saturating_sub(self.done) * line, 0.0);
        let down = &self.down[self.done..];
        par_rows(&mut self.open, line, |i, row| {
            let (first, weights) = &down[i];
            for y in start.max(*first)..end.min(first + weights.len()) {
                let weight = weights[y - first];
                for (sum, v) in row.iter_mut().zip(&wide[(y - start) * line..]) {
                    *sum += v * weight;
                }
            }
        });
        let finished = down.partition_point(|(first, weights)| first + weights.len() <= end);
        let open = &self.open;
        par_rows(&mut self.out[self.done * line..][..finished * line], line, |i, row| {
            for (o, v) in row.iter_mut().zip(&open[i * line..]) {
                *o = v.round().clamp(0.0, 255.0) as u8;
            }
        });
        self.open.drain(..finished * line);
        self.done += finished;
    }

    /// The result, once every row has been given.
    fn finish(self) -> Result<Vec<u8>, EnhanceError> {
        if self.done < self.to.1 {
            return Err(EnhanceError::Model(format!("{} of {} rows were made", self.done, self.to.1)));
        }
        Ok(self.out)
    }
}
