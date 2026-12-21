//! Overlapped tiles for image-to-image models, and their exact reassembly.
//!
//! A convolutional network's output pixel depends on the input pixels within its receptive radius. Run a picture
//! in tiles that each carry at least that radius of real context around the part they keep, and the kept parts
//! are the same pixels a whole-picture run gives: interior tile edges see real neighbours, and tiles at the
//! picture's border see the border exactly as the whole picture does. No blending is needed, so blending cannot
//! hide a coordinate or padding mistake (the tests compare against a whole-picture run).
//!
//! Two kinds of model cannot be tiled exactly. One normalises over its whole tile; its tiles are blended across their
//! context with a linear fade ([`Blend::add`]). The other takes only one tile size and draws detail of its own (a
//! diffusion model): it runs on fixed square windows that overlap by a quarter ([`plan_windows`]), a picture smaller
//! than a window is padded past its edge, a narrow band mirrored and then repeated ([`pad_edges`]), and cropped after,
//! and the windows are blended by a Hann window kept at full weight on the picture's border ([`Blend::add_hann`]).
//!
//! The crate knows nothing about models or pixel formats beyond interleaved 8-bit channels: a runner supplies the
//! tile size, the context and the scale, and runs each tile.

#![forbid(unsafe_code)]
// No panic path in production code: malformed input reports an error (Craft house rules).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

/// A rectangle in pixels: `x`, `y` of its top-left corner, `w` × `h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl Rect {
    /// The pixel count.
    pub fn area(self) -> u64 {
        u64::from(self.w) * u64::from(self.h)
    }
}

/// One tile: the part of the source it keeps (`core`), and the part a model is run on (`input`: the core with up
/// to `context` pixels around it, clipped to the source).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    /// The source pixels this tile's result keeps.
    pub core: Rect,
    /// The source pixels the model is run on.
    pub input: Rect,
}

impl Tile {
    /// Where the core sits inside the model's output for `input`, at `scale`.
    pub fn core_in_output(&self, scale: u32) -> Rect {
        Rect { x: (self.core.x - self.input.x) * scale, y: (self.core.y - self.input.y) * scale, w: self.core.w * scale, h: self.core.h * scale }
    }

    /// Where the core goes in the whole result, at `scale`.
    pub fn core_in_result(&self, scale: u32) -> Rect {
        Rect { x: self.core.x * scale, y: self.core.y * scale, w: self.core.w * scale, h: self.core.h * scale }
    }
}

/// Why a plan or a placement was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileError {
    /// A size of zero (picture, tile or scale).
    Empty,
    /// The result would not fit in memory addresses.
    TooLarge,
    /// A buffer is not the size its dimensions say.
    BufferSize { expected: usize, got: usize },
    /// Windows that would leave gaps, or a picture smaller than its window (pad it first).
    Window,
}

impl std::fmt::Display for TileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TileError::Empty => write!(f, "a picture, tile or scale of zero"),
            TileError::TooLarge => write!(f, "the result is too large"),
            TileError::BufferSize { expected, got } => write!(f, "a buffer of {got} bytes where {expected} were expected"),
            TileError::Window => write!(f, "windows that leave gaps, or a picture smaller than its window"),
        }
    }
}

impl std::error::Error for TileError {}

/// The tiles covering a `width` × `height` picture: cores of at most `tile` × `tile` in reading order, each with up
/// to `context` pixels of the picture around it.
pub fn plan(width: u32, height: u32, tile: u32, context: u32) -> Result<Vec<Tile>, TileError> {
    if width == 0 || height == 0 || tile == 0 {
        return Err(TileError::Empty);
    }
    let mut tiles = Vec::new();
    let mut y = 0;
    while y < height {
        let h = tile.min(height - y);
        let mut x = 0;
        while x < width {
            let w = tile.min(width - x);
            let core = Rect { x, y, w, h };
            let x0 = x.saturating_sub(context);
            let y0 = y.saturating_sub(context);
            let x1 = x.saturating_add(w).saturating_add(context).min(width);
            let y1 = y.saturating_add(h).saturating_add(context).min(height);
            tiles.push(Tile { core, input: Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 } });
            x += w;
        }
        y += h;
    }
    Ok(tiles)
}

/// Tiles whose inputs all have one size: at most `window` × `window`, cores balanced so the picture splits evenly,
/// each core with at least `context` pixels of real picture around it. A window near an edge is shifted inward
/// instead of cut short, so it carries more context there, never less. A model that prepares its work per input size
/// (a GPU kernel tuned by measurement) then meets one size per picture instead of one per edge. A picture no larger
/// than the window in one direction is one tile across that way.
pub fn plan_uniform(width: u32, height: u32, window: u32, context: u32) -> Result<Vec<Tile>, TileError> {
    if width == 0 || height == 0 || window <= context.saturating_mul(2) {
        return Err(TileError::Empty);
    }
    let (xs, ys) = (axis(width, window, context), axis(height, window, context));
    let mut tiles = Vec::with_capacity(xs.len() * ys.len());
    for &((y, h), (iy, ih)) in &ys {
        for &((x, w), (ix, iw)) in &xs {
            tiles.push(Tile { core: Rect { x, y, w, h }, input: Rect { x: ix, y: iy, w: iw, h: ih } });
        }
    }
    Ok(tiles)
}

/// One direction of [`plan_uniform`]: each core's start and length, and its window's start and length.
fn axis(len: u32, window: u32, context: u32) -> Vec<((u32, u32), (u32, u32))> {
    if len <= window {
        return vec![((0, len), (0, len))];
    }
    let most = window - 2 * context;
    let core = len.div_ceil(len.div_ceil(most));
    let span = (core + 2 * context).min(len);
    let mut out = Vec::new();
    let mut start = 0;
    while start < len {
        let length = core.min(len - start);
        out.push(((start, length), (start.saturating_sub(context).min(len - span), span)));
        start += length;
    }
    out
}

/// Fixed square windows for a model that takes one tile size: each window's side, and the step between windows, in
/// source pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Windows {
    pub side: u32,
    pub stride: u32,
}

impl Windows {
    /// Windows of `side` that overlap by a quarter of a window.
    pub fn quarter_overlap(side: u32) -> Windows {
        Windows { side, stride: (side / 4 * 3 + side % 4 * 3 / 4).max(1) }
    }
}

/// Where windows of `side` start along an axis of `len`, `stride` apart: the first at 0 and, when the steps fall short,
/// one more flush with the end.
fn starts(len: u32, side: u32, stride: u32) -> Vec<u32> {
    if len <= side {
        return vec![0];
    }
    let mut out: Vec<u32> = (0..len - side).step_by(stride as usize).collect();
    if out.last().is_some_and(|&s| s + side < len) {
        out.push(len - side);
    }
    out
}

/// The windows covering a `width × height` picture at least one window wide and tall (pad a smaller one with
/// [`pad_edges`] first), in reading order. Each tile's input is a whole window, and so is its core: blended tiles keep
/// all of their output.
pub fn plan_windows(width: u32, height: u32, windows: Windows) -> Result<Vec<Tile>, TileError> {
    let Windows { side, stride } = windows;
    if width == 0 || height == 0 || side == 0 {
        return Err(TileError::Empty);
    }
    if stride == 0 || stride > side || width < side || height < side {
        return Err(TileError::Window);
    }
    let (xs, ys) = (starts(width, side, stride), starts(height, side, stride));
    let mut tiles = Vec::with_capacity(xs.len() * ys.len());
    for &y in &ys {
        for &x in &xs {
            let rect = Rect { x, y, w: side, h: side };
            tiles.push(Tile { core: rect, input: rect });
        }
    }
    Ok(tiles)
}

/// How many pixels [`pad_edges`] mirrors past a picture's last column and row before it repeats one. Measured with a
/// diffusion model on 128-px pictures at 1×, 2× and 4×, and at 4× shrunk to ½ first: 4 left no flat edge, 8 and more
/// drew the mirrored band as strands and seams, and mirroring the whole window redrew the whole picture.
const MIRRORED: u32 = 4;

/// `src` (`width × height`, `channels` bytes per pixel) grown to at least `min_width × min_height` to the right and
/// downward: past its last column and row, [`MIRRORED`] pixels mirror the picture without repeating them, and the last
/// of those is repeated after (`a b c d e f` goes on `e d c b b b …`). A model that draws detail of its own continues a
/// run of equal pixels as a flat streak; repeating the picture's own last pixel made it part of that run. A picture
/// narrower than the band mirrors what it has, and one pixel wide or tall repeats that pixel. Returns the pixels and
/// their size; a picture already that large comes back as it is.
pub fn pad_edges(src: &[u8], width: u32, height: u32, channels: usize, min_width: u32, min_height: u32) -> Result<(Vec<u8>, u32, u32), TileError> {
    let expected = buffer_len(width, height, channels)?;
    if src.len() != expected {
        return Err(TileError::BufferSize { expected, got: src.len() });
    }
    if width == 0 || height == 0 {
        return Err(TileError::Empty);
    }
    let (pw, ph) = (width.max(min_width), height.max(min_height));
    let mut out = Vec::with_capacity(buffer_len(pw, ph, channels)?);
    let row = width as usize * channels;
    for y in 0..ph {
        let start = padded_from(y, height) as usize * row;
        let line = src.get(start..start + row).ok_or(TileError::TooLarge)?;
        out.extend_from_slice(line);
        for x in width..pw {
            let at = padded_from(x, width) as usize * channels;
            out.extend_from_slice(line.get(at..at + channels).ok_or(TileError::TooLarge)?);
        }
    }
    Ok((out, pw, ph))
}

/// Where position `i` of an axis of `len` pixels padded by [`pad_edges`] comes from: itself inside the axis; past its
/// end, mirrored for up to [`MIRRORED`] pixels (never past the first), then the last of those.
fn padded_from(i: u32, len: u32) -> u32 {
    let last = len.saturating_sub(1);
    if i <= last {
        return i;
    }
    last - (i - last).min(MIRRORED).min(last)
}

/// The pixels of `rect` from an interleaved `width`-wide picture with `channels` bytes per pixel.
pub fn extract(src: &[u8], width: u32, height: u32, channels: usize, rect: Rect) -> Result<Vec<u8>, TileError> {
    let expected = buffer_len(width, height, channels)?;
    if src.len() != expected {
        return Err(TileError::BufferSize { expected, got: src.len() });
    }
    let row = rect.w as usize * channels;
    let mut out = Vec::with_capacity(row * rect.h as usize);
    for y in rect.y..rect.y + rect.h {
        let start = (y as usize * width as usize + rect.x as usize) * channels;
        out.extend_from_slice(src.get(start..start + row).ok_or(TileError::TooLarge)?);
    }
    Ok(out)
}

/// Copies the core of a tile's model output (`output`, the `input` rect at `scale`) into its place in `result`, a
/// `width × scale`-wide picture.
pub fn place(result: &mut [u8], width: u32, height: u32, channels: usize, scale: u32, tile: &Tile, output: &[u8]) -> Result<(), TileError> {
    if scale == 0 {
        return Err(TileError::Empty);
    }
    let (rw, rh) = (width.checked_mul(scale).ok_or(TileError::TooLarge)?, height.checked_mul(scale).ok_or(TileError::TooLarge)?);
    let expected = buffer_len(rw, rh, channels)?;
    if result.len() != expected {
        return Err(TileError::BufferSize { expected, got: result.len() });
    }
    let (ow, oh) = (tile.input.w * scale, tile.input.h * scale);
    let expected_out = buffer_len(ow, oh, channels)?;
    if output.len() != expected_out {
        return Err(TileError::BufferSize { expected: expected_out, got: output.len() });
    }
    let from = tile.core_in_output(scale);
    let to = tile.core_in_result(scale);
    let row = from.w as usize * channels;
    for dy in 0..from.h as usize {
        let s = ((from.y as usize + dy) * ow as usize + from.x as usize) * channels;
        let d = ((to.y as usize + dy) * rw as usize + to.x as usize) * channels;
        let (Some(src), Some(dst)) = (output.get(s..s + row), result.get_mut(d..d + row)) else { return Err(TileError::TooLarge) };
        dst.copy_from_slice(src);
    }
    Ok(())
}

/// Tiles blended into a result, for models whose output depends on more than a local neighbourhood (a
/// normalisation over the whole tile): each tile's output is weighted by how far it lies from the tile's edges inside
/// the picture — nothing in the outer half of the context margin, rising linearly to full weight across its inner half,
/// full weight in the core — and overlapping tiles are averaged by weight. Edges on the picture's border keep full
/// weight, since the whole-picture run sees the same border. Every pixel is in some tile's core, so every pixel has
/// a full-weight contributor.
pub struct Blend {
    width: u32,
    channels: usize,
    sum: Vec<f32>,
    weight: Vec<f32>,
}

impl Blend {
    /// An empty result of `width × height` (the result's size, at the model's scale) with `channels` per pixel.
    pub fn new(width: u32, height: u32, channels: usize) -> Result<Self, TileError> {
        let pixels = buffer_len(width, height, 1)?;
        let values = pixels.checked_mul(channels).ok_or(TileError::TooLarge)?;
        Ok(Blend { width, channels, sum: vec![0.0; values], weight: vec![0.0; pixels] })
    }

    /// Adds `tile`'s model output (`output`, the tile's input rect at `scale`). `source` is the picture's size and
    /// `margin` the context, in source pixels, over which the tile's inner edges fade.
    pub fn add(&mut self, tile: &Tile, scale: u32, margin: u32, source: (u32, u32), output: &[u8]) -> Result<(), TileError> {
        let (ow, oh) = (tile.input.w * scale, tile.input.h * scale);
        let expected = buffer_len(ow, oh, self.channels)?;
        if output.len() != expected {
            return Err(TileError::BufferSize { expected, got: output.len() });
        }
        let ramp = f64::from(margin * scale);
        // Weight along one axis at output index `i` of `n`, with the tile's near and far edges inside the picture or not.
        let axis = |n: u32, near_inside: bool, far_inside: bool| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let near = if near_inside { f64::from(i) + 0.5 } else { f64::INFINITY };
                    let far = if far_inside { f64::from(n - i) - 0.5 } else { f64::INFINITY };
                    let d = near.min(far);
                    if ramp <= 0.0 { 1.0 } else { ((d - ramp / 2.0) / (ramp / 2.0)).clamp(0.0, 1.0) as f32 }
                })
                .collect()
        };
        let wx = axis(ow, tile.input.x > 0, tile.input.x + tile.input.w < source.0);
        let wy = axis(oh, tile.input.y > 0, tile.input.y + tile.input.h < source.1);
        self.add_weighted(tile, scale, &wx, &wy, output)
    }

    /// Adds `tile`'s model output (`output`, the tile's input rect at `scale`) weighted by a Hann window along each
    /// axis, `0.5 − 0.5·cos(2πi/n)` over the output's `n` pixels, except that the half of each side lying on the
    /// picture's border keeps full weight. `source` is the picture's size. Windows overlapping by a quarter then pass
    /// smoothly from one to the next, and the picture's border keeps its own window's pixels.
    pub fn add_hann(&mut self, tile: &Tile, scale: u32, source: (u32, u32), output: &[u8]) -> Result<(), TileError> {
        let (ow, oh) = (tile.input.w * scale, tile.input.h * scale);
        let expected = buffer_len(ow, oh, self.channels)?;
        if output.len() != expected {
            return Err(TileError::BufferSize { expected, got: output.len() });
        }
        let hann = |n: u32, near_border: bool, far_border: bool| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    if (near_border && i < n / 2) || (far_border && i >= n / 2) {
                        1.0
                    } else {
                        (0.5 - 0.5 * (std::f64::consts::TAU * f64::from(i) / f64::from(n)).cos()) as f32
                    }
                })
                .collect()
        };
        let wx = hann(ow, tile.input.x == 0, tile.input.x + tile.input.w >= source.0);
        let wy = hann(oh, tile.input.y == 0, tile.input.y + tile.input.h >= source.1);
        self.add_weighted(tile, scale, &wx, &wy, output)
    }

    /// Adds `output` (the tile's input rect at `scale`, checked by the caller) weighted by `wx[x] · wy[y]`.
    fn add_weighted(&mut self, tile: &Tile, scale: u32, wx: &[f32], wy: &[f32], output: &[u8]) -> Result<(), TileError> {
        let ow = tile.input.w * scale;
        let (x0, y0) = ((tile.input.x * scale) as usize, (tile.input.y * scale) as usize);
        let c = self.channels;
        for (dy, &wyv) in wy.iter().enumerate() {
            if wyv == 0.0 {
                continue;
            }
            let row = (y0 + dy) * self.width as usize;
            for (dx, &wxv) in wx.iter().enumerate() {
                let w = wxv * wyv;
                if w == 0.0 {
                    continue;
                }
                let at = row + x0 + dx;
                let from = (dy * ow as usize + dx) * c;
                let (Some(src), Some(dst), Some(weight)) = (output.get(from..from + c), self.sum.get_mut(at * c..at * c + c), self.weight.get_mut(at)) else {
                    return Err(TileError::TooLarge);
                };
                for (d, s) in dst.iter_mut().zip(src) {
                    *d += w * f32::from(*s);
                }
                *weight += w;
            }
        }
        Ok(())
    }

    /// The blended result, `width × height × channels` bytes.
    pub fn finish(self) -> Vec<u8> {
        let c = self.channels;
        let mut out = vec![0u8; self.sum.len()];
        for ((o, s), w) in out.chunks_exact_mut(c).zip(self.sum.chunks_exact(c)).zip(&self.weight) {
            for (o, s) in o.iter_mut().zip(s) {
                *o = if *w > 0.0 { (s / w).round().clamp(0.0, 255.0) as u8 } else { 0 };
            }
        }
        out
    }
}

/// `width × height × channels`, checked.
pub fn buffer_len(width: u32, height: u32, channels: usize) -> Result<usize, TileError> {
    (width as usize).checked_mul(height as usize).and_then(|n| n.checked_mul(channels)).ok_or(TileError::TooLarge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// A stand-in model with a receptive radius of `radius`: each output pixel (at `scale`) is the sum, wrapped to a
    /// byte, of the input pixels within `radius` that lie inside the picture it is given. Run on a tile, it sees the
    /// tile's edges as the picture's edges: exactly what makes too little context visible.
    fn box_model(src: &[u8], w: u32, h: u32, radius: i64, scale: u32) -> Vec<u8> {
        let mut out = vec![0u8; (w * scale * h * scale) as usize];
        for oy in 0..h * scale {
            for ox in 0..w * scale {
                let (cx, cy) = (i64::from(ox / scale), i64::from(oy / scale));
                let mut sum = 0u32;
                for y in (cy - radius).max(0)..=(cy + radius).min(i64::from(h) - 1) {
                    for x in (cx - radius).max(0)..=(cx + radius).min(i64::from(w) - 1) {
                        sum += u32::from(src[(y * i64::from(w) + x) as usize]);
                    }
                }
                out[(oy * w * scale + ox) as usize] = (sum % 251) as u8;
            }
        }
        out
    }

    fn picture(w: u32, h: u32) -> Vec<u8> {
        (0..w * h).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect()
    }

    fn tiled(src: &[u8], w: u32, h: u32, tile: u32, context: u32, radius: i64, scale: u32) -> Vec<u8> {
        let mut result = vec![0u8; (w * scale * h * scale) as usize];
        for t in plan(w, h, tile, context).unwrap() {
            let input = extract(src, w, h, 1, t.input).unwrap();
            let output = box_model(&input, t.input.w, t.input.h, radius, scale);
            place(&mut result, w, h, 1, scale, &t, &output).unwrap();
        }
        result
    }

    #[test]
    fn enough_context_reproduces_the_whole_picture_run_exactly() {
        let (w, h) = (37, 23);
        let src = picture(w, h);
        let whole = box_model(&src, w, h, 3, 4);
        assert_eq!(tiled(&src, w, h, 8, 3, 3, 4), whole);
    }

    #[test]
    fn too_little_context_shows_at_the_seams() {
        // Guards the test above: if context did not matter, it would prove nothing.
        let (w, h) = (37, 23);
        let src = picture(w, h);
        assert_ne!(tiled(&src, w, h, 8, 1, 3, 4), box_model(&src, w, h, 3, 4));
    }

    #[test]
    fn cores_cover_every_pixel_once() {
        let tiles = plan(1000, 7, 256, 40).unwrap();
        assert_eq!(tiles.iter().map(|t| t.core.area()).sum::<u64>(), 7000);
        assert!(tiles.iter().all(|t| t.input.x <= t.core.x && t.input.x + t.input.w >= t.core.x + t.core.w));
    }

    #[test]
    fn wrong_buffers_are_errors() {
        assert_eq!(plan(0, 5, 8, 2), Err(TileError::Empty));
        assert!(matches!(extract(&[0; 3], 2, 2, 1, Rect { x: 0, y: 0, w: 1, h: 1 }), Err(TileError::BufferSize { .. })));
        let t = plan(4, 4, 4, 0).unwrap()[0];
        let mut result = vec![0u8; 16 * 4];
        assert!(matches!(place(&mut result, 4, 4, 1, 2, &t, &[0; 5]), Err(TileError::BufferSize { .. })));
    }

    fn tiled_uniform(src: &[u8], w: u32, h: u32, window: u32, context: u32, radius: i64, scale: u32) -> Vec<u8> {
        let mut result = vec![0u8; (w * scale * h * scale) as usize];
        for t in plan_uniform(w, h, window, context).unwrap() {
            let input = extract(src, w, h, 1, t.input).unwrap();
            let output = box_model(&input, t.input.w, t.input.h, radius, scale);
            place(&mut result, w, h, 1, scale, &t, &output).unwrap();
        }
        result
    }

    #[test]
    fn blending_tiles_of_a_local_model_gives_the_exact_result() {
        // Consistent predictions blend to themselves: with context twice the model's radius, the faded half of each
        // margin holds the only wrong (edge-blind) pixels, so blending must reproduce the whole-picture run exactly.
        let (w, h, radius, scale) = (53, 41, 2i64, 3u32);
        let src = picture(w, h);
        let context = 2 * radius as u32;
        let mut blend = Blend::new(w * scale, h * scale, 1).unwrap();
        for t in plan_uniform(w, h, 12 + 2 * context, context).unwrap() {
            let input = extract(&src, w, h, 1, t.input).unwrap();
            blend.add(&t, scale, context, (w, h), &box_model(&input, t.input.w, t.input.h, radius, scale)).unwrap();
        }
        assert_eq!(blend.finish(), box_model(&src, w, h, radius, scale));
    }

    #[test]
    fn uniform_tiles_share_one_input_size_and_cover_every_pixel_once() {
        let tiles = plan_uniform(1000, 700, 580, 34).unwrap();
        let first = tiles[0].input;
        assert!(tiles.iter().all(|t| (t.input.w, t.input.h) == (first.w, first.h)), "one input size for the picture");
        assert!(first.w <= 580 && first.h <= 580);
        assert_eq!(tiles.iter().map(|t| t.core.area()).sum::<u64>(), 700_000);
        assert_eq!(plan_uniform(10, 10, 4, 2), Err(TileError::Empty), "a window with no room for a core");
    }

    /// A stand-in model whose output pixel (at `scale`) depends on its own input pixel only: every window agrees on
    /// every pixel, so blended windows must give the whole-picture run exactly, wherever they fall.
    fn pointwise(src: &[u8], w: u32, h: u32, scale: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * scale * h * scale) as usize);
        for oy in 0..h * scale {
            for ox in 0..w * scale {
                out.push(src[((oy / scale) * w + ox / scale) as usize].wrapping_mul(7).wrapping_add(3));
            }
        }
        out
    }

    /// `src` run in quarter-overlapping windows of `side`: padded, blended with the Hann window and cropped back.
    fn windowed(src: &[u8], w: u32, h: u32, side: u32, scale: u32) -> Vec<u8> {
        let (padded, pw, ph) = pad_edges(src, w, h, 1, side, side).unwrap();
        let mut blend = Blend::new(pw * scale, ph * scale, 1).unwrap();
        for t in plan_windows(pw, ph, Windows::quarter_overlap(side)).unwrap() {
            let input = extract(&padded, pw, ph, 1, t.input).unwrap();
            blend.add_hann(&t, scale, (pw, ph), &pointwise(&input, side, side, scale)).unwrap();
        }
        extract(&blend.finish(), pw * scale, ph * scale, 1, Rect { x: 0, y: 0, w: w * scale, h: h * scale }).unwrap()
    }

    #[test]
    fn padding_mirrors_a_band_past_the_edge_and_repeats_beyond_it() {
        // Every pixel different: 7 × 6 padded to 20 × 16, so the band and the repeat after it both show.
        let (w, h, pw, ph) = (7u32, 6u32, 20u32, 16u32);
        let src: Vec<u8> = (0..w * h).map(|i| i as u8).collect();
        let (padded, gw, gh) = pad_edges(&src, w, h, 1, pw, ph).unwrap();
        assert_eq!((gw, gh), (pw, ph));
        assert_eq!(extract(&padded, pw, ph, 1, Rect { x: 0, y: 0, w, h }).unwrap(), src, "the picture is kept");
        let at = |x: u32, y: u32| padded[(y * pw + x) as usize];
        let band = MIRRORED;
        for y in 0..ph {
            assert!((1..=band).all(|d| at(w - 1 + d, y) == at(w - 1 - d, y)), "row {y}: the band mirrors the picture");
            assert!((w + band..pw).all(|x| at(x, y) == at(w - 1 + band, y)), "row {y}: past the band, one pixel repeats");
            assert_ne!(at(w, y), at(w - 1, y), "row {y}: the picture's last pixel is not repeated");
        }
        for x in 0..pw {
            assert!((1..=band).all(|d| at(x, h - 1 + d) == at(x, h - 1 - d)), "column {x}: the band mirrors the picture");
            assert!((h + band..ph).all(|y| at(x, y) == at(x, h - 1 + band)), "column {x}: past the band, one pixel repeats");
            assert_ne!(at(x, h), at(x, h - 1), "column {x}: the picture's last pixel is not repeated");
        }
        // Narrower than the band, a picture mirrors what it has; one pixel wide or tall, there is nothing to mirror.
        assert_eq!(pad_edges(&[7, 8, 9], 3, 1, 1, 7, 1).unwrap().0, [7, 8, 9, 8, 7, 7, 7], "3 × 1");
        assert_eq!(pad_edges(&[7], 1, 1, 1, 3, 2).unwrap().0, [7; 6], "1 × 1");
        assert_eq!(pad_edges(&[7, 8, 9], 1, 3, 1, 2, 3).unwrap().0, [7, 7, 8, 8, 9, 9], "1 × 3");
        assert_eq!(pad_edges(&src, w, h, 1, 2, 2).unwrap().0, src, "a picture already large enough is left as it is");
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 48, ..ProptestConfig::default() })]

        #[test]
        fn hann_blended_windows_of_a_pointwise_model_give_the_whole_run(w in 1u32..70, h in 1u32..70, side in 2u32..24, scale in 1u32..4) {
            let src = picture(w, h);
            prop_assert_eq!(windowed(&src, w, h, side, scale), pointwise(&src, w, h, scale));
        }

        #[test]
        fn windows_cover_the_picture_and_end_flush_with_it(len in 1u32..400, side in 1u32..64, shorter in 0u32..64) {
            let stride = side.saturating_sub(shorter).max(1);
            let len = len.max(side);
            let tiles = plan_windows(len, side, Windows { side, stride }).unwrap();
            prop_assert!(tiles.iter().all(|t| t.input.w == side && t.input.h == side && t.input.x + side <= len));
            prop_assert_eq!(tiles[0].input.x, 0);
            prop_assert_eq!(tiles[tiles.len() - 1].input.x + side, len);
            prop_assert!(tiles.windows(2).all(|p| p[1].input.x > p[0].input.x && p[1].input.x - p[0].input.x <= stride));
        }

        #[test]
        fn uniform_tiling_with_enough_context_is_exact(w in 1u32..60, h in 1u32..60, core in 1u32..16, radius in 0i64..4, scale in 1u32..4) {
            let src = picture(w, h);
            let window = core + 2 * radius as u32;
            prop_assert_eq!(tiled_uniform(&src, w, h, window, radius as u32, radius, scale), box_model(&src, w, h, radius, scale));
        }

        #[test]
        fn tiling_with_enough_context_is_exact(w in 1u32..40, h in 1u32..40, tile in 1u32..16, radius in 0i64..4, scale in 1u32..4) {
            let src = picture(w, h);
            prop_assert_eq!(tiled(&src, w, h, tile, radius as u32, radius, scale), box_model(&src, w, h, radius, scale));
        }
    }
}
