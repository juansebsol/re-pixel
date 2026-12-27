//! The VAE: FLUX.1-schnell's AutoencoderKL (Apache-2.0) on Burn, with native Metal shaders on macOS; FLUX.2's
//! (Apache-2.0) is the same network with 32 latent channels instead of 16 and a 1×1 convolution on each side of the
//! latent, read when the file has them.
//!
//! Learned from the published architecture (Diffusers' AutoencoderKL, Apache-2.0) and the weight file's names and
//! shapes, which give every width and how many blocks there are:
//! - encoder: a 3×3 convolution, down blocks of residual blocks (each two group-normed, SiLU-activated 3×3
//!   convolutions and a 1×1 shortcut when the width changes), a stride-2 convolution after each but the last
//!   (padded on the right and bottom only), a middle of residual block, single-head attention over every position and
//!   residual block, a group norm, SiLU and a 3×3 convolution to twice the latent channels (mean, then log variance);
//! - decoder: a 3×3 convolution, the middle, up blocks of residual blocks each followed (but the last) by a
//!   nearest-neighbour doubling and a 3×3 convolution, a group norm, SiLU and a 3×3 convolution to RGB.
//!
//! Group norms (32 groups, ε 1e-6) and the attention run in f32. The encoder runs in f32, because its latent is what
//! the transformer reads (in f16 it changes the texture the model draws); the decoder runs in f16, which costs
//! nothing visible (54 dB from f32), where the card supports f16.
//!
//! Large convolutions run in strips of output rows. Autotune times every convolution shape once per run of the app,
//! including a direct convolution that never wins and takes up to 27 s on a whole 1024-px layer; on strips of 4096
//! output pixels the first tile's tuning drops from about seven minutes to under one, and a warm tile is no slower.
//!
//! On a graphics card with memory of its own, where the transformer takes turns with the VAE ([`Layers::InStrips`]),
//! what a large convolution reads is made a strip at a time too (the group norm and SiLU before it, the decoder's
//! doubling, the encoder's padding), and each strip is written into the output as it is made, so a full-size layer is
//! held about once rather than three or four times over: what lets a card with 4 GB of its own take a 1024-px tile.
//! The card also draws the desktop, so it finishes a few strips before it is given more ([`crate::pieces`]). It is a
//! little slower and rounds a little differently; a Mac makes each layer whole ([`Layers::Whole`]).

use crate::Fault;
use crate::config::VAE_FACTOR;
use crate::runner::{read, sync};
use crate::weights::{Weights, WeightsError};
use burn::prelude::*;
use burn::tensor::activation::{silu, softmax};
use burn::tensor::module::{conv2d, interpolate};
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions, PadMode};
use burn::tensor::{FloatDType, TensorData};

/// Output pixels per convolution strip.
const STRIP_PIXELS: usize = 4096;
/// Output pixels per strip of a 1×1 convolution where layers are made in strips ([`Layers::InStrips`]).
const POINT_STRIP_PIXELS: usize = 32 * STRIP_PIXELS;
/// Output pixels handed to the card before it finishes them, where layers are made in strips: handed over whole, the
/// large layers left 1.5 s of work waiting on an M5 Pro ([`crate::pieces`]).
const PIXELS_AT_ONCE: usize = 4 * STRIP_PIXELS;
/// The group norms' groups and ε.
const GROUPS: usize = 32;
const NORM_EPS: f64 = 1e-6;
/// Queries per step of the middle attention (2048 × 16384 scores in f32 is 128 MB), and where layers are made in strips,
/// so that a step keeps the card busy for less long ([`crate::pieces`]).
const ATTENTION_CHUNK: usize = 2048;
const ATTENTION_CHUNK_IN_STRIPS: usize = 512;
/// The most a group norm's statistics read at once, counted in f32: as many groups go in at once as fit. The
/// decoder's last layers are 256 channels of a 1024-px tile, which in f32 would be 1 GB at once, twice over.
const NORM_STATS_BYTES: usize = 128 << 20;

/// How the VAE makes a large layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layers {
    /// Each layer's input made whole, then convolved in strips that are joined: the faster way, holding a full-size
    /// layer three or four times over at its peak (about 3 GB for a 1024-px tile). Where the card shares the
    /// computer's memory (a Mac).
    Whole,
    /// What a convolution reads made a strip at a time and each strip written into the output in place, so a
    /// full-size layer is held about once (about 2 GB at the peak for a 1024-px tile): on a graphics card with memory
    /// of its own. A layer small enough for one strip is made whole either way.
    InStrips,
}

struct Conv {
    weight: Tensor<4>,
    bias: Tensor<1>,
    stride: usize,
    pad: usize,
    /// The weights as one matrix, `[out, k·k·in]` in (row, column, channel) order, where the convolution runs as
    /// matrix products ([`GEMM_CONVOLUTIONS`]); `None` elsewhere.
    matrix: Option<Tensor<2>>,
}

/// Rows `a..b` of `x`, `[1, C, H, W]`.
fn rows(x: &Tensor<4>, a: usize, b: usize) -> Tensor<4> {
    let [n, c, _, w] = x.dims();
    x.clone().slice([0..n, 0..c, a..b, 0..w])
}

impl Conv {
    /// The convolution of `x`, made in strips that are joined when the output is large.
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.of(&x, Layers::Whole)
    }

    /// The convolution of `x`, a large one made as `layers` says.
    fn of(&self, x: &Tensor<4>, layers: Layers) -> Tensor<4> {
        let [_, _, h, w] = x.dims();
        self.over([h, w], [0, 0], &|a, b| rows(x, a, b), layers)
    }

    /// Output rows per strip for an input of `[height, width]` with `[right, bottom]` columns and rows of zeros
    /// added, and the output's height and width.
    fn strips(&self, [h, w]: [usize; 2], [right, bottom]: [usize; 2], layers: Layers) -> (usize, usize, usize) {
        let k = self.weight.dims()[2];
        let (s, p) = (self.stride, self.pad);
        let (ho, wo) = ((h + bottom + 2 * p - k) / s + 1, (w + right + 2 * p - k) / s + 1);
        let pixels = match (k, layers) {
            (1, Layers::Whole) => return (ho, ho, wo),
            (1, Layers::InStrips) => POINT_STRIP_PIXELS,
            _ => STRIP_PIXELS,
        };
        let budget = if crate::runner::apple_vulkan() { 9 << 20 } else { GEMM_COLUMN_ELEMENTS };
        let pixels = if self.matrix.is_some() { pixels.min(budget / (k * k * self.weight.dims()[1]).max(1)) } else { pixels };
        ((pixels / wo.max(1)).max(1), ho, wo)
    }

    /// Whether `layers` makes this convolution's input a strip at a time: in strips, and where the output takes more
    /// than one.
    fn in_strips(&self, layers: Layers, size: [usize; 2], added: [usize; 2]) -> bool {
        let (rows, ho, _) = self.strips(size, added, layers);
        layers == Layers::InStrips && rows < ho
    }

    /// The convolution of SiLU(`norm`(x)). In strips, each strip norms only the rows it reads, with the statistics of
    /// the whole of `x`.
    fn after_norm(&self, norm: &Norm, x: &Tensor<4>, layers: Layers) -> Tensor<4> {
        let [_, _, h, w] = x.dims();
        if !self.in_strips(layers, [h, w], [0, 0]) {
            return self.forward(silu(norm.forward(x.clone())));
        }
        let stats = norm.stats(x);
        self.over([h, w], [0, 0], &|a, b| silu(norm.apply(rows(x, a, b), &stats)), layers)
    }

    /// The convolution of `x` doubled by nearest neighbour. In strips, each strip doubles only the rows it reads.
    fn after_doubling(&self, x: &Tensor<4>, layers: Layers) -> Tensor<4> {
        let [_, _, h, w] = x.dims();
        let doubling = |x: Tensor<4>, rows: usize| interpolate(x, InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([rows, 2 * w]));
        if !self.in_strips(layers, [2 * h, 2 * w], [0, 0]) {
            return self.forward(doubling(x.clone(), 2 * h));
        }
        self.over(
            [2 * h, 2 * w],
            [0, 0],
            &|a, b| {
                let (low, high) = (a / 2, b.div_ceil(2));
                rows(&doubling(rows(x, low, high), 2 * (high - low)), a - 2 * low, b - 2 * low)
            },
            layers,
        )
    }

    /// The convolution of `x` with a column of zeros added on the right and a row at the bottom (the encoder's
    /// down-sampling). In strips, they are added to each strip.
    fn after_edge(&self, x: &Tensor<4>, layers: Layers) -> Tensor<4> {
        let [_, _, h, w] = x.dims();
        if !self.in_strips(layers, [h, w], [1, 1]) {
            return self.forward(x.clone().pad((0, 1, 0, 1), PadMode::Constant(0.0)));
        }
        self.over([h, w], [1, 1], &|a, b| rows(x, a, b), layers)
    }

    /// The convolution of an input of `[height, width]` with `[right, bottom]` columns and rows of zeros added, whose
    /// rows `a..b` (of its own height) `input` makes. A large output is made in strips of output rows: each asks for
    /// the input rows it reads, the kernel's halo included, padded with zeros only at the picture's edge. Whole, the
    /// strips are joined at the end; in strips, each is written into the output as it is made.
    fn over(&self, [h, w]: [usize; 2], [right, bottom]: [usize; 2], input: &dyn Fn(usize, usize) -> Tensor<4>, layers: Layers) -> Tensor<4> {
        let [out, _, k, _] = self.weight.dims();
        let (s, p) = (self.stride, self.pad);
        let (rows, ho, wo) = self.strips([h, w], [right, bottom], layers);
        let edged = |x: Tensor<4>, top: usize, below: usize| if right + top + below > 0 { x.pad((0, right, top, below), PadMode::Constant(0.0)) } else { x };
        let apply = |x, vertical| match &self.matrix {
            Some(matrix) => self.forward_as_products(x, matrix, vertical),
            None => conv2d(x, self.weight.clone(), Some(self.bias.clone()), ConvOptions::new([s, s], [vertical, p], [1, 1], 1)),
        };
        if rows >= ho {
            return apply(edged(input(0, h), 0, bottom), p);
        }
        let (mut joined, mut output) = (Vec::new(), None);
        if layers == Layers::InStrips {
            output = Some(Tensor::<4>::empty([1, out, ho, wo], (&self.weight.device(), self.weight.dtype())));
        }
        let (mut r, mut waiting) = (0, 0);
        while r < ho {
            let n = rows.min(ho - r);
            let start = (r * s) as isize - p as isize;
            let end = ((r + n - 1) * s + k) as isize - p as isize;
            let (top, below) = ((-start).max(0) as usize, (end - h as isize).max(0) as usize);
            let (a, b) = (start.max(0) as usize, (end.max(0) as usize).min(h));
            let strip = apply(edged(input(a, b), top, below), 0);
            match output.take() {
                Some(o) => output = Some(o.slice_assign([0..1, 0..out, r..r + n, 0..wo], strip)),
                None => joined.push(strip),
            }
            r += n;
            waiting += n * wo;
            if layers == Layers::InStrips && waiting >= PIXELS_AT_ONCE {
                // A card lost here is reported by the wait after the layer.
                let _ = self.weight.device().sync();
                waiting = 0;
            }
        }
        output.unwrap_or_else(|| Tensor::cat(joined, 2))
    }

    /// Unfold each patch as a view, then put kernel offsets before channels to match as_matrix.
    fn forward_as_products(&self, x: Tensor<4>, matrix: &Tensor<2>, vertical: usize) -> Tensor<4> {
        let [out, c, k, _] = self.weight.dims();
        let p = self.pad;
        let x = if p + vertical == 0 { x } else { x.pad((p, p, vertical, vertical), PadMode::Constant(0.0)) };
        let windows = x.unfold::<5, _>(2, k, self.stride).unfold::<6, _>(3, k, self.stride);
        let [_, _, rows, width, _, _] = windows.dims();
        let columns = windows.permute([0, 4, 5, 1, 2, 3]).reshape([k * k * c, rows * width]);
        let y = matrix.clone().matmul(columns) + self.bias.clone().reshape([out, 1]);
        y.reshape([1, out, rows, width])
    }
}

/// A convolution's weights `[out, in, k, k]` as the matrix [`Conv::forward_as_products`] multiplies by.
fn as_matrix(weight: &Tensor<4>) -> Tensor<2> {
    let [out, input, k, _] = weight.dims();
    weight.clone().permute([0, 2, 3, 1]).reshape([out, k * k * input])
}

/// Burn's matrix products ran six times faster than its convolutions on an RTX 3090.
/// Apple Vulkan also benefits from using them for stride-2 downsampling.
const GEMM_CONVOLUTIONS: bool = cfg!(target_os = "linux");
/// The most elements a strip's stacked inputs may hold (64 Mi: 128 MB in f16, 256 MB in f32); twice as many is no
/// faster on an RTX 3090.
const GEMM_COLUMN_ELEMENTS: usize = 64 << 20;

struct Norm {
    scale: Tensor<4>,
    shift: Tensor<4>,
    dtype: FloatDType,
}

/// A group norm's statistics: each group's mean and standard deviation, `[N, groups, 1]` in f32.
type Stats = (Tensor<3>, Tensor<3>);

impl Norm {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [n, c, h, w] = x.dims();
        let g = x.cast(FloatDType::F32).reshape([n, GROUPS, (c / GROUPS) * h * w]);
        let (var, mean) = g.clone().var_mean_bias(2);
        let y = (g - mean) / var.add_scalar(NORM_EPS).sqrt();
        (y.reshape([n, c, h, w]) * self.scale.clone() + self.shift.clone()).cast(self.dtype)
    }

    /// The statistics of the whole of `x`, a few groups at a time ([`NORM_STATS_BYTES`]).
    fn stats(&self, x: &Tensor<4>) -> Stats {
        self.stats_within(x, NORM_STATS_BYTES)
    }

    /// The statistics of the whole of `x`, reading as many groups at once as fit in `bytes` in f32. Each group's are
    /// its own, whichever groups it is read with.
    fn stats_within(&self, x: &Tensor<4>, bytes: usize) -> Stats {
        let [n, c, h, w] = x.dims();
        let (width, size) = (c / GROUPS, (c / GROUPS) * h * w);
        // Each row's first, then the rows' together: the variance within the rows plus the variance between them. The
        // card works on every row at once, where one number from each whole group keeps it busy a few at a time.
        let of = |groups: Tensor<4>, count: usize| {
            let (within, means) = groups.cast(FloatDType::F32).reshape([n, count, width * h, w]).var_mean_bias(3);
            let (between, mean) = means.reshape([n, count, width * h]).var_mean_bias(2);
            let var = within.reshape([n, count, width * h]).mean_dim(2) + between;
            (mean, var.add_scalar(NORM_EPS).sqrt())
        };
        let at_once = (bytes / (n * size * 4).max(1)).clamp(1, GROUPS);
        if at_once == GROUPS {
            return of(x.clone(), GROUPS);
        }
        let (mut means, mut deviations) = (Vec::new(), Vec::new());
        for first in (0..GROUPS).step_by(at_once) {
            let count = at_once.min(GROUPS - first);
            let (mean, deviation) = of(x.clone().slice([0..n, first * width..(first + count) * width, 0..h, 0..w]), count);
            means.push(mean);
            deviations.push(deviation);
        }
        (Tensor::cat(means, 1), Tensor::cat(deviations, 1))
    }

    /// `x`, all of a tensor or rows of it, normed with the whole tensor's `stats`.
    fn apply(&self, x: Tensor<4>, (mean, deviation): &Stats) -> Tensor<4> {
        let [n, c, h, w] = x.dims();
        let y = (x.cast(FloatDType::F32).reshape([n, GROUPS, (c / GROUPS) * h * w]) - mean.clone()) / deviation.clone();
        (y.reshape([n, c, h, w]) * self.scale.clone() + self.shift.clone()).cast(self.dtype)
    }
}

struct Resnet {
    norm1: Norm,
    conv1: Conv,
    norm2: Norm,
    conv2: Conv,
    shortcut: Option<Conv>,
}

impl Resnet {
    fn forward(&self, x: Tensor<4>, layers: Layers) -> Tensor<4> {
        let h = self.conv1.after_norm(&self.norm1, &x, layers);
        let h = self.conv2.after_norm(&self.norm2, &h, layers);
        match &self.shortcut {
            Some(c) => c.of(&x, layers) + h,
            None => x + h,
        }
    }
}

/// A linear layer as (Wᵀ `[in, out]`, bias `[1, out]`), f32.
type Linear = (Tensor<2>, Tensor<2>);

struct Attention {
    norm: Norm,
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
    dtype: FloatDType,
}

impl Attention {
    /// One head over every position, in f32, queries in chunks.
    fn forward(&self, x: Tensor<4>, device: &Device, layers: Layers) -> Result<Tensor<4>, Fault> {
        let [n, c, h, w] = x.dims();
        let l = h * w;
        let t = self.norm.forward(x.clone()).cast(FloatDType::F32).reshape([c, l]).transpose();
        let apply = |t: Tensor<2>, (w, b): &Linear| t.matmul(w.clone()) + b.clone();
        let q = apply(t.clone(), &self.query);
        let kt = apply(t.clone(), &self.key).transpose();
        let v = apply(t, &self.value);
        let scale = 1.0 / (c as f64).sqrt();
        let chunk = if layers == Layers::InStrips { ATTENTION_CHUNK_IN_STRIPS } else { ATTENTION_CHUNK };
        let mut parts = Vec::with_capacity(l.div_ceil(chunk));
        let mut s = 0;
        while s < l {
            let len = chunk.min(l - s);
            let scores = q.clone().slice([s..s + len, 0..c]).matmul(kt.clone()).mul_scalar(scale);
            parts.push(softmax(scores, 1).matmul(v.clone()));
            sync(device, "the middle attention")?;
            s += len;
        }
        let o = apply(Tensor::cat(parts, 0), &self.out);
        Ok(x + o.transpose().reshape([n, c, h, w]).cast(self.dtype))
    }
}

struct Middle {
    first: Resnet,
    attention: Attention,
    second: Resnet,
}

/// Reads tensors onto the device in one working precision, checking each shape against the widths so far.
struct Builder<'a> {
    weights: &'a mut Weights,
    device: &'a Device,
    dtype: FloatDType,
}

impl Builder<'_> {
    fn floats(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, WeightsError> {
        self.weights.floats(name, shape)
    }

    fn conv(&mut self, prefix: &str, input: usize, stride: usize) -> Result<(Conv, usize), WeightsError> {
        let name = format!("{prefix}.weight");
        let shape = self.weights.entry(&name)?.shape;
        let (out, k) = match shape.as_slice() {
            [out, i, k, k2] if *i == input && k == k2 && k % 2 == 1 => (*out, *k),
            _ => return Err(WeightsError::Shape { name, got: shape, want: vec![0, input, 3, 3] }),
        };
        let weight = self.floats(&name, &[out, input, k, k])?;
        let bias = self.floats(&format!("{prefix}.bias"), &[out])?;
        // The down-sampling convolutions pad on the right and bottom themselves; the others pad by half the kernel.
        let pad = if stride == 1 { k / 2 } else { 0 };
        let weight = Tensor::<4>::from_data(TensorData::new(weight, [out, input, k, k]), self.device).cast(self.dtype);
        let matrix = (GEMM_CONVOLUTIONS && (stride == 1 || crate::runner::apple_vulkan())).then(|| as_matrix(&weight));
        let conv = Conv { weight, bias: Tensor::<1>::from_data(TensorData::new(bias, [out]), self.device).cast(self.dtype), stride, pad, matrix };
        Ok((conv, out))
    }

    /// The convolution `prefix` from `channels` to as many, or `None` when the file has none.
    fn same_width(&mut self, prefix: &str, channels: usize) -> Result<Option<Conv>, WeightsError> {
        if !self.weights.has(&format!("{prefix}.weight")) {
            return Ok(None);
        }
        let (conv, out) = self.conv(prefix, channels, 1)?;
        if out != channels {
            return Err(WeightsError::Config(format!("{prefix} changes the width")));
        }
        Ok(Some(conv))
    }

    fn norm(&mut self, prefix: &str, channels: usize) -> Result<Norm, WeightsError> {
        if !channels.is_multiple_of(GROUPS) {
            return Err(WeightsError::Config(format!("{prefix} has {channels} channels, not a multiple of {GROUPS} groups")));
        }
        let scale = self.floats(&format!("{prefix}.weight"), &[channels])?;
        let shift = self.floats(&format!("{prefix}.bias"), &[channels])?;
        let column = |v: Vec<f32>| Tensor::<1>::from_data(TensorData::new(v, [channels]), self.device).cast(FloatDType::F32).reshape([1, channels, 1, 1]);
        Ok(Norm { scale: column(scale), shift: column(shift), dtype: self.dtype })
    }

    fn linear(&mut self, prefix: &str, channels: usize) -> Result<Linear, WeightsError> {
        let w = self.floats(&format!("{prefix}.weight"), &[channels, channels])?;
        let b = self.floats(&format!("{prefix}.bias"), &[channels])?;
        let w = Tensor::<2>::from_data(TensorData::new(w, [channels, channels]), self.device).cast(FloatDType::F32).transpose();
        let b = Tensor::<1>::from_data(TensorData::new(b, [channels]), self.device).cast(FloatDType::F32).unsqueeze_dim(0);
        Ok((w, b))
    }

    fn resnet(&mut self, prefix: &str, input: usize) -> Result<(Resnet, usize), WeightsError> {
        let norm1 = self.norm(&format!("{prefix}.norm1"), input)?;
        let (conv1, out) = self.conv(&format!("{prefix}.conv1"), input, 1)?;
        let norm2 = self.norm(&format!("{prefix}.norm2"), out)?;
        let (conv2, out2) = self.conv(&format!("{prefix}.conv2"), out, 1)?;
        if out2 != out {
            return Err(WeightsError::Config(format!("{prefix}.conv2 changes the width")));
        }
        let shortcut = if self.weights.has(&format!("{prefix}.conv_shortcut.weight")) {
            let (c, o) = self.conv(&format!("{prefix}.conv_shortcut"), input, 1)?;
            if o != out {
                return Err(WeightsError::Config(format!("{prefix}.conv_shortcut does not match the block's width")));
            }
            Some(c)
        } else if input != out {
            return Err(WeightsError::Missing(format!("{prefix}.conv_shortcut.weight")));
        } else {
            None
        };
        Ok((Resnet { norm1, conv1, norm2, conv2, shortcut }, out))
    }

    fn middle(&mut self, prefix: &str, channels: usize) -> Result<Middle, WeightsError> {
        let (first, c1) = self.resnet(&format!("{prefix}.resnets.0"), channels)?;
        let a = format!("{prefix}.attentions.0");
        let attention = Attention {
            norm: self.norm(&format!("{a}.group_norm"), c1)?,
            query: self.linear(&format!("{a}.to_q"), c1)?,
            key: self.linear(&format!("{a}.to_k"), c1)?,
            value: self.linear(&format!("{a}.to_v"), c1)?,
            out: self.linear(&format!("{a}.to_out.0"), c1)?,
            dtype: self.dtype,
        };
        let (second, c2) = self.resnet(&format!("{prefix}.resnets.1"), c1)?;
        if c2 != channels {
            return Err(WeightsError::Config(format!("{prefix} changes the width")));
        }
        Ok(Middle { first, attention, second })
    }
}

/// How many consecutive `prefix.{i}.{probe}` the file has.
fn count(weights: &Weights, prefix: &str, probe: &str) -> usize {
    (0..).take_while(|i| weights.has(&format!("{prefix}.{i}.{probe}"))).count()
}

type Stage = (Vec<Resnet>, Option<Conv>);

/// The VAE on one device.
pub(crate) struct Vae {
    device: Device,
    layers: Layers,
    /// The latent's channels.
    latent: usize,
    encoder_dtype: FloatDType,
    decoder_dtype: FloatDType,
    encode_in: Conv,
    down: Vec<Stage>,
    encode_middle: Middle,
    encode_norm: Norm,
    encode_out: Conv,
    /// The 1×1 convolutions after the encoder and before the decoder, where the file has them.
    after_encoder: Option<Conv>,
    before_decoder: Option<Conv>,
    decode_in: Conv,
    decode_middle: Middle,
    up: Vec<Stage>,
    decode_norm: Norm,
    decode_out: Conv,
}

impl Vae {
    /// Reads the VAE, whose latent has `latent` channels, from `weights`. `half_decoder`: decode in f16. `layers`: how
    /// its large layers are made.
    pub(crate) fn load(weights: &mut Weights, device: &Device, latent: usize, half_decoder: bool, layers: Layers) -> Result<Vae, WeightsError> {
        let encoder_dtype = FloatDType::F32;
        let decoder_dtype = if half_decoder { FloatDType::F16 } else { FloatDType::F32 };
        let downs = count(weights, "encoder.down_blocks", "resnets.0.conv1.weight");
        let ups = count(weights, "decoder.up_blocks", "resnets.0.conv1.weight");
        // A latent one eighth of the tile: three halvings, so four blocks each way.
        if downs != 4 || ups != 4 || 1 << (downs - 1) != VAE_FACTOR {
            return Err(WeightsError::Config("the VAE does not have four blocks each way".to_owned()));
        }
        let mut b = Builder { weights, device, dtype: encoder_dtype };
        let (encode_in, mut c) = b.conv("encoder.conv_in", 3, 1)?;
        let mut down = Vec::with_capacity(downs);
        for i in 0..downs {
            let p = format!("encoder.down_blocks.{i}");
            let layers = count(b.weights, &format!("{p}.resnets"), "conv1.weight");
            let mut res = Vec::with_capacity(layers);
            for j in 0..layers {
                let (r, out) = b.resnet(&format!("{p}.resnets.{j}"), c)?;
                res.push(r);
                c = out;
            }
            let ds = if i + 1 < downs {
                let (conv, out) = b.conv(&format!("{p}.downsamplers.0.conv"), c, 2)?;
                c = out;
                Some(conv)
            } else {
                None
            };
            down.push((res, ds));
        }
        let encode_middle = b.middle("encoder.mid_block", c)?;
        let encode_norm = b.norm("encoder.conv_norm_out", c)?;
        let (encode_out, moments) = b.conv("encoder.conv_out", c, 1)?;
        if moments != 2 * latent {
            return Err(WeightsError::Config(format!("the VAE's latent does not have {latent} channels")));
        }
        let after_encoder = b.same_width("quant_conv", moments)?;

        b.dtype = decoder_dtype;
        let before_decoder = b.same_width("post_quant_conv", latent)?;
        let (decode_in, mut c) = b.conv("decoder.conv_in", latent, 1)?;
        let decode_middle = b.middle("decoder.mid_block", c)?;
        let mut up = Vec::with_capacity(ups);
        for i in 0..ups {
            let p = format!("decoder.up_blocks.{i}");
            let layers = count(b.weights, &format!("{p}.resnets"), "conv1.weight");
            let mut res = Vec::with_capacity(layers);
            for j in 0..layers {
                let (r, out) = b.resnet(&format!("{p}.resnets.{j}"), c)?;
                res.push(r);
                c = out;
            }
            let us = if i + 1 < ups {
                let (conv, out) = b.conv(&format!("{p}.upsamplers.0.conv"), c, 1)?;
                c = out;
                Some(conv)
            } else {
                None
            };
            up.push((res, us));
        }
        let decode_norm = b.norm("decoder.conv_norm_out", c)?;
        let (decode_out, rgb) = b.conv("decoder.conv_out", c, 1)?;
        if rgb != 3 {
            return Err(WeightsError::Config("the VAE does not decode to RGB".to_owned()));
        }
        Ok(Vae {
            device: device.clone(),
            layers,
            latent,
            encoder_dtype,
            decoder_dtype,
            encode_in,
            down,
            encode_middle,
            encode_norm,
            encode_out,
            after_encoder,
            before_decoder,
            decode_in,
            decode_middle,
            up,
            decode_norm,
            decode_out,
        })
    }

    fn sync(&self) -> Result<(), Fault> {
        sync(&self.device, "the VAE")?;
        crate::runner::ease_pressure(&self.device);
        Ok(())
    }

    /// `tile`: `[3, S, S]` in 0..1. Returns the latent's mean, `[C, S/8, S/8]`, not scaled.
    pub(crate) fn encode(&self, tile: Vec<f32>, side: usize, stop: &dyn Fn() -> bool) -> Result<Vec<f32>, Fault> {
        let x = Tensor::<4>::from_data(TensorData::new(tile, [1, 3, side, side]), &self.device).mul_scalar(2.0).sub_scalar(1.0).cast(self.encoder_dtype);
        let mut x = self.encode_in.forward(x);
        for (res, ds) in &self.down {
            for r in res {
                x = r.forward(x, self.layers);
                self.sync()?;
            }
            if stop() {
                return Err(Fault::Cancelled);
            }
            if let Some(c) = ds {
                if crate::runner::apple_vulkan() {
                    self.device.memory_cleanup();
                }
                x = c.after_edge(&x, self.layers);
                self.sync()?;
            }
        }
        let m = &self.encode_middle;
        let x = m.second.forward(m.attention.forward(m.first.forward(x, self.layers), &self.device, self.layers)?, self.layers);
        let moments = self.encode_out.after_norm(&self.encode_norm, &x, self.layers);
        let moments = self.after_encoder.iter().fold(moments, |x, c| c.forward(x));
        let l = side / VAE_FACTOR;
        let mean = moments.slice([0..1, 0..self.latent, 0..l, 0..l]).cast(FloatDType::F32);
        let v = read(mean, "reading the latent back");
        self.device.memory_cleanup();
        v
    }

    /// `latent`: `[C, L, L]`, not scaled. Returns `[3, 8L, 8L]` in 0..1.
    pub(crate) fn decode(&self, latent: Vec<f32>, l: usize, stop: &dyn Fn() -> bool) -> Result<Vec<f32>, Fault> {
        let z = Tensor::<4>::from_data(TensorData::new(latent, [1, self.latent, l, l]), &self.device).cast(self.decoder_dtype);
        let z = self.before_decoder.iter().fold(z, |x, c| c.forward(x));
        let m = &self.decode_middle;
        let first = m.first.forward(self.decode_in.forward(z), self.layers);
        let mut x = m.second.forward(m.attention.forward(first, &self.device, self.layers)?, self.layers);
        self.sync()?;
        for (res, us) in &self.up {
            for r in res {
                x = r.forward(x, self.layers);
                self.sync()?;
            }
            if stop() {
                return Err(Fault::Cancelled);
            }
            if let Some(c) = us {
                if crate::runner::apple_vulkan() {
                    self.device.memory_cleanup();
                }
                x = c.after_doubling(&x, self.layers);
                self.sync()?;
            }
        }
        let img = self.decode_out.after_norm(&self.decode_norm, &x, self.layers).cast(FloatDType::F32).clamp(-1.0, 1.0).add_scalar(1.0).mul_scalar(0.5);
        let v = read(img, "reading the picture back");
        self.device.memory_cleanup();
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tensor of `shape` filled with a fixed pattern in -1..1.
    fn pattern<const D: usize>(shape: [usize; D], seed: f32, device: &Device) -> Tensor<D> {
        let n = shape.iter().product::<usize>();
        let values: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.618 + seed) * 12.9898).sin()).collect();
        Tensor::<D>::from_data(TensorData::new(values, shape), device)
    }

    fn conv(input: usize, output: usize, k: usize, stride: usize, seed: f32, device: &Device) -> Conv {
        let weight = pattern([output, input, k, k], seed, device).mul_scalar(1.0 / (input * k * k) as f64);
        Conv { matrix: None, weight, bias: pattern([output], seed + 1.0, device).mul_scalar(0.1), stride, pad: if stride == 1 { k / 2 } else { 0 } }
    }

    fn norm(channels: usize, seed: f32, device: &Device) -> Norm {
        let column = |s: f32| pattern([channels], s, device).reshape([1, channels, 1, 1]);
        Norm { scale: column(seed).add_scalar(1.0), shift: column(seed + 1.0).mul_scalar(0.1), dtype: FloatDType::F32 }
    }

    /// The group norm as one whole-tensor computation, as the VAE made it before its layers went in strips.
    fn whole_norm(n: &Norm, x: Tensor<4>) -> Tensor<4> {
        let [b, c, h, w] = x.dims();
        let g = x.reshape([b, GROUPS, (c / GROUPS) * h * w]);
        let (var, mean) = g.clone().var_mean_bias(2);
        ((g - mean) / var.add_scalar(NORM_EPS).sqrt()).reshape([b, c, h, w]) * n.scale.clone() + n.shift.clone()
    }

    fn whole_conv(c: &Conv, x: Tensor<4>) -> Tensor<4> {
        conv2d(x, c.weight.clone(), Some(c.bias.clone()), ConvOptions::new([c.stride, c.stride], [c.pad, c.pad], [1, 1], 1))
    }

    /// The largest difference between `a` and `b`, which must be the same shape.
    fn largest_difference(a: Tensor<4>, b: Tensor<4>) -> f32 {
        assert_eq!(a.dims(), b.dims());
        (a - b).abs().max().into_scalar::<f32>()
    }

    /// What a layer made in strips may differ by from the whole computation: rounding in f32 where the strips' and
    /// the whole layer's convolutions add up in another order. A strip off by a row or a column is wrong by far more.
    const ROUNDING: f32 = 1e-4;

    #[test]
    fn a_residual_block_made_in_strips_gives_the_whole_layers_result() {
        if !crate::gpu::available(true) {
            return;
        }
        let device = crate::runner::device();
        // 150 rows of 64: output strips of 64, 64 and 22 rows, so every kind of strip edge is crossed.
        let x = pattern([1, 32, 150, 64], 0.5, &device);
        let block = Resnet {
            norm1: norm(32, 2.0, &device),
            conv1: conv(32, 64, 3, 1, 3.0, &device),
            norm2: norm(64, 4.0, &device),
            conv2: conv(64, 64, 3, 1, 5.0, &device),
            shortcut: Some(conv(32, 64, 1, 1, 6.0, &device)),
        };
        let h = whole_conv(&block.conv1, silu(whole_norm(&block.norm1, x.clone())));
        let h = whole_conv(&block.conv2, silu(whole_norm(&block.norm2, h)));
        let whole = block.shortcut.as_ref().map_or_else(|| x.clone(), |c| whole_conv(c, x.clone())) + h;
        let difference = largest_difference(block.forward(x, Layers::InStrips), whole);
        assert!(difference < ROUNDING, "the strips differ from the whole block by {difference}");
    }

    #[test]
    fn a_group_norm_read_a_few_groups_at_a_time_has_the_whole_tensors_statistics() {
        if !crate::gpu::available(true) {
            return;
        }
        let device = crate::runner::device();
        let x = pattern([1, 64, 40, 50], 1.5, &device);
        let n = norm(64, 9.0, &device);
        // Five groups at a time, then two: the last read holds fewer groups than the others.
        let (whole_mean, whole_deviation) = n.stats_within(&x, usize::MAX);
        let group = 2 * 40 * 50 * 4;
        let (mean, deviation) = n.stats_within(&x, 5 * group);
        let differences = [(mean - whole_mean).abs().max(), (deviation - whole_deviation).abs().max()].map(|d| d.into_scalar::<f32>());
        assert!(differences.iter().all(|d| *d < 1e-6), "the statistics differ by {differences:?}");
    }

    #[test]
    fn a_doubling_made_in_strips_gives_the_whole_layers_result() {
        if !crate::gpu::available(true) {
            return;
        }
        let device = crate::runner::device();
        // Doubled to 82 × 132: output strips of 31, 31 and 20 rows, whose input rows start on even and odd rows of the
        // doubling.
        let x = pattern([1, 16, 41, 66], 0.25, &device);
        let c = conv(16, 16, 3, 1, 7.0, &device);
        let doubled = interpolate(x.clone(), InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([82, 132]));
        let difference = largest_difference(c.after_doubling(&x, Layers::InStrips), whole_conv(&c, doubled));
        assert!(difference < ROUNDING, "the strips differ from the whole doubling by {difference}");
    }

    #[test]
    fn a_down_sampling_made_in_strips_gives_the_whole_layers_result() {
        if !crate::gpu::available(true) {
            return;
        }
        let device = crate::runner::device();
        // 130 rows of 256, padded on the right and bottom, at stride 2: output strips of 32, 32 and 1 rows, the last
        // reading the added row of zeros.
        let x = pattern([1, 8, 130, 256], 0.75, &device);
        let mut c = conv(8, 8, 3, 2, 8.0, &device);
        let reference = whole_conv(&c, x.clone().pad((0, 1, 0, 1), PadMode::Constant(0.0)));
        let difference = largest_difference(c.after_edge(&x, Layers::InStrips), reference.clone());
        assert!(difference < ROUNDING, "the strips differ from the whole down-sampling by {difference}");
        let matrix = as_matrix(&c.weight);
        // The last output row reads two input rows and the padded edge.
        let last = rows(&x, 128, 130).pad((0, 1, 0, 1), PadMode::Constant(0.0));
        assert!(largest_difference(c.forward_as_products(last, &matrix, 0), rows(&reference, 64, 65)) < ROUNDING);
        c.matrix = Some(matrix);
        assert!(largest_difference(c.after_edge(&x, Layers::InStrips), reference) < ROUNDING);
    }

    #[test]
    fn convolutions_as_matrix_products_give_burns_convolution() {
        if !crate::gpu::available(true) {
            return;
        }
        let device = crate::runner::device();
        for k in [1, 3] {
            let mut c = conv(32, 24, k, 1, 2.0, &device);
            let x = pattern([1, 32, 37, 29], 1.0, &device);
            let reference = whole_conv(&c, x.clone());
            c.matrix = Some(as_matrix(&c.weight));
            let result = c.forward(x.clone());
            assert!(largest_difference(result, reference.clone()) < ROUNDING);
            if k == 3 {
                let middle = c.forward_as_products(rows(&x, 3, 10), c.matrix.as_ref().unwrap(), 0);
                assert!(largest_difference(middle, rows(&reference, 4, 9)) < ROUNDING);
            }
        }
    }
}
