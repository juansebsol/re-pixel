//! The VAE: FLUX.1-schnell's AutoencoderKL (Apache-2.0) on Burn, with native Metal shaders on macOS.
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
//! On Linux the stride-1 convolutions run as matrix products instead ([`Conv::forward_as_products`]): on an RTX 3090
//! Burn's convolution kernels (WGSL) reach about 1 trillion operations a second against 5 to 9 for its matrix
//! products, and a 1024-px tile's encode and decode take 3.1 s instead of 49 s, closer to the publisher's results
//! (48.1 dB against 43.8 dB on its reference crop).

use crate::Fault;
use crate::config::{LATENT_CHANNELS, VAE_FACTOR};
use crate::weights::{Weights, WeightsError};
use burn::prelude::*;
use burn::tensor::activation::{silu, softmax};
use burn::tensor::module::{conv2d, interpolate};
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions, PadMode};
use burn::tensor::{FloatDType, TensorData};

/// Output pixels per convolution strip.
const STRIP_PIXELS: usize = 4096;
/// The group norms' groups and ε.
const GROUPS: usize = 32;
const NORM_EPS: f64 = 1e-6;
/// Queries per step of the middle attention (2048 × 16384 scores in f32 is 128 MB).
const ATTENTION_CHUNK: usize = 2048;

struct Conv {
    weight: Tensor<4>,
    bias: Tensor<1>,
    stride: usize,
    pad: usize,
    /// The weights as one matrix, `[out, k·k·in]` in (row, column, channel) order, where the convolution runs as
    /// matrix products ([`GEMM_CONVOLUTIONS`]); `None` elsewhere.
    matrix: Option<Tensor<2>>,
}

impl Conv {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        if let Some(matrix) = &self.matrix {
            return self.forward_as_products(x, matrix, GEMM_COLUMN_ELEMENTS);
        }
        let [_, c, h, w] = x.dims();
        let k = self.weight.dims()[2];
        let (s, p) = (self.stride, self.pad);
        let (ho, wo) = ((h + 2 * p - k) / s + 1, (w + 2 * p - k) / s + 1);
        let rows = (STRIP_PIXELS / wo.max(1)).max(1);
        if k == 1 || rows >= ho {
            return conv2d(x, self.weight.clone(), Some(self.bias.clone()), ConvOptions::new([s, s], [p, p], [1, 1], 1));
        }
        // Each strip takes its input rows with the kernel's halo, padded with zeros only at the picture's edge.
        let mut strips = Vec::with_capacity(ho.div_ceil(rows));
        let mut r = 0;
        while r < ho {
            let n = rows.min(ho - r);
            let start = (r * s) as isize - p as isize;
            let end = ((r + n - 1) * s + k) as isize - p as isize;
            let (top, bottom) = ((-start).max(0) as usize, (end - h as isize).max(0) as usize);
            let (a, b) = (start.max(0) as usize, (end.max(0) as usize).min(h));
            let mut strip = x.clone().slice([0..1, 0..c, a..b, 0..w]);
            if top > 0 || bottom > 0 {
                strip = strip.pad((0, 0, top, bottom), PadMode::Constant(0.0));
            }
            strips.push(conv2d(strip, self.weight.clone(), Some(self.bias.clone()), ConvOptions::new([s, s], [0, p], [1, 1], 1)));
            r += n;
        }
        Tensor::cat(strips, 2)
    }

    /// The convolution as matrix products, one per strip of output rows: the k² shifted views of the padded input
    /// stacked into `[k·k·in, rows·width]` (im2col), multiplied by the weights' matrix. Stride 1 only. The same sums
    /// as Burn's convolution, in another order. A strip's stacked inputs hold at most `budget` elements.
    fn forward_as_products(&self, x: Tensor<4>, matrix: &Tensor<2>, budget: usize) -> Tensor<4> {
        let [_, c, h, w] = x.dims();
        let [out, _, k, _] = self.weight.dims();
        let p = self.pad;
        let bias = self.bias.clone().reshape([out, 1]);
        if k == 1 {
            let y = matrix.clone().matmul(x.reshape([c, h * w])) + bias;
            return y.reshape([1, out, h, w]);
        }
        let x = if p > 0 { x.pad((p, p, p, p), PadMode::Constant(0.0)) } else { x };
        let (ho, wo) = (h + 2 * p - k + 1, w + 2 * p - k + 1);
        let rows = (budget / (k * k * c * wo).max(1)).max(1);
        let mut strips = Vec::with_capacity(ho.div_ceil(rows));
        let mut r = 0;
        while r < ho {
            let n = rows.min(ho - r);
            let shifted: Vec<Tensor<2>> =
                (0..k * k).map(|i| x.clone().slice([0..1, 0..c, r + i / k..r + i / k + n, i % k..i % k + wo]).reshape([c, n * wo])).collect();
            let y = matrix.clone().matmul(Tensor::cat(shifted, 0)) + bias.clone();
            strips.push(y.reshape([1, out, n, wo]));
            r += n;
        }
        Tensor::cat(strips, 2)
    }
}

/// A convolution's weights `[out, in, k, k]` as the matrix [`Conv::forward_as_products`] multiplies by.
fn as_matrix(weight: &Tensor<4>) -> Tensor<2> {
    let [out, input, k, _] = weight.dims();
    weight.clone().permute([0, 2, 3, 1]).reshape([out, k * k * input])
}

/// Whether the stride-1 convolutions run as matrix products ([`Conv::forward_as_products`]): on Linux, where Burn's
/// convolution kernels reach about a sixth of its matrix products' speed on an RTX 3090 (docs/hardware-support.md).
/// Elsewhere Burn's own convolution, as measured there.
const GEMM_CONVOLUTIONS: bool = cfg!(target_os = "linux");
/// The most elements a strip's stacked inputs may hold (64 Mi: 128 MB in f16, 256 MB in f32); twice as many is no
/// faster on an RTX 3090.
const GEMM_COLUMN_ELEMENTS: usize = 64 << 20;

struct Norm {
    scale: Tensor<4>,
    shift: Tensor<4>,
    dtype: FloatDType,
}

impl Norm {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [n, c, h, w] = x.dims();
        let g = x.cast(FloatDType::F32).reshape([n, GROUPS, (c / GROUPS) * h * w]);
        let (var, mean) = g.clone().var_mean_bias(2);
        let y = (g - mean) / var.add_scalar(NORM_EPS).sqrt();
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
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let h = self.conv1.forward(silu(self.norm1.forward(x.clone())));
        let h = self.conv2.forward(silu(self.norm2.forward(h)));
        match &self.shortcut {
            Some(c) => c.forward(x) + h,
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
    fn forward(&self, x: Tensor<4>, device: &Device) -> Tensor<4> {
        let [n, c, h, w] = x.dims();
        let l = h * w;
        let t = self.norm.forward(x.clone()).cast(FloatDType::F32).reshape([c, l]).transpose();
        let apply = |t: Tensor<2>, (w, b): &Linear| t.matmul(w.clone()) + b.clone();
        let q = apply(t.clone(), &self.query);
        let kt = apply(t.clone(), &self.key).transpose();
        let v = apply(t, &self.value);
        let scale = 1.0 / (c as f64).sqrt();
        let mut parts = Vec::with_capacity(l.div_ceil(ATTENTION_CHUNK));
        let mut s = 0;
        while s < l {
            let len = ATTENTION_CHUNK.min(l - s);
            let scores = q.clone().slice([s..s + len, 0..c]).matmul(kt.clone()).mul_scalar(scale);
            parts.push(softmax(scores, 1).matmul(v.clone()));
            let _ = device.sync();
            s += len;
        }
        let o = apply(Tensor::cat(parts, 0), &self.out);
        x + o.transpose().reshape([n, c, h, w]).cast(self.dtype)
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
        let matrix = (GEMM_CONVOLUTIONS && stride == 1).then(|| as_matrix(&weight));
        let conv = Conv { weight, bias: Tensor::<1>::from_data(TensorData::new(bias, [out]), self.device).cast(self.dtype), stride, pad, matrix };
        Ok((conv, out))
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
    encoder_dtype: FloatDType,
    decoder_dtype: FloatDType,
    encode_in: Conv,
    down: Vec<Stage>,
    encode_middle: Middle,
    encode_norm: Norm,
    encode_out: Conv,
    decode_in: Conv,
    decode_middle: Middle,
    up: Vec<Stage>,
    decode_norm: Norm,
    decode_out: Conv,
}

impl Vae {
    /// Reads the VAE from `weights`. `half_decoder`: decode in f16.
    pub(crate) fn load(weights: &mut Weights, device: &Device, half_decoder: bool) -> Result<Vae, WeightsError> {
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
        if moments != 2 * LATENT_CHANNELS {
            return Err(WeightsError::Config(format!("the VAE's latent does not have {LATENT_CHANNELS} channels")));
        }

        b.dtype = decoder_dtype;
        let (decode_in, mut c) = b.conv("decoder.conv_in", LATENT_CHANNELS, 1)?;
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
        let _ = device.sync();
        Ok(Vae {
            device: device.clone(),
            encoder_dtype,
            decoder_dtype,
            encode_in,
            down,
            encode_middle,
            encode_norm,
            encode_out,
            decode_in,
            decode_middle,
            up,
            decode_norm,
            decode_out,
        })
    }

    fn sync(&self) {
        let _ = self.device.sync();
    }

    /// `tile`: `[3, S, S]` in 0..1. Returns the latent's mean, `[16, S/8, S/8]`, not scaled.
    pub(crate) fn encode(&self, tile: Vec<f32>, side: usize, stop: &dyn Fn() -> bool) -> Result<Vec<f32>, Fault> {
        let x = Tensor::<4>::from_data(TensorData::new(tile, [1, 3, side, side]), &self.device).mul_scalar(2.0).sub_scalar(1.0).cast(self.encoder_dtype);
        let mut x = self.encode_in.forward(x);
        for (res, ds) in &self.down {
            for r in res {
                x = r.forward(x);
                self.sync();
            }
            if stop() {
                return Err(Fault::Cancelled);
            }
            if let Some(c) = ds {
                x = c.forward(x.pad((0, 1, 0, 1), PadMode::Constant(0.0)));
                self.sync();
            }
        }
        let m = &self.encode_middle;
        let x = m.second.forward(m.attention.forward(m.first.forward(x), &self.device));
        let moments = self.encode_out.forward(silu(self.encode_norm.forward(x)));
        let l = side / VAE_FACTOR;
        let mean = moments.slice([0..1, 0..LATENT_CHANNELS, 0..l, 0..l]).cast(FloatDType::F32);
        let v = mean.into_data().try_into_vec::<f32>().map_err(|e| Fault::Failed(format!("reading the latent back: {e:?}")));
        self.device.memory_cleanup();
        v
    }

    /// `latent`: `[16, L, L]`, not scaled. Returns `[3, 8L, 8L]` in 0..1.
    pub(crate) fn decode(&self, latent: Vec<f32>, l: usize, stop: &dyn Fn() -> bool) -> Result<Vec<f32>, Fault> {
        let z = Tensor::<4>::from_data(TensorData::new(latent, [1, LATENT_CHANNELS, l, l]), &self.device).cast(self.decoder_dtype);
        let m = &self.decode_middle;
        let mut x = m.second.forward(m.attention.forward(m.first.forward(self.decode_in.forward(z)), &self.device));
        self.sync();
        for (res, us) in &self.up {
            for r in res {
                x = r.forward(x);
                self.sync();
            }
            if stop() {
                return Err(Fault::Cancelled);
            }
            if let Some(c) = us {
                let [_, _, h, w] = x.dims();
                x = c.forward(interpolate(x, InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([h * 2, w * 2])));
                self.sync();
            }
        }
        let img = self.decode_out.forward(silu(self.decode_norm.forward(x))).cast(FloatDType::F32).clamp(-1.0, 1.0).add_scalar(1.0).mul_scalar(0.5);
        let v = img.into_data().try_into_vec::<f32>().map_err(|e| Fault::Failed(format!("reading the picture back: {e:?}")));
        self.device.memory_cleanup();
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tensor of `shape` from integer arithmetic, values in -1..1.
    fn pattern<const D: usize>(shape: [usize; D], seed: usize, device: &Device) -> Tensor<D> {
        let n = shape.iter().product::<usize>();
        let v: Vec<f32> = (0..n).map(|i| ((i * 2_654_435_761 + seed * 40_503) % 2001) as f32 / 1000.0 - 1.0).collect();
        Tensor::<D>::from_data(TensorData::new(v, shape), device)
    }

    #[test]
    fn convolutions_as_matrix_products_give_burns_convolution() {
        if !crate::runner::graphics_card_answers() {
            eprintln!("skipped: no graphics card answered");
            return;
        }
        let device = Device::default();
        let (c, out, h, w) = (32, 24, 37, 29);
        let x = pattern([1, c, h, w], 1, &device);
        for (k, budget) in [(3, 64 << 20), (3, 9 * c * w * 5), (3, 1), (1, 64 << 20)] {
            let weight = pattern([out, c, k, k], 2, &device);
            let bias = pattern([out], 3, &device);
            let matrix = as_matrix(&weight);
            let conv = Conv { weight: weight.clone(), bias: bias.clone(), stride: 1, pad: k / 2, matrix: None };
            let ours = conv.forward_as_products(x.clone(), &matrix, budget);
            let burns = conv2d(x.clone(), weight, Some(bias), ConvOptions::new([1, 1], [k / 2, k / 2], [1, 1], 1));
            assert_eq!(ours.dims(), burns.dims(), "{k}×{k}, strips of {budget} elements");
            let diff = (ours - burns.clone()).abs().max().into_scalar::<f32>();
            let size = burns.abs().max().into_scalar::<f32>();
            // Sums of up to 288 products of values below 1, in f32, in another order.
            assert!(diff <= size * 1e-5, "{k}×{k}, strips of {budget} elements: {diff} off, of {size}");
        }
    }
}
