//! DAT on Burn: the Dual Aggregation Transformer for image super-resolution (Chen et al., "Dual Aggregation
//! Transformer for Image Super-Resolution", ICCV 2023, arXiv 2308.03364) in the form Philip Hofmann's published DAT-2
//! weights use (`4xBHI_dat2_real`, `4xRealWebPhoto_v4_dat2`, CC-BY-4.0).
//!
//! Learned from the paper and from published model files, not from another implementation's source: the tensor names
//! and shapes of the weights, and the operator graph of the author's ONNX export of `4xRealWebPhoto_v4_dat2` (GitHub
//! release `4xRealWebPhoto_v4_dat2` of Phhofm/models), which fixes what names cannot: where each branch's windows lie
//! and how they shift, the attention mask, which branch modulates which, the activations and the constants. The tests
//! check this network against that export run by an independent runtime.
//!
//! - The picture, less the mean colour of the training set, goes through a 3×3 convolution to `dim` (180) features,
//!   taken as one token per pixel and layer-normalised.
//! - Groups (6) of blocks (6) follow, each group ending in a 3×3 convolution added to the group's input. Blocks
//!   alternate, both pre-normalised with a residual around the attention and around the feed-forward part:
//!   - spatial blocks (even): self-attention inside rectangular windows, half the channels in windows 8 tall and 32
//!     wide, the other half in windows 32 tall and 8 wide, 3 heads each, with a bias per head from a small network
//!     over the relative offsets the file stores. Every other spatial block, counted across the whole network, rolls
//!     the picture by half a window first (and back after), masking pairs of pixels that came from different regions
//!     with -100. The
//!     picture is padded with zeros (after the query, key and value projection) to a multiple of 32 and cropped after.
//!   - channel blocks (odd): self-attention across channels, 6 heads, queries and keys L2-normalised over the pixels,
//!     scaled by a learned temperature per head.
//!   - In both, a depthwise 3×3 convolution of the values (with batch norm and GELU) runs beside the attention. A
//!     spatial block scales the attention's output per channel from the convolution's pooled features and the
//!     convolution per pixel from the attention's output; a channel block does the opposite. The two are added and
//!     projected.
//!   - The feed-forward part: a linear layer to twice the features, GELU, its second half layer-normalised and through
//!     a depthwise 3×3 convolution as a gate on the first half, and a linear layer back.
//! - After the groups: a layer norm, a 3×3 convolution added to the first convolution's output, a 3×3 convolution to
//!   64 features with a leaky ReLU (slope 0.01), two doublings (a 3×3 convolution to four times the features and a
//!   pixel shuffle), a last 3×3 convolution to RGB and the mean colour added back.
//!
//! The channel attention and the pooled features see the whole input, so tiles never join exactly; the pipeline
//! blends them.

use crate::net::NetError;
use burn::prelude::*;
use burn::tensor::TensorData;
use burn::tensor::activation::{gelu, leaky_relu, sigmoid, softmax};
use burn::tensor::module::conv2d;
use burn::tensor::ops::{ConvOptions, PadMode};
use safetensors::{Dtype, SafeTensors};

/// The ε of every layer norm and batch norm, and of the queries' and keys' L2 norm, from the published graph.
const NORM_EPS: f32 = 1e-5;
const L2_EPS: f64 = 1e-12;
/// The mean colour subtracted from the picture and added back, from the published graph.
const MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];
/// The slope of the leaky ReLU before the doublings, from the published graph.
const SLOPE: f64 = 0.01;
/// What the mask adds where two pixels of a shifted window came from different regions.
const MASK: f32 = -100.0;
/// The two window shapes (height, width): the first half of the channels, then the second.
const WINDOWS: [(usize, usize); 2] = [(8, 32), (32, 8)];
/// The picture is padded to a multiple of the longer window side.
const PAD_TO: usize = 32;
/// The network's scale: two doublings.
const SCALE: usize = 4;

/// One tensor's floats and shape, checked to be 32-bit floats of `want`'s shape.
fn floats(st: &SafeTensors<'_>, name: &str, want: &[usize]) -> Result<Vec<f32>, NetError> {
    let t = st.tensor(name).map_err(|_| NetError::Missing(name.to_owned()))?;
    if t.dtype() != Dtype::F32 {
        return Err(NetError::Dtype(name.to_owned()));
    }
    if t.shape() != want {
        return Err(NetError::Shape { name: name.to_owned(), got: t.shape().to_vec(), want: want.to_vec() });
    }
    Ok(t.data().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// One tensor of 64-bit integers of `want`'s shape.
fn integers(st: &SafeTensors<'_>, name: &str, want: &[usize]) -> Result<Vec<i64>, NetError> {
    let t = st.tensor(name).map_err(|_| NetError::Missing(name.to_owned()))?;
    if t.dtype() != Dtype::I64 {
        return Err(NetError::Dtype(name.to_owned()));
    }
    if t.shape() != want {
        return Err(NetError::Shape { name: name.to_owned(), got: t.shape().to_vec(), want: want.to_vec() });
    }
    Ok(t.data().as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b)).collect())
}

/// A convolution with its padding and groups.
struct Conv {
    weight: Tensor<4>,
    bias: Tensor<1>,
    padding: usize,
    groups: usize,
    /// The weights as one matrix, `[out, k·k·in]` in (row, column, channel) order, where the convolution runs as
    /// matrix products ([`GEMM_CONVOLUTIONS`], not grouped); `None` elsewhere.
    matrix: Option<Tensor<2>>,
}

impl Conv {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        if let Some(matrix) = &self.matrix {
            return self.forward_as_products(x, matrix, GEMM_COLUMN_ELEMENTS);
        }
        let p = self.padding;
        conv2d(x, self.weight.clone(), Some(self.bias.clone()), ConvOptions::new([1, 1], [p, p], [1, 1], self.groups))
    }

    /// The convolution as matrix products, one per strip of output rows: the k² shifted views of the padded input
    /// stacked into `[k·k·in, rows·width]` (im2col), multiplied by the weights' matrix. Not grouped, stride 1, padded
    /// by half the kernel. The same sums as Burn's convolution, in another order. A strip's stacked inputs hold at most
    /// `budget` elements.
    fn forward_as_products(&self, x: Tensor<4>, matrix: &Tensor<2>, budget: usize) -> Tensor<4> {
        let [_, c, h, w] = x.dims();
        let [out, _, k, _] = self.weight.dims();
        let p = self.padding;
        let bias = self.bias.clone().reshape([out, 1]);
        if k == 1 {
            return (matrix.clone().matmul(x.reshape([c, h * w])) + bias).reshape([1, out, h, w]);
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
            strips.push((matrix.clone().matmul(Tensor::cat(shifted, 0)) + bias.clone()).reshape([1, out, n, wo]));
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

/// Whether the convolutions that are not grouped run as matrix products ([`Conv::forward_as_products`]): on Linux,
/// where Burn's convolution kernels (WGSL) reach about a tenth of its matrix products' speed on an RTX 3090
/// (docs/hardware-support.md). Elsewhere Burn's own convolution, as measured there. The depthwise convolutions keep it
/// everywhere.
const GEMM_CONVOLUTIONS: bool = cfg!(target_os = "linux");
/// The fewest output channels a convolution runs as matrix products with: the last convolution, to RGB at the whole
/// output size, is faster as Burn's convolution (4 ms against 36 ms for a 1024-px output).
const GEMM_MIN_OUTPUT: usize = 16;
/// The most elements a strip's stacked inputs may hold (64 Mi: 256 MB in f32).
const GEMM_COLUMN_ELEMENTS: usize = 64 << 20;

/// The convolution `prefix` of `[out, input, k, groups]` (weights `[out, input / groups, k, k]`), with the batch norm
/// `norm` after it folded in when given.
fn conv(st: &SafeTensors<'_>, prefix: &str, norm: Option<&str>, [out, input, k, groups]: [usize; 4], device: &Device) -> Result<Conv, NetError> {
    let mut weight = floats(st, &format!("{prefix}.weight"), &[out, input / groups, k, k])?;
    let mut bias = floats(st, &format!("{prefix}.bias"), &[out])?;
    if let Some(n) = norm {
        let scale = floats(st, &format!("{n}.weight"), &[out])?;
        let shift = floats(st, &format!("{n}.bias"), &[out])?;
        let mean = floats(st, &format!("{n}.running_mean"), &[out])?;
        let var = floats(st, &format!("{n}.running_var"), &[out])?;
        let per = weight.len() / out;
        for o in 0..out {
            let s = scale[o] / (var[o] + NORM_EPS).sqrt();
            weight[o * per..(o + 1) * per].iter_mut().for_each(|w| *w *= s);
            bias[o] = (bias[o] - mean[o]) * s + shift[o];
        }
    }
    let weight = Tensor::<4>::from_data(TensorData::new(weight, [out, input / groups, k, k]), device);
    let matrix = (GEMM_CONVOLUTIONS && groups == 1 && out >= GEMM_MIN_OUTPUT).then(|| as_matrix(&weight));
    Ok(Conv { weight, bias: Tensor::<1>::from_data(TensorData::new(bias, [out]), device), padding: k / 2, groups, matrix })
}

/// A linear layer, its weight transposed for `x · W`.
struct Linear {
    weight: Tensor<2>,
    bias: Tensor<2>,
}

impl Linear {
    fn read(st: &SafeTensors<'_>, prefix: &str, out: usize, input: usize, device: &Device) -> Result<Linear, NetError> {
        let weight = floats(st, &format!("{prefix}.weight"), &[out, input])?;
        let bias = floats(st, &format!("{prefix}.bias"), &[out])?;
        Ok(Linear {
            weight: Tensor::<2>::from_data(TensorData::new(weight, [out, input]), device).transpose(),
            bias: Tensor::<2>::from_data(TensorData::new(bias, [1, out]), device),
        })
    }

    /// `x`: `[tokens, input]`.
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        x.matmul(self.weight.clone()) + self.bias.clone()
    }
}

/// A layer norm over each token's features.
struct Norm {
    scale: Tensor<2>,
    shift: Tensor<2>,
}

impl Norm {
    fn read(st: &SafeTensors<'_>, prefix: &str, dim: usize, device: &Device) -> Result<Norm, NetError> {
        let scale = floats(st, &format!("{prefix}.weight"), &[dim])?;
        let shift = floats(st, &format!("{prefix}.bias"), &[dim])?;
        Ok(Norm {
            scale: Tensor::<2>::from_data(TensorData::new(scale, [1, dim]), device),
            shift: Tensor::<2>::from_data(TensorData::new(shift, [1, dim]), device),
        })
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let (var, mean) = x.clone().var_mean_bias(1);
        (x - mean).div(var.add_scalar(f64::from(NORM_EPS)).sqrt()) * self.scale.clone() + self.shift.clone()
    }
}

/// A layer norm on the CPU, for the position-bias network the file's constants feed.
fn norm_cpu(x: &mut [f32], scale: &[f32], shift: &[f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let d = (var + NORM_EPS).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v = (*v - mean) / d * scale[i] + shift[i];
    }
}

/// `y = W · x + b` on the CPU (`weight` row-major `[out, input]`).
fn linear_cpu(x: &[f32], weight: &[f32], bias: &[f32]) -> Vec<f32> {
    bias.iter().enumerate().map(|(o, b)| b + x.iter().enumerate().map(|(i, v)| v * weight[o * x.len() + i]).sum::<f32>()).collect()
}

/// The bias each head adds to each pair of positions in a window: the file's relative offsets through the
/// position-bias network (a projection, then three stages of layer norm, ReLU and a linear layer, the last to one
/// value per head), looked up by the file's index of each pair's offset. `[heads, n, n]`.
fn position_bias(st: &SafeTensors<'_>, prefix: &str, n: usize, offsets: usize, device: &Device) -> Result<(Tensor<3>, usize), NetError> {
    let p = format!("{prefix}.pos");
    let hidden = st.tensor(&format!("{p}.pos_proj.weight")).ok().and_then(|t| t.shape().first().copied()).unwrap_or(0);
    let heads = st.tensor(&format!("{p}.pos3.2.weight")).ok().and_then(|t| t.shape().first().copied()).unwrap_or(0);
    if hidden == 0 || heads == 0 {
        return Err(NetError::Missing(format!("{p} (the position-bias network)")));
    }
    let biases = floats(st, &format!("{prefix}.rpe_biases"), &[offsets, 2])?;
    let index = integers(st, &format!("{prefix}.relative_position_index"), &[n, n])?;
    let proj_w = floats(st, &format!("{p}.pos_proj.weight"), &[hidden, 2])?;
    let proj_b = floats(st, &format!("{p}.pos_proj.bias"), &[hidden])?;
    let mut stages = Vec::new();
    for (stage, out) in [("pos1", hidden), ("pos2", hidden), ("pos3", heads)] {
        stages.push((
            floats(st, &format!("{p}.{stage}.0.weight"), &[hidden])?,
            floats(st, &format!("{p}.{stage}.0.bias"), &[hidden])?,
            floats(st, &format!("{p}.{stage}.2.weight"), &[out, hidden])?,
            floats(st, &format!("{p}.{stage}.2.bias"), &[out])?,
        ));
    }
    let table: Vec<Vec<f32>> = biases
        .chunks(2)
        .map(|offset| {
            let mut v = linear_cpu(offset, &proj_w, &proj_b);
            for (scale, shift, weight, bias) in &stages {
                norm_cpu(&mut v, scale, shift);
                v.iter_mut().for_each(|x| *x = x.max(0.0));
                v = linear_cpu(&v, weight, bias);
            }
            v
        })
        .collect();
    let mut out = vec![0.0f32; heads * n * n];
    for (pair, &at) in index.iter().enumerate() {
        let row = usize::try_from(at)
            .ok()
            .and_then(|i| table.get(i))
            .ok_or_else(|| NetError::Missing(format!("{prefix}.relative_position_index (an index past the offsets)")))?;
        for h in 0..heads {
            out[h * n * n + pair] = row[h];
        }
    }
    Ok((Tensor::<3>::from_data(TensorData::new(out, [heads, n, n]), device), heads))
}

/// The parts every block's attention has: the projection in and out, the convolution beside the attention and the
/// two interactions between them.
struct Mixing {
    qkv: Linear,
    proj: Linear,
    dwconv: Conv,
    channel_in: Conv,
    channel_out: Conv,
    spatial_in: Conv,
    spatial_out: Conv,
}

impl Mixing {
    fn read(st: &SafeTensors<'_>, p: &str, dim: usize, device: &Device) -> Result<Mixing, NetError> {
        let reduced = st.tensor(&format!("{p}.channel_interaction.1.weight")).ok().and_then(|t| t.shape().first().copied()).unwrap_or(0);
        let narrow = st.tensor(&format!("{p}.spatial_interaction.0.weight")).ok().and_then(|t| t.shape().first().copied()).unwrap_or(0);
        if reduced == 0 || narrow == 0 {
            return Err(NetError::Missing(format!("{p} (the interactions)")));
        }
        Ok(Mixing {
            qkv: Linear::read(st, &format!("{p}.qkv"), 3 * dim, dim, device)?,
            proj: Linear::read(st, &format!("{p}.proj"), dim, dim, device)?,
            dwconv: conv(st, &format!("{p}.dwconv.0"), Some(&format!("{p}.dwconv.1")), [dim, dim, 3, dim], device)?,
            channel_in: conv(st, &format!("{p}.channel_interaction.1"), Some(&format!("{p}.channel_interaction.2")), [reduced, dim, 1, 1], device)?,
            channel_out: conv(st, &format!("{p}.channel_interaction.4"), None, [dim, reduced, 1, 1], device)?,
            spatial_in: conv(st, &format!("{p}.spatial_interaction.0"), Some(&format!("{p}.spatial_interaction.1")), [narrow, dim, 1, 1], device)?,
            spatial_out: conv(st, &format!("{p}.spatial_interaction.3"), None, [1, narrow, 1, 1], device)?,
        })
    }

    /// The convolution beside the attention, on the values as a picture.
    fn convolution(&self, values: Tensor<4>) -> Tensor<4> {
        gelu(self.dwconv.forward(values))
    }

    /// The per-channel scale from a picture's pooled features: `[1, dim]`.
    fn channel_scale(&self, picture: Tensor<4>) -> Tensor<2> {
        let [_, c, h, w] = picture.dims();
        // One reduction over the flattened picture: two chained ones (`mean_dim(2).mean_dim(3)`) of a transposed picture
        // gave wrong values on Burn's GPU backend (checked against the ONNX export).
        let pooled = picture.reshape([1, c, h * w]).mean_dim(2).reshape([1, c, 1, 1]);
        sigmoid(self.channel_out.forward(gelu(self.channel_in.forward(pooled)))).reshape([1, c])
    }

    /// The per-pixel scale from a picture: `[1, 1, h, w]`.
    fn spatial_scale(&self, picture: Tensor<4>) -> Tensor<4> {
        sigmoid(self.spatial_out.forward(gelu(self.spatial_in.forward(picture))))
    }
}

/// One window shape's branch of a spatial block: its heads and the bias per pair of positions.
struct Branch {
    window: (usize, usize),
    heads: usize,
    bias: Tensor<3>,
}

enum Attention {
    Spatial { branches: Vec<Branch>, shifted: bool },
    Channel { heads: usize, temperature: Box<Tensor<3>> },
}

struct Block {
    norm1: Norm,
    mixing: Mixing,
    attention: Attention,
    norm2: Norm,
    fc1: Linear,
    gate_norm: Norm,
    gate_conv: Conv,
    fc2: Linear,
}

struct Group {
    blocks: Vec<Block>,
    conv: Conv,
}

/// The network, on one device.
pub(crate) struct Dat {
    first: Conv,
    before: Norm,
    groups: Vec<Group>,
    norm: Norm,
    after_body: Conv,
    before_upsample: Conv,
    upsample: [Conv; 2],
    last: Conv,
    dim: usize,
}

/// Tokens `[h·w, c]` as a picture `[1, c, h, w]`.
fn picture(tokens: Tensor<2>, h: usize, w: usize) -> Tensor<4> {
    let [_, c] = tokens.dims();
    tokens.transpose().reshape([1, c, h, w])
}

/// A picture `[1, c, h, w]` as tokens `[h·w, c]`.
fn tokens(picture: Tensor<4>) -> Tensor<2> {
    let [_, c, h, w] = picture.dims();
    picture.reshape([c, h * w]).transpose()
}

/// `x` (`[c, h, w]`) rolled by `dy` rows and `dx` columns (forward is down and right), as `torch.roll` does.
fn roll(x: Tensor<3>, dy: usize, dx: usize) -> Tensor<3> {
    let [_, h, w] = x.dims();
    let x = if dy.is_multiple_of(h) { x } else { Tensor::cat(vec![x.clone().narrow(1, h - dy % h, dy % h), x.narrow(1, 0, h - dy % h)], 1) };
    if dx.is_multiple_of(w) { x } else { Tensor::cat(vec![x.clone().narrow(2, w - dx % w, dx % w), x.narrow(2, 0, w - dx % w)], 2) }
}

/// The shifted windows' attention masks, `[windows, 1, n, n]` (−100 between positions from different regions, 0
/// elsewhere), made on first use for each padded size and window and kept for the picture.
#[derive(Default)]
struct Masks(std::cell::RefCell<Vec<(MaskKey, Tensor<4>)>>);

/// A mask's padded picture size (height, width) and window (height, width).
type MaskKey = (usize, usize, (usize, usize));

impl Masks {
    fn get(&self, hp: usize, wp: usize, window: (usize, usize), device: &Device) -> Tensor<4> {
        let key = (hp, wp, window);
        if let Some((_, mask)) = self.0.borrow().iter().find(|(k, _)| *k == key) {
            return mask.clone();
        }
        let labels = regions(hp, wp, window, device);
        let differ = (labels.clone().unsqueeze_dim::<3>(1) - labels.unsqueeze_dim::<3>(2)).abs().clamp_max(1.0);
        let mask: Tensor<4> = differ.mul_scalar(f64::from(MASK)).unsqueeze_dim(1);
        self.0.borrow_mut().push((key, mask.clone()));
        mask
    }
}

/// The region of each position of each window, for the shifted windows of a `hp × wp` picture: three bands each way
/// (all but the last window, the last window's first half, its second half), numbered row by row. `[windows, n]`.
fn regions(hp: usize, wp: usize, (wh, ww): (usize, usize), device: &Device) -> Tensor<2> {
    let band = |at: usize, size: usize, window: usize| -> usize {
        if at < size - window {
            0
        } else if at < size - window / 2 {
            1
        } else {
            2
        }
    };
    let (rows, cols) = (hp / wh, wp / ww);
    let mut out = Vec::with_capacity(hp * wp);
    for r in 0..rows {
        for c in 0..cols {
            for y in 0..wh {
                for x in 0..ww {
                    out.push((band(r * wh + y, hp, wh) * 3 + band(c * ww + x, wp, ww)) as f32);
                }
            }
        }
    }
    Tensor::<2>::from_data(TensorData::new(out, [rows * cols, wh * ww]), device)
}

impl Dat {
    /// Whether the file's names are DAT's (the first block's first window branch is there).
    pub(crate) fn recognises(bytes: &[u8]) -> bool {
        SafeTensors::deserialize(bytes).is_ok_and(|st| st.tensor("layers.0.blocks.0.attn.attns.0.rpe_biases").is_ok())
    }

    /// Builds the network from a safetensors file's bytes, checking every name, shape and type before anything is
    /// sent to `device`.
    pub(crate) fn from_safetensors(bytes: &[u8], device: &Device) -> Result<Dat, NetError> {
        let st = SafeTensors::deserialize(bytes).map_err(|_| NetError::NotSafetensors)?;
        let dim = st.tensor("conv_first.weight").ok().and_then(|t| t.shape().first().copied()).unwrap_or(0);
        let hidden = st.tensor("layers.0.blocks.0.ffn.fc1.weight").ok().and_then(|t| t.shape().first().copied()).unwrap_or(0);
        let feat = st.tensor("conv_before_upsample.0.weight").ok().and_then(|t| t.shape().first().copied()).unwrap_or(0);
        if dim == 0 || hidden != 2 * dim || feat == 0 || !dim.is_multiple_of(2) {
            return Err(NetError::Missing("conv_first, the first block's feed-forward layer and conv_before_upsample (a DAT network)".to_owned()));
        }
        let mut groups = Vec::new();
        // Spatial blocks shift their windows every other time, counted across the whole network (from the published
        // graph): with three per group, the pattern flips from one group to the next.
        let mut spatial = 0usize;
        while st.tensor(&format!("layers.{}.conv.weight", groups.len())).is_ok() {
            let g = groups.len();
            let mut blocks = Vec::new();
            while st.tensor(&format!("layers.{g}.blocks.{}.norm1.weight", blocks.len())).is_ok() {
                let i = blocks.len();
                let p = format!("layers.{g}.blocks.{i}");
                let attention = if i % 2 == 0 {
                    let mut branches = Vec::new();
                    for (k, &(wh, ww)) in WINDOWS.iter().enumerate() {
                        let n = wh * ww;
                        let (bias, heads) = position_bias(&st, &format!("{p}.attn.attns.{k}"), n, (2 * wh - 1) * (2 * ww - 1), device)?;
                        if !(dim / 2).is_multiple_of(heads) {
                            return Err(NetError::Missing(format!("{p}.attn.attns.{k} (heads that divide the channels)")));
                        }
                        branches.push(Branch { window: (wh, ww), heads, bias });
                    }
                    let shifted = spatial % 2 == 1;
                    spatial += 1;
                    Attention::Spatial { branches, shifted }
                } else {
                    let heads = st.tensor(&format!("{p}.attn.temperature")).ok().and_then(|t| t.shape().first().copied()).unwrap_or(0);
                    if heads == 0 || !dim.is_multiple_of(heads) {
                        return Err(NetError::Missing(format!("{p}.attn.temperature")));
                    }
                    let temperature = floats(&st, &format!("{p}.attn.temperature"), &[heads, 1, 1])?;
                    Attention::Channel { heads, temperature: Box::new(Tensor::<3>::from_data(TensorData::new(temperature, [heads, 1, 1]), device)) }
                };
                blocks.push(Block {
                    norm1: Norm::read(&st, &format!("{p}.norm1"), dim, device)?,
                    mixing: Mixing::read(&st, &format!("{p}.attn"), dim, device)?,
                    attention,
                    norm2: Norm::read(&st, &format!("{p}.norm2"), dim, device)?,
                    fc1: Linear::read(&st, &format!("{p}.ffn.fc1"), hidden, dim, device)?,
                    gate_norm: Norm::read(&st, &format!("{p}.ffn.sg.norm"), dim, device)?,
                    gate_conv: conv(&st, &format!("{p}.ffn.sg.conv"), None, [dim, dim, 3, dim], device)?,
                    fc2: Linear::read(&st, &format!("{p}.ffn.fc2"), dim, dim, device)?,
                });
            }
            if blocks.is_empty() {
                return Err(NetError::Missing(format!("layers.{g}.blocks.0")));
            }
            groups.push(Group { blocks, conv: conv(&st, &format!("layers.{g}.conv"), None, [dim, dim, 3, 1], device)? });
        }
        if groups.is_empty() {
            return Err(NetError::Missing("layers.0 (a residual group)".to_owned()));
        }
        Ok(Dat {
            first: conv(&st, "conv_first", None, [dim, 3, 3, 1], device)?,
            before: Norm::read(&st, "before_RG.1", dim, device)?,
            groups,
            norm: Norm::read(&st, "norm", dim, device)?,
            after_body: conv(&st, "conv_after_body", None, [dim, dim, 3, 1], device)?,
            before_upsample: conv(&st, "conv_before_upsample.0", None, [feat, dim, 3, 1], device)?,
            upsample: [conv(&st, "upsample.0", None, [feat * 4, feat, 3, 1], device)?, conv(&st, "upsample.2", None, [feat * 4, feat, 3, 1], device)?],
            last: conv(&st, "conv_last", None, [3, feat, 3, 1], device)?,
            dim,
        })
    }

    /// The network's scale.
    pub(crate) fn scale(&self) -> usize {
        SCALE
    }

    /// The window attention of a spatial block: `qkv` `[h·w, 3·dim]` in, the attention's output `[h·w, dim]` out.
    fn windows(&self, qkv: Tensor<2>, branches: &[Branch], shifted: bool, (h, w): (usize, usize), masks: &Masks, device: &Device) -> Tensor<2> {
        let dim = self.dim;
        let half = dim / 2;
        let (hp, wp) = (h.div_ceil(PAD_TO) * PAD_TO, w.div_ceil(PAD_TO) * PAD_TO);
        // The projections as a picture, padded with zeros at the bottom and right.
        let mut padded = qkv.transpose().reshape([3 * dim, h, w]);
        if hp > h {
            padded = Tensor::cat(vec![padded, Tensor::zeros([3 * dim, hp - h, w], device)], 1);
        }
        if wp > w {
            padded = Tensor::cat(vec![padded, Tensor::zeros([3 * dim, hp, wp - w], device)], 2);
        }
        let mut outs = Vec::with_capacity(branches.len());
        for (k, b) in branches.iter().enumerate() {
            let (wh, ww) = b.window;
            let (rows, cols, n, d) = (hp / wh, wp / ww, wh * ww, half / b.heads);
            let (dy, dx) = if shifted { (wh / 2, ww / 2) } else { (0, 0) };
            // One of q, k, v for this branch's channels, rolled back by half a window when shifted, in windows:
            // `[windows, heads, n, d]`.
            let part = |which: usize| -> Tensor<4> {
                let x = padded.clone().narrow(0, which * dim + k * half, half);
                let x = if shifted { roll(x, hp - dy, wp - dx) } else { x };
                x.reshape([half, rows, wh, cols, ww]).permute([1, 3, 2, 4, 0]).reshape([rows * cols, n, b.heads, d]).swap_dims(1, 2)
            };
            let (q, key, v) = (part(0), part(1), part(2));
            let mut attn = q.mul_scalar(1.0 / (d as f64).sqrt()).matmul(key.swap_dims(2, 3)) + b.bias.clone().unsqueeze_dim(0);
            if shifted {
                attn = attn + masks.get(hp, wp, b.window, device);
            }
            let out = softmax(attn, 3).matmul(v).swap_dims(1, 2).reshape([rows, cols, wh, ww, half]).permute([4, 0, 2, 1, 3]).reshape([half, hp, wp]);
            let out = if shifted { roll(out, dy, dx) } else { out };
            outs.push(out.narrow(1, 0, h).narrow(2, 0, w).reshape([half, h * w]));
        }
        Tensor::cat(outs, 0).transpose()
    }

    fn block(&self, b: &Block, t: Tensor<2>, h: usize, w: usize, masks: &Masks, device: &Device) -> Tensor<2> {
        let t = self.attend(b, t, h, w, masks, device);
        self.feed(b, t, h, w)
    }

    /// The attention half of a block, with its residual.
    fn attend(&self, b: &Block, t: Tensor<2>, h: usize, w: usize, masks: &Masks, device: &Device) -> Tensor<2> {
        let dim = self.dim;
        let l = h * w;
        let qkv = b.mixing.qkv.forward(b.norm1.forward(t.clone()));
        let mixed = match &b.attention {
            Attention::Spatial { branches, shifted } => {
                let values = picture(qkv.clone().narrow(1, 2 * dim, dim), h, w);
                let attended = self.windows(qkv, branches, *shifted, (h, w), masks, device);
                let conv = b.mixing.convolution(values);
                // The convolution's pooled features scale the attention per channel; the attention scales the
                // convolution per pixel.
                let scaled = attended.clone() * b.mixing.channel_scale(conv.clone());
                let gated = conv * b.mixing.spatial_scale(picture(attended, h, w));
                scaled + tokens(gated)
            }
            Attention::Channel { heads, temperature } => {
                let d = dim / heads;
                // `[heads, d, l]` each.
                let part = |which: usize| qkv.clone().narrow(1, which * dim, dim).reshape([l, *heads, d]).permute([1, 2, 0]);
                let unit = |x: Tensor<3>| {
                    let norm = x.clone().powf_scalar(2.0).sum_dim(2).sqrt().clamp_min(L2_EPS);
                    x / norm
                };
                let (q, key, v) = (unit(part(0)), unit(part(1)), part(2));
                let attn = softmax(q.matmul(key.swap_dims(1, 2)) * temperature.as_ref().clone(), 2);
                let attended = attn.matmul(v.clone()).permute([2, 0, 1]).reshape([l, dim]);
                let conv = b.mixing.convolution(v.reshape([1, dim, h, w]));
                // The attention's pooled features scale the convolution per channel; the convolution scales the
                // attention per pixel.
                let gated = conv.clone() * b.mixing.channel_scale(picture(attended.clone(), h, w)).reshape([1, dim, 1, 1]);
                let scaled = attended * tokens(b.mixing.spatial_scale(conv));
                scaled + tokens(gated)
            }
        };
        t + b.mixing.proj.forward(mixed)
    }

    /// The feed-forward half of a block, with its residual.
    fn feed(&self, b: &Block, t: Tensor<2>, h: usize, w: usize) -> Tensor<2> {
        let dim = self.dim;
        let hidden = gelu(b.fc1.forward(b.norm2.forward(t.clone())));
        let first = hidden.clone().narrow(1, 0, dim);
        let gate = tokens(b.gate_conv.forward(picture(b.gate_norm.forward(hidden.narrow(1, dim, dim)), h, w)));
        t + b.fc2.forward(first * gate)
    }

    /// `x`: `[1, 3, H, W]` RGB in 0..1. Returns `[1, 3, 4H, 4W]`, not clamped.
    fn forward(&self, x: Tensor<4>, device: &Device) -> Tensor<4> {
        let [_, _, h, w] = x.dims();
        let mean = Tensor::<4>::from_data(TensorData::new(MEAN.to_vec(), [1, 3, 1, 1]), device);
        let features = self.first.forward(x - mean.clone());
        let mut t = self.before.forward(tokens(features.clone()));
        // The shifted windows' masks depend only on the picture's size and the window: made once per picture.
        let masks = Masks::default();
        for group in &self.groups {
            let input = t.clone();
            for block in &group.blocks {
                t = self.block(block, t, h, w, &masks, device);
            }
            t = input + tokens(group.conv.forward(picture(t, h, w)));
        }
        let y = self.after_body.forward(picture(self.norm.forward(t), h, w)) + features;
        let mut y = leaky_relu(self.before_upsample.forward(y), SLOPE);
        for up in &self.upsample {
            let y2 = up.forward(y);
            let [_, c4, hh, ww] = y2.dims();
            let c = c4 / 4;
            y = y2.reshape([1, c, 2, 2, hh, ww]).permute([0, 1, 4, 2, 5, 3]).reshape([1, c, hh * 2, ww * 2]);
        }
        self.last.forward(y) + mean
    }

    /// RGB8 in (`w × h × 3` bytes), RGB8 at 4× out. The caller guards it: Burn may panic.
    pub(crate) fn upscale_rgb(&self, rgb: &[u8], w: usize, h: usize, device: &Device) -> Option<Vec<u8>> {
        let planar: Vec<f32> = (0..3).flat_map(|c| rgb.iter().skip(c).step_by(3).map(|v| f32::from(*v) / 255.0)).collect();
        let x = Tensor::<4>::from_data(TensorData::new(planar, [1, 3, h, w]), device);
        let y = self.forward(x, device).clamp(0.0, 1.0).mul_scalar(255.0).add_scalar(0.5);
        let (oh, ow) = (h * SCALE, w * SCALE);
        let y = y.reshape([3, oh * ow]).permute([1, 0]).reshape([oh * ow * 3]);
        let values = y.into_data().try_to_vec::<f32>().ok()?;
        Some(values.into_iter().map(|v| v as u8).collect())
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
            let conv = Conv { weight: weight.clone(), bias: bias.clone(), padding: k / 2, groups: 1, matrix: None };
            let ours = conv.forward_as_products(x.clone(), &as_matrix(&weight), budget);
            let burns = conv2d(x.clone(), weight, Some(bias), ConvOptions::new([1, 1], [k / 2, k / 2], [1, 1], 1));
            assert_eq!(ours.dims(), burns.dims(), "{k}×{k}, strips of {budget} elements");
            let diff = (ours - burns.clone()).abs().max().into_scalar::<f32>();
            let size = burns.abs().max().into_scalar::<f32>();
            // Sums of up to 288 products of values below 1, in f32, in another order.
            assert!(diff <= size * 1e-5, "{k}×{k}, strips of {budget} elements: {diff} off, of {size}");
        }
    }
}
