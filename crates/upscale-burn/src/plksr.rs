//! RealPLKSR on Burn: the partial-large-kernel super-resolution network (Lee et al., "Partial Large Kernel CNNs for
//! Efficient Super-Resolution", arXiv 2404.11848) in the real-world-degradation form its published weights use.
//!
//! Learned from the paper and from published model files, not from another implementation's source: the tensor
//! names and shapes of the weights (`feats.0`, the blocks `feats.1` …, the last convolution), and the operator graph
//! of darktable's ONNX export of RealPLKSR weights (huggingface.co/darktable-org/upscale-realplksr-onnx, revision
//! 0bb636ee, MIT), which fixes what names cannot: the order inside a block, the activation (Mish, written there as
//! `x·tanh(softplus(x))`), the normalisation (a group norm of 4 groups, ε 1e-5) and the global residual (the input
//! repeated per output channel before the pixel shuffle, which is nearest-neighbour enlargement). The tests check this
//! network against that export run by an independent runtime.
//!
//! One block, on `dim` (64) features:
//! 1. channel mixer: 3×3 convolution to `2·dim`, Mish, 3×3 convolution back to `dim`;
//! 2. partial large kernel: a k×k convolution (17) on the first `pdim` (16) channels, the others passed through;
//! 3. element-wise attention: multiplied by the sigmoid of a 3×3 convolution of itself;
//! 4. refine: a 1×1 convolution;
//! 5. group norm with a learned scale and shift per channel; the block's input added back.
//!
//! The group norm averages over the whole input, so the output depends on all of it: tiles of this network never join
//! exactly, and the pipeline blends them (or runs a picture whole when it fits).

use crate::net::{NetError, expect, read};
use burn::prelude::*;
use burn::tensor::TensorData;
use burn::tensor::activation::{mish, sigmoid};
use burn::tensor::module::{conv2d, interpolate};
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions};
use safetensors::{Dtype, SafeTensors};
use std::path::Path;

/// The group norm's groups, from the published graph (not derivable from the weights).
const GROUPS: usize = 4;
/// The group norm's ε, from the published graph.
const EPSILON: f64 = 1e-5;

/// A convolution's weight and bias, and its padding.
pub(crate) struct Conv {
    weight: Tensor<4>,
    bias: Tensor<1>,
    padding: usize,
}

impl Conv {
    pub(crate) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let p = self.padding;
        conv2d(x, self.weight.clone(), Some(self.bias.clone()), ConvOptions::new([1, 1], [p, p], [1, 1], 1))
    }
}

struct Block {
    mixer_in: Conv,
    mixer_out: Conv,
    large: Conv,
    attention: Conv,
    refine: Conv,
    /// The group norm's per-channel scale and shift, shaped `[1, dim, 1, 1]`.
    norm_scale: Tensor<4>,
    norm_shift: Tensor<4>,
    /// Channels the large kernel convolves.
    partial: usize,
}

/// The network, on one device.
pub(crate) struct RealPlksr {
    first: Conv,
    blocks: Vec<Block>,
    last: Conv,
    dim: usize,
    pub(crate) bytes_per_pixel: u64,
    pub(crate) scale: usize,
}

/// The convolution `prefix.weight` / `prefix.bias` with the weight shape `[out, input, k, k]`, padded to keep size.
pub(crate) fn conv(st: &SafeTensors<'_>, prefix: &str, out: usize, input: usize, k: usize, device: &Device) -> Result<Conv, NetError> {
    let (w_name, b_name) = (format!("{prefix}.weight"), format!("{prefix}.bias"));
    let (weight, ws) = read(st, &w_name)?;
    let (bias, bs) = read(st, &b_name)?;
    expect(&w_name, &ws, &[out, input, k, k])?;
    expect(&b_name, &bs, &[out])?;
    Ok(Conv {
        weight: Tensor::<4>::from_data(TensorData::new(weight, [out, input, k, k]), device),
        bias: Tensor::<1>::from_data(TensorData::new(bias, [out]), device),
        padding: k / 2,
    })
}

/// Only the contiguous blocks and the first output convolution after them run.
struct Layout {
    dim: usize,
    hidden: usize,
    blocks: usize,
    last: usize,
    scale: usize,
    partial: usize,
    kernel: usize,
}

impl Layout {
    fn read(info: impl Fn(&str) -> Option<(Dtype, Vec<usize>)>) -> Result<Self, NetError> {
        let leading = |name: &str| info(name).map(|(_, shape)| shape.first().copied().unwrap_or(0));
        let check = |name: &str, want: &[usize]| {
            let (dtype, shape) = info(name).ok_or_else(|| NetError::Missing(name.to_owned()))?;
            if dtype != Dtype::F32 {
                return Err(NetError::Dtype(name.to_owned()));
            }
            expect(name, &shape, want)
        };
        let convolution = |name: &str, out, input, k| {
            check(&format!("{name}.weight"), &[out, input, k, k])?;
            check(&format!("{name}.bias"), &[out])
        };
        let dim = leading("feats.0.weight").unwrap_or(0);
        let hidden = leading("feats.1.channel_mixer.0.weight").unwrap_or(0);
        if dim == 0 || hidden == 0 || !dim.is_multiple_of(GROUPS) {
            return Err(NetError::Missing("feats.1 (a RealPLKSR block)".to_owned()));
        }
        let mut index = 2usize;
        while leading(&format!("feats.{index}.channel_mixer.0.weight")).is_some() {
            index += 1;
        }
        // Dropout can leave gaps before the output convolution.
        let (last, out) = (index..index + 4)
            .find_map(|i| leading(&format!("feats.{i}.weight")).map(|out| (i, out)))
            .ok_or(NetError::Missing("the last convolution".to_owned()))?;
        let scale = (1..=8).find(|s| 3 * s * s == out).ok_or(NetError::Scale(out))?;
        let partial = leading("feats.1.lk.conv.weight").unwrap_or(0);
        let kernel = info("feats.1.lk.conv.weight").and_then(|(_, shape)| shape.get(2).copied()).unwrap_or(0);
        if partial == 0 || partial > dim || kernel.is_multiple_of(2) {
            return Err(NetError::Missing("feats.1 (a RealPLKSR block)".to_owned()));
        }
        convolution("feats.0", dim, 3, 3)?;
        for block in 1..index {
            let p = format!("feats.{block}");
            convolution(&format!("{p}.channel_mixer.0"), hidden, dim, 3)?;
            convolution(&format!("{p}.channel_mixer.2"), dim, hidden, 3)?;
            convolution(&format!("{p}.lk.conv"), partial, partial, kernel)?;
            convolution(&format!("{p}.attn.f.0"), dim, dim, 3)?;
            convolution(&format!("{p}.refine"), dim, dim, 1)?;
            check(&format!("{p}.norm.weight"), &[dim])?;
            check(&format!("{p}.norm.bias"), &[dim])?;
        }
        convolution(&format!("feats.{last}"), out, dim, 3)?;
        Ok(Self { dim, hidden, blocks: index - 1, last, scale, partial, kernel })
    }

    fn bytes_per_pixel(&self) -> u64 {
        (self.dim.max(self.hidden).max(3 * self.scale * self.scale) as u64).saturating_mul(4)
    }
}

/// Read just the header when planning tiles, before the GPU runner loads the network.
pub(crate) fn activation_bytes(weights: &Path, required_scale: Option<usize>) -> Option<u64> {
    let metadata = crate::net::header(weights)?;
    let layout = Layout::read(|name| metadata.info(name).map(|t| (t.dtype, t.shape.clone()))).ok()?;
    required_scale.is_none_or(|s| s == layout.scale).then(|| layout.bytes_per_pixel())
}

impl RealPlksr {
    /// Whether the file's names are RealPLKSR's (the first block's channel mixer is there).
    pub(crate) fn recognises(bytes: &[u8]) -> bool {
        SafeTensors::deserialize(bytes).is_ok_and(|st| st.tensor("feats.1.channel_mixer.0.weight").is_ok())
    }

    /// Builds the network from a safetensors file's bytes, checking every name, shape and type before anything is
    /// sent to `device`.
    pub(crate) fn from_safetensors(bytes: &[u8], device: &Device) -> Result<RealPlksr, NetError> {
        let st = SafeTensors::deserialize(bytes).map_err(|_| NetError::NotSafetensors)?;
        let layout = Layout::read(|name| st.tensor(name).ok().map(|t| (t.dtype(), t.shape().to_vec())))?;
        let Layout { dim, hidden, blocks: count, last: last_index, scale, partial, kernel } = layout;
        let first = conv(&st, "feats.0", dim, 3, 3, device)?;
        let mut blocks = Vec::new();
        for index in 1..=count {
            let p = format!("feats.{index}");
            let (scale_name, shift_name) = (format!("{p}.norm.weight"), format!("{p}.norm.bias"));
            let (scale, ss) = read(&st, &scale_name)?;
            let (shift, hs) = read(&st, &shift_name)?;
            expect(&scale_name, &ss, &[dim])?;
            expect(&shift_name, &hs, &[dim])?;
            blocks.push(Block {
                mixer_in: conv(&st, &format!("{p}.channel_mixer.0"), hidden, dim, 3, device)?,
                mixer_out: conv(&st, &format!("{p}.channel_mixer.2"), dim, hidden, 3, device)?,
                large: conv(&st, &format!("{p}.lk.conv"), partial, partial, kernel, device)?,
                attention: conv(&st, &format!("{p}.attn.f.0"), dim, dim, 3, device)?,
                refine: conv(&st, &format!("{p}.refine"), dim, dim, 1, device)?,
                norm_scale: Tensor::<1>::from_data(TensorData::new(scale, [dim]), device).reshape([1, dim, 1, 1]),
                norm_shift: Tensor::<1>::from_data(TensorData::new(shift, [dim]), device).reshape([1, dim, 1, 1]),
                partial,
            });
        }
        let last = conv(&st, &format!("feats.{last_index}"), 3 * scale * scale, dim, 3, device)?;
        let bytes_per_pixel = layout.bytes_per_pixel();
        Ok(RealPlksr { first, blocks, last, dim, bytes_per_pixel, scale })
    }

    /// `x`: `[1, 3, H, W]` RGB in 0..1. Returns `[1, 3, H·s, W·s]`, not clamped.
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [_, _, h, w] = x.dims();
        let mut features = self.first.forward(x.clone());
        for block in &self.blocks {
            features = self.block(block, features, h, w);
        }
        let s = self.scale;
        let out = self.last.forward(features);
        let out = out.reshape([1, 3, s, s, h, w]).permute([0, 1, 4, 2, 5, 3]).reshape([1, 3, h * s, w * s]);
        out + interpolate(x, InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([h * s, w * s]))
    }

    fn block(&self, b: &Block, input: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
        let y = b.mixer_out.forward(mish(b.mixer_in.forward(input.clone())));
        let rest = self.dim - b.partial;
        let y = Tensor::cat(vec![b.large.forward(y.clone().narrow(1, 0, b.partial)), y.narrow(1, b.partial, rest)], 1);
        let y = y.clone() * sigmoid(b.attention.forward(y));
        let y = b.refine.forward(y);
        // Group norm: each group's mean and (biased) variance over its channels and every pixel.
        let grouped = y.reshape([1, GROUPS, (self.dim / GROUPS) * h * w]);
        let (variance, mean) = grouped.clone().var_mean_bias(2);
        let normed = (grouped - mean).div(variance.add_scalar(EPSILON).sqrt()).reshape([1, self.dim, h, w]);
        normed * b.norm_scale.clone() + b.norm_shift.clone() + input
    }

    /// RGB8 in (`w × h × 3` bytes), RGB8 at the network's scale out. The caller guards it: Burn may panic.
    pub(crate) fn upscale_rgb(&self, rgb: &[u8], w: usize, h: usize, device: &Device) -> Option<Vec<u8>> {
        let planar: Vec<f32> = (0..3).flat_map(|c| rgb.iter().skip(c).step_by(3).map(|v| f32::from(*v) / 255.0)).collect();
        let x = Tensor::<4>::from_data(TensorData::new(planar, [1, 3, h, w]), device);
        let y = self.forward(x).clamp(0.0, 1.0).mul_scalar(255.0).add_scalar(0.5);
        let (oh, ow) = (h * self.scale, w * self.scale);
        let y = y.reshape([3, oh * ow]).permute([1, 0]).reshape([oh * ow * 3]);
        let values = y.into_data().try_to_vec::<f32>().ok()?;
        Some(values.into_iter().map(|v| v as u8).collect())
    }
}

#[test]
fn padded_header_and_unused_weights_do_not_change_the_mixer_width() {
    use std::io::Write;

    let mut tensors = serde_json::Map::new();
    let mut end = 0;
    let mut add = |name: String, shape: &[usize]| {
        let start = end;
        end += shape.iter().product::<usize>() * 4;
        tensors.insert(name, serde_json::json!({"dtype":"F32", "shape":shape, "data_offsets":[start,end]}));
    };
    for (name, out, input, k) in [
        ("0", 4, 3, 3),
        ("1.channel_mixer.0", 160, 4, 3),
        ("1.channel_mixer.2", 4, 160, 3),
        ("1.lk.conv", 2, 2, 3),
        ("1.attn.f.0", 4, 4, 3),
        ("1.refine", 4, 4, 1),
        ("3", 48, 4, 3),
        ("99", 8192, 1, 1),
    ] {
        add(format!("feats.{name}.weight"), &[out, input, k, k]);
        add(format!("feats.{name}.bias"), &[out]);
    }
    add("feats.1.norm.weight".into(), &[4]);
    add("feats.1.norm.bias".into(), &[4]);
    let header = serde_json::to_vec(&tensors).unwrap();
    let mut file = tempfile::NamedTempFile::new().unwrap();
    let size = (16 << 20) + 1u64;
    file.write_all(&size.to_le_bytes()).unwrap();
    file.write_all(&header).unwrap();
    file.write_all(&vec![b' '; size as usize - header.len()]).unwrap();
    file.as_file().set_len(8 + size + end as u64).unwrap();
    assert_eq!(activation_bytes(file.path(), Some(4)), Some(160 * 4));
    for name in ["feats.0.bias", "feats.1.norm.weight", "feats.1.lk.conv.weight", "feats.3.bias"] {
        let mut broken = tensors.clone();
        let value = broken.remove(name).unwrap();
        broken.insert("unused".into(), value);
        let bytes = serde_json::to_vec(&broken).unwrap();
        let mut other = tempfile::NamedTempFile::new().unwrap();
        other.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        other.write_all(&bytes).unwrap();
        other.as_file().set_len(8 + bytes.len() as u64 + end as u64).unwrap();
        assert_eq!(activation_bytes(other.path(), Some(4)), None, "{name}");
    }
    file.as_file().set_len(8 + size).unwrap();
    assert_eq!(activation_bytes(file.path(), Some(4)), None);
}
