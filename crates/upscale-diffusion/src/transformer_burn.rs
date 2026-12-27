//! The transformer on Burn: the same network as [`crate::transformer`] (Candle), on any graphics card Burn's wgpu
//! route reaches (Metal on a Mac; Vulkan or DirectX 12 elsewhere), where Candle has only Metal and NVIDIA's CUDA.
//!
//! Each step follows the Candle version. Between steps the activations are BF16 where the card computes in bf16 (a
//! Mac), rounded where Candle rounds, so the two give the same velocity up to rounding. WGSL, the shading language
//! of other cards on Burn's wgpu route, has no bf16, so there the activations are f32: no rounding at all, and a few
//! hundred MB more at once on a 1024-px tile.
//! - the blocks' linear layers are Burn's block-scaled 8-bit tensors made from the very Q8_0 bytes Candle uses (one
//!   f16 scale and 32 signed bytes per block, from RePixel's file or quantized the same way as the publisher's file is
//!   read), multiplied in f32;
//! - the layer norms, the queries' and keys' RMS norms, the rotary positions, the residuals and the modulation run in
//!   f32;
//! - the light version attends over each token's neighbourhood, a chunk of tokens at a time, all heads at once;
//! - attention over the whole tile runs in the activations' type through Burn's plain attention (scores, softmax, product), one head at
//!   a time on a 1024-px tile. All 20 heads at once would hold 20 × 4096² scores, twice over with the softmax: 2.7 GB
//!   in f32, more than an 8 GB card has beside the weights. One head at a time holds about 0.13 GB. The scale is
//!   given, which keeps Burn on its plain attention: left to choose on an RTX 3070, Burn took other kernels, and the
//!   step took 7 to 18 times as long.
//!
//! The 2 × 2 patches are cut and put back on the processor, which is exact and cheap (a 128 × 128 latent).
//!
//! The weights can also wait in the processor's memory ([`HostTransformer`]) and go to the card one block at a time
//! during a step, so that on a graphics card with memory of its own the VAE has the card to itself while it works, and
//! the step itself holds one block's weights rather than all of them (runner.rs).

use crate::config::{BRIDGE_BLOCK, Config, LATENT_CHANNELS};
use crate::neighborhood::{Chunk, Neighborhood};
use crate::pieces::{TOKENS_AT_ONCE, by_tokens};
use crate::quantize::{Q8_BLOCK_BYTES, packed_row_bytes, q8_0};
use crate::runner::{read, sync};
use crate::weights::{Dtype, Weights, WeightsError};
use crate::{Fault, LoadError};
use burn::prelude::*;
use burn::tensor::activation::{gelu, silu};
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::quantization::{QuantScheme, QuantValue, ScaleDtype};
use burn::tensor::{FloatDType, TensorData, f16};
use std::borrow::Borrow;

/// The epsilon of the modulated layer norms.
const LAYER_NORM_EPS: f64 = 1e-5;
/// The most one attention call's score matrix may take, counted in f32: as many heads go in at once as fit. One head
/// on a 1024-px tile (64 MB); on Linux four (256 MB), which on an RTX 3090 takes the step from 7–8 s, varying, to a
/// steady 4.4 s, the card's peak unchanged (docs/hardware-support.md).
const ATTENTION_SCORE_BYTES: usize = if cfg!(target_os = "linux") { 256 << 20 } else { 64 << 20 };
/// Whether the 8-bit layers' products and the attention run in f16 where the card computes in f16 and not in bf16
/// (on Linux): about twice as fast on an RTX 3090 for the step, and as close to the publisher's results (48.06 dB
/// against 48.09 dB in f32 on its reference crop). Elsewhere f32, as measured on Windows (RTX 3070).
const HALF_PRODUCTS: bool = cfg!(target_os = "linux");

/// The activations' type between steps: BF16, as in the publisher's pipeline, where `device` computes in it; f32
/// elsewhere.
pub(crate) fn activations(device: &Device) -> FloatDType {
    if device.supports_dtype(FloatDType::BF16) { FloatDType::BF16 } else { FloatDType::F32 }
}

/// Whether the products and the attention run in f16 here, with `activations` between steps: where
/// [`HALF_PRODUCTS`], the activations are f32 (the card has no bf16) and `device` computes in f16.
fn half(device: &Device, activations: FloatDType) -> bool {
    HALF_PRODUCTS && activations == FloatDType::F32 && device.supports_dtype(FloatDType::F16)
}

/// The type the 8-bit layers multiply in: f16 where [`half`], otherwise f32.
fn products(device: &Device, activations: FloatDType) -> FloatDType {
    if half(device, activations) { FloatDType::F16 } else { FloatDType::F32 }
}

/// A linear layer, `y = x Wᵀ + b`, with W kept transposed (`[in, out]`) and b as a row (`[1, out]`).
enum Linear {
    /// 8-bit weights; the bias in f32. Multiplies in `products` (f32, or f16 where [`products`] says) and gives
    /// `output`, the activations' type.
    Quantized { weight: Tensor<2>, bias: Option<Tensor<2>>, products: FloatDType, output: FloatDType },
    /// Weights and bias in `dtype` (the activations' type, or f32).
    Plain { weight: Tensor<2>, bias: Option<Tensor<2>>, dtype: FloatDType },
}

impl Linear {
    /// `x`: `[tokens, in]`. The result `[tokens, out]` in the activations' type (quantized) or the layer's own.
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        match self {
            Linear::Quantized { weight, bias, products, output } => {
                let y = match products {
                    FloatDType::F32 => x.cast(FloatDType::F32).matmul(weight.clone()),
                    half => x.cast(*half).matmul(weight.clone()).cast(FloatDType::F32),
                };
                match bias {
                    Some(b) => y + b.clone(),
                    None => y,
                }
                .cast(*output)
            }
            Linear::Plain { weight, bias, dtype } => {
                let y = x.cast(*dtype).matmul(weight.clone());
                match bias {
                    Some(b) => y + b.clone(),
                    None => y,
                }
            }
        }
    }
}

/// A block's queries, keys and values: three layers, or one that gives them side by side (the light version).
enum Projections {
    Separate(Box<[Linear; 3]>),
    Joined(Box<Linear>),
}

impl Projections {
    fn forward(&self, x: Tensor<2>) -> [Tensor<2>; 3] {
        match self {
            Projections::Separate(layers) => {
                let [q, k, v] = layers.as_ref();
                [q.forward(x.clone()), k.forward(x.clone()), v.forward(x)]
            }
            Projections::Joined(layer) => {
                let y = layer.forward(x);
                let [tokens, all] = y.dims();
                [0, 1, 2].map(|i| y.clone().slice([0..tokens, i * all / 3..(i + 1) * all / 3]))
            }
        }
    }
}

/// The light version's layer between its blocks, added to what they pass on: a product without a bias, and the bias
/// (`[1, width]`, f32).
struct Bridge {
    layer: Linear,
    bias: Tensor<2>,
}

/// Neighbourhood attention's chunks, and its masks on the card: `[1, 1, queries, keys]`, true where a key is hidden.
struct Windows {
    chunks: Vec<Chunk>,
    masks: Vec<Tensor<4, Bool>>,
}

impl Windows {
    fn new(grid: usize, device: &Device) -> Windows {
        let Neighborhood { chunks, masks } = Neighborhood::new(grid);
        let masks = masks.into_iter().map(|m| Tensor::from_data(TensorData::new(m.hidden, [1, 1, m.queries, m.keys]), device));
        Windows { chunks, masks: masks.collect() }
    }
}

/// One block's layers and its rows of the baked tables.
struct Block {
    projections: Projections,
    out: Linear,
    /// `[head]`, f32.
    query_norm: Tensor<1>,
    key_norm: Tensor<1>,
    ff_in: Linear,
    ff_out: Linear,
    /// `[timesteps, 6 × width]`: shift, scale and gate for the attention, then for the feed-forward (f32).
    modulation: Tensor<2>,
    /// `[timesteps, width]`: the baked cross-attention output (f32).
    bias: Tensor<2>,
}

/// The network on one Burn device.
pub(crate) struct BurnTransformer {
    embed: Linear,
    blocks: Vec<Block>,
    bridge: Option<Bridge>,
    /// The light version's attention; `None` attends over the whole tile.
    windows: Option<Windows>,
    /// `[timesteps, time width]` (f32).
    time_embed: Tensor<2>,
    out_modulation: Linear,
    out: Linear,
    /// The rotary angles' cosines and sines, `[1, tokens, head / 2, 1]` (f32).
    cos: Tensor<4>,
    sin: Tensor<4>,
    width: usize,
    head: usize,
    latent: usize,
    timesteps: usize,
    time_width: usize,
    /// The activations' type between steps ([`activations`]).
    activations: FloatDType,
    /// What a block passes on: the activations' type, or f32 in the light version.
    carried: FloatDType,
    /// Tokens the layers take at once; `None`: all of them ([`by_tokens`]).
    at_once: Option<usize>,
    device: Device,
}

/// How a linear layer is kept (as in the Candle version).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A block's layer: 8-bit when quantizing.
    Block,
    /// In the activations' type: BF16 as the publisher keeps it, or f32 where the card has no bf16.
    Activations,
    /// f32 (the timestep modulation, which the publisher keeps in f32).
    F32,
}

/// A linear layer's weights in the processor's memory, as they go to a card.
enum HostLinear {
    /// 8-bit, `[out, in]`; the bias in f32.
    Quantized { weight: TensorData, bias: Option<TensorData> },
    /// f32, `[out, in]`, kept on the card as `kind` says.
    Plain { weight: TensorData, bias: Option<TensorData>, kind: Kind },
}

/// `data` on `device`, as it is.
fn card<const D: usize>(data: &TensorData, device: &Device) -> Tensor<D> {
    Tensor::<D>::from_data(data.clone(), device)
}

impl HostLinear {
    fn upload(&self, device: &Device, activations: FloatDType) -> Linear {
        let row = |b: &TensorData| card::<1>(b, device).unsqueeze_dim::<2>(0);
        match self {
            HostLinear::Quantized { weight, bias } => Linear::Quantized {
                weight: card::<2>(weight, device).transpose(),
                bias: bias.as_ref().map(row),
                products: products(device, activations),
                output: activations,
            },
            HostLinear::Plain { weight, bias, kind } => {
                let dtype = if *kind == Kind::F32 { FloatDType::F32 } else { activations };
                Linear::Plain { weight: card::<2>(weight, device).cast(dtype).transpose(), bias: bias.as_ref().map(|b| row(b).cast(dtype)), dtype }
            }
        }
    }
}

/// A block's queries, keys and values in the processor's memory.
enum HostProjections<L = HostLinear> {
    Separate(Box<[L; 3]>),
    Joined(Box<L>),
}

impl HostProjections {
    fn upload(&self, device: &Device, activations: FloatDType) -> Projections {
        match self {
            HostProjections::Separate(layers) => Projections::Separate(Box::new(layers.each_ref().map(|l| l.upload(device, activations)))),
            HostProjections::Joined(layer) => Projections::Joined(Box::new(layer.upload(device, activations))),
        }
    }
}

/// One block's weights in the processor's memory.
struct HostBlock<L = HostLinear, T = TensorData> {
    projections: HostProjections<L>,
    out: L,
    query_norm: T,
    key_norm: T,
    ff_in: L,
    ff_out: L,
    modulation: T,
    bias: T,
}

impl HostBlock {
    fn upload(&self, device: &Device, activations: FloatDType) -> Block {
        Block {
            projections: self.projections.upload(device, activations),
            out: self.out.upload(device, activations),
            query_norm: card(&self.query_norm, device),
            key_norm: card(&self.key_norm, device),
            ff_in: self.ff_in.upload(device, activations),
            ff_out: self.ff_out.upload(device, activations),
            modulation: card(&self.modulation, device),
            bias: card(&self.bias, device),
        }
    }
}

enum Blocks {
    Cached(Vec<HostBlock>),
    // The CPU and GPU share RAM here. Keep the checked file open and unpack one block per upload.
    Stream { file: std::sync::Mutex<Weights>, config: Box<Config>, quantize: bool },
}

pub(crate) struct HostTransformer {
    embed: HostLinear,
    blocks: Blocks,
    /// The light version's bridge: its layer and bias.
    bridge: Option<(HostLinear, TensorData)>,
    time_embed: TensorData,
    out_modulation: HostLinear,
    out: HostLinear,
    cos: TensorData,
    sin: TensorData,
    width: usize,
    head: usize,
    latent: usize,
    timesteps: usize,
    time_width: usize,
}

impl HostTransformer {
    pub(crate) fn read(mut weights: Weights, config: &Config, device: &Device, quantize: bool, stream: bool) -> Result<Self, LoadError> {
        let mut reader = Reader { weights: &mut weights, quantize, scheme: scheme(device) };
        let mut host = Self::common(&mut reader, config)?;
        host.blocks = if stream {
            Blocks::Stream { file: std::sync::Mutex::new(weights), config: Box::new(config.clone()), quantize }
        } else {
            Blocks::Cached((0..config.num_visual_blocks).map(|i| reader.block(config, i)).collect::<Result<_, _>>()?)
        };
        Ok(host)
    }

    fn common(r: &mut Reader<'_>, config: &Config) -> Result<Self, LoadError> {
        let width = config.model_dim;
        let head = config.head_dim();
        let light = config.is_light();
        let timesteps = config.baked_timesteps.len();
        let patch = LATENT_CHANNELS * 4;
        if r.weights.has(&format!("visual_transformer_blocks.{}.self_attention.out_layer.weight", config.num_visual_blocks)) {
            return Err(WeightsError::Config("the weights have more blocks than the configuration".to_owned()).into());
        }
        let bridge = if light { Some((r.linear("bridge", width, width, false, Kind::Activations)?, r.floats("bridge_bias", [width])?)) } else { None };
        let embed = r.linear("visual_embeddings.in_layer", patch, width, true, Kind::Activations)?;
        let time_embed = r.floats("time_embed_table", [timesteps, config.time_dim])?;
        let out_modulation = r.linear("out_layer.modulation.out_layer", config.time_dim, 2 * width, true, Kind::F32)?;
        let out = r.linear("out_layer.out_layer", width, patch, true, Kind::Activations)?;

        // Rotary angles: time (always position 0), then the token's row and column on the patch grid.
        let grid = config.baked_latent_size / 2;
        let [at, ah, aw] = config.axes_dims.map(|d| frequencies(d / 2));
        let mut angles = Vec::with_capacity(grid * grid * head / 2);
        for row in 0..grid {
            for col in 0..grid {
                angles.extend(at.iter().map(|_| 0.0f32));
                angles.extend(ah.iter().map(|f| row as f32 * f));
                angles.extend(aw.iter().map(|f| col as f32 * f));
            }
        }
        let shape = [1, grid * grid, head / 2, 1];
        Ok(HostTransformer {
            embed,
            blocks: Blocks::Cached(Vec::new()),
            bridge,
            time_embed,
            out_modulation,
            out,
            cos: TensorData::new(angles.iter().map(|a| a.cos()).collect::<Vec<f32>>(), shape),
            sin: TensorData::new(angles.iter().map(|a| a.sin()).collect::<Vec<f32>>(), shape),
            width,
            head,
            latent: config.baked_latent_size,
            timesteps,
            time_width: config.time_dim,
        })
    }

    /// The velocity, as [`BurnTransformer::velocity`] gives it, with the blocks sent to `device` one at a time from
    /// memory or the checked file. Each block's weights reach the card just before it runs and
    /// leave it once it has, so the card holds one block (about 85 MB in 8 bits) instead of all fifty (4.2 GB). The
    /// same weights reach the card once per step either way.
    ///
    /// Each block computes as it does on the card, to the bit, because no upload falls inside a stretch of the step's
    /// queued work: Burn fuses each stretch as a whole, and an upload inside one splits it, so its kernels are fused
    /// and chosen otherwise and round a little differently. The first block goes to the card, and is synced there,
    /// before the step queues anything (the patches, the embedding and the first block are one stretch, as on the
    /// card), and each later block once the block before it has finished. Uploading the first block in the step, after
    /// the embedding was queued, put GitHub's macOS runner a few levels off on a third of a tile's values, run after
    /// run, where Apple M4 and RTX 3070 cards were not.
    pub(crate) fn velocity_block_by_block(
        &self,
        device: &Device,
        latent: &[f32],
        row: usize,
        stop: &dyn Fn() -> bool,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<f32>, Fault> {
        let activations = activations(device);
        let network = self.assemble(Vec::new(), device, activations, Some(TOKENS_AT_ONCE));
        sync(device, "uploading the transformer")?;
        let uploaded = |b: &HostBlock| {
            let block = b.upload(device, activations);
            device.sync().map_err(|e| Fault::Failed(format!("uploading a block: {e:?}")))?;
            Ok(block)
        };
        let count = match &self.blocks {
            Blocks::Cached(blocks) => blocks.len(),
            Blocks::Stream { config, .. } => config.num_visual_blocks,
        };
        let mut rest = (0..count).map(|i| {
            if stop() {
                return Err(Fault::Cancelled);
            }
            match &self.blocks {
                Blocks::Cached(blocks) => uploaded(&blocks[i]),
                Blocks::Stream { file, config, quantize } => {
                    let mut weights = file.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let mut reader = Reader { weights: &mut weights, quantize: *quantize, scheme: scheme(device) };
                    let block = reader.block(config, i).map_err(Fault::Load)?;
                    uploaded(&block)
                }
            }
        });
        let first = rest.next().transpose()?;
        network.velocity_through(latent, row, stop, progress, count, first.into_iter().map(Ok).chain(rest))
    }

    /// The network on `device` with `blocks` already there, its layers taking `at_once` tokens at a time.
    fn assemble(&self, blocks: Vec<Block>, device: &Device, activations: FloatDType, at_once: Option<usize>) -> BurnTransformer {
        BurnTransformer {
            embed: self.embed.upload(device, activations),
            blocks,
            bridge: self
                .bridge
                .as_ref()
                .map(|(layer, bias)| Bridge { layer: layer.upload(device, activations), bias: card::<1>(bias, device).unsqueeze_dim::<2>(0) }),
            windows: self.bridge.as_ref().map(|_| Windows::new(self.latent / 2, device)),
            time_embed: card(&self.time_embed, device),
            out_modulation: self.out_modulation.upload(device, activations),
            out: self.out.upload(device, activations),
            cos: card(&self.cos, device),
            sin: card(&self.sin, device),
            width: self.width,
            head: self.head,
            latent: self.latent,
            timesteps: self.timesteps,
            time_width: self.time_width,
            activations,
            carried: if self.bridge.is_some() { FloatDType::F32 } else { activations },
            at_once,
            device: device.clone(),
        }
    }
}

/// The 8-bit form: signed values with one f16 scale per 32 along each row.
fn scheme(device: &Device) -> QuantScheme {
    // The file stores half scales. Widen them exactly when the GPU cannot compile f16 dequantization shaders.
    let scale = if device.supports_dtype(FloatDType::F16) { ScaleDtype::F16 } else { ScaleDtype::F32 };
    QuantScheme::default().with_value(QuantValue::Q8S).per_block([32], scale)
}

/// Splits Q8_0 blocks (an f16 scale, then 32 signed bytes) into values and scales; `None` unless they are exactly the
/// blocks of `values` numbers.
fn unpack(packed: &[u8], values: usize) -> Option<(Vec<i8>, Vec<f32>)> {
    if !values.is_multiple_of(32) || packed.len() != packed_row_bytes(values).ok()? {
        return None;
    }
    let mut q = Vec::with_capacity(values);
    let mut scales = Vec::with_capacity(values / 32);
    for block in packed.as_chunks::<Q8_BLOCK_BYTES>().0 {
        let [lo, hi, rest @ ..] = block;
        scales.push(f16::from_le_bytes([*lo, *hi]).to_f32());
        q.extend(rest.iter().map(|b| i8::from_le_bytes([*b])));
    }
    (q.len() == values).then_some((q, scales))
}

struct Reader<'a> {
    weights: &'a mut Weights,
    quantize: bool,
    scheme: QuantScheme,
}

// Keep one list of tensor names and shapes for header checks and payload reads.
trait BlockReader {
    type Linear;
    type Data;
    fn floats<const D: usize>(&mut self, name: &str, shape: [usize; D]) -> Result<Self::Data, LoadError>;
    fn linear(&mut self, prefix: &str, input: usize, output: usize, bias: bool, kind: Kind) -> Result<Self::Linear, LoadError>;

    fn block(&mut self, config: &Config, i: usize) -> Result<HostBlock<Self::Linear, Self::Data>, LoadError> {
        let (width, head, timesteps) = (config.model_dim, config.head_dim(), config.baked_timesteps.len());
        let light = config.is_light();
        let p = format!("visual_transformer_blocks.{i}");
        let (heads, ff) = config.block(i);
        let inner = heads * head;
        Ok(HostBlock {
            projections: if light {
                HostProjections::Joined(Box::new(self.linear(&format!("{p}.self_attention.qkv"), width, 3 * inner, true, Kind::Block)?))
            } else {
                HostProjections::Separate(Box::new([
                    self.linear(&format!("{p}.self_attention.to_query"), width, inner, true, Kind::Block)?,
                    self.linear(&format!("{p}.self_attention.to_key"), width, inner, true, Kind::Block)?,
                    self.linear(&format!("{p}.self_attention.to_value"), width, inner, true, Kind::Block)?,
                ]))
            },
            out: self.linear(&format!("{p}.self_attention.out_layer"), inner, width, true, Kind::Block)?,
            query_norm: self.floats(&format!("{p}.self_attention.query_norm.weight"), [head])?,
            key_norm: self.floats(&format!("{p}.self_attention.key_norm.weight"), [head])?,
            ff_in: self.linear(&format!("{p}.feed_forward.in_layer"), width, ff, false, Kind::Block)?,
            ff_out: self.linear(&format!("{p}.feed_forward.out_layer"), ff, width, false, Kind::Block)?,
            modulation: self.floats(&format!("{p}.visual_modulation_table"), [timesteps, 6 * width])?,
            bias: self.floats(&format!("{p}.xattn_bias_table"), [timesteps, width])?,
        })
    }
}

pub(crate) fn check_blocks(mut weights: &Weights, config: &Config) -> Result<(), LoadError> {
    for i in 0..config.num_visual_blocks {
        weights.block(config, i)?;
    }
    Ok(())
}

impl BlockReader for &Weights {
    type Linear = ();
    type Data = ();

    fn floats<const D: usize>(&mut self, name: &str, shape: [usize; D]) -> Result<(), LoadError> {
        match self.checked_entry(name, &shape)?.dtype {
            Dtype::Bf16 | Dtype::F32 => Ok(()),
            _ => Err(WeightsError::Dtype(name.to_owned()).into()),
        }
    }

    fn linear(&mut self, prefix: &str, input: usize, output: usize, bias: bool, kind: Kind) -> Result<(), LoadError> {
        let name = format!("{prefix}.weight");
        if self.entry(&name)?.dtype == Dtype::U8 {
            self.checked_entry(&name, &packed_shape(&name, kind, input, output)?)?;
        } else {
            self.floats(&name, [output, input])?;
        }
        if bias {
            self.floats(&format!("{prefix}.bias"), [output])?;
        }
        Ok(())
    }
}

fn packed_shape(name: &str, kind: Kind, input: usize, output: usize) -> Result<[usize; 2], WeightsError> {
    if kind != Kind::Block || !input.is_multiple_of(32) {
        return Err(WeightsError::Config(format!("{name} is 8-bit where this model keeps it in full")));
    }
    Ok([output, packed_row_bytes(input)?])
}

impl BlockReader for Reader<'_> {
    type Linear = HostLinear;
    type Data = TensorData;

    /// The tensor `name` of `shape` in f32 (exact for BF16 and f32 files).
    fn floats<const D: usize>(&mut self, name: &str, shape: [usize; D]) -> Result<TensorData, LoadError> {
        let values = self.weights.floats(name, &shape)?;
        Ok(TensorData::new(values, shape))
    }

    /// The linear layer `prefix` from `input` to `output` features, to be kept as `kind` says.
    fn linear(&mut self, prefix: &str, input: usize, output: usize, bias: bool, kind: Kind) -> Result<HostLinear, LoadError> {
        let name = format!("{prefix}.weight");
        if self.weights.entry(&name)?.dtype == Dtype::U8 {
            let (_, packed) = self.weights.bytes(&name, &packed_shape(&name, kind, input, output)?)?;
            return self.quantized(&name, &packed, prefix, input, output, bias);
        }
        // Q8_0 packs 32 values with one scale, so the input width must divide into 32s.
        if kind == Kind::Block && self.quantize && input.is_multiple_of(32) {
            let (dtype, bytes) = self.weights.bytes(&name, &[output, input])?;
            let packed = q8_0(dtype, &bytes, &[output, input])?;
            drop(bytes);
            return self.quantized(&name, &packed, prefix, input, output, bias);
        }
        let weight = self.floats(&name, [output, input])?;
        let bias = if bias { Some(self.floats(&format!("{prefix}.bias"), [output])?) } else { None };
        Ok(HostLinear::Plain { weight, bias, kind })
    }
}

impl Reader<'_> {
    /// An 8-bit layer from its Q8_0 blocks, `[output, input / 32 × 34]` bytes.
    fn quantized(&mut self, name: &str, packed: &[u8], prefix: &str, input: usize, output: usize, bias: bool) -> Result<HostLinear, LoadError> {
        let (values, scales) = unpack(packed, output * input).ok_or_else(|| WeightsError::Config(format!("{name} is not whole 8-bit blocks")))?;
        let weight = TensorData::quantized(values, [output, input], self.scheme, &scales, None);
        // Appending the scales grew the buffer to about twice the values; while the weights wait in the processor's
        // memory between steps, a copy of exactly its bytes holds half as much.
        let weight = TensorData::try_from_bytes_vec(weight.as_bytes().to_vec(), [output, input], weight.dtype()).unwrap_or(weight);
        let bias = if bias { Some(self.floats(&format!("{prefix}.bias"), [output])?) } else { None };
        Ok(HostLinear::Quantized { weight, bias })
    }
}

/// `exp(-ln(10000) · i / n)` for `i` in `0..n`: the rotary frequencies of one axis with `n` pairs.
fn frequencies(n: usize) -> Vec<f32> {
    (0..n).map(|i| (-(10_000f32).ln() * i as f32 / n as f32).exp()).collect()
}

impl BurnTransformer {
    /// Reads the network from `weights` onto `device`, checking every name and shape against `config`. Each block's
    /// weights reach the card before the next is read, so the processor holds one block at a time.
    pub(crate) fn load(weights: &mut Weights, config: &Config, device: &Device, quantize: bool) -> Result<BurnTransformer, LoadError> {
        let activations = activations(device);
        let mut blocks = Vec::with_capacity(config.num_visual_blocks);
        let mut reader = Reader { weights, quantize, scheme: scheme(device) };
        let host = HostTransformer::common(&mut reader, config)?;
        for i in 0..config.num_visual_blocks {
            blocks.push(reader.block(config, i)?.upload(device, activations));
            device.sync().map_err(|e| LoadError::Card(format!("{e:?}")))?;
        }
        let network = host.assemble(blocks, device, activations, None);
        device.sync().map_err(|e| LoadError::Card(format!("{e:?}")))?;
        Ok(network)
    }

    fn tokens(&self) -> usize {
        (self.latent / 2) * (self.latent / 2)
    }

    /// `layer_norm(x) · (scale + 1) + shift` in f32, then in the activations' type. `shift` and `scale` are rows,
    /// `[1, width]`.
    fn modulate(&self, x: Tensor<2>, shift: Tensor<2>, scale: Tensor<2>) -> Tensor<2> {
        let x = x.cast(FloatDType::F32);
        let (var, mean) = x.clone().var_mean_bias(1);
        let normed = (x - mean) / var.add_scalar(LAYER_NORM_EPS).sqrt();
        (normed * scale.add_scalar(1.0) + shift).cast(self.activations)
    }

    /// `x + gate · y` in f32, in the type blocks pass on.
    fn residual(&self, x: Tensor<2>, y: Tensor<2>, gate: Tensor<2>) -> Tensor<2> {
        (x.cast(FloatDType::F32) + y.cast(FloatDType::F32) * gate).cast(self.carried)
    }

    /// `[tokens, heads × head]` to `[1, heads, tokens, head]`; queries and keys RMS-normed and rotated.
    fn heads(&self, x: Tensor<2>, norm: Option<&Tensor<1>>) -> Tensor<4> {
        let (t, d) = (self.tokens(), self.head);
        let h = x.dims()[1] / d;
        let x = x.reshape([t, h, d]);
        let Some(norm) = norm else { return x.swap_dims(0, 1).reshape([1, h, t, d]) };
        let x = x.cast(FloatDType::F32);
        let rms = x.clone().square().mean_dim(2).add_scalar(f64::from(f32::EPSILON)).sqrt();
        let x = (x / rms * norm.clone().reshape([1, 1, d])).cast(self.activations);
        // Interleaved rotary positions: each pair (2i, 2i + 1) of a head turns by the token's angle i.
        let pairs = x.swap_dims(0, 1).cast(FloatDType::F32).reshape([h, t, d / 2, 2]);
        let even = pairs.clone().slice([0..h, 0..t, 0..d / 2, 0..1]);
        let odd = pairs.slice([0..h, 0..t, 0..d / 2, 1..2]);
        let turned = Tensor::cat(vec![even.clone() * self.cos.clone() - odd.clone() * self.sin.clone(), even * self.sin.clone() + odd * self.cos.clone()], 3);
        turned.reshape([1, h, t, d]).cast(self.activations)
    }

    /// Attention, `[1, heads, tokens, head]` each: over the whole tile, or over each token's neighbourhood.
    fn attention(&self, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>) -> Tensor<4> {
        match &self.windows {
            Some(windows) => self.neighborhood_attention(windows, q, k, v),
            None => self.whole_attention(q, k, v),
        }
    }

    /// Each token attends to its window, a chunk of tokens at a time, all heads at once: 43 MB of scores in f32 at the
    /// most on a 1024-px tile, for a block with all 20 heads.
    fn neighborhood_attention(&self, windows: &Windows, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>) -> Tensor<4> {
        let (g, d) = (self.latent / 2, self.head);
        let h = q.dims()[1];
        let on_the_grid = |x: Tensor<4>| x.reshape([h, g, g, d]);
        let (q, k, v) = (on_the_grid(q), on_the_grid(k), on_the_grid(v));
        // Chunks come in row order, so each row of chunks is joined along the columns and the rows then along the rows.
        let mut rows = Vec::new();
        let mut row = Vec::new();
        for chunk in &windows.chunks {
            let part = |x: &Tensor<4>, rows: &std::ops::Range<usize>, columns: &std::ops::Range<usize>| {
                x.clone().slice([0..h, rows.clone(), columns.clone(), 0..d]).reshape([1, h, rows.len() * columns.len(), d])
            };
            let mask = chunk.mask.and_then(|m| windows.masks.get(m)).map(|m| m.clone().expand([1, h, chunk.queries(), chunk.keys()]));
            // Given a scale, Burn always takes its plain attention (see the top).
            let options = AttentionModuleOptions { scale: Some(1.0 / (d as f64).sqrt()), ..AttentionModuleOptions::default() };
            let (keys, values) = (part(&k, &chunk.key_rows, &chunk.key_columns), part(&v, &chunk.key_rows, &chunk.key_columns));
            let y = attention(part(&q, &chunk.rows, &chunk.columns), keys, values, mask, None, options);
            row.push(y.reshape([h, chunk.rows.len(), chunk.columns.len(), d]));
            if chunk.columns.end == g {
                rows.push(Tensor::cat(std::mem::take(&mut row), 2));
            }
        }
        Tensor::cat(rows, 1).reshape([1, h, g * g, d])
    }

    /// Attention over every token, as many heads at a time as keep the score matrix within [`ATTENTION_SCORE_BYTES`].
    /// The heads are independent, so this is the same attention.
    fn whole_attention(&self, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>) -> Tensor<4> {
        let (t, h, d) = (self.tokens(), q.dims()[1], self.head);
        // Given a scale, Burn always takes its plain attention (see the top).
        let options = || AttentionModuleOptions { scale: Some(1.0 / (d as f64).sqrt()), ..AttentionModuleOptions::default() };
        let per = (ATTENTION_SCORE_BYTES / (t * t * 4).max(1)).clamp(1, h);
        // In f16 where [`half`], and back; otherwise in the activations' type, as they come.
        let half = half(&self.device, self.activations);
        let (q, k, v) = if half { (q.cast(FloatDType::F16), k.cast(FloatDType::F16), v.cast(FloatDType::F16)) } else { (q, k, v) };
        let a = if per == h {
            attention(q, k, v, None, None, options())
        } else {
            let mut parts = Vec::with_capacity(h.div_ceil(per));
            for start in (0..h).step_by(per) {
                let heads = start..(start + per).min(h);
                let part = |x: &Tensor<4>| x.clone().slice([0..1, heads.clone(), 0..t, 0..d]);
                parts.push(attention(part(&q), part(&k), part(&v), None, None, options()));
            }
            Tensor::cat(parts, 1)
        };
        if half { a.cast(self.activations) } else { a }
    }

    /// One block. Only the attention reads across tokens; what comes before and after it goes by [`by_tokens`].
    fn block(&self, b: &Block, x: Tensor<2>, row: usize) -> Result<Tensor<2>, Fault> {
        let (w, t, d) = (self.width, self.tokens(), self.head);
        let m = b.modulation.clone().slice([row..row + 1, 0..6 * w]);
        let part = |j: usize| m.clone().slice([0..1, j * w..(j + 1) * w]);
        let [q, k, v] =
            by_tokens(&self.device, t, self.at_once, |tokens| b.projections.forward(self.modulate(x.clone().slice([tokens, 0..w]), part(0), part(1))))?;
        let (q, k, v) = (self.heads(q, Some(&b.query_norm)), self.heads(k, Some(&b.key_norm)), self.heads(v, None));
        let h = q.dims()[1];
        let a = self.attention(q, k, v).reshape([h, t, d]).swap_dims(0, 1).reshape([t, h * d]);
        let [x] = by_tokens(&self.device, t, self.at_once, |tokens| {
            let (x, a) = (x.clone().slice([tokens.clone(), 0..w]), a.clone().slice([tokens, 0..h * d]));
            let x = self.residual(x, b.out.forward(a), part(2));
            let x = (x.cast(FloatDType::F32) + b.bias.clone().slice([row..row + 1, 0..w])).cast(self.carried);
            let n = self.modulate(x.clone(), part(3), part(4));
            let f = gelu(b.ff_in.forward(n).cast(FloatDType::F32)).cast(self.activations);
            [self.residual(x, b.ff_out.forward(f), part(5))]
        })?;
        Ok(x)
    }

    /// The velocity for a scaled latent `[16 × L × L]` (channel-major) at table row `row`, as `[16 × L × L]`.
    /// `stop` is asked between blocks; `progress` hears each finished block.
    pub(crate) fn velocity(&self, latent: &[f32], row: usize, stop: &dyn Fn() -> bool, progress: &dyn Fn(usize, usize)) -> Result<Vec<f32>, Fault> {
        self.velocity_through(latent, row, stop, progress, self.blocks.len(), self.blocks.iter().map(Ok))
    }

    /// [`BurnTransformer::velocity`] through the `count` blocks of `blocks`, taken one at a time: this network's own,
    /// or blocks that reach the card only as their turn comes ([`HostTransformer::velocity_block_by_block`]). Each is
    /// dropped once it has run and the card has finished with it.
    fn velocity_through<B: Borrow<Block>>(
        &self,
        latent: &[f32],
        row: usize,
        stop: &dyn Fn() -> bool,
        progress: &dyn Fn(usize, usize),
        count: usize,
        blocks: impl Iterator<Item = Result<B, Fault>>,
    ) -> Result<Vec<f32>, Fault> {
        let (l, g, c) = (self.latent, self.latent / 2, LATENT_CHANNELS);
        if latent.len() != c * l * l || row >= self.timesteps {
            return Err(Fault::Failed("the latent or the step does not fit the model".to_owned()));
        }
        // Token (r, q) holds its 2 × 2 patch as (row in patch, column in patch, channel).
        let mut patches = vec![0f32; g * g * 4 * c];
        for (i, p) in patches.iter_mut().enumerate() {
            let (token, f) = (i / (4 * c), i % (4 * c));
            let (r, q, dy, dx, ch) = (token / g, token % g, f / (2 * c), (f / c) % 2, f % c);
            *p = latent[ch * l * l + (2 * r + dy) * l + 2 * q + dx];
        }
        let x = Tensor::<2>::from_data(TensorData::new(patches, [g * g, 4 * c]), &self.device).cast(self.activations);
        let mut x = self.embed.forward(x).cast(self.carried);
        for (i, b) in blocks.enumerate() {
            if stop() {
                return Err(Fault::Cancelled);
            }
            if let Some(bridge) = self.bridge.as_ref().filter(|_| i == BRIDGE_BLOCK) {
                [x] = by_tokens(&self.device, g * g, self.at_once, |tokens| {
                    let x = x.clone().slice([tokens, 0..self.width]);
                    [x.clone().cast(FloatDType::F32) + bridge.layer.forward(x.cast(self.activations)).cast(FloatDType::F32) + bridge.bias.clone()]
                })?;
            }
            x = self.block(b?.borrow(), x, row)?;
            sync(&self.device, "a block")?;
            crate::runner::ease_pressure(&self.device);
            progress(i + 1, count);
        }
        let w = self.width;
        let te = self.time_embed.clone().slice([row..row + 1, 0..self.time_width]);
        let m = self.out_modulation.forward(silu(te));
        let (shift, scale) = (m.clone().slice([0..1, 0..w]), m.slice([0..1, w..2 * w]));
        let y = self.out.forward(self.modulate(x, shift, scale)).cast(FloatDType::F32);
        let y = read(y, "reading the velocity back")?;
        self.device.memory_cleanup();
        if y.len() != g * g * 4 * c {
            return Err(Fault::Failed("the velocity came back the wrong size".to_owned()));
        }
        // Each token's 64 features are (channel, row in patch, column in patch).
        let mut v = vec![0f32; c * l * l];
        for (i, value) in y.into_iter().enumerate() {
            let (token, f) = (i / (4 * c), i % (4 * c));
            let (r, q, ch, dy, dx) = (token / g, token % g, f / 4, (f / 2) % 2, f % 2);
            v[ch * l * l + (2 * r + dy) * l + 2 * q + dx] = value;
        }
        Ok(v)
    }
}
