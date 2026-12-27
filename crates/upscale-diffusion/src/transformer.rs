//! The transformer: Kandinsky 5's visual blocks as Kandinsky ImageSR 2.0 bakes them, on Candle.
//!
//! Learned from the published architecture (kandinsky-image-sr, MIT; Diffusers' Kandinsky 5 transformer, Apache-2.0)
//! and the weight file's names and shapes. With the text conditioning baked in, a tile's latent goes through:
//! - 2 × 2 patches of the 16-channel latent, one token each (features in row, column, channel order), and a linear
//!   embedding to the model width;
//! - blocks, each a modulated layer norm, self-attention (RMS-normed queries and keys, interleaved rotary positions
//!   over the height and width axes, one scaled dot product), a gated residual, the baked cross-attention bias, a
//!   modulated layer norm, a GELU feed-forward and a gated residual. The modulation (shift, scale, gate twice) and
//!   the bias are table rows for the timestep;
//! - a modulated layer norm from the timestep's embedding, a linear layer back to 64 features, and the patches put
//!   back (channel, row, column order).
//!
//! The light version ([`crate::Version::Light`]) is the same network with fewer blocks, each with its own number of heads and
//! feed-forward width, and four differences: queries, keys and values come from one joined layer; each token attends to
//! its neighbourhood ([`crate::neighborhood`]); a bridge layer and its bias are added before block
//! [`crate::config::BRIDGE_BLOCK`]; and what a block passes on stays in f32, as its publisher's code keeps it.
//!
//! Like the publisher's pipeline, residuals and modulation run in f32 and each result is rounded to BF16. The blocks'
//! linear layers are quantized to 8 bits (Q8_0) as the file is read: 22 s a tile against 20 s in BF16 on an M4, in
//! about half the memory, within 1.1 levels of BF16 on average (docs/design/kandinsky-imagesr.md).

use crate::config::{BRIDGE_BLOCK, Config, LATENT_CHANNELS};
use crate::neighborhood::{Chunk, Neighborhood};
use crate::quantize::packed_row_bytes;
use crate::weights::{Dtype, Weights, WeightsError};
use crate::{Fault, LoadError};
use candle_core::quantized::{GgmlDType, QMatMul, QTensor, ggml_file};
use candle_core::{DType, Device, Module, Tensor};

/// The epsilon of the modulated layer norms.
const LAYER_NORM_EPS: f64 = 1e-5;

/// A linear layer, `y = x Wᵀ + b`.
enum Linear {
    /// 8-bit weights through Candle's quantized product, which takes and gives f32; the bias in f32.
    Quantized { matmul: QMatMul, bias: Option<Tensor> },
    /// Weights as stored (BF16 or f32).
    Plain(candle_nn::Linear),
}

impl Linear {
    /// `x` in BF16 (f32 for an f32 layer); the result in the layer's own type.
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Linear::Quantized { matmul, bias } => {
                let y = matmul.forward(&x.to_dtype(DType::F32)?.contiguous()?)?;
                let y = match bias {
                    Some(b) => y.broadcast_add(b)?,
                    None => y,
                };
                y.to_dtype(DType::BF16)
            }
            Linear::Plain(l) => l.forward(x),
        }
    }
}

/// A block's queries, keys and values: three layers, or one that gives them side by side (the light version).
enum Projections {
    Separate(Box<[Linear; 3]>),
    Joined(Linear),
}

impl Projections {
    fn forward(&self, x: &Tensor) -> candle_core::Result<[Tensor; 3]> {
        match self {
            Projections::Separate(layers) => {
                let [q, k, v] = layers.as_ref();
                Ok([q.forward(x)?, k.forward(x)?, v.forward(x)?])
            }
            Projections::Joined(layer) => {
                let y = layer.forward(x)?;
                let part = y.dim(2)? / 3;
                Ok([y.narrow(2, 0, part)?, y.narrow(2, part, part)?, y.narrow(2, 2 * part, part)?])
            }
        }
    }
}

/// The light version's layer between its blocks, added to what they pass on: a product without a bias, and the bias (f32).
struct Bridge {
    layer: Linear,
    bias: Tensor,
}

/// Neighbourhood attention's chunks, and its masks on the card: 0 where a token sees a key, minus infinity where not (BF16).
struct Windows {
    chunks: Vec<Chunk>,
    masks: Vec<Tensor>,
}

/// One block's layers and its rows of the baked tables.
struct Block {
    projections: Projections,
    out: Linear,
    query_norm: Tensor,
    key_norm: Tensor,
    ff_in: Linear,
    ff_out: Linear,
    /// `[timesteps, 6 × width]`: shift, scale and gate for the attention, then for the feed-forward (BF16).
    modulation: Tensor,
    /// `[timesteps, width]`: the baked cross-attention output (f32).
    bias: Tensor,
}

/// The network on one device.
pub(crate) struct Transformer {
    embed: Linear,
    blocks: Vec<Block>,
    bridge: Option<Bridge>,
    /// The light version's attention; `None` attends over the whole tile.
    windows: Option<Windows>,
    /// What a block passes on: BF16, or f32 in the light version.
    carried: DType,
    /// `[timesteps, time width]` (f32).
    time_embed: Tensor,
    out_modulation: Linear,
    out: Linear,
    /// The rotary angles of every token, `[tokens, head / 2]`.
    cos: Tensor,
    sin: Tensor,
    ones: Tensor,
    zeros: Tensor,
    width: usize,
    head: usize,
    latent: usize,
    device: Device,
}

/// The tensor's bytes as a Candle tensor on the processor.
fn host(dtype: Dtype, bytes: &[u8], shape: &[usize]) -> candle_core::Result<Tensor> {
    let dtype = match dtype {
        Dtype::Bf16 => DType::BF16,
        Dtype::F32 => DType::F32,
        Dtype::U8 => DType::U8,
        Dtype::I64 => DType::I64,
    };
    Tensor::from_raw_buffer(bytes, dtype, shape, &Device::Cpu)
}

/// How a linear layer is kept.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A block's layer: 8-bit when quantizing.
    Block,
    /// BF16, like the activations.
    Bf16,
    /// f32 (the timestep modulation, which the publisher keeps in f32).
    F32,
}

struct Reader<'a> {
    weights: &'a mut Weights,
    device: &'a Device,
    quantize: bool,
}

impl Reader<'_> {
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Tensor, LoadError> {
        let (dtype, bytes) = self.weights.bytes(name, shape)?;
        Ok(host(dtype, &bytes, shape)?.to_device(self.device)?)
    }

    fn f32(&mut self, name: &str, shape: &[usize]) -> Result<Tensor, LoadError> {
        Ok(self.tensor(name, shape)?.to_dtype(DType::F32)?)
    }

    /// The linear layer `prefix` from `input` to `output` features, kept as `kind` says.
    fn linear(&mut self, prefix: &str, input: usize, output: usize, bias: bool, kind: Kind) -> Result<Linear, LoadError> {
        let name = format!("{prefix}.weight");
        if self.weights.entry(&name)?.dtype == Dtype::U8 {
            return self.packed(&name, prefix, input, output, bias, kind);
        }
        let (dtype, bytes) = self.weights.bytes(&name, &[output, input])?;
        let weight = host(dtype, &bytes, &[output, input])?;
        drop(bytes);
        let bias = if bias { Some(self.tensor(&format!("{prefix}.bias"), &[output])?) } else { None };
        // Q8_0 packs 32 values with one scale, so the input width must divide into 32s.
        if kind == Kind::Block && self.quantize && input.is_multiple_of(32) {
            let q = QTensor::quantize_onto(&weight, GgmlDType::Q8_0, self.device)?;
            let bias = bias.map(|b| b.to_dtype(DType::F32)).transpose()?;
            return Ok(Linear::Quantized { matmul: QMatMul::from_qtensor(q)?, bias });
        }
        let dtype = if kind == Kind::F32 { DType::F32 } else { DType::BF16 };
        let bias = bias.map(|b| b.to_dtype(dtype)).transpose()?;
        Ok(Linear::Plain(candle_nn::Linear::new(weight.to_dtype(dtype)?.to_device(self.device)?, bias)))
    }
}

impl Reader<'_> {
    /// A linear layer already 8-bit in RePixel's converted file: its weight's rows packed as Q8_0 blocks.
    fn packed(&mut self, name: &str, prefix: &str, input: usize, output: usize, bias: bool, kind: Kind) -> Result<Linear, LoadError> {
        if kind != Kind::Block || !input.is_multiple_of(32) {
            return Err(WeightsError::Config(format!("{name} is 8-bit where this model keeps it in full")).into());
        }
        // The shape check makes the bytes exactly the blocks of an `output × input` weight, which Candle reads as
        // they are.
        let (_, bytes) = self.weights.bytes(name, &[output, packed_row_bytes(input)?])?;
        let q = ggml_file::qtensor_from_ggml(GgmlDType::Q8_0, &bytes, vec![output, input], self.device)?;
        let bias = if bias { Some(self.tensor(&format!("{prefix}.bias"), &[output])?.to_dtype(DType::F32)?) } else { None };
        Ok(Linear::Quantized { matmul: QMatMul::from_qtensor(q)?, bias })
    }
}

/// `exp(-ln(10000) · i / n)` for `i` in `0..n`: the rotary frequencies of one axis with `n` pairs.
fn frequencies(n: usize) -> Vec<f32> {
    (0..n).map(|i| (-(10_000f32).ln() * i as f32 / n as f32).exp()).collect()
}

impl Windows {
    fn new(grid: usize, device: &Device) -> candle_core::Result<Windows> {
        let Neighborhood { chunks, masks } = Neighborhood::new(grid);
        let masks = masks.into_iter().map(|m| {
            let values: Vec<f32> = m.hidden.iter().map(|hidden| if *hidden { f32::NEG_INFINITY } else { 0.0 }).collect();
            Tensor::from_vec(values, (1, 1, m.queries, m.keys), device)?.to_dtype(DType::BF16)
        });
        Ok(Windows { chunks, masks: masks.collect::<candle_core::Result<_>>()? })
    }
}

impl Transformer {
    /// Reads the network from `weights`, checking every name and shape against `config`.
    pub(crate) fn load(weights: &mut Weights, config: &Config, device: &Device, quantize: bool) -> Result<Transformer, LoadError> {
        let width = config.model_dim;
        let head = config.head_dim();
        let light = config.is_light();
        let timesteps = config.baked_timesteps.len();
        let patch = LATENT_CHANNELS * 4;
        let mut r = Reader { weights, device, quantize };
        let mut blocks = Vec::with_capacity(config.num_visual_blocks);
        for i in 0..config.num_visual_blocks {
            let p = format!("visual_transformer_blocks.{i}");
            let (heads, ff) = config.block(i);
            let inner = heads * head;
            blocks.push(Block {
                projections: if light {
                    Projections::Joined(r.linear(&format!("{p}.self_attention.qkv"), width, 3 * inner, true, Kind::Block)?)
                } else {
                    Projections::Separate(Box::new([
                        r.linear(&format!("{p}.self_attention.to_query"), width, inner, true, Kind::Block)?,
                        r.linear(&format!("{p}.self_attention.to_key"), width, inner, true, Kind::Block)?,
                        r.linear(&format!("{p}.self_attention.to_value"), width, inner, true, Kind::Block)?,
                    ]))
                },
                out: r.linear(&format!("{p}.self_attention.out_layer"), inner, width, true, Kind::Block)?,
                query_norm: r.f32(&format!("{p}.self_attention.query_norm.weight"), &[head])?,
                key_norm: r.f32(&format!("{p}.self_attention.key_norm.weight"), &[head])?,
                ff_in: r.linear(&format!("{p}.feed_forward.in_layer"), width, ff, false, Kind::Block)?,
                ff_out: r.linear(&format!("{p}.feed_forward.out_layer"), ff, width, false, Kind::Block)?,
                modulation: r.tensor(&format!("{p}.visual_modulation_table"), &[timesteps, 6 * width])?,
                bias: r.f32(&format!("{p}.xattn_bias_table"), &[timesteps, width])?,
            });
        }
        if r.weights.has(&format!("visual_transformer_blocks.{}.self_attention.out_layer.weight", config.num_visual_blocks)) {
            return Err(WeightsError::Config("the weights have more blocks than the configuration".to_owned()).into());
        }
        let bridge =
            if light { Some(Bridge { layer: r.linear("bridge", width, width, false, Kind::Bf16)?, bias: r.f32("bridge_bias", &[width])? }) } else { None };
        let embed = r.linear("visual_embeddings.in_layer", patch, width, true, Kind::Bf16)?;
        let time_embed = r.f32("time_embed_table", &[timesteps, config.time_dim])?;
        let out_modulation = r.linear("out_layer.modulation.out_layer", config.time_dim, 2 * width, true, Kind::F32)?;
        let out = r.linear("out_layer.out_layer", width, patch, true, Kind::Bf16)?;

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
        let angles = Tensor::from_vec(angles, (grid * grid, head / 2), device)?;
        let windows = if light { Some(Windows::new(grid, device)?) } else { None };
        Ok(Transformer {
            embed,
            blocks,
            bridge,
            windows,
            carried: if light { DType::F32 } else { DType::BF16 },
            time_embed,
            out_modulation,
            out,
            cos: angles.cos()?,
            sin: angles.sin()?,
            ones: Tensor::ones(width, DType::F32, device)?,
            zeros: Tensor::zeros(width, DType::F32, device)?,
            width,
            head,
            latent: config.baked_latent_size,
            device: device.clone(),
        })
    }

    fn tokens(&self) -> usize {
        (self.latent / 2) * (self.latent / 2)
    }

    /// `layer_norm(x) · (scale + 1) + shift` in f32, rounded to BF16.
    fn modulate(&self, x: &Tensor, shift: &Tensor, scale: &Tensor) -> candle_core::Result<Tensor> {
        let normed = candle_nn::ops::layer_norm(&x.to_dtype(DType::F32)?, &self.ones, &self.zeros, LAYER_NORM_EPS as f32)?;
        normed.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(shift)?.to_dtype(DType::BF16)
    }

    /// `x + gate · y` in f32, in the type blocks pass on.
    fn residual(&self, x: &Tensor, y: &Tensor, gate: &Tensor) -> candle_core::Result<Tensor> {
        x.to_dtype(DType::F32)?.add(&y.to_dtype(DType::F32)?.broadcast_mul(gate)?)?.to_dtype(self.carried)
    }

    /// `[1, tokens, heads × head]` to `[1, heads, tokens, head]`; queries and keys RMS-normed and rotated.
    fn heads(&self, x: &Tensor, norm: Option<&Tensor>) -> candle_core::Result<Tensor> {
        let x = x.reshape((1, self.tokens(), x.dim(2)? / self.head, self.head))?;
        let Some(norm) = norm else { return x.transpose(1, 2)?.contiguous() };
        let x = candle_nn::ops::rms_norm(&x.to_dtype(DType::F32)?.contiguous()?, norm, f32::EPSILON)?.to_dtype(DType::BF16)?;
        let x = x.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)?;
        candle_nn::rotary_emb::rope_i(&x, &self.cos, &self.sin)?.to_dtype(DType::BF16)
    }

    /// Attention, `[1, heads, tokens, head]` each: over the whole tile, or over each token's neighbourhood.
    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> candle_core::Result<Tensor> {
        let scale = 1.0 / (self.head as f32).sqrt();
        let Some(windows) = &self.windows else { return candle_nn::ops::sdpa(q, k, v, None, false, scale, 1.0) };
        let (g, heads) = (self.latent / 2, q.dim(1)?);
        let on_the_grid = |x: &Tensor| x.reshape((heads, g, g, self.head));
        let (q, k, v) = (on_the_grid(q)?, on_the_grid(k)?, on_the_grid(v)?);
        // Chunks come in row order, so each row of chunks is joined along the columns and the rows then along the rows.
        let mut rows: Vec<Tensor> = Vec::new();
        let mut row: Vec<Tensor> = Vec::new();
        for chunk in &windows.chunks {
            let part = |x: &Tensor, rows: &std::ops::Range<usize>, columns: &std::ops::Range<usize>| {
                x.narrow(1, rows.start, rows.len())?.narrow(2, columns.start, columns.len())?.contiguous()?.reshape((
                    1,
                    heads,
                    rows.len() * columns.len(),
                    self.head,
                ))
            };
            let mask = match chunk.mask.and_then(|m| windows.masks.get(m)) {
                Some(mask) => Some(mask.broadcast_as((1, heads, chunk.queries(), chunk.keys()))?),
                None => None,
            };
            let keys = part(&k, &chunk.key_rows, &chunk.key_columns)?;
            let values = part(&v, &chunk.key_rows, &chunk.key_columns)?;
            let y = candle_nn::ops::sdpa(&part(&q, &chunk.rows, &chunk.columns)?, &keys, &values, mask.as_ref(), false, scale, 1.0)?;
            row.push(y.reshape((heads, chunk.rows.len(), chunk.columns.len(), self.head))?);
            if chunk.columns.end == g {
                rows.push(Tensor::cat(&row, 2)?);
                row.clear();
            }
        }
        Tensor::cat(&rows, 1)?.reshape((1, heads, g * g, self.head))
    }

    fn block(&self, b: &Block, x: &Tensor, row: usize) -> candle_core::Result<Tensor> {
        let w = self.width;
        let m = b.modulation.get(row)?.to_dtype(DType::F32)?;
        let part = |j: usize| m.narrow(0, j * w, w)?.reshape((1, 1, w));
        let h = self.modulate(x, &part(0)?, &part(1)?)?;
        let [q, k, v] = b.projections.forward(&h)?;
        let q = self.heads(&q, Some(&b.query_norm))?;
        let k = self.heads(&k, Some(&b.key_norm))?;
        let v = self.heads(&v, None)?;
        let a = self.attention(&q, &k, &v)?;
        let a = b.out.forward(&a.transpose(1, 2)?.contiguous()?.reshape((1, self.tokens(), ()))?)?;
        let x = self.residual(x, &a, &part(2)?)?;
        let x = x.to_dtype(DType::F32)?.broadcast_add(&b.bias.get(row)?.reshape((1, 1, w))?)?.to_dtype(self.carried)?;
        let h = self.modulate(&x, &part(3)?, &part(4)?)?;
        let f = b.ff_out.forward(&b.ff_in.forward(&h)?.gelu_erf()?)?;
        self.residual(&x, &f, &part(5)?)
    }

    /// The velocity for a scaled latent `[16 × L × L]` (channel-major) at table row `row`, as `[16 × L × L]`.
    /// `stop` is asked between blocks; `progress` hears each finished block.
    pub(crate) fn velocity(&self, latent: &[f32], row: usize, stop: &dyn Fn() -> bool, progress: &dyn Fn(usize, usize)) -> Result<Vec<f32>, Fault> {
        let (l, g) = (self.latent, self.latent / 2);
        let x = Tensor::from_slice(latent, (1, LATENT_CHANNELS, l, l), &self.device)?.to_dtype(DType::BF16)?.permute((0, 2, 3, 1))?;
        let x = x.reshape((1, g, 2, g, 2, LATENT_CHANNELS))?.permute((0, 1, 3, 2, 4, 5))?.contiguous()?.reshape((1, g * g, 4 * LATENT_CHANNELS))?;
        let mut x = self.embed.forward(&x)?.to_dtype(self.carried)?;
        for (i, b) in self.blocks.iter().enumerate() {
            if stop() {
                return Err(Fault::Cancelled);
            }
            if let Some(bridge) = self.bridge.as_ref().filter(|_| i == BRIDGE_BLOCK) {
                let across = bridge.layer.forward(&x.to_dtype(DType::BF16)?)?.to_dtype(DType::F32)?;
                x = x.to_dtype(DType::F32)?.add(&across)?.broadcast_add(&bridge.bias)?.to_dtype(self.carried)?;
            }
            x = self.block(b, &x, row)?;
            // Drains the queue: Candle's Metal pool frees nothing until it is drained.
            self.device.synchronize()?;
            progress(i + 1, self.blocks.len());
        }
        let te = self.time_embed.get(row)?.unsqueeze(0)?;
        let m = self.out_modulation.forward(&candle_nn::ops::silu(&te)?)?;
        let (shift, scale) = (m.narrow(1, 0, self.width)?.unsqueeze(0)?, m.narrow(1, self.width, self.width)?.unsqueeze(0)?);
        let h = self.modulate(&x, &shift, &scale)?;
        let y = self.out.forward(&h)?.reshape((1, g, g, LATENT_CHANNELS, 2, 2))?.permute((0, 3, 1, 4, 2, 5))?.contiguous()?;
        let v = y.reshape((LATENT_CHANNELS * l * l,))?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        self.device.synchronize()?;
        Ok(v)
    }
}
