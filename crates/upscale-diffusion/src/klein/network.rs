//! FLUX.2 \[klein\]'s transformer on Burn, with its blocks' weights in 4 bits on the graphics card.
//!
//! Learned from the published architecture (Diffusers' `Flux2Transformer2DModel`, Apache-2.0) and the weight file's
//! names and shapes, which give every width and how many blocks there are:
//! - the picture's tokens and the instruction's go through double blocks, each stream with layers of its own and one
//!   attention over both, then joined through single blocks, whose attention and feed-forward share their layers;
//! - every layer norm is moved by a shift, a scale and a gate made from the step's time. All blocks of a kind share
//!   them, so they are worked out once per step when the model loads ([`Step`]) and their large layers never reach the
//!   card;
//! - queries and keys are RMS-normed and turned by rotary positions on four axes: the picture a token belongs to, its
//!   row, its column, and its place in the instruction.
//!
//! The blocks' linear layers are Burn's block-scaled 4-bit tensors made from the file's very Q4_0 blocks (one f16 scale
//! per 32 values). Products run in f32 except on Apple Vulkan with f16 support. Attention uses f16 where available.
//!
//! On a graphics card with memory of its own the blocks wait in the processor's memory and go to the card one at a time
//! ([`Turns::On`]), as Fine detail's do; crate::transformer_burn says why nothing is uploaded inside a stretch of
//! queued work.

use crate::gguf::{Gguf, Q4_BLOCK, Q4_BLOCK_BYTES, Stored, bf16};
use crate::pieces::by_tokens;
use crate::runner::{read, sync};
use crate::weights::WeightsError;
use crate::{Fault, LoadError, Turns};
use burn::prelude::*;
use burn::tensor::activation::silu;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::quantization::{QuantScheme, QuantValue, ScaleDtype};
use burn::tensor::{DType, FloatDType, TensorData};
use std::ops::Range;

/// Tokens the layers take at once where they go in pieces. A token is more work here than in Fine detail's network.
const TOKENS_AT_ONCE: usize = 512;
/// The epsilon of the layer norms, and of the queries' and keys' RMS norms.
const NORM_EPS: f64 = 1e-6;
/// The base of the rotary positions, and their axes.
const ROTARY_BASE: f32 = 2000.0;
const ROTARY_AXES: usize = 4;
/// The width of the step's time as sines and cosines.
const TIME_WIDTH: usize = 256;
/// Where the picture being cleaned sits on the first rotary axis; the picture being drawn is at 0.
const SOURCE_POSITION: f32 = 10.0;
/// The most one attention call's score matrix may take: as many heads go in at once as fit.
const ATTENTION_SCORE_BYTES: usize = 64 << 20;

/// The network's widths and depths, as the file's shapes give them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) width: usize,
    /// The feed-forward's width after its gate.
    hidden: usize,
    head: usize,
    /// The numbers in one token of the picture.
    pub(crate) patch: usize,
    double_blocks: usize,
    single_blocks: usize,
}

impl Shape {
    fn read(file: &Gguf) -> Result<Shape, WeightsError> {
        let count = |prefix: &str, probe: &str| (0..).take_while(|i| file.has(&format!("{prefix}.{i}.{probe}"))).count();
        let two = |name: &str| match file.tensor(name)?.shape.as_slice() {
            [out, input] => Ok((*out, *input)),
            other => Err(WeightsError::Shape { name: name.to_owned(), got: other.to_vec(), want: vec![0, 0] }),
        };
        let (width, patch) = two("img_in.weight")?;
        let (gated, _) = two("double_blocks.0.img_mlp.0.weight")?;
        let head = file.tensor("double_blocks.0.img_attn.norm.query_norm.scale")?.shape.iter().product::<usize>();
        let shape = Shape {
            width,
            hidden: gated / 2,
            head,
            patch,
            double_blocks: count("double_blocks", "img_attn.qkv.weight"),
            single_blocks: count("single_blocks", "linear1.weight"),
        };
        if head == 0 || !head.is_multiple_of(2 * ROTARY_AXES) || width == 0 || !width.is_multiple_of(head) || !patch.is_multiple_of(4) || patch == 0 {
            return Err(WeightsError::Config(format!("a width of {width} in heads of {head}")));
        }
        Ok(shape)
    }

    fn heads(self) -> usize {
        self.width / self.head
    }

    /// The blocks a step runs.
    pub(crate) fn blocks(self) -> usize {
        self.double_blocks + self.single_blocks
    }
}

/// One stream's layers in a double block. `M` is a matrix and `V` a row of numbers: in the processor's memory
/// ([`TensorData`]) or on the card.
struct Stream<M, V> {
    query_key_value: M,
    query_norm: V,
    key_norm: V,
    out: M,
    widen: M,
    narrow: M,
}

/// One block's layers.
enum Block<M, V> {
    /// The picture's stream and the instruction's.
    Double(Box<[Stream<M, V>; 2]>),
    /// The joined stream: `narrow` takes the attention's result and the feed-forward's side by side.
    Single { query_key_value: M, widen: M, query_norm: V, key_norm: V, narrow: M },
}

type HostBlock = Block<TensorData, TensorData>;
type CardBlock = Block<Tensor<2>, Tensor<1>>;

/// A matrix on `device`, in the file’s `[out, in]` order.
fn matrix(data: &TensorData, device: &Device) -> Tensor<2> {
    Tensor::<2>::from_data(data.clone(), device)
}

fn product(weight: &Tensor<2>) -> impl Fn(Tensor<2>) -> Tensor<2> + use<> {
    // Expand Q4 once per group of token batches. M1 kernels can read fewer values than a packed word holds.
    let weight = if crate::runner::apple_vulkan() && matches!(weight.dtype(), DType::QFloat(_)) {
        let dtype = if weight.device().supports_dtype(FloatDType::F16) { FloatDType::F16 } else { FloatDType::F32 };
        weight.clone().dequantize().cast(dtype)
    } else {
        weight.clone()
    }
    .transpose();
    move |x| {
        if weight.dtype() == DType::F16 { x.cast(FloatDType::F16).matmul(weight.clone()).cast(FloatDType::F32) } else { x.matmul(weight.clone()) }
    }
}

impl HostBlock {
    fn upload(&self, device: &Device) -> Result<CardBlock, LoadError> {
        let row = |data: &TensorData| Tensor::<1>::from_data(data.clone(), device);
        let block = match self {
            Block::Double(streams) => Block::Double(Box::new(streams.each_ref().map(|s| Stream {
                query_key_value: matrix(&s.query_key_value, device),
                query_norm: row(&s.query_norm),
                key_norm: row(&s.key_norm),
                out: matrix(&s.out, device),
                widen: matrix(&s.widen, device),
                narrow: matrix(&s.narrow, device),
            }))),
            Block::Single { query_key_value, widen, query_norm, key_norm, narrow } => Block::Single {
                query_key_value: matrix(query_key_value, device),
                widen: matrix(widen, device),
                query_norm: row(query_norm),
                key_norm: row(key_norm),
                narrow: matrix(narrow, device),
            },
        };
        device.sync().map_err(|e| LoadError::Card(format!("uploading a block: {e:?}")))?;
        Ok(block)
    }
}

/// Burn's form of a Q4_0 weight: signed 4-bit values, eight to a word, with one scale per 32 along each row.
fn scheme(half: bool) -> QuantScheme {
    QuantScheme::default().with_value(QuantValue::Q4F).per_block([Q4_BLOCK as u8], if half { ScaleDtype::F16 } else { ScaleDtype::F32 })
}

/// Q4_0 blocks in Burn's order: every value first, in order from the low bits up, then every scale. The file keeps a
/// value as itself plus 8, which in 4 bits is the signed value with its top bit turned over.
fn repack(blocks: &[u8], half: bool) -> Vec<u8> {
    let blocks = blocks.as_chunks::<Q4_BLOCK_BYTES>().0;
    let mut packed = Vec::with_capacity(blocks.len() * (Q4_BLOCK_BYTES + if half { 0 } else { 2 }));
    for [_, _, values @ ..] in blocks {
        let pairs = values.as_chunks::<2>().0;
        packed.extend(pairs.iter().map(|[a, b]| ((a & 15) | (b << 4)) ^ 0x88));
        packed.extend(pairs.iter().map(|[a, b]| ((a >> 4) | (b & 0xf0)) ^ 0x88));
    }
    for [low, high, ..] in blocks {
        let bytes = [*low, *high];
        if half {
            packed.extend(bytes);
        } else {
            packed.extend(burn::tensor::f16::from_le_bytes(bytes).to_f32().to_le_bytes());
        }
    }
    packed
}

/// Reads layers from the file into the processor's memory, checking each shape.
struct Reader<'a> {
    file: &'a mut Gguf,
    shape: Shape,
    half: bool,
}

impl Reader<'_> {
    fn row(&mut self, name: &str) -> Result<TensorData, WeightsError> {
        let head = self.shape.head;
        Ok(TensorData::new(self.file.floats(name, &[head])?, [head]))
    }

    /// The matrix `name`, `[out, input]`.
    fn matrix(&mut self, name: &str, out: usize, input: usize) -> Result<TensorData, WeightsError> {
        let (stored, bytes) = self.file.bytes(name, &[out, input])?;
        part(self.half, name, stored, &bytes, [out, input])
    }

    /// The matrix `name`, `[out.0 + out.1, input]`, as two that share its input.
    fn two_matrices(&mut self, name: &str, out: (usize, usize), input: usize) -> Result<(TensorData, TensorData), WeightsError> {
        let (stored, bytes) = self.file.bytes(name, &[out.0 + out.1, input])?;
        let (first, second) = bytes.split_at(bytes.len() / (out.0 + out.1).max(1) * out.0);
        Ok((part(self.half, name, stored, first, [out.0, input])?, part(self.half, name, stored, second, [out.1, input])?))
    }

    fn stream(&mut self, block: usize, stream: &str) -> Result<Stream<TensorData, TensorData>, WeightsError> {
        let Shape { width, hidden, .. } = self.shape;
        let p = format!("double_blocks.{block}.{stream}");
        Ok(Stream {
            query_key_value: self.matrix(&format!("{p}_attn.qkv.weight"), 3 * width, width)?,
            query_norm: self.row(&format!("{p}_attn.norm.query_norm.scale"))?,
            key_norm: self.row(&format!("{p}_attn.norm.key_norm.scale"))?,
            out: self.matrix(&format!("{p}_attn.proj.weight"), width, width)?,
            widen: self.matrix(&format!("{p}_mlp.0.weight"), 2 * hidden, width)?,
            narrow: self.matrix(&format!("{p}_mlp.2.weight"), width, hidden)?,
        })
    }

    fn block(&mut self, index: usize) -> Result<HostBlock, WeightsError> {
        let Shape { width, hidden, double_blocks, .. } = self.shape;
        let Some(single) = index.checked_sub(double_blocks) else {
            return Ok(Block::Double(Box::new([self.stream(index, "img")?, self.stream(index, "txt")?])));
        };
        let p = format!("single_blocks.{single}");
        let (query_key_value, widen) = self.two_matrices(&format!("{p}.linear1.weight"), (3 * width, 2 * hidden), width)?;
        Ok(Block::Single {
            query_key_value,
            widen,
            query_norm: self.row(&format!("{p}.norm.query_norm.scale"))?,
            key_norm: self.row(&format!("{p}.norm.key_norm.scale"))?,
            narrow: self.matrix(&format!("{p}.linear2.weight"), width, width + hidden)?,
        })
    }
}

/// A matrix, or rows of one, from the file's bytes: 4-bit as it is, anything else in f32.
fn part(half: bool, name: &str, stored: Stored, bytes: &[u8], shape: [usize; 2]) -> Result<TensorData, WeightsError> {
    Ok(match stored {
        Stored::Q4_0 => TensorData::try_from_bytes_vec(repack(bytes, half), shape, DType::QFloat(scheme(half)))
            .map_err(|_| WeightsError::Config(format!("{name} is not whole 4-bit blocks")))?,
        Stored::Bf16 => TensorData::new(bf16(bytes), shape),
        Stored::F32 => TensorData::new(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect::<Vec<f32>>(), shape),
    })
}

/// `rows × x` for each of `inputs`: the matrix `name`, `[out, input]`, read and multiplied on the processor.
fn times(file: &mut Gguf, name: &str, out: usize, inputs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, WeightsError> {
    let input = inputs.first().map_or(0, Vec::len);
    let weight = file.floats(name, &[out, input])?;
    Ok(inputs.iter().map(|x| weight.chunks_exact(input.max(1)).map(|row| dot(row, x)).collect()).collect())
}

/// The sum of the products of `a` and `b`, in eight running sums so that the compiler can use the processor's vectors.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0f32; 8];
    for (a, b) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for (sum, (a, b)) in sums.iter_mut().zip(a.iter().zip(b)) {
            *sum += a * b;
        }
    }
    let rest = a.len() / 8 * 8;
    sums.iter().sum::<f32>() + a.iter().zip(b).skip(rest).map(|(a, b)| a * b).sum::<f32>()
}

/// What one step's time does to every block's layer norms: rows of shifts, scales and gates, each a width long.
pub(crate) struct Step {
    /// Shift, scale and gate for the attention, then for the feed-forward: the picture's stream, the instruction's.
    double: [Vec<f32>; 2],
    /// Shift, scale and gate.
    single: Vec<f32>,
    /// Shift and scale.
    last: Vec<f32>,
}

/// Works out the [`Step`] of each of `times` (1 is all noise, 0 the finished picture).
fn steps(file: &mut Gguf, width: usize, noise: &[f32]) -> Result<Vec<Step>, WeightsError> {
    let half = TIME_WIDTH / 2;
    let waves = |t: &f32| -> Vec<f32> {
        let angle = |i: usize| t * 1000.0 * (-(10_000f32).ln() * i as f32 / half as f32).exp();
        (0..half).map(|i| angle(i).cos()).chain((0..half).map(|i| angle(i).sin())).collect()
    };
    let silu = |v: Vec<Vec<f32>>| -> Vec<Vec<f32>> { v.into_iter().map(|v| v.into_iter().map(|x| x / (1.0 + (-x).exp())).collect()).collect() };
    let time = times(file, "time_in.in_layer.weight", width, &noise.iter().map(waves).collect::<Vec<_>>())?;
    let time = silu(times(file, "time_in.out_layer.weight", width, &silu(time))?);
    let image = times(file, "double_stream_modulation_img.lin.weight", 6 * width, &time)?;
    let text = times(file, "double_stream_modulation_txt.lin.weight", 6 * width, &time)?;
    let single = times(file, "single_stream_modulation.lin.weight", 3 * width, &time)?;
    let last = times(file, "final_layer.adaLN_modulation.1.weight", 2 * width, &time)?;
    let rows = image.into_iter().zip(text).zip(single).zip(last);
    Ok(rows.map(|(((image, text), single), last)| Step { double: [image, text], single, last }).collect())
}

/// Shifts, scales and gates on the card, `[1, width]` each, `N` of them.
fn rows<const N: usize>(values: &[f32], width: usize, device: &Device) -> [Tensor<2>; N] {
    let all = Tensor::<2>::from_data(TensorData::new(values.to_vec(), [N, width]), device);
    std::array::from_fn(|i| all.clone().slice([i..i + 1, 0..width]))
}

/// [`Step`] on the card.
struct CardStep {
    double: [[Tensor<2>; 6]; 2],
    single: [Tensor<2>; 3],
    last: [Tensor<2>; 2],
}

/// Where the blocks' weights are between steps.
enum Blocks {
    Card(Vec<CardBlock>),
    Host(Vec<HostBlock>),
}

/// The network for one size of tile and its instructions.
pub(crate) struct Network {
    shape: Shape,
    blocks: Blocks,
    image_in: Tensor<2>,
    image_out: Tensor<2>,
    /// Each instruction's tokens, `[tokens, width]`.
    texts: [Tensor<2>; TEXTS],
    steps: Vec<Step>,
    /// The rotary angles' cosines and sines, `[1, tokens, head / 2, 1]`.
    cos: Tensor<4>,
    sin: Tensor<4>,
    /// The tile's tokens along a side.
    grid: usize,
    /// The attention's type.
    half: FloatDType,
    /// Tokens the layers take at once; `None`: all of them ([`by_tokens`]).
    at_once: Option<usize>,
    device: Device,
}

/// The instructions a network is loaded with.
pub(crate) const TEXTS: usize = 2;

/// What the network is loaded for.
pub(crate) struct Job<'a> {
    /// Each instruction's tokens after the network's first layer, row after row; as many in each.
    pub(crate) texts: [&'a [f32]; TEXTS],
    /// The tile's tokens along a side.
    pub(crate) grid: usize,
    /// How noisy the picture is at each step.
    pub(crate) noise: &'a [f32],
}

/// Where a run is: the instruction it follows and its step, each by its place in the [`Job`].
#[derive(Clone, Copy)]
pub(crate) struct At {
    pub(crate) text: usize,
    pub(crate) step: usize,
}

/// The rotary angles, `[tokens, head / 2]`: the instruction's tokens, the picture being drawn, the picture given.
fn angles(head: usize, text: usize, grid: usize) -> Vec<f32> {
    let pairs = head / 2 / ROTARY_AXES;
    let frequencies: Vec<f32> = (0..pairs).map(|i| ROTARY_BASE.powf(-(i as f32) / pairs as f32)).collect();
    let square = |picture: f32| (0..grid * grid).map(move |i| [picture, (i / grid) as f32, (i % grid) as f32, 0.0]);
    let positions = (0..text).map(|i| [0.0, 0.0, 0.0, i as f32]).chain(square(0.0)).chain(square(SOURCE_POSITION));
    positions.flat_map(|axes| axes.into_iter().flat_map(|at| frequencies.iter().map(move |f| at * f)).collect::<Vec<f32>>()).collect()
}

impl Network {
    /// Reads the network from `file` for `job`, its blocks on `device` or waiting in the processor's memory as `turns`
    /// says.
    pub(crate) fn load(file: &mut Gguf, job: &Job<'_>, device: &Device, turns: Turns) -> Result<Network, LoadError> {
        let shape = Shape::read(file)?;
        let Shape { width, head, patch, .. } = shape;
        let numbers = job.texts[0].len();
        if numbers == 0 || !numbers.is_multiple_of(width) || job.texts.iter().any(|t| t.len() != numbers) {
            return Err(WeightsError::Config(format!("a width of {width}, which is not the instructions'")).into());
        }
        let text = numbers / width;
        let steps = steps(file, width, job.noise)?;
        let half = device.supports_dtype(FloatDType::F16);
        let mut reader = Reader { file, shape, half };
        let (image_in, image_out) = (reader.matrix("img_in.weight", width, patch)?, reader.matrix("final_layer.linear.weight", patch, width)?);
        // On the card, each block's weights reach it before the next is read, so the processor holds one at a time.
        let blocks = match turns {
            Turns::Off => Blocks::Card((0..shape.blocks()).map(|i| reader.block(i)?.upload(device)).collect::<Result<_, LoadError>>()?),
            Turns::On => Blocks::Host((0..shape.blocks()).map(|i| reader.block(i)).collect::<Result<_, _>>()?),
        };
        let angles = angles(head, text, job.grid);
        let tokens = text + 2 * job.grid * job.grid;
        let turned =
            |f: fn(f32) -> f32| Tensor::<4>::from_data(TensorData::new(angles.iter().copied().map(f).collect::<Vec<f32>>(), [1, tokens, head / 2, 1]), device);
        let network = Network {
            shape,
            blocks,
            image_in: matrix(&image_in, device),
            image_out: matrix(&image_out, device),
            texts: job.texts.map(|t| Tensor::from_data(TensorData::new(t.to_vec(), [text, width]), device)),
            steps,
            cos: turned(f32::cos),
            sin: turned(f32::sin),
            grid: job.grid,
            half: if half { FloatDType::F16 } else { FloatDType::F32 },
            at_once: (turns == Turns::On).then_some(TOKENS_AT_ONCE),
            device: device.clone(),
        };
        device.sync().map_err(|e| LoadError::Card(format!("{e:?}")))?;
        Ok(network)
    }

    pub(crate) fn shape(&self) -> Shape {
        self.shape
    }

    /// `layer_norm(x) · (1 + scale) + shift`.
    fn modulate(x: Tensor<2>, shift: &Tensor<2>, scale: &Tensor<2>) -> Tensor<2> {
        let (var, mean) = x.clone().var_mean_bias(1);
        (x - mean) / var.add_scalar(NORM_EPS).sqrt() * scale.clone().add_scalar(1.0) + shift.clone()
    }

    /// The feed-forward's gate: the first half of `x`, through SiLU, times the second.
    fn gated(&self, x: Tensor<2>) -> Tensor<2> {
        let ([tokens, _], hidden) = (x.dims(), self.shape.hidden);
        silu(x.clone().slice([0..tokens, 0..hidden])) * x.slice([0..tokens, hidden..2 * hidden])
    }

    /// Queries, keys and values from their joint layer's result, `[heads, tokens, head]` each, queries and keys normed.
    fn split(&self, x: Tensor<2>, query_norm: &Tensor<1>, key_norm: &Tensor<1>) -> [Tensor<3>; 3] {
        let ([tokens, _], width, heads, head) = (x.dims(), self.shape.width, self.shape.heads(), self.shape.head);
        let part = |i: usize| x.clone().slice([0..tokens, i * width..(i + 1) * width]).reshape([tokens, heads, head]);
        let normed = |x: Tensor<3>, norm: &Tensor<1>| {
            let rms = x.clone().square().mean_dim(2).add_scalar(NORM_EPS).sqrt();
            x / rms * norm.clone().reshape([1, 1, head])
        };
        [normed(part(0), query_norm), normed(part(1), key_norm), part(2)].map(|x| x.swap_dims(0, 1))
    }

    /// Each pair of a head's numbers turned by its token's angle.
    fn rotate(&self, x: Tensor<3>) -> Tensor<3> {
        let [heads, tokens, head] = x.dims();
        let pairs = x.reshape([heads, tokens, head / 2, 2]);
        let even = pairs.clone().slice([0..heads, 0..tokens, 0..head / 2, 0..1]);
        let odd = pairs.slice([0..heads, 0..tokens, 0..head / 2, 1..2]);
        let (cos, sin) = (self.cos.clone(), self.sin.clone());
        let turned = vec![even.clone() * cos.clone() - odd.clone() * sin.clone(), even * sin + odd * cos];
        Tensor::cat(turned, 3).reshape([heads, tokens, head])
    }

    /// Attention over every token, as many heads at a time as keep the scores within [`ATTENTION_SCORE_BYTES`]; the
    /// result is `[tokens, width]`. Given a scale, Burn takes its plain attention (crate::transformer_burn).
    fn attend(&self, [q, k, v]: [Tensor<3>; 3]) -> Tensor<2> {
        let [heads, tokens, head] = q.dims();
        let [q, k, v] = [self.rotate(q), self.rotate(k), v].map(|x| x.cast(self.half));
        let number = if self.half == FloatDType::F16 { 2 } else { 4 };
        let at_once = (ATTENTION_SCORE_BYTES / (tokens * tokens * number).max(1)).clamp(1, heads);
        let mut parts = Vec::with_capacity(heads.div_ceil(at_once));
        for first in (0..heads).step_by(at_once) {
            let last = (first + at_once).min(heads);
            let part = |x: &Tensor<3>| x.clone().slice([first..last, 0..tokens, 0..head]).unsqueeze_dim::<4>(0);
            let options = AttentionModuleOptions { scale: Some(1.0 / (head as f64).sqrt()), ..AttentionModuleOptions::default() };
            parts.push(attention(part(&q), part(&k), part(&v), None, None, options));
        }
        let joined = Tensor::cat(parts, 1).reshape([heads, tokens, head]).swap_dims(0, 1);
        joined.reshape([tokens, heads * head]).cast(FloatDType::F32)
    }

    /// Where the layers go in pieces, waits until the card has done the attention, before it is given the next piece.
    fn wait_in_pieces(&self) -> Result<(), Fault> {
        if self.at_once.is_some() { sync(&self.device, "a block") } else { Ok(()) }
    }

    /// One double block: the picture's tokens and the instruction's, after it. Only the attention reads across tokens;
    /// what comes before and after it goes by [`by_tokens`], here and in a single block.
    fn double(&self, [image, text]: &[Stream<Tensor<2>, Tensor<1>>; 2], x: Tensor<2>, y: Tensor<2>, step: &CardStep) -> Result<[Tensor<2>; 2], Fault> {
        let ([pictures, width], [words, _]) = (x.dims(), y.dims());
        let read = |s: &Stream<Tensor<2>, Tensor<1>>, x: &Tensor<2>, [shift, scale, ..]: &[Tensor<2>; 6]| -> Result<[Tensor<3>; 3], Fault> {
            let qkv = product(&s.query_key_value);
            let [joint] =
                by_tokens(&self.device, x.dims()[0], self.at_once, |tokens| [qkv(Self::modulate(x.clone().slice([tokens, 0..width]), shift, scale))])?;
            Ok(self.split(joint, &s.query_norm, &s.key_norm))
        };
        let write = |s: &Stream<Tensor<2>, Tensor<1>>, x: Tensor<2>, a: Tensor<2>, [_, _, gate, shift, scale, last]: &[Tensor<2>; 6]| {
            let (out, widen, narrow) = (product(&s.out), product(&s.widen), product(&s.narrow));
            by_tokens(&self.device, x.dims()[0], self.at_once, |tokens| {
                let (x, a) = (x.clone().slice([tokens.clone(), 0..width]), a.clone().slice([tokens, 0..width]));
                let x = x + out(a) * gate.clone();
                let hidden = self.gated(widen(Self::modulate(x.clone(), shift, scale)));
                [x + narrow(hidden) * last.clone()]
            })
        };
        let [for_image, for_text] = &step.double;
        // The instruction's tokens come first.
        let [q, k, v] = read(text, &y, for_text)?;
        let [qi, ki, vi] = read(image, &x, for_image)?;
        let a = self.attend([Tensor::cat(vec![q, qi], 1), Tensor::cat(vec![k, ki], 1), Tensor::cat(vec![v, vi], 1)]);
        self.wait_in_pieces()?;
        let (at, ai) = (a.clone().slice([0..words, 0..width]), a.slice([words..words + pictures, 0..width]));
        let ([x], [y]) = (write(image, x, ai, for_image)?, write(text, y, at, for_text)?);
        Ok([x, y])
    }

    fn run(&self, block: &CardBlock, state: State, step: &CardStep) -> Result<State, Fault> {
        match block {
            Block::Double(streams) => {
                let [pictures, words] = self.double(streams, state.pictures, state.words, step)?;
                Ok(State { pictures, words, joined: None })
            }
            Block::Single { query_key_value, widen, query_norm, key_norm, narrow } => {
                let [shift, scale, gate] = &step.single;
                let x = state.joined.unwrap_or_else(|| Tensor::cat(vec![state.words.clone(), state.pictures.clone()], 0));
                let [count, width] = x.dims();
                let part = |x: &Tensor<2>, tokens: Range<usize>| x.clone().slice([tokens, 0..width]);
                let [joint] = {
                    let qkv = product(query_key_value);
                    by_tokens(&self.device, count, self.at_once, |tokens| [qkv(Self::modulate(part(&x, tokens), shift, scale))])?
                };
                let a = self.attend(self.split(joint, query_norm, key_norm));
                self.wait_in_pieces()?;
                let (widen, narrow) = (product(widen), product(narrow));
                let [x] = by_tokens(&self.device, count, self.at_once, |tokens| {
                    let (x, a) = (part(&x, tokens.clone()), part(&a, tokens));
                    let hidden = self.gated(widen(Self::modulate(x.clone(), shift, scale)));
                    [x + narrow(Tensor::cat(vec![a, hidden], 1)) * gate.clone()]
                })?;
                Ok(State { pictures: state.pictures, words: state.words, joined: Some(x) })
            }
        }
    }

    /// Which way the noisy picture's tokens move `at` a step and for an instruction. `noisy` and `source` are `grid²`
    /// tokens, row after row. `stop` is asked between blocks; `progress` hears each finished block.
    pub(crate) fn velocity(&self, noisy: &[f32], source: &[f32], at: At, stop: &dyn Fn() -> bool, progress: &dyn Fn(usize)) -> Result<Vec<f32>, Fault> {
        let (Shape { width, patch, .. }, squares) = (self.shape, self.grid * self.grid);
        let unfit = || Fault::Failed("the picture or the step does not fit the model".to_owned());
        let step = self.steps.get(at.step).ok_or_else(unfit)?;
        let text = self.texts.get(at.text).ok_or_else(unfit)?;
        if noisy.len() != squares * patch || source.len() != noisy.len() {
            return Err(unfit());
        }
        let card = |b: &HostBlock| b.upload(&self.device).map_err(|e| Fault::Failed(e.to_string()));
        // Nothing is uploaded once the step has queued work: the first block goes to the card before the tokens do.
        let first = match &self.blocks {
            Blocks::Host(blocks) => blocks.first().map(card).transpose()?,
            Blocks::Card(_) => None,
        };
        let on_card = CardStep {
            double: [rows(&step.double[0], width, &self.device), rows(&step.double[1], width, &self.device)],
            single: rows(&step.single, width, &self.device),
            last: rows(&step.last, width, &self.device),
        };
        let tokens = Tensor::<2>::from_data(TensorData::new([noisy, source].concat(), [2 * squares, patch]), &self.device);
        self.device.sync().map_err(|e| Fault::Failed(format!("{e:?}")))?;
        let mut state = State { pictures: product(&self.image_in)(tokens), words: text.clone(), joined: None };
        let after = |block: &CardBlock, state: State, done: usize| -> Result<State, Fault> {
            if stop() {
                return Err(Fault::Cancelled);
            }
            let state = self.run(block, state, &on_card)?;
            sync(&self.device, "a block")?;
            crate::runner::ease_pressure(&self.device);
            progress(done);
            Ok(state)
        };
        match &self.blocks {
            Blocks::Card(blocks) => {
                for (i, block) in blocks.iter().enumerate() {
                    state = after(block, state, i + 1)?;
                }
            }
            Blocks::Host(blocks) => {
                for (i, block) in first.into_iter().map(Ok).chain(blocks.iter().skip(1).map(card)).enumerate() {
                    state = after(&block?, state, i + 1)?;
                }
            }
        }
        let words = text.dims()[0];
        let drawn = match state.joined {
            Some(x) => x.slice([words..words + squares, 0..width]),
            None => state.pictures.slice([0..squares, 0..width]),
        };
        let [shift, scale] = &on_card.last;
        let velocity = product(&self.image_out)(Self::modulate(drawn, shift, scale));
        let velocity = read(velocity, "reading the step back")?;
        self.device.memory_cleanup();
        if velocity.len() == noisy.len() { Ok(velocity) } else { Err(unfit()) }
    }
}

/// The tokens between blocks: two streams, then one of both (the instruction's tokens first).
struct State {
    pictures: Tensor<2>,
    words: Tensor<2>,
    joined: Option<Tensor<2>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_q4_0_block_reaches_burn_with_its_values_and_scale() {
        if !crate::gpu::available(true) {
            eprintln!("skipped: no graphics card answered");
            return;
        }
        // Two blocks: value i of the first is (i mod 16) − 8 at scale 0.5, and the second counts down at −2.
        let nibbles = |f: &dyn Fn(u8) -> u8| (0..16u8).map(|i| f(i) | (f(i + 16) << 4)).collect::<Vec<u8>>();
        let mut blocks = burn::tensor::f16::from_f32(0.5).to_le_bytes().to_vec();
        blocks.extend(nibbles(&|i| i % 16));
        blocks.extend(burn::tensor::f16::from_f32(-2.0).to_le_bytes());
        blocks.extend(nibbles(&|i| 15 - i / 2));
        let device = crate::runner::device();
        let data = part(device.supports_dtype(FloatDType::F16), "a", Stored::Q4_0, &blocks, [2, 32]).unwrap();
        let weight = matrix(&data, &device);
        let got = weight.clone().dequantize().into_data().try_into_vec::<f32>().unwrap();
        let want: Vec<f32> = (0..32).map(|i| ((i % 16) as f32 - 8.0) * 0.5).chain((0..32).map(|i| ((15 - i / 2) as f32 - 8.0) * -2.0)).collect();
        assert_eq!(got, want);

        let input: Vec<_> = (0..32).map(|i| (i % 3) as f32 - 1.0).collect();
        let expected: Vec<_> = want.as_chunks::<32>().0.iter().map(|row| dot(row, &input)).collect();
        let x = Tensor::from_data(TensorData::new(input, [1, 32]), &device);
        assert_eq!(product(&weight)(x).into_data().try_into_vec::<f32>().unwrap(), expected);
    }
}
