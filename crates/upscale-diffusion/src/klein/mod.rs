//! FLUX.2 \[klein\] 4B (Black Forest Labs, Apache-2.0) as a Craft AI engine runner that does two things ([`Edit`]): it
//! draws a photograph again without its dust, hairs and scratches, and it draws a black and white one in colour.
//!
//! - A request is one square tile of [`KLEIN_TILE`] pixels as an inline PNG, and which edit to make ([`EDIT_PARAM`]);
//!   the answer is the tile drawn again. The model redraws every pixel, a little differently from the picture it was
//!   given, so the caller takes from its answer only what was asked for: the damaged places (repixel-enhancement's
//!   `dust`) or the colours (its `colorize`).
//! - Two steps from the same noise every time, so a tile always gives the same result.
//! - The transformer runs on Burn on every computer, from the 4-bit file as it is published (2.5 GB), which the
//!   graphics card multiplies without unpacking. Off the Mac it takes turns with the VAE ([`Turns`]), as Fine detail's
//!   does. The VAE is Fine detail's code with this model's weights.
//! - The model takes its instruction as the output of an 8 GB text model. RePixel only ever gives it one of two, so that
//!   output, worked out once for each, ships with it ([`Instruction`]) and the text model does not.
//! - The network is RePixel's own, written from the published architecture. The design and measurements are in
//!   docs/design/dust-and-scratches.md and docs/design/colorize.md.

mod network;
mod sampler;

use crate::gguf::Gguf;
use crate::runner::{Lease, card_failed, file_name, graphics_card_answers, guarded, no_card, on_card, tile_in, tile_out};
use crate::vae::Vae;
use crate::weights::{Weights, WeightsError};
use crate::{ENGINE, Turns};
use burn::tensor::{FloatDType, f16};
use craft_ai_core::{AiError, CapabilityId, CapabilitySpec, InputRole, ModelId, ModelInfo, Output, Request};
use craft_ai_engine::{LoadedModel, ModelRunner, RunContext};
use craft_ai_features::GpuVendor;
use network::{At, Job, Network};
use sampler::Scale;
use std::path::Path;
use std::sync::Arc;

/// The model id.
pub const KLEIN_MODEL_ID: &str = "flux.2-klein-4b";
/// The model's name for people (the credit line, not an interface label).
pub const KLEIN_MODEL_LABEL: &str = "FLUX.2 [klein] 4B, by Black Forest Labs";
/// The capability the runner answers: a picture in, the same picture edited out.
pub const KLEIN_CAPABILITY: &str = "image.edit";
/// The transformer in 4 bits. It sits beside the VAE.
pub const KLEIN_FILE: &str = "flux-2-klein-4b-q4_0.gguf";
/// The VAE's file (the publisher's `vae/diffusion_pytorch_model.safetensors`), and the one the runner is given: the
/// shared client registers `.safetensors` files and refuses a `.gguf`, so the runner finds the transformer beside it.
pub const KLEIN_VAE_FILE: &str = "flux-2-klein-4b-vae.safetensors";
/// The side of the tile the runner takes and gives, in pixels.
pub const KLEIN_TILE: u32 = 768;

/// The latent's channels, and the pixels along a side that one of the network's tokens covers.
const LATENT: usize = 32;
const TOKEN_PIXELS: usize = 16;

/// Klein 4B joins the source, noisy tile and instruction. Its gated layer produces two FP32 rows per token.
pub(crate) const WIDEN_BYTES: u64 = {
    let grid = KLEIN_TILE as u64 / TOKEN_PIXELS as u64;
    let tokens = 2 * grid * grid + 512;
    let hidden = 3 * 3072;
    tokens * 2 * hidden * size_of::<f32>() as u64
};

/// Added to the variances the latent is scaled by.
const VARIANCE_EPS: f32 = 1e-4;
/// The largest transformer file the runner opens (the published one is 2.5 GB), and the largest VAE (168 MB).
const MAX_TRANSFORMER_BYTES: u64 = 4 << 30;
const MAX_VAE_BYTES: u64 = 1 << 30;
/// Working memory per pixel of a tile, beyond the weights: with everything on the card, and taking turns (one block and
/// its step, or the VAE in strips). From a 768-px tile's peaks on a Mac: 3.8 GB and 2.0 GB with the weights.
const WORKING_BYTES_PER_PIXEL: u64 = 2048;
const STRIP_WORKING_BYTES_PER_PIXEL: u64 = 2816;

/// The request option that says which [`Edit`] to make, by its name; [`Edit::RemoveDust`] when it is left out.
pub const EDIT_PARAM: &str = "edit";

/// What the model can be asked to do with a tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Edit {
    /// Draw it without dust, hairs and scratches.
    #[default]
    RemoveDust,
    /// Draw a black and white photograph in colour.
    Colorize,
}

impl Edit {
    /// Its name in a request.
    pub fn name(self) -> &'static str {
        match self {
            Edit::RemoveDust => "remove_dust",
            Edit::Colorize => "colorize",
        }
    }

    /// The edit `request` asks for.
    fn asked(request: &Request) -> Result<Edit, AiError> {
        let Some(asked) = request.params.get(EDIT_PARAM) else { return Ok(Edit::default()) };
        let known = [Edit::RemoveDust, Edit::Colorize].into_iter().find(|e| asked.as_str() == Some(e.name()));
        known.ok_or_else(|| AiError::invalid(format!("This model can {} or {}.", Edit::RemoveDust.name(), Edit::Colorize.name())))
    }
}

/// What the model is told to do, as its transformer reads it: the text model's output for one instruction, through the
/// transformer's own first layer.
#[derive(Debug, Clone)]
pub struct Instruction {
    /// Tokens of the transformer's width, one after another.
    tokens: Vec<f32>,
}

impl Instruction {
    /// "Remove the dust specks, hairs and scratches from this scanned photograph. Change nothing else.", for this
    /// model's 4B transformer: 512 tokens of 3072 numbers, in 8 bits. ATTRIBUTION.md says how it was made.
    pub fn remove_dust() -> Instruction {
        Instruction::unpack(include_bytes!("remove-dust.q8"))
    }

    /// "Colorize this black and white photograph with natural, realistic colors. Change nothing else.", in the same form.
    pub fn colorize() -> Instruction {
        Instruction::unpack(include_bytes!("colorize.q8"))
    }

    /// Blocks of 32 signed bytes, each after its scale in half precision.
    fn unpack(bytes: &[u8]) -> Instruction {
        let blocks = bytes.as_chunks::<34>().0;
        let tokens = blocks.iter().flat_map(|[low, high, values @ ..]| {
            let scale = f16::from_le_bytes([*low, *high]).to_f32();
            values.iter().map(move |v| f32::from(i8::from_le_bytes([*v])) * scale)
        });
        Instruction { tokens: tokens.collect() }
    }

    /// An instruction of `tokens`, each as many numbers as the transformer is wide, one after another.
    pub fn from_tokens(tokens: Vec<f32>) -> Instruction {
        Instruction { tokens }
    }
}

/// The instruction for each [`Edit`]; both the same number of tokens long.
#[derive(Debug, Clone)]
pub struct Instructions {
    pub remove_dust: Instruction,
    pub colorize: Instruction,
}

/// FLUX.2 \[klein\] 4B on the graphics card, with its instructions.
pub struct KleinRunner {
    info: ModelInfo,
    instructions: Arc<Instructions>,
    tile: u32,
}

impl KleinRunner {
    /// The runner RePixel offers: tiles of [`KLEIN_TILE`], and its instructions.
    pub fn new() -> Result<Self, AiError> {
        Self::with(Instructions { remove_dust: Instruction::remove_dust(), colorize: Instruction::colorize() }, KLEIN_TILE)
    }

    /// The runner for other instructions or another size of tile (a multiple of 16 pixels).
    pub fn with(instructions: Instructions, tile: u32) -> Result<Self, AiError> {
        let id = ModelId::new(KLEIN_MODEL_ID).map_err(|e| AiError::invalid(e.to_string()))?;
        let capability = CapabilityId::parse(KLEIN_CAPABILITY).map_err(|e| AiError::invalid(e.to_string()))?;
        let spec = CapabilitySpec::new(capability).accepting(InputRole::Source, 1).requiring(InputRole::Source);
        Ok(KleinRunner { info: ModelInfo::new(id, KLEIN_MODEL_LABEL).with(spec), instructions: Arc::new(instructions), tile })
    }

    /// Loads the VAE file at `vae` with the transformer ([`KLEIN_FILE`]) beside it. `turns`: whether the transformer
    /// takes turns with the VAE on the card.
    pub fn load_taking_turns(&self, vae: &Path, turns: Turns) -> Result<LoadedKlein, AiError> {
        LoadedKlein::load(vae, &self.instructions, self.tile, turns)
    }
}

impl ModelRunner for KleinRunner {
    fn engine(&self) -> &str {
        ENGINE
    }

    fn model(&self) -> ModelInfo {
        self.info.clone()
    }

    fn accelerators(&self) -> &[GpuVendor] {
        // As for Fine detail: Apple silicon on a Mac, and any card that answers elsewhere.
        if cfg!(target_os = "macos") { &[GpuVendor::Apple] } else { &[] }
    }

    fn load(&self, weights: &Path) -> Result<Box<dyn LoadedModel>, AiError> {
        Ok(Box::new(self.load_taking_turns(weights, Turns::for_this_computer())?))
    }

    fn memory_needed(&self, weights: &Path) -> Option<u64> {
        memory_for(weights, self.tile, Turns::for_this_computer())
    }
}

/// What the model will hold of the graphics card while it works on a tile: the VAE in two precisions and its working
/// memory, and the transformer with it unless the two take turns.
fn memory_for(vae: &Path, tile: u32, turns: Turns) -> Option<u64> {
    let held = std::fs::metadata(vae.with_file_name(KLEIN_FILE)).ok()?.len();
    let half = crate::runner::half_precision();
    let held = crate::runner::scaled_bytes(held, 18, 16, half);
    let (vae, pixels) = crate::runner::decoder_budget(std::fs::metadata(vae).ok()?.len(), u64::from(tile) * u64::from(tile), half);
    Some(match turns {
        Turns::Off => held + vae + pixels * WORKING_BYTES_PER_PIXEL,
        Turns::On => vae + pixels * STRIP_WORKING_BYTES_PER_PIXEL,
    })
}

/// A weights problem, in words a person can act on.
fn not_this_model(e: &WeightsError) -> AiError {
    AiError::unsupported(format!("This is not FLUX.2 [klein] 4B in 4 bits: {e}."))
}

/// The model in memory.
pub struct LoadedKlein {
    network: Network,
    vae: Vae,
    scale: Scale,
    /// How noisy the picture is before each step, and after the last.
    noise: [f32; sampler::STEPS + 1],
    tile: u32,
    held: u64,
    /// The cubecl stream all of this model's work runs on; the last field, so the networks are dropped before it is
    /// handed back.
    stream: Lease,
}

impl LoadedKlein {
    fn load(vae_path: &Path, instructions: &Instructions, tile: u32, turns: Turns) -> Result<LoadedKlein, AiError> {
        let side = tile as usize;
        if side == 0 || !side.is_multiple_of(TOKEN_PIXELS) {
            return Err(AiError::invalid(format!("A tile's side must be a multiple of {TOKEN_PIXELS} pixels.")));
        }
        let transformer = vae_path.with_file_name(KLEIN_FILE);
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).map_err(|_| AiError::unsupported(format!("{} is missing.", file_name(p))));
        if size(&transformer)? > MAX_TRANSFORMER_BYTES || size(vae_path)? > MAX_VAE_BYTES {
            return Err(AiError::unsupported("The model files are far larger than this model's."));
        }
        // Both headers are checked before anything reaches a graphics card.
        let mut file = Gguf::open(&transformer).map_err(|e| not_this_model(&e))?;
        let mut vae_file = Weights::open(vae_path).map_err(|e| not_this_model(&e))?;
        let scale = scale(&mut vae_file).map_err(|e| not_this_model(&e))?;
        if !graphics_card_answers() {
            return Err(no_card());
        }
        let grid = side / TOKEN_PIXELS;
        let noise = sampler::schedule(grid * grid);
        let stream = Lease::take();
        let device = crate::runner::device();
        let (network, vae) = stream.executes(|| {
            guarded(|| {
                let texts = [&instructions.remove_dust.tokens, &instructions.colorize.tokens].map(Vec::as_slice);
                let job = Job { texts, grid, noise: &noise[..sampler::STEPS] };
                let network = Network::load(&mut file, &job, &device, turns).map_err(|e| match e {
                    crate::LoadError::Weights(w) => not_this_model(&w),
                    card => AiError::from(card),
                })?;
                let layers = crate::runner::vae_layers(side, turns == Turns::On);
                let vae = Vae::load(&mut vae_file, &device, LATENT, device.supports_dtype(FloatDType::F16), layers).map_err(|e| not_this_model(&e))?;
                device.sync().map_err(|_| card_failed(&device, "loading the model"))?;
                Ok::<_, AiError>((network, vae))
            })
            .ok_or_else(|| card_failed(&device, "loading the model"))?
        })?;
        if network.shape().patch != scale.mean.len() {
            return Err(not_this_model(&WeightsError::Config("the transformer and the VAE do not fit each other".to_owned())));
        }
        let held = memory_for(vae_path, tile, turns).unwrap_or(0);
        Ok(LoadedKlein { network, vae, scale, noise, tile, held, stream })
    }

    /// The tile's side in pixels.
    pub fn tile(&self) -> u32 {
        self.tile
    }

    /// Draws one RGB8 tile ([`LoadedKlein::tile`] pixels square) again with `edit` made.
    pub fn draw_rgb(&self, rgb: &[u8], edit: Edit) -> Result<Vec<u8>, AiError> {
        self.draw(rgb, edit, &|| false, &|_| {})
    }

    fn draw(&self, rgb: &[u8], edit: Edit, stop: &dyn Fn() -> bool, progress: &dyn Fn(u8)) -> Result<Vec<u8>, AiError> {
        self.stream.executes(|| self.draw_on_its_stream(rgb, edit, stop, progress))
    }

    fn draw_on_its_stream(&self, rgb: &[u8], edit: Edit, stop: &dyn Fn() -> bool, progress: &dyn Fn(u8)) -> Result<Vec<u8>, AiError> {
        let side = self.tile as usize;
        let (area, grid) = (side * side, side / TOKEN_PIXELS);
        if rgb.len() != area * 3 {
            return Err(AiError::invalid("The tile's size and its pixels do not match."));
        }
        let planes: Vec<f32> = (0..3).flat_map(|c| rgb.iter().skip(c).step_by(3).map(|v| f32::from(*v) / 255.0)).collect();
        progress(1);
        let device = crate::runner::device();
        let source = on_card(&device, "encoding the tile", || self.vae.encode(planes, side, stop))?;
        let source = sampler::tokens(&source, &self.scale, grid);
        // The noise is drawn as a picture of `patch` channels, and the tokens take it across them.
        let (patch, squares) = (self.scale.mean.len(), grid * grid);
        let drawn = sampler::noise(patch * squares);
        let mut picture: Vec<f32> = (0..squares).flat_map(|t| drawn.iter().skip(t).step_by(squares)).copied().collect();
        let blocks = self.network.shape().blocks();
        let text = match edit {
            Edit::RemoveDust => 0,
            Edit::Colorize => 1,
        };
        for step in 0..sampler::STEPS {
            let done = |block: usize| progress(5 + (85 * (step * blocks + block) / (sampler::STEPS * blocks).max(1)) as u8);
            let velocity = on_card(&device, "running the model", || self.network.velocity(&picture, &source, At { text, step }, stop, &done))?;
            let change = self.noise[step + 1] - self.noise[step];
            picture.iter_mut().zip(velocity).for_each(|(x, v)| *x += change * v);
        }
        let latent = sampler::latent(&picture, &self.scale, grid);
        let decoded = on_card(&device, "decoding the tile", || self.vae.decode(latent, 2 * grid, stop))?;
        let mut out = vec![0u8; area * 3];
        for (c, plane) in decoded.chunks_exact(area).enumerate().take(3) {
            for (pixel, v) in out.as_chunks_mut::<3>().0.iter_mut().zip(plane) {
                pixel[c] = (v * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        Ok(out)
    }
}

/// The latent's scale from the VAE's file.
fn scale(file: &mut Weights) -> Result<Scale, WeightsError> {
    let numbers = 4 * LATENT;
    let mean = file.floats("bn.running_mean", &[numbers])?;
    let deviation = file.floats("bn.running_var", &[numbers])?.into_iter().map(|v| (v + VARIANCE_EPS).sqrt()).collect();
    Ok(Scale { mean, deviation })
}

impl LoadedModel for LoadedKlein {
    fn run(&mut self, request: &Request, ctx: &RunContext) -> Result<Vec<Output>, AiError> {
        ctx.check_cancelled()?;
        let edit = Edit::asked(request)?;
        let (rgb, w, h) = tile_in(request)?;
        if (w, h) != (self.tile, self.tile) {
            return Err(AiError::invalid(format!("This model takes a square tile of {} pixels.", self.tile)));
        }
        let out = self.draw(&rgb, edit, &|| ctx.is_cancelled(), &|p| ctx.progress(p))?;
        ctx.check_cancelled()?;
        let output = tile_out(out, self.tile)?;
        ctx.progress(100);
        Ok(vec![output])
    }

    fn memory_bytes(&self) -> Option<u64> {
        Some(self.held)
    }
}
