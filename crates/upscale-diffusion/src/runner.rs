//! The runner on the Craft AI engine contract: `ModelRunner` describes and loads, `LoadedModel` runs one tile.

use crate::config::{self, Config, DEFAULT_CREATIVITY, MAX_CREATIVITY};
use crate::resize::bicubic;
use crate::transformer::Transformer;
use crate::transformer_burn::{BurnTransformer, HostTransformer, activations};
use crate::vae::{Layers, Vae};
use crate::weights::{Dtype, Weights, WeightsError};
use crate::{CONFIG_FILE, CREATIVITY_PARAM, ENGINE, Fault, LoadError, MODEL_ID, MODEL_LABEL, SCALING, VAE_FILE};
use burn::prelude::Device as BurnDevice;
use burn::tensor::{FloatDType, Tensor as BurnTensor, TensorData};
use craft::image_codecs::{self as codecs, ChannelLayout, EncodeOptions, Format, Image, PngCompression};
use craft_ai_core::{AiError, CapabilityId, CapabilitySpec, ErrorKind, InputRole, ModelId, ModelInfo, Output, Payload, Request};
use craft_ai_engine::{LoadedModel, ModelRunner, RunContext};
use craft_ai_features::GpuVendor;
use cubecl_environment::stream::StreamId;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{LazyLock, Mutex, PoisonError};

/// The largest transformer file the runner opens (the published one is 7.9 GB).
const MAX_TRANSFORMER_BYTES: u64 = 12 << 30;
/// The largest VAE file (the published one is 168 MB).
const MAX_VAE_BYTES: u64 = 1 << 30;
/// Working memory per output pixel of a tile, beyond the weights: the decoder's widest layers at full size, a few
/// alive at once (about 4 GB for a 1024-px tile, which with the 8-bit weights gives the 9 GB measured on an M4).
const WORKING_BYTES_PER_PIXEL: u64 = 4096;
/// Working memory per output pixel of a tile where the VAE makes its large layers in strips (taking turns), beyond the
/// weights: about 2.25 GB for a 1024-px tile. Burn on an M4 held 2.0–2.5 GB at the peak, the VAE's weights included.
const STRIP_WORKING_BYTES_PER_PIXEL: u64 = 2304;
/// Working memory per output pixel during the transformer's step on Burn, beyond its weights: the activations in f32
/// and one attention head's scores at a time (about 0.5 GB for a 1024-px tile).
const STEP_BYTES_PER_PIXEL: u64 = 512;

/// Runs `work`, turning a panic inside Burn, Candle or the GPU layer into `None`. `AssertUnwindSafe` holds because a
/// caller that gets `None` drops everything the closure touched and reports an error.
fn guarded<T>(work: impl FnOnce() -> T) -> Option<T> {
    catch_unwind(AssertUnwindSafe(work)).ok()
}

/// Said when the GPU layer fails mid-way.
fn card_failed(what: &str) -> AiError {
    AiError::new(ErrorKind::Provider, format!("The graphics card stopped while {what}. Try again."))
}

impl From<Fault> for AiError {
    fn from(fault: Fault) -> AiError {
        match fault {
            Fault::Cancelled => AiError::cancelled(),
            Fault::Failed(why) => AiError::new(ErrorKind::Provider, format!("The graphics card could not finish the tile: {why}")),
        }
    }
}

/// The stream the card check runs on, whichever thread asks. By default cubecl gives each thread a stream of its own,
/// with memory pools it keeps after the thread ends, so Burn's work here runs on a stream that outlives threads: this
/// one for the check, and each loaded model's own ([`Lease`]), as repixel-upscale-burn does.
static PROBE_STREAM: LazyLock<StreamId> = LazyLock::new(StreamId::allocate);

/// The streams of models that have been dropped. A stream keeps its memory pool after its model is gone, so the next
/// model to load takes one of these before a new one is made: there are never more streams than models loaded at once.
static FREE_STREAMS: Mutex<Vec<StreamId>> = Mutex::new(Vec::new());

/// A stream lent to one loaded model for its lifetime, handed back when the model is dropped.
struct Lease(StreamId);

impl Lease {
    fn take() -> Lease {
        let free = FREE_STREAMS.lock().unwrap_or_else(PoisonError::into_inner).pop();
        Lease(free.unwrap_or_else(StreamId::allocate))
    }

    /// Runs `work` with this stream as the current one.
    fn executes<T>(&self, work: impl FnOnce() -> T) -> T {
        self.0.executes(work)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        FREE_STREAMS.lock().unwrap_or_else(PoisonError::into_inner).push(self.0);
    }
}

/// Whether Burn's graphics card answers one small calculation now. A computer without a usable card panics on the
/// first operation rather than at start-up, so one is tried, guarded.
pub fn graphics_card_answers() -> bool {
    PROBE_STREAM
        .executes(|| {
            guarded(|| {
                let device = BurnDevice::default();
                let probe = BurnTensor::<1>::from_data(TensorData::new(vec![1.0f32, 2.0], [2]), &device);
                probe.sum().into_data().try_into_vec::<f32>().ok().and_then(|v| v.first().copied()) == Some(3.0)
            })
        })
        .unwrap_or(false)
}

/// The graphics card this model's Burn work runs on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphicsCard {
    /// The card as it names itself ("NVIDIA GeForce RTX 3070").
    pub name: String,
    /// Its PCI vendor and device ids, where its graphics route reports them.
    pub pci: Option<(u32, u32)>,
}

/// The graphics card Burn's work runs on here, or `None` where no card answers (no card, or only a software one).
/// Opens the card, as [`graphics_card_answers`] does.
pub fn graphics_card() -> Option<GraphicsCard> {
    PROBE_STREAM
        .executes(|| {
            guarded(|| {
                let identity = BurnDevice::default().identity()?;
                let vendor = identity.physical.as_ref()?.vendor.map(|v| v.id());
                // cubecl names a wgpu card's measurements by its PCI ids; the vendor must agree with the one it reports.
                let pci = pci_ids(&identity.fingerprint).filter(|(v, _)| vendor == Some(*v));
                Some(GraphicsCard { name: identity.name, pci })
            })
        })
        .flatten()
}

/// The PCI vendor and device ids in cubecl's fingerprint of a wgpu card, `spirv_{vendor}_{device}` in decimal.
fn pci_ids(fingerprint: &str) -> Option<(u32, u32)> {
    let mut ids = fingerprint.strip_prefix("spirv_")?.split('_').map(str::parse::<u32>);
    match (ids.next(), ids.next(), ids.next()) {
        (Some(Ok(vendor)), Some(Ok(device)), None) => Some((vendor, device)),
        _ => None,
    }
}

/// What loading `transformer` (with its siblings) will hold of the graphics card while it works on a tile.
///
/// Staying on the card ([`Turns::Off`]): the 8-bit transformer, the VAE in two precisions and a tile's working memory,
/// all at once. Taking turns ([`Turns::On`]): the VAE, and then either the VAE's working memory, its large layers made
/// in strips, or one of the transformer's blocks with its step's working memory, never both. Between tiles such a card
/// holds only the VAE, while the transformer waits in the processor's memory.
fn memory_for(transformer: &Path, turns: Turns) -> Option<u64> {
    let t = std::fs::metadata(transformer).ok()?.len();
    let v = std::fs::metadata(transformer.with_file_name(VAE_FILE)).ok()?.len();
    let config = Config::read(&transformer.with_file_name(CONFIG_FILE)).ok()?;
    let (tile, blocks) = (config.tile() as u64, config.num_visual_blocks.max(1) as u64);
    // Q8_0 keeps 34 bytes per 32 values, against 64 in BF16 (RePixel's file is 8-bit already); the VAE's BF16 file
    // becomes an f32 encoder and an f16 decoder.
    let held = if Weights::open(transformer).ok()?.holds(Dtype::U8) { t } else { t / 64 * 34 };
    let (vae, working) = (v * 3, tile * tile * WORKING_BYTES_PER_PIXEL);
    Some(match turns {
        Turns::Off => held + vae + working,
        Turns::On => vae + (tile * tile * STRIP_WORKING_BYTES_PER_PIXEL).max(held / blocks + tile * tile * STEP_BYTES_PER_PIXEL),
    })
}

/// The engine that runs the transformer. The VAE runs on Burn either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformerEngine {
    /// Candle's Metal kernels: the engine on an Apple-silicon Mac.
    Candle,
    /// Burn, on any graphics card its wgpu route reaches: the engine on Windows, Linux and Intel Macs.
    Burn,
}

impl TransformerEngine {
    /// The engine for this computer: Candle on an Apple-silicon Mac, where it is a little faster than Burn with the same
    /// picture (docs/design/fine-detail-on-burn.md); Burn elsewhere, where Candle reaches no graphics card without
    /// NVIDIA's libraries (an Intel Mac builds Candle without Metal). `REPIXEL_FINE_DETAIL_ENGINE` set to `burn` or
    /// `candle` overrides it, for comparing the two.
    pub fn from_env() -> TransformerEngine {
        match std::env::var("REPIXEL_FINE_DETAIL_ENGINE").as_deref() {
            Ok("burn") => TransformerEngine::Burn,
            Ok("candle") => TransformerEngine::Candle,
            _ if cfg!(all(target_os = "macos", target_arch = "aarch64")) => TransformerEngine::Candle,
            _ => TransformerEngine::Burn,
        }
    }
}

/// Whether the transformer on Burn takes turns with the VAE on the graphics card.
///
/// Loaded, the 8-bit transformer holds about 4.9 GB of a card, and the VAE needs about 3 GB more to encode or decode
/// a 1024-px tile, so a card with 8 GB of its own holds either but not both (measured on an RTX 3070). Taking turns,
/// the transformer goes to the card a block at a time and the VAE makes its large layers in strips, so a tile holds
/// about 2.5 GB of Burn's memory at the peak (measured through Burn on an M4): a card with 4 GB of its own is enough.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turns {
    /// The transformer stays on the card with the VAE. Where the card shares the system's memory (a Mac), waiting in
    /// the processor's memory would save nothing.
    Off,
    /// The transformer's weights wait in the processor's memory and go to the card a block at a time during its step,
    /// so the VAE has the card to itself while it encodes and decodes, and the step holds one block's weights (about
    /// 85 MB) rather than all fifty. Each tile copies the weights to the card once more (4.2 GB), as it would all at once.
    On,
}

impl Turns {
    /// Off on an Apple-silicon Mac, on elsewhere: a graphics card there has memory of its own (an Intel Mac's AMD card
    /// has 4 or 8 GB), and where it shares the computer's memory, taking turns costs a copy per tile, not a failure.
    pub fn for_this_computer() -> Turns {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) { Turns::Off } else { Turns::On }
    }
}

/// The transformer on its engine.
enum Network {
    Candle(Box<Transformer>),
    Burn(Box<BurnTransformer>),
    /// On Burn, taking turns ([`Turns::On`]): in the processor's memory between steps.
    Waiting(Box<HostTransformer>),
}

impl Network {
    fn velocity(&self, latent: &[f32], row: usize, stop: &dyn Fn() -> bool, progress: &dyn Fn(usize, usize)) -> Result<Vec<f32>, Fault> {
        match self {
            Network::Candle(t) => t.velocity(latent, row, stop, progress),
            Network::Burn(t) => t.velocity(latent, row, stop, progress),
            Network::Waiting(host) => {
                let device = BurnDevice::default();
                let velocity = host.velocity_block_by_block(&device, latent, row, stop, progress);
                // The last block off the card, and its pages given back, before the VAE decodes.
                let _ = device.sync();
                device.memory_cleanup();
                velocity
            }
        }
    }
}

/// Kandinsky ImageSR 2.0 on the graphics card.
pub struct DiffusionRunner {
    info: ModelInfo,
}

impl DiffusionRunner {
    /// The runner: capability `image.upscale`, one `Source` tile in.
    pub fn new() -> Result<Self, AiError> {
        let id = ModelId::new(MODEL_ID).map_err(|e| AiError::invalid(e.to_string()))?;
        let capability = CapabilityId::parse("image.upscale").map_err(|e| AiError::invalid(e.to_string()))?;
        let spec = CapabilitySpec::new(capability).accepting(InputRole::Source, 1).requiring(InputRole::Source);
        Ok(DiffusionRunner { info: ModelInfo::new(id, MODEL_LABEL).with(spec) })
    }
}

impl ModelRunner for DiffusionRunner {
    fn engine(&self) -> &str {
        ENGINE
    }

    fn model(&self) -> ModelInfo {
        self.info.clone()
    }

    fn accelerators(&self) -> &[GpuVendor] {
        // Apple silicon on such a Mac. Elsewhere (an Intel Mac too) none is named, as for RePixel's other Burn runners:
        // wgpu runs on whichever card answers, and RePixel checks that card's own memory before it offers Fine detail
        // (repixel-inference).
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) { &[GpuVendor::Apple] } else { &[] }
    }

    fn load(&self, weights: &Path) -> Result<Box<dyn LoadedModel>, AiError> {
        Ok(Box::new(LoadedDiffusion::load(weights)?))
    }

    fn memory_needed(&self, weights: &Path) -> Option<u64> {
        memory_for(weights, Turns::for_this_computer())
    }
}

/// The model in memory: the transformer on Candle's Metal device or on Burn's, the VAE on Burn's.
pub struct LoadedDiffusion {
    config: Config,
    transformer: Network,
    engine: TransformerEngine,
    vae: Vae,
    held: u64,
    /// The transformer's activations are BF16 ([`LoadedDiffusion::computes_in_bf16`]).
    bf16: bool,
    /// The cubecl stream all of this model's Burn work runs on (the VAE, and the transformer on Burn). The shared engine
    /// runs each tile on a new thread, and cubecl's default stream is the thread's own, with memory pools kept after the
    /// thread ends; one stream per model reuses one pool and keeps the model's work apart from anything else on the card.
    /// The last field, so the networks are dropped before the stream is handed back.
    stream: Lease,
}

/// A weights problem, in words a person can act on.
fn not_this_model(e: &WeightsError) -> AiError {
    AiError::unsupported(format!("This is not Kandinsky ImageSR 2.0: {e}."))
}

impl From<LoadError> for AiError {
    fn from(e: LoadError) -> AiError {
        match e {
            LoadError::Weights(w) => not_this_model(&w),
            LoadError::Card(why) => AiError::unsupported(format!("The graphics card could not take the model: {why}")),
        }
    }
}

impl LoadedDiffusion {
    /// Loads the transformer file at `transformer` (RePixel's 8-bit file or the publisher's) with its siblings: the VAE
    /// ([`VAE_FILE`]) and the transformer's configuration ([`CONFIG_FILE`]) in the same folder. The blocks' linear
    /// layers are 8-bit either way. The transformer runs on [`TransformerEngine::from_env`].
    pub fn load(transformer: &Path) -> Result<Self, AiError> {
        Self::load_on(transformer, true, TransformerEngine::from_env())
    }

    /// As [`LoadedDiffusion::load`]; `quantize` false keeps the publisher's blocks in BF16 (for checking the 8-bit
    /// form; RePixel's file stays 8-bit).
    pub fn load_with(transformer: &Path, quantize: bool) -> Result<Self, AiError> {
        Self::load_on(transformer, quantize, TransformerEngine::from_env())
    }

    /// As [`LoadedDiffusion::load_with`], with the transformer on `engine`, taking turns with the VAE as
    /// [`Turns::for_this_computer`] says.
    pub fn load_on(transformer: &Path, quantize: bool, engine: TransformerEngine) -> Result<Self, AiError> {
        Self::load_taking_turns(transformer, quantize, engine, Turns::for_this_computer())
    }

    /// As [`LoadedDiffusion::load_on`], with `turns` saying whether the transformer on Burn takes turns with the VAE
    /// on the card. On Candle (Metal, whose card shares the system's memory) the transformer always stays.
    pub fn load_taking_turns(transformer: &Path, quantize: bool, engine: TransformerEngine, turns: Turns) -> Result<Self, AiError> {
        let config = Config::read(&transformer.with_file_name(CONFIG_FILE)).map_err(|e| not_this_model(&e))?;
        let vae_path = transformer.with_file_name(VAE_FILE);
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).map_err(|_| AiError::unsupported(format!("{} is missing beside the model.", file_name(p))));
        if size(transformer)? > MAX_TRANSFORMER_BYTES || size(&vae_path)? > MAX_VAE_BYTES {
            return Err(AiError::unsupported("The model files are far larger than this model's."));
        }
        // Every header is checked before anything reaches a graphics card.
        let mut transformer_weights = Weights::open(transformer).map_err(|e| not_this_model(&e))?;
        let mut vae_weights = Weights::open(&vae_path).map_err(|e| not_this_model(&e))?;
        // Off an Apple-silicon Mac the transformer runs on Burn: Candle reaches a graphics card through Metal only, and
        // is built with Metal on Apple silicon only.
        if engine == TransformerEngine::Candle && !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            return Err(AiError::unsupported("Candle reaches only an Apple-silicon Mac's graphics card; elsewhere this model runs on Burn."));
        }
        let no_card = || AiError::unsupported("No graphics card answered, so this model cannot run here.");
        let candle = match engine {
            TransformerEngine::Candle => Some(candle_core::Device::new_metal(0).map_err(|_| no_card())?),
            TransformerEngine::Burn => None,
        };
        if !graphics_card_answers() {
            return Err(no_card());
        }
        let stream = Lease::take();
        let (network, vae, bf16) = stream.executes(|| -> Result<(Network, Vae, bool), AiError> {
            let burn = BurnDevice::default();
            let bf16 = candle.is_some() || activations(&burn) == FloatDType::BF16;
            let network = match &candle {
                Some(candle) => Network::Candle(Box::new(
                    guarded(|| Transformer::load(&mut transformer_weights, &config, candle, quantize)).ok_or_else(|| card_failed("loading the model"))??,
                )),
                None if turns == Turns::On => Network::Waiting(Box::new(HostTransformer::read(&mut transformer_weights, &config, quantize)?)),
                None => Network::Burn(Box::new(
                    guarded(|| BurnTransformer::load(&mut transformer_weights, &config, &burn, quantize)).ok_or_else(|| card_failed("loading the model"))??,
                )),
            };
            let half = burn.supports_dtype(FloatDType::F16);
            // Taking turns, the card has memory of its own, which may be as little as 4 GB, so the VAE makes its large
            // layers in strips; a card that shares the computer's memory makes them whole, which is faster.
            let layers = if matches!(network, Network::Waiting(_)) { Layers::InStrips } else { Layers::Whole };
            let vae = guarded(|| Vae::load(&mut vae_weights, &burn, half, layers))
                .ok_or_else(|| card_failed("loading the model"))?
                .map_err(|e| not_this_model(&e))?;
            Ok((network, vae, bf16))
        })?;
        let turns = if matches!(network, Network::Waiting(_)) { Turns::On } else { Turns::Off };
        let held = memory_for(transformer, turns).unwrap_or(0);
        Ok(LoadedDiffusion { config, transformer: network, engine, vae, held, bf16, stream })
    }

    /// The engine the transformer runs on.
    pub fn engine(&self) -> TransformerEngine {
        self.engine
    }

    /// Whether the transformer takes turns with the VAE on the card.
    pub fn turns(&self) -> Turns {
        if matches!(self.transformer, Network::Waiting(_)) { Turns::On } else { Turns::Off }
    }

    /// Whether the transformer's activations are BF16, rounded where the publisher's pipeline rounds: on Candle, and on
    /// Burn where the card computes in bf16 (a Mac). Elsewhere they are f32, since WGSL has no bf16, and the tiles land
    /// further from the publisher's: about as far as its own two precision settings are from each other.
    pub fn computes_in_bf16(&self) -> bool {
        self.bf16
    }

    /// The output tile's side in pixels (1024 for the published model). A request's tile is this side divided by the
    /// scale.
    pub fn tile(&self) -> u32 {
        self.config.tile() as u32
    }

    /// Enlarges one square RGB8 tile (`side × side × 3` bytes) to the model's tile at strength `creativity` (0 to 8).
    /// The scale is the model's tile divided by `side`: 1, 2 or 4.
    pub fn upscale_rgb(&self, rgb: &[u8], side: u32, creativity: u32) -> Result<Vec<u8>, AiError> {
        self.upscale(rgb, side, creativity, &|| false, &|_| {})
    }

    fn upscale(&self, rgb: &[u8], side: u32, creativity: u32, stop: &dyn Fn() -> bool, progress: &dyn Fn(u8)) -> Result<Vec<u8>, AiError> {
        self.stream.executes(|| self.upscale_on_its_stream(rgb, side, creativity, stop, progress))
    }

    fn upscale_on_its_stream(&self, rgb: &[u8], side: u32, creativity: u32, stop: &dyn Fn() -> bool, progress: &dyn Fn(u8)) -> Result<Vec<u8>, AiError> {
        let tile = self.config.tile();
        let s = side as usize;
        if s == 0 || rgb.len() != s * s * 3 {
            return Err(AiError::invalid("The tile's size and its pixels do not match."));
        }
        let scale = tile.is_multiple_of(s).then(|| (tile / s) as u32).filter(|f| config::SCALES.contains(f)).ok_or_else(|| wrong_tile(tile))?;
        if creativity > MAX_CREATIVITY {
            return Err(strength_refused());
        }
        let t = config::timestep(scale, creativity).ok_or_else(strength_refused)?;
        let row = self.config.row(t).ok_or_else(|| AiError::unsupported("This model file has no step for that strength."))?;

        let planes: Vec<Vec<f32>> = (0..3).map(|c| rgb.iter().skip(c).step_by(3).map(|v| f32::from(*v) / 255.0).collect()).collect();
        let enlarged: Vec<f32> = planes.iter().flat_map(|p| if scale == 1 { p.clone() } else { bicubic(p, s, s, tile, tile) }).collect();
        progress(2);
        let latent = guarded(|| self.vae.encode(enlarged, tile, stop)).ok_or_else(|| card_failed("encoding the tile"))??;
        let lq: Vec<f32> = latent.iter().map(|v| v * SCALING).collect();
        progress(15);
        let velocity = guarded(|| self.transformer.velocity(&lq, row, stop, &|i, n| progress(15 + (60 * i / n.max(1)) as u8)))
            .ok_or_else(|| card_failed("running the model"))??;
        let t = t as f32;
        let corrected: Vec<f32> = lq.iter().zip(&velocity).map(|(z, v)| (z - t * v) / SCALING).collect();
        let decoded = guarded(|| self.vae.decode(corrected, self.config.baked_latent_size, stop)).ok_or_else(|| card_failed("decoding the tile"))??;
        // To 8 bits as the publisher's pipeline does: scaled, clamped and truncated.
        let area = tile * tile;
        let mut out = vec![0u8; area * 3];
        for (c, plane) in decoded.chunks_exact(area).enumerate().take(3) {
            for (i, v) in plane.iter().enumerate() {
                out[i * 3 + c] = (v * 255.0).clamp(0.0, 255.0) as u8;
            }
        }
        Ok(out)
    }
}

fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

fn wrong_tile(tile: usize) -> AiError {
    AiError::invalid(format!("This model takes a square tile of {} pixels (4×), {} (2×) or {tile} (1×).", tile / 4, tile / 2))
}

fn strength_refused() -> AiError {
    AiError::invalid(format!("The strength must be a whole number from 0 to {MAX_CREATIVITY}."))
}

impl LoadedModel for LoadedDiffusion {
    fn run(&mut self, request: &Request, ctx: &RunContext) -> Result<Vec<Output>, AiError> {
        ctx.check_cancelled()?;
        let bytes = match request.inputs.iter().find(|i| i.role == InputRole::Source).map(|i| &i.payload) {
            Some(Payload::Inline { data, .. }) => data,
            _ => return Err(AiError::invalid("The tile must be sent inline.")),
        };
        let image = codecs::decode(bytes).map_err(|e| AiError::invalid(format!("The tile could not be read: {e}")))?;
        let (w, h) = image.dimensions();
        if w != h {
            return Err(wrong_tile(self.config.tile()));
        }
        let creativity = match request.params.get(CREATIVITY_PARAM) {
            None => DEFAULT_CREATIVITY,
            Some(v) => v.as_u64().filter(|c| *c <= u64::from(MAX_CREATIVITY)).map(|c| c as u32).ok_or_else(strength_refused)?,
        };
        let rgb = image.convert(ChannelLayout::Rgb, codecs::SampleType::U8).into_data();
        let out = self.upscale(&rgb, w, creativity, &|| ctx.is_cancelled(), &|p| ctx.progress(p))?;
        ctx.check_cancelled()?;
        let tile = self.tile();
        let result = Image::from_u8(tile, tile, ChannelLayout::Rgb, out).map_err(|e| AiError::invalid(e.to_string()))?;
        let options = EncodeOptions { png_compression: PngCompression::Fast, ..EncodeOptions::default() };
        let png = codecs::encode(&result, Format::Png, &options).map_err(|e| AiError::invalid(e.to_string()))?;
        ctx.progress(100);
        Ok(vec![Output { payload: Payload::inline("image/png", png)?, label: None }])
    }

    fn memory_bytes(&self) -> Option<u64> {
        Some(self.held)
    }
}
