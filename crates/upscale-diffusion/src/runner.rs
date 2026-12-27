//! The runner on the Craft AI engine contract: `ModelRunner` describes and loads, `LoadedModel` runs one tile.

mod memory;
pub(crate) use memory::ease_pressure;
use memory::{MemoryMode, gpu_work};

use crate::config::{self, Config, DEFAULT_CREATIVITY, LATENT_CHANNELS, MAX_CREATIVITY};
use crate::resize::bicubic;
use crate::transformer::Transformer;
use crate::transformer_burn::{BurnTransformer, HostTransformer, activations};
use crate::vae::{Layers, Vae};
use crate::version::Version;
use crate::weights::{Dtype, Weights, WeightsError};
use crate::{CREATIVITY_PARAM, ENGINE, Fault, LoadError, SCALING, VAE_FILE};
use burn::prelude::Device as BurnDevice;
use burn::tensor::wgpu::wgpu::{Adapter, AdapterInfo, Backends, DeviceType, Instance, InstanceDescriptor};
use burn::tensor::{FloatDType, Tensor as BurnTensor, TensorData};
use craft::image_codecs::{self as codecs, ChannelLayout, EncodeOptions, Format, Image, PngCompression};
use craft_ai_core::{AiError, CapabilityId, CapabilitySpec, ErrorKind, InputRole, ModelId, ModelInfo, Output, Payload, Request};
use craft_ai_engine::{LoadedModel, ModelRunner, RunContext};
use craft_ai_features::GpuVendor;
use cubecl_environment::stream::StreamId;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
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
/// and the attention scores for the active heads.
const STEP_BYTES_PER_PIXEL: u64 = 512;

/// Runs `work`, turning a panic inside Burn, Candle or the GPU layer into `None`. `AssertUnwindSafe` holds because a
/// caller that gets `None` drops everything the closure touched and reports an error.
pub(crate) fn guarded<T>(work: impl FnOnce() -> T) -> Option<T> {
    catch_unwind(AssertUnwindSafe(work)).ok()
}

/// Waits until the card has done everything handed to it; `what` names that work should it fail.
pub(crate) fn sync(device: &BurnDevice, what: &str) -> Result<(), Fault> {
    device.sync().map_err(|e| Fault::Failed(format!("{what}: {e}")))
}

/// The values of `x`, read back from the card; `what` says so should it fail.
pub(crate) fn read<const D: usize>(x: BurnTensor<D>, what: &str) -> Result<Vec<f32>, Fault> {
    let data = x.try_into_data().map_err(|e| Fault::Failed(format!("{what}: {e}")))?;
    data.try_into_vec::<f32>().map_err(|e| Fault::Failed(format!("{what}: {e:?}")))
}

/// Runs a tile's `work` on `device`, turning its failure, or a panic inside Burn, Candle or the GPU layer, into an
/// error a person can read. `doing` says what it was ("encoding the tile").
pub(crate) fn on_card<T>(device: &BurnDevice, doing: &str, work: impl FnOnce() -> Result<T, Fault>) -> Result<T, AiError> {
    match gpu_work(device, doing, work)? {
        Err(Fault::Failed(_)) if lost(device) => Err(card_lost()),
        result => result.map_err(Into::into),
    }
}

/// Said when the GPU layer fails while `doing` something: that it can be tried again, or, where the card is lost, that
/// it cannot.
pub(crate) fn card_failed(device: &BurnDevice, doing: &str) -> AiError {
    if lost(device) { card_lost() } else { AiError::new(ErrorKind::Provider, format!("The graphics card stopped while {doing}. Try again.")) }
}

/// Whether `device`, which answered before, is lost: Windows resets a card that does not let other work in within
/// about two seconds, and what a program had open on it then fails until the program is started again. Waiting for the
/// card reports that alone, not a calculation that went wrong.
fn lost(device: &BurnDevice) -> bool {
    !matches!(guarded(|| device.sync()), Some(Ok(())))
}

/// Said when the card is lost.
fn card_lost() -> AiError {
    AiError::new(
        ErrorKind::Provider,
        "The graphics card stopped answering, and RePixel cannot use it again until it is restarted. Close RePixel and open it again.",
    )
}

/// Said when a model is loaded and no card answers: this computer has none, or it has been lost since it answered.
pub(crate) fn no_card() -> AiError {
    if ANSWERED.load(Ordering::Relaxed) { card_lost() } else { AiError::unsupported("No graphics card answered, so this model cannot run here.") }
}

/// The stream the card check runs on, whichever thread asks. By default cubecl gives each thread a stream of its own,
/// with memory pools it keeps after the thread ends, so Burn's work here runs on a stream that outlives threads: this
/// one for the check, and each loaded model's own ([`Lease`]), as repixel-upscale-burn does.
static PROBE_STREAM: LazyLock<StreamId> = LazyLock::new(StreamId::allocate);

/// Whether a graphics card has answered since the program started ([`graphics_card_answers`]).
static ANSWERED: AtomicBool = AtomicBool::new(false);

/// The streams of models that have been dropped. A stream keeps its memory pool after its model is gone, so the next
/// model to load takes one of these before a new one is made: there are never more streams than models loaded at once.
static FREE_STREAMS: Mutex<Vec<StreamId>> = Mutex::new(Vec::new());

/// A stream lent to one loaded model for its lifetime, handed back when the model is dropped.
pub(crate) struct Lease(StreamId);

impl Lease {
    pub(crate) fn take() -> Lease {
        let free = FREE_STREAMS.lock().unwrap_or_else(PoisonError::into_inner).pop();
        Lease(free.unwrap_or_else(StreamId::allocate))
    }

    /// Runs `work` with this stream as the current one.
    pub(crate) fn executes<T>(&self, work: impl FnOnce() -> T) -> T {
        self.0.executes(work)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        FREE_STREAMS.lock().unwrap_or_else(PoisonError::into_inner).push(self.0);
    }
}

// Only the experimental Apple path can opt into a driver without a Vulkan conformance report.
static APPLE_VULKAN: LazyLock<Option<(BurnDevice, AdapterInfo, u64)>> = LazyLock::new(|| {
    if !cfg!(all(target_os = "linux", target_arch = "aarch64")) || std::env::var("REPIXEL_APPLE_VULKAN").as_deref() != Ok("1") {
        return None;
    }
    guarded(|| {
        use burn::tensor::wgpu::{
            MemoryConfiguration, WgpuSetup,
            wgpu::{DeviceDescriptor, Features, InstanceFlags, MemoryHints},
        };
        let mut desc = InstanceDescriptor::new_without_display_handle();
        desc.backends = Backends::VULKAN;
        desc.flags |= InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER;
        let instance = Instance::new(desc);
        let adapter = burn::tensor::try_read_sync(instance.enumerate_adapters(Backends::VULKAN))?.into_iter().find(|adapter| {
            let info = adapter.get_info();
            info.device_type == DeviceType::IntegratedGpu && info.name.starts_with("Apple M")
        })?;
        let info = adapter.get_info();
        // CubeCL sizes both buffers in its bandwidth probe from this limit. The widest FP16 decoder layer needs 512 MiB.
        let mut limits = adapter.limits();
        if adapter.features().contains(Features::SHADER_F16) {
            limits.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size.min(512 << 20);
        }
        let limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let descriptor = DeviceDescriptor {
            required_limits: limits,
            required_features: adapter.features() - Features::all_experimental_mask(),
            memory_hints: MemoryHints::MemoryUsage,
            ..Default::default()
        };
        let (device, queue) = burn::tensor::try_read_sync(adapter.request_device(&descriptor))?.ok()?;
        let setup = WgpuSetup { instance, adapter, device, queue, backend: info.backend };
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            use burn::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig, autotune::BenchConfig};

            // CubeCL tunes once per process. Keep user settings and leave an active runtime alone.
            let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
            let bench = &mut config.autotune.bench;
            let default = BenchConfig::default();
            if bench.adaptive && bench.samples() == default.samples() && bench.short_circuit_samples == default.short_circuit_samples {
                bench.min_samples = 1;
                bench.max_samples = 2;
                bench.short_circuit_samples = 1;
                CubeClRuntimeConfig::try_set(config);
            }
        }
        let burn = BurnDevice::wgpu_options().tasks_max(2).memory_config(MemoryConfiguration::ExclusivePages).setup(setup).init().ok()?;
        Some((burn, info, limit))
    })
    .flatten()
});

pub(crate) fn device() -> BurnDevice {
    APPLE_VULKAN.as_ref().map(|(device, _, _)| device.clone()).unwrap_or_default()
}

/// Whether the requested Apple Vulkan device initialized successfully.
pub fn apple_vulkan() -> bool {
    APPLE_VULKAN.is_some()
}

/// Whether Burn's graphics card answers one small calculation now. A computer without a usable card panics on the
/// first operation rather than at start-up, so one is tried, guarded.
pub fn graphics_card_answers() -> bool {
    let answers = PROBE_STREAM
        .executes(|| {
            guarded(|| {
                let device = device();
                let probe = BurnTensor::<1>::from_data(TensorData::new(vec![1.0f32, 2.0], [2]), &device);
                probe.sum().try_into_data().ok().and_then(|data| data.try_into_vec::<f32>().ok()).and_then(|v| v.first().copied()) == Some(3.0)
            })
        })
        .unwrap_or(false);
    ANSWERED.fetch_or(answers, Ordering::Relaxed);
    answers
}

/// The graphics card this model's Burn work runs on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphicsCard {
    /// The card as it names itself ("NVIDIA GeForce RTX 3070").
    pub name: String,
    /// Its PCI vendor and device ids, where its graphics route reports them.
    pub pci: Option<(u32, u32)>,
    /// Its PCI address, `domain:bus:device.function` (`0000:01:00.0`), where its graphics route reports it (Vulkan).
    pub address: Option<String>,
}

/// The graphics card Burn's work runs on here, or `None` where no card answers (no card, or only a software one).
/// Opens the card, as [`graphics_card_answers`] does.
pub fn graphics_card() -> Option<GraphicsCard> {
    PROBE_STREAM
        .executes(|| {
            guarded(|| {
                let identity = device().identity()?;
                let vendor = identity.physical.as_ref()?.vendor.map(|v| v.id());
                // cubecl names a wgpu card's measurements by its PCI ids; the vendor must agree with the one it reports.
                let pci = pci_ids(&identity.fingerprint).filter(|(v, _)| vendor == Some(*v));
                let address = identity.physical.as_ref()?.pci_address.map(|a| a.to_string());
                Some(GraphicsCard { name: identity.name, pci, address })
            })
        })
        .flatten()
}

fn buffer_limit(adapter: &Adapter) -> u64 {
    let limits = adapter.limits();
    limits.max_storage_buffer_binding_size.min(limits.max_buffer_size)
}

/// Match the adapter Burn actually uses. Enumeration order can differ on multi-GPU systems.
fn linux_gpu() -> Option<&'static (AdapterInfo, u64)> {
    static ADAPTER: LazyLock<Option<(AdapterInfo, u64)>> = LazyLock::new(|| {
        guarded(|| {
            if let Some((_, info, limit)) = APPLE_VULKAN.as_ref() {
                return graphics_card_answers().then(|| (info.clone(), *limit));
            }
            let card = graphics_card()?;
            let mut descriptor = InstanceDescriptor::new_without_display_handle();
            let backends = Backends::VULKAN | Backends::GL;
            descriptor.backends = backends;
            let instance = Instance::new(descriptor);
            let adapters = burn::tensor::try_read_sync(instance.enumerate_adapters(backends))?;
            let mut matching = adapters.iter().map(|a| (a.get_info(), buffer_limit(a))).filter(|(a, _)| {
                a.name == card.name
                    && card.pci.is_none_or(|id| id == (a.vendor, a.device))
                    && matches!(a.device_type, DeviceType::IntegratedGpu | DeviceType::DiscreteGpu)
            });
            let (mut info, mut limit) = matching.next()?;
            for (other, other_limit) in matching {
                limit = limit.min(other_limit);
                if other.device_type != info.device_type {
                    return None;
                }
                if info.device_pci_bus_id != other.device_pci_bus_id {
                    info.device_pci_bus_id.clear();
                }
            }
            if !graphics_card_answers() {
                return None;
            }
            Some((info, limit))
        })
        .flatten()
    });
    if cfg!(target_os = "linux") { ADAPTER.as_ref() } else { None }
}

/// The hardware adapter selected for diffusion on Linux.
pub fn linux_adapter() -> Option<&'static AdapterInfo> {
    linux_gpu().map(|(info, _)| info)
}

/// Storage available to one GPU buffer and the precision used by the decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuBuffer {
    pub bytes: u64,
    pub half: bool,
}

impl GpuBuffer {
    pub fn fits_decoder(self, side: u32) -> bool {
        decoder_pixels(self.bytes, self.half) >= u64::from(side).pow(2)
    }
}

/// The driver limit on the GPU selected for diffusion.
pub fn linux_buffer() -> Option<GpuBuffer> {
    linux_gpu().map(|(_, limit)| GpuBuffer { bytes: *limit, half: half_precision() })
}

// Even in strips the decoder stores a full layer with 256 channels.
fn decoder_pixels(limit: u64, half: bool) -> u64 {
    limit / (256 * if half { 2 } else { 4 })
}

pub(crate) fn vae_layers(side: usize, taking_turns: bool) -> Layers {
    if taking_turns || apple_vulkan() {
        return Layers::InStrips;
    }
    linux_gpu().map_or(Layers::Whole, |(_, limit)| layers_for_buffer(*limit, side))
}

fn layers_for_buffer(limit: u64, side: usize) -> Layers {
    // Whole-layer normalization expands even a half-precision decoder to f32.
    if decoder_pixels(limit, false) < (side as u64).saturating_pow(2) { Layers::InStrips } else { Layers::Whole }
}

#[test]
fn decoder_storage_and_whole_layer_normalization_have_different_limits() {
    let pixels = 1024 * 1024;
    assert_eq!(layers_for_buffer(512 << 20, 1024), Layers::InStrips);
    assert_eq!(layers_for_buffer((1 << 30) - 1, 1024), Layers::InStrips);
    assert_eq!(layers_for_buffer(1 << 30, 1024), Layers::Whole);
    assert_eq!(layers_for_buffer(768 << 20, 768), Layers::Whole);
    for (half, limit) in [(true, 512 << 20), (false, 1 << 30)] {
        assert!(decoder_pixels(limit - 1, half) < pixels);
        assert_eq!(decoder_pixels(limit, half), pixels);
        assert!(decoder_pixels(limit + 1, half) >= pixels);
    }
}

/// Integrated adapters share the system's memory budget.
pub fn linux_shared_gpu() -> bool {
    linux_adapter().is_some_and(|a| a.device_type == burn::tensor::wgpu::wgpu::DeviceType::IntegratedGpu)
}

/// The PCI vendor and device ids in cubecl's fingerprint of a wgpu card, `spirv_{vendor}_{device}` in decimal.
fn pci_ids(fingerprint: &str) -> Option<(u32, u32)> {
    let mut ids = fingerprint.strip_prefix("spirv_")?.split('_').map(str::parse::<u32>);
    match (ids.next(), ids.next(), ids.next()) {
        (Some(Ok(vendor)), Some(Ok(device)), None) => Some((vendor, device)),
        _ => None,
    }
}

/// Estimated GPU memory for one tile, including model weights.
///
/// Staying on the card ([`Turns::Off`]): the 8-bit transformer, the VAE in two precisions and a tile's working memory,
/// all at once. Taking turns ([`Turns::On`]): the VAE, and then either the VAE's working memory, its large layers made
/// in strips, or one of the transformer's blocks with its step's working memory, never both. Between tiles such a card
/// holds only the VAE, while the transformer waits in the processor's memory.
fn memory_for(t: u64, v: u64, config: &Config, packed: bool, turns: Turns) -> u64 {
    let (tile, blocks) = (config.tile() as u64, config.num_visual_blocks.max(1) as u64);
    let half = half_precision();
    let held = scaled_bytes(t, if packed { 34 } else { 64 }, 32, half);
    let (vae, pixels) = decoder_budget(v, tile * tile, half);
    match turns {
        Turns::Off => held + vae + pixels * WORKING_BYTES_PER_PIXEL,
        Turns::On => vae + (pixels * STRIP_WORKING_BYTES_PER_PIXEL).max(held / blocks + tile * tile * STEP_BYTES_PER_PIXEL),
    }
}

pub(crate) fn half_precision() -> bool {
    guarded(|| device().supports_dtype(FloatDType::F16)).unwrap_or(false)
}

// The scale after each block occupies two bytes in the file and two or four on the GPU.
pub(crate) fn scaled_bytes(bytes: u64, file_block: u64, values: u64, half: bool) -> u64 {
    bytes.div_ceil(file_block) * (values + if half { 2 } else { 4 })
}

// Keep the existing f16 estimate and budget for twice the decoder workspace when it runs in f32.
pub(crate) fn decoder_budget(file: u64, pixels: u64, half: bool) -> (u64, u64) {
    if half { (file * 3, pixels) } else { (file * 4, pixels * 2) }
}

/// The engine that runs the transformer. The VAE runs on Burn either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformerEngine {
    /// Candle's Metal kernels: the engine on a Mac.
    Candle,
    /// Burn, on any graphics card its wgpu route reaches: the engine on Windows and Linux.
    Burn,
}

impl TransformerEngine {
    /// The engine for this computer: Candle on a Mac, where it is a little faster than Burn with the same picture
    /// (docs/design/fine-detail-on-burn.md); Burn elsewhere, where Candle reaches no graphics card without NVIDIA's
    /// libraries. `REPIXEL_FINE_DETAIL_ENGINE` set to `burn` or `candle` overrides it, for comparing the two.
    pub fn from_env() -> TransformerEngine {
        match std::env::var("REPIXEL_FINE_DETAIL_ENGINE").as_deref() {
            Ok("burn") => TransformerEngine::Burn,
            Ok("candle") => TransformerEngine::Candle,
            _ if cfg!(target_os = "macos") => TransformerEngine::Candle,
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
    /// The transformer stays on the GPU alongside the VAE.
    Off,
    /// The transformer's weights wait in the processor's memory and go to the card a block at a time during its step,
    /// so the VAE has the card to itself while it encodes and decodes, and the step holds one block's weights (about
    /// 85 MB) rather than all fifty. Each tile copies the weights to the card once more (4.2 GB), as it would all at once.
    On,
}

impl Turns {
    /// Linux defaults to strips because integrated GPUs can still limit individual allocations.
    pub fn for_this_computer() -> Turns {
        if cfg!(target_os = "macos") { Turns::Off } else { Turns::On }
    }
}

/// The transformer on its engine.
enum Network {
    Candle(Box<Transformer>),
    Burn(Box<BurnTransformer>),
    /// Read one block at a time from RAM or the checked weights file.
    Waiting(Box<HostTransformer>),
}

impl Network {
    fn velocity(&self, latent: &[f32], row: usize, stop: &dyn Fn() -> bool, progress: &dyn Fn(usize, usize)) -> Result<Vec<f32>, Fault> {
        match self {
            Network::Candle(t) => t.velocity(latent, row, stop, progress),
            Network::Burn(t) => t.velocity(latent, row, stop, progress),
            Network::Waiting(host) => {
                let device = device();
                let velocity = host.velocity_block_by_block(&device, latent, row, stop, progress);
                // The last block off the card, and its pages given back, before the VAE decodes.
                let synced = device.sync().map_err(|e| Fault::Failed(format!("{e:?}")));
                device.memory_cleanup();
                let result = velocity?;
                synced?;
                Ok(result)
            }
        }
    }
}

/// Kandinsky ImageSR 2.0, in one of its two versions, on the graphics card.
pub struct DiffusionRunner {
    info: ModelInfo,
    version: Version,
}

impl DiffusionRunner {
    /// The full version's runner: capability `image.upscale`, one `Source` tile in.
    pub fn new() -> Result<Self, AiError> {
        Self::for_version(Version::Full)
    }

    /// `version`'s runner.
    pub fn for_version(version: Version) -> Result<Self, AiError> {
        let id = ModelId::new(version.model_id()).map_err(|e| AiError::invalid(e.to_string()))?;
        let capability = CapabilityId::parse("image.upscale").map_err(|e| AiError::invalid(e.to_string()))?;
        let spec = CapabilitySpec::new(capability).accepting(InputRole::Source, 1).requiring(InputRole::Source);
        Ok(DiffusionRunner { info: ModelInfo::new(id, version.label()).with(spec), version })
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
        // Apple silicon on a Mac. Elsewhere none is named, as for RePixel's other Burn runners: wgpu runs on whichever
        // card answers, and RePixel checks that card's own memory before it offers Fine detail (repixel-inference).
        if cfg!(target_os = "macos") { &[GpuVendor::Apple] } else { &[] }
    }

    fn load(&self, weights: &Path) -> Result<Box<dyn LoadedModel>, AiError> {
        if Version::of(weights) != self.version {
            return Err(AiError::unsupported(format!("{} is not a file of {}.", file_name(weights), self.version.label())));
        }
        memory::load(weights)
    }

    fn memory_needed(&self, weights: &Path) -> Option<u64> {
        let t = std::fs::metadata(weights).ok()?.len();
        let v = std::fs::metadata(weights.with_file_name(VAE_FILE)).ok()?.len();
        let config = Config::read(&weights.with_file_name(self.version.config_file())).ok()?;
        let packed = Weights::open(weights).ok()?.holds(Dtype::U8);
        Some(memory_for(t, v, &config, packed, MemoryMode::current().turns()))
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
            LoadError::Card(why) if memory::allocation_failure(&why) => memory::out_of_memory(),
            LoadError::Card(why) => AiError::unsupported(format!("The graphics card could not take the model: {why}")),
        }
    }
}

impl LoadedDiffusion {
    /// Loads the transformer file at `transformer` (RePixel's 8-bit file or the publisher's) with its siblings: the VAE
    /// ([`VAE_FILE`]) and the transformer's configuration ([`Version::config_file`]) in the same folder. The file's name
    /// says which version it is. The blocks' linear layers are 8-bit either way. The transformer runs on [`TransformerEngine::from_env`].
    pub fn load(transformer: &Path) -> Result<Self, AiError> {
        Self::load_on(transformer, true, TransformerEngine::from_env())
    }

    /// As [`LoadedDiffusion::load`]; `quantize` false keeps the publisher's blocks in BF16 (for checking the 8-bit
    /// form; RePixel's file stays 8-bit).
    pub fn load_with(transformer: &Path, quantize: bool) -> Result<Self, AiError> {
        Self::load_on(transformer, quantize, TransformerEngine::from_env())
    }

    /// As [`LoadedDiffusion::load_with`], using the selected engine and Fine detail memory mode.
    pub fn load_on(transformer: &Path, quantize: bool, engine: TransformerEngine) -> Result<Self, AiError> {
        MemoryMode::current().load(|turns| Self::load_taking_turns(transformer, quantize, engine, turns))
    }

    /// As [`LoadedDiffusion::load_on`], with `turns` saying whether the transformer on Burn takes turns with the VAE
    /// on the card. On Candle (Metal, whose card shares the system's memory) the transformer always stays.
    pub fn load_taking_turns(transformer: &Path, quantize: bool, engine: TransformerEngine, turns: Turns) -> Result<Self, AiError> {
        let version = Version::of(transformer);
        let config = Config::read(&transformer.with_file_name(version.config_file())).map_err(|e| not_this_model(&e))?;
        if config.is_light() != (version == Version::Light) {
            return Err(not_this_model(&WeightsError::Config(format!("{} belongs to the model's other version", version.config_file()))));
        }
        let vae_path = transformer.with_file_name(VAE_FILE);
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).map_err(|_| AiError::unsupported(format!("{} is missing beside the model.", file_name(p))));
        let (t, v) = (size(transformer)?, size(&vae_path)?);
        if t > MAX_TRANSFORMER_BYTES || v > MAX_VAE_BYTES {
            return Err(AiError::unsupported("The model files are far larger than this model's."));
        }
        // Every header is checked before anything reaches a graphics card.
        let mut transformer_weights = Weights::open(transformer).map_err(|e| not_this_model(&e))?;
        let mut vae_weights = Weights::open(&vae_path).map_err(|e| not_this_model(&e))?;
        // Both resident loaders reserve the block list before reading its tensors.
        let has_block = |i| transformer_weights.has(&format!("visual_transformer_blocks.{i}.self_attention.out_layer.weight"));
        if !(0..config.num_visual_blocks).all(has_block) || has_block(config.num_visual_blocks) {
            return Err(not_this_model(&WeightsError::Config("the block count does not match the weights".to_owned())));
        }
        let packed = transformer_weights.holds(Dtype::U8);
        if packed && turns == Turns::On && engine == TransformerEngine::Burn {
            crate::transformer_burn::check_blocks(&transformer_weights, &config)?;
        }
        // Off the Mac the transformer runs on Burn: Candle reaches a graphics card here through Metal only.
        if engine == TransformerEngine::Candle && !cfg!(target_os = "macos") {
            return Err(AiError::unsupported("Candle reaches only a Mac's graphics card; elsewhere this model runs on Burn."));
        }
        let candle = match engine {
            TransformerEngine::Candle => Some(candle_core::Device::new_metal(0).map_err(|_| no_card())?),
            TransformerEngine::Burn => None,
        };
        if !graphics_card_answers() {
            return Err(no_card());
        }
        let stream = Lease::take();
        let loaded = stream.executes(|| -> Result<(Network, Vae, bool), AiError> {
            let burn = device();
            let bf16 = candle.is_some() || activations(&burn) == FloatDType::BF16;
            let network = match &candle {
                Some(candle) => Network::Candle(Box::new(
                    guarded(|| Transformer::load(&mut transformer_weights, &config, candle, quantize))
                        .ok_or_else(|| card_failed(&burn, "loading the model"))??,
                )),
                None if turns == Turns::On => {
                    Network::Waiting(Box::new(HostTransformer::read(transformer_weights, &config, &burn, quantize, packed && linux_shared_gpu())?))
                }
                None => Network::Burn(Box::new(gpu_work(&burn, "loading the model", || {
                    BurnTransformer::load(&mut transformer_weights, &config, &burn, quantize)
                })??)),
            };
            let half = burn.supports_dtype(FloatDType::F16);
            // Uploading one block at a time and decoding in strips both reduce peak GPU memory.
            let layers = vae_layers(config.tile(), matches!(network, Network::Waiting(_)));
            let vae = gpu_work(&burn, "loading the model", || {
                let vae = Vae::load(&mut vae_weights, &burn, LATENT_CHANNELS, half, layers)?;
                burn.sync().map_err(|e| LoadError::Card(format!("{e:?}")))?;
                Ok::<_, LoadError>(vae)
            })??;
            Ok((network, vae, bf16))
        });
        if loaded.as_ref().is_err_and(memory::exhausted) {
            memory::reclaim(&stream);
        }
        let (network, vae, bf16) = loaded?;
        let turns = if matches!(network, Network::Waiting(_)) { Turns::On } else { Turns::Off };
        let held = memory_for(t, v, &config, packed, turns);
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
        if s == 0 || s > tile || rgb.len() != s * s * 3 {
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
        let device = device();
        let latent = on_card(&device, "encoding the tile", || self.vae.encode(enlarged, tile, stop))?;
        let lq: Vec<f32> = latent.iter().map(|v| v * SCALING).collect();
        progress(15);
        let velocity = on_card(&device, "running the model", || self.transformer.velocity(&lq, row, stop, &|i, n| progress(15 + (60 * i / n.max(1)) as u8)))?;
        let t = t as f32;
        let corrected: Vec<f32> = lq.iter().zip(&velocity).map(|(z, v)| (z - t * v) / SCALING).collect();
        let decoded = on_card(&device, "decoding the tile", || self.vae.decode(corrected, self.config.baked_latent_size, stop))?;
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

pub(crate) fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

fn wrong_tile(tile: usize) -> AiError {
    AiError::invalid(format!("This model takes a square tile of {} pixels (4×), {} (2×) or {tile} (1×).", tile / 4, tile / 2))
}

fn strength_refused() -> AiError {
    AiError::invalid(format!("The strength must be a whole number from 0 to {MAX_CREATIVITY}."))
}

/// A request's one tile, as RGB8 pixels with its width and height.
pub(crate) fn tile_in(request: &Request) -> Result<(Vec<u8>, u32, u32), AiError> {
    let bytes = match request.inputs.iter().find(|i| i.role == InputRole::Source).map(|i| &i.payload) {
        Some(Payload::Inline { data, .. }) => data,
        _ => return Err(AiError::invalid("The tile must be sent inline.")),
    };
    let image = codecs::decode(bytes).map_err(|e| AiError::invalid(format!("The tile could not be read: {e}")))?;
    let (w, h) = image.dimensions();
    Ok((image.convert(ChannelLayout::Rgb, codecs::SampleType::U8).into_data(), w, h))
}

/// A square tile of RGB8 pixels as a run's output, an inline PNG.
pub(crate) fn tile_out(rgb: Vec<u8>, side: u32) -> Result<Output, AiError> {
    let result = Image::from_u8(side, side, ChannelLayout::Rgb, rgb).map_err(|e| AiError::invalid(e.to_string()))?;
    let options = EncodeOptions { png_compression: PngCompression::Fast, ..EncodeOptions::default() };
    let png = codecs::encode(&result, Format::Png, &options).map_err(|e| AiError::invalid(e.to_string()))?;
    Ok(Output { payload: Payload::inline("image/png", png)?, label: None })
}

impl LoadedModel for LoadedDiffusion {
    fn run(&mut self, request: &Request, ctx: &RunContext) -> Result<Vec<Output>, AiError> {
        ctx.check_cancelled()?;
        let (rgb, w, h) = tile_in(request)?;
        if w != h {
            return Err(wrong_tile(self.config.tile()));
        }
        let creativity = match request.params.get(CREATIVITY_PARAM) {
            None => DEFAULT_CREATIVITY,
            Some(v) => v.as_u64().filter(|c| *c <= u64::from(MAX_CREATIVITY)).map(|c| c as u32).ok_or_else(strength_refused)?,
        };
        let out = self.upscale(&rgb, w, creativity, &|| ctx.is_cancelled(), &|p| ctx.progress(p))?;
        ctx.check_cancelled()?;
        let output = tile_out(out, self.tile())?;
        ctx.progress(100);
        Ok(vec![output])
    }

    fn memory_bytes(&self) -> Option<u64> {
        Some(self.held)
    }
}

impl From<Fault> for AiError {
    fn from(fault: Fault) -> AiError {
        match fault {
            Fault::Cancelled => AiError::cancelled(),
            Fault::Load(error) => error.into(),
            Fault::Failed(why) if memory::allocation_failure(&why) => memory::out_of_memory(),
            Fault::Failed(why) => AiError::new(ErrorKind::Provider, format!("The graphics card could not finish the tile: {why}")),
        }
    }
}
