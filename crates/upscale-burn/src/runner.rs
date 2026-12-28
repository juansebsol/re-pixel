//! The runner on the Craft AI engine contract: `ModelRunner` describes and loads, `LoadedModel` runs one request.

use crate::blend::blend_weights;
use crate::dat::Dat;
use crate::gfpgan::{FACE_SIDE, Gfpgan};
use crate::net::Net;
use crate::plksr::RealPlksr;
use crate::rrdb::Rrdb;
use crate::{ENGINE, MODEL_ID, MODEL_LABEL};
use burn::prelude::Device;
use craft::image_codecs::{self as codecs, ChannelLayout, EncodeOptions, Format, Image, PngCompression};
use craft_ai_core::{AiError, CapabilityId, CapabilitySpec, ErrorKind, InputRole, ModelId, ModelInfo, Output, Payload, Request};
use craft_ai_engine::{LoadedModel, ModelRunner, RunContext};
use craft_ai_features::GpuVendor;
use cubecl_environment::stream::StreamId;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{Mutex, PoisonError};

/// The largest upscaler weights file the runner loads.
pub(crate) const MAX_WEIGHTS_BYTES: u64 = 256 << 20;
/// The largest face-restorer weights file: GFPGAN v1.4 is about 350 MB.
const MAX_FACE_WEIGHTS_BYTES: u64 = 512 << 20;
/// The largest input the runner takes in one request, in pixels: a tile, not a whole photo (RePixel tiles).
pub const MAX_INPUT_PIXELS: u64 = 1024 * 1024;

/// Runs `work`, turning a panic inside Burn or the GPU layer into `None`. `AssertUnwindSafe` holds because a caller
/// that gets `None` drops everything the closure touched and reports an error.
fn guarded<T>(work: impl FnOnce() -> T) -> Option<T> {
    catch_unwind(AssertUnwindSafe(work)).ok()
}

/// Said when the GPU layer fails while `doing` something on `device`: that it can be tried again, or, where the card is
/// lost, that it cannot. Windows resets a card that does not let other work in within about two seconds, and what a
/// program had open on it then fails until the program is started again. Waiting for the card reports that alone, not a
/// calculation that went wrong.
fn card_failed(device: &Device, doing: &str, has_cpu: bool) -> AiError {
    if matches!(guarded(|| device.sync()), Some(Ok(()))) {
        let advice = if has_cpu { "Try again, or use the processor." } else { "Close other apps using the graphics card and try again." };
        AiError::new(ErrorKind::Provider, format!("The graphics card stopped while {doing}. {advice}"))
    } else {
        card_lost()
    }
}

fn no_card(kind: Kind) -> AiError {
    if kind == Kind::Srvgg {
        AiError::unsupported("No graphics card answered, so this route cannot run here. Use the processor route.")
    } else {
        AiError::unsupported("This model needs a graphics card. Check the graphics driver and restart RePixel.")
    }
}

#[test]
fn only_general_and_art_offer_the_processor() {
    assert!(no_card(Kind::Srvgg).to_string().contains("processor"));
    for kind in [Kind::RealPlksr, Kind::Rrdb, Kind::Dat, Kind::Gfpgan] {
        assert!(!no_card(kind).to_string().contains("processor"));
    }
}

/// Said when the card is lost.
fn card_lost() -> AiError {
    AiError::new(
        ErrorKind::Provider,
        "The graphics card stopped answering, and RePixel cannot use it again until it is restarted. Close RePixel and open it again.",
    )
}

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

pub use repixel_gpu::graphics_card_answers;

/// The network a weights file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Real-ESRGAN's SRVGGNetCompact (`body.N` tensors).
    Srvgg,
    /// RealPLKSR (`feats.N` tensors).
    RealPlksr,
    /// Real-ESRGAN's RRDBNet (`body.N.rdbM` tensors).
    Rrdb,
    /// DAT, the dual aggregation transformer (`layers.N.blocks.M.attn` tensors).
    Dat,
    /// GFPGAN, the face restorer (`conv_body_first`, `stylegan_decoder`).
    Gfpgan,
}

impl Kind {
    /// The network the safetensors file at `weights` holds, from its tensor names; `None` for anything else.
    pub fn of_file(weights: &Path) -> Option<Kind> {
        let bytes = std::fs::read(weights).ok()?;
        if Gfpgan::recognises(&bytes) {
            Some(Kind::Gfpgan)
        } else if RealPlksr::recognises(&bytes) {
            Some(Kind::RealPlksr)
        } else if Rrdb::recognises(&bytes) {
            Some(Kind::Rrdb)
        } else if Dat::recognises(&bytes) {
            Some(Kind::Dat)
        } else if safetensors::SafeTensors::deserialize(&bytes).is_ok_and(|st| st.tensor("body.0.weight").is_ok()) {
            Some(Kind::Srvgg)
        } else {
            None
        }
    }
}

/// Real-ESRGAN General v3 on Burn.
pub struct SrvggBurnRunner {
    info: ModelInfo,
}

/// A RealPLKSR model on Burn (the web-photo model).
pub struct PlksrBurnRunner {
    info: ModelInfo,
}

/// Real-ESRGAN's RRDBNet on Burn.
pub struct RrdbBurnRunner {
    info: ModelInfo,
}

/// DAT on Burn (the photo model).
pub struct DatBurnRunner {
    info: ModelInfo,
}

/// GFPGAN, the face restorer, on Burn.
pub struct GfpganBurnRunner {
    info: ModelInfo,
}

impl GfpganBurnRunner {
    /// The face restorer's runner: capability `image.restore-face`, one aligned `Source` face in.
    pub fn new() -> Result<Self, AiError> {
        let id = ModelId::new(crate::FACE_MODEL_ID).map_err(|e| AiError::invalid(e.to_string()))?;
        let capability = CapabilityId::parse(crate::FACE_CAPABILITY).map_err(|e| AiError::invalid(e.to_string()))?;
        let spec = CapabilitySpec::new(capability).accepting(InputRole::Source, 1).requiring(InputRole::Source);
        Ok(GfpganBurnRunner { info: ModelInfo::new(id, crate::FACE_LABEL).with(spec) })
    }
}

impl ModelRunner for GfpganBurnRunner {
    fn engine(&self) -> &str {
        ENGINE
    }

    fn model(&self) -> ModelInfo {
        self.info.clone()
    }

    fn accelerators(&self) -> &[GpuVendor] {
        if cfg!(target_os = "macos") { &[GpuVendor::Apple] } else { &[] }
    }

    fn load(&self, weights: &Path) -> Result<Box<dyn LoadedModel>, AiError> {
        Ok(Box::new(LoadedBurn::load_as(weights, Kind::Gfpgan)?))
    }

    fn memory_needed(&self, weights: &Path) -> Option<u64> {
        // The weights, plus the largest activations: 64 features at 512 × 512, a few alive at once.
        let file = std::fs::metadata(weights).ok()?.len();
        Some(file + (FACE_SIDE * FACE_SIDE * 64 * 4 * 6) as u64)
    }
}

fn upscale_info(id: &str, label: &str) -> Result<ModelInfo, AiError> {
    let id = ModelId::new(id).map_err(|e| AiError::invalid(e.to_string()))?;
    let capability = CapabilityId::parse("image.upscale").map_err(|e| AiError::invalid(e.to_string()))?;
    Ok(ModelInfo::new(id, label).with(CapabilitySpec::new(capability).accepting(InputRole::Source, 1).requiring(InputRole::Source)))
}

impl SrvggBurnRunner {
    /// The General model's runner: capability `image.upscale`, one `Source` picture in.
    pub fn new() -> Result<Self, AiError> {
        SrvggBurnRunner::named(MODEL_ID, MODEL_LABEL)
    }

    /// The runner of another model of the same network, under its own id and name, so each model is logged as
    /// itself. The network's size is read from the weights file.
    pub fn named(id: &str, label: &str) -> Result<Self, AiError> {
        Ok(SrvggBurnRunner { info: upscale_info(id, label)? })
    }
}

impl PlksrBurnRunner {
    /// The web-photo model's runner: capability `image.upscale`, one `Source` picture in.
    pub fn new() -> Result<Self, AiError> {
        PlksrBurnRunner::named(crate::WEB_PHOTO_MODEL_ID, crate::WEB_PHOTO_LABEL)
    }

    /// The runner of another RealPLKSR model (the text and repair models), under its own id and name, so each model is
    /// logged as itself. The scale is read from the weights file.
    pub fn named(id: &str, label: &str) -> Result<Self, AiError> {
        Ok(PlksrBurnRunner { info: upscale_info(id, label)? })
    }
}

impl ModelRunner for PlksrBurnRunner {
    fn engine(&self) -> &str {
        ENGINE
    }

    fn model(&self) -> ModelInfo {
        self.info.clone()
    }

    fn accelerators(&self) -> &[GpuVendor] {
        if cfg!(target_os = "macos") { &[GpuVendor::Apple] } else { &[] }
    }

    fn load(&self, weights: &Path) -> Result<Box<dyn LoadedModel>, AiError> {
        Ok(Box::new(LoadedBurn::load_as(weights, Kind::RealPlksr)?))
    }

    fn memory_needed(&self, weights: &Path) -> Option<u64> {
        // About six feature tensors are alive at once.
        let file = std::fs::metadata(weights).ok()?.len();
        let stride = crate::plksr::activation_bytes(weights, None)?;
        let pixels = crate::pixels_for_buffer(crate::WEB_PHOTO_MAX_PIXELS, stride, repixel_gpu::linux_buffer_bytes());
        file.checked_add(pixels.checked_mul(stride)?.checked_mul(6)?)
    }
}

impl RrdbBurnRunner {
    /// The RRDBNet runner: capability `image.upscale`, one `Source` picture in.
    pub fn new() -> Result<Self, AiError> {
        Ok(RrdbBurnRunner { info: upscale_info(crate::RRDB_MODEL_ID, crate::RRDB_LABEL)? })
    }
}

impl ModelRunner for RrdbBurnRunner {
    fn engine(&self) -> &str {
        ENGINE
    }

    fn model(&self) -> ModelInfo {
        self.info.clone()
    }

    fn accelerators(&self) -> &[GpuVendor] {
        if cfg!(target_os = "macos") { &[GpuVendor::Apple] } else { &[] }
    }

    fn load(&self, weights: &Path) -> Result<Box<dyn LoadedModel>, AiError> {
        Ok(Box::new(LoadedBurn::load_as(weights, Kind::Rrdb)?))
    }

    fn memory_needed(&self, weights: &Path) -> Option<u64> {
        // Three 4× feature tensors can be live together.
        let file = std::fs::metadata(weights).ok()?.len();
        Some(file + crate::rrdb_max_pixels() * crate::RRDB_BYTES_PER_PIXEL * 3)
    }
}

impl DatBurnRunner {
    /// The photo model's runner: capability `image.upscale`, one `Source` picture in.
    pub fn new() -> Result<Self, AiError> {
        Ok(DatBurnRunner { info: upscale_info(crate::PHOTO_MODEL_ID, crate::PHOTO_LABEL)? })
    }
}

impl ModelRunner for DatBurnRunner {
    fn engine(&self) -> &str {
        ENGINE
    }

    fn model(&self) -> ModelInfo {
        self.info.clone()
    }

    fn accelerators(&self) -> &[GpuVendor] {
        if cfg!(target_os = "macos") { &[GpuVendor::Apple] } else { &[] }
    }

    fn load(&self, weights: &Path) -> Result<Box<dyn LoadedModel>, AiError> {
        Ok(Box::new(LoadedBurn::load_as(weights, Kind::Dat)?))
    }

    fn memory_needed(&self, weights: &Path) -> Option<u64> {
        let file = std::fs::metadata(weights).ok()?.len();
        file.checked_add(crate::PhotoLayout::from_weights(weights)?.working_bytes()?)
    }
}

impl ModelRunner for SrvggBurnRunner {
    fn engine(&self) -> &str {
        ENGINE
    }

    fn model(&self) -> ModelInfo {
        self.info.clone()
    }

    fn accelerators(&self) -> &[GpuVendor] {
        // Measured on Apple Silicon only; other cards wgpu reaches are not claimed until they are measured.
        if cfg!(target_os = "macos") { &[GpuVendor::Apple] } else { &[] }
    }

    fn load(&self, weights: &Path) -> Result<Box<dyn LoadedModel>, AiError> {
        Ok(Box::new(LoadedBurn::load_as(weights, Kind::Srvgg)?))
    }

    fn memory_needed(&self, weights: &Path) -> Option<u64> {
        // The weights, plus the activations of two feature tensors for the largest tile.
        let file = std::fs::metadata(weights).ok()?.len();
        let stride = crate::net::activation_bytes(weights, None)?;
        let pixels = crate::pixels_for_buffer(MAX_INPUT_PIXELS, stride, repixel_gpu::linux_buffer_bytes());
        file.checked_add(pixels.checked_mul(stride)?.checked_mul(2)?)
    }
}

/// The network a loaded model runs.
enum Network {
    Srvgg(Net),
    RealPlksr(Box<RealPlksr>),
    Rrdb(Box<Rrdb>),
    Dat(Box<Dat>),
    Gfpgan(Box<Gfpgan>),
}

/// The loaded network on the GPU.
pub struct LoadedBurn {
    net: Network,
    device: Device,
    /// For the General model with its weak-denoise sibling beside it: both files, and the denoise strength the network
    /// was last built at (1: the General model as published).
    denoise: Option<Denoise>,
    /// The cubecl stream all of this model's work runs on. The shared engine runs each request (a tile) on a new
    /// thread, and cubecl's default stream is the thread's own, with memory pools kept after the thread ends: each tile
    /// left 0.5–0.7 GB behind until an 8 GB card ran out (2026-12-08, an RTX 3070). One stream per model reuses one
    /// pool, and keeps the model's work apart from anything else on the card, as a thread's stream did. The last field,
    /// so the network is dropped before the stream is handed back.
    stream: Lease,
}

/// What a denoise strength is blended from, and the strength the loaded network has.
struct Denoise {
    strong: Vec<u8>,
    weak: Option<Vec<u8>>,
    strength: f32,
}

/// Builds the `kind` network from a weights file's `bytes` on `device`.
fn network(kind: Kind, bytes: &[u8], device: &Device) -> Result<Network, AiError> {
    let failed = || card_failed(device, "loading the model", kind == Kind::Srvgg);
    Ok(match kind {
        Kind::Srvgg => guarded(|| Net::from_safetensors(bytes, device))
            .ok_or_else(failed)?
            .map(Network::Srvgg)
            .map_err(|e| AiError::unsupported(format!("This is not Real-ESRGAN General v3: {e}")))?,
        Kind::RealPlksr => guarded(|| RealPlksr::from_safetensors(bytes, device))
            .ok_or_else(failed)?
            .map(|net| Network::RealPlksr(Box::new(net)))
            .map_err(|e| AiError::unsupported(format!("This is not a RealPLKSR model: {e}")))?,
        Kind::Dat => guarded(|| Dat::from_safetensors(bytes, device))
            .ok_or_else(failed)?
            .map(|net| Network::Dat(Box::new(net)))
            .map_err(|e| AiError::unsupported(format!("This is not a DAT model: {e}")))?,
        Kind::Rrdb => guarded(|| Rrdb::from_safetensors(bytes, device))
            .ok_or_else(failed)?
            .map(|net| Network::Rrdb(Box::new(net)))
            .map_err(|e| AiError::unsupported(format!("This is not Real-ESRGAN x4plus: {e}")))?,
        Kind::Gfpgan => guarded(|| Gfpgan::from_safetensors(bytes, device))
            .ok_or_else(failed)?
            .map(|net| Network::Gfpgan(Box::new(net)))
            .map_err(|e| AiError::unsupported(format!("This is not GFPGAN v1.4: {e}")))?,
    })
}

impl LoadedBurn {
    /// Loads the safetensors file at `weights` onto the default GPU device as whichever network it holds.
    pub fn load(weights: &Path) -> Result<Self, AiError> {
        let kind = Kind::of_file(weights)
            .ok_or_else(|| AiError::unsupported("This is not a model this route runs (Real-ESRGAN General v3 or x4plus, RealPLKSR or GFPGAN)."))?;
        LoadedBurn::load_as(weights, kind)
    }

    /// Loads the safetensors file at `weights` onto the default GPU device, checking that it is the `kind` network.
    pub fn load_as(weights: &Path, kind: Kind) -> Result<Self, AiError> {
        let len = std::fs::metadata(weights).map_err(|_| AiError::unsupported("The model file is not readable."))?.len();
        if len > if kind == Kind::Gfpgan { MAX_FACE_WEIGHTS_BYTES } else { MAX_WEIGHTS_BYTES } {
            return Err(AiError::unsupported("The model file is far larger than the models this route runs."));
        }
        let bytes = std::fs::read(weights).map_err(|_| AiError::unsupported("The model file is not readable."))?;
        if !graphics_card_answers() {
            // One that answered before has been lost since.
            return Err(if repixel_gpu::previously_answered() { card_lost() } else { no_card(kind) });
        }
        let device = repixel_gpu::device();
        // Only the General model's file has the weak-denoise sibling the denoise strength blends with.
        let sibling = weights.with_file_name(crate::WEAK_DENOISE_WEIGHTS);
        let general = weights.file_name().is_some_and(|n| n == crate::GENERAL_WEIGHTS);
        let denoise = (kind == Kind::Srvgg && general && sibling.is_file()).then(|| {
            let weak = sibling.metadata().ok().filter(|m| m.len() <= MAX_WEIGHTS_BYTES).and_then(|_| std::fs::read(sibling).ok());
            Denoise { strong: bytes.clone(), weak, strength: 1.0 }
        });
        let stream = Lease::take();
        let net = stream.executes(|| network(kind, &bytes, &device))?;
        Ok(LoadedBurn { net, device, denoise, stream })
    }

    /// Reduced strength needs both sets of weights.
    fn set_denoise(&mut self, strength: f32) -> Result<(), AiError> {
        let Some(denoise) = self.denoise.as_mut() else {
            return if strength < 1.0 { Err(AiError::unsupported("Reduced denoise needs the General model's denoise weights.")) } else { Ok(()) };
        };
        let strength = strength.clamp(0.0, 1.0);
        if denoise.strength == strength {
            return Ok(());
        }
        let blended;
        let weights = if strength == 1.0 {
            &denoise.strong
        } else {
            blended = denoise
                .weak
                .as_ref()
                .and_then(|weak| blend_weights(&denoise.strong, weak, strength))
                .ok_or_else(|| AiError::unsupported("The weak-denoise weights are not the General model's network."))?;
            &blended
        };
        let device = &self.device;
        let net = self
            .stream
            .executes(|| guarded(|| Net::from_safetensors(weights, device)))
            .ok_or_else(|| card_failed(device, "loading the model", true))?
            .map_err(|e| AiError::unsupported(format!("The blended weights are not Real-ESRGAN General v3: {e}")))?;
        self.net = Network::Srvgg(net);
        denoise.strength = strength;
        Ok(())
    }

    /// Upscales one RGB8 picture (`w × h × 3` bytes) by the model's scale.
    pub fn upscale_rgb(&self, rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>, AiError> {
        let pixels = u64::from(w) * u64::from(h);
        let fits = match &self.net {
            Network::Rrdb(_) => pixels <= crate::rrdb_max_pixels(),
            Network::RealPlksr(net) => pixels <= crate::pixels_for_buffer(crate::WEB_PHOTO_MAX_PIXELS, net.bytes_per_pixel, repixel_gpu::linux_buffer_bytes()),
            Network::Srvgg(net) => pixels <= crate::pixels_for_buffer(MAX_INPUT_PIXELS, net.bytes_per_pixel, repixel_gpu::linux_buffer_bytes()),
            Network::Dat(net) => net.layout.fits(w, h),
            Network::Gfpgan(_) => pixels <= MAX_INPUT_PIXELS,
        };
        if !fits {
            return Err(AiError::invalid("The picture is larger than one tile; send it in tiles."));
        }
        let (wu, hu) = (w as usize, h as usize);
        if rgb.len() != wu * hu * 3 || w == 0 || h == 0 {
            return Err(AiError::invalid("The picture's size and its pixels do not match."));
        }
        let device = &self.device;
        self.stream
            .executes(|| {
                guarded(|| match &self.net {
                    Network::Srvgg(net) => net.upscale_rgb(rgb, wu, hu, device),
                    Network::RealPlksr(net) => net.upscale_rgb(rgb, wu, hu, device),
                    Network::Rrdb(net) => net.upscale_rgb(rgb, wu, hu, device),
                    Network::Dat(net) => net.upscale_rgb(rgb, wu, hu, device),
                    Network::Gfpgan(net) if wu == FACE_SIDE && hu == FACE_SIDE => net.restore_rgb(rgb, device),
                    Network::Gfpgan(_) => None,
                })
            })
            .flatten()
            .ok_or_else(|| card_failed(device, "upscaling", matches!(self.net, Network::Srvgg(_))))
    }

    /// The network's scale (1 for the face restorer).
    pub fn scale(&self) -> u32 {
        match &self.net {
            Network::Srvgg(net) => net.scale as u32,
            Network::RealPlksr(net) => net.scale as u32,
            Network::Rrdb(net) => net.scale() as u32,
            Network::Dat(net) => net.scale() as u32,
            Network::Gfpgan(_) => 1,
        }
    }

    /// Restores one aligned face: RGB8, [`FACE_SIDE`] square.
    pub fn restore_face(&self, rgb: &[u8]) -> Result<Vec<u8>, AiError> {
        if !matches!(self.net, Network::Gfpgan(_)) {
            return Err(AiError::unsupported("This model does not restore faces."));
        }
        let side = FACE_SIDE as u32;
        self.upscale_rgb(rgb, side, side)
    }

    /// The face restorer's raw output (`-1..1`, planar, not clamped) for planar `-1..1` input: for checking the
    /// network against another runtime.
    pub fn face_forward_planar(&self, planar: Vec<f32>) -> Option<Vec<f32>> {
        match &self.net {
            Network::Gfpgan(net) => self.stream.executes(|| guarded(|| net.forward_planar(planar, &self.device))).flatten(),
            _ => None,
        }
    }
}

impl LoadedModel for LoadedBurn {
    fn run(&mut self, request: &Request, ctx: &RunContext) -> Result<Vec<Output>, AiError> {
        ctx.check_cancelled()?;
        let bytes = match request.inputs.iter().find(|i| i.role == InputRole::Source).map(|i| &i.payload) {
            Some(Payload::Inline { data, .. }) => data,
            _ => return Err(AiError::invalid("The picture must be sent inline.")),
        };
        let image = codecs::decode(bytes).map_err(|e| AiError::invalid(format!("The picture could not be read: {e}")))?;
        let (w, h) = image.dimensions();
        if u64::from(w) * u64::from(h) > MAX_INPUT_PIXELS {
            return Err(AiError::invalid("The picture is larger than one tile; send it in tiles."));
        }
        if matches!(self.net, Network::Gfpgan(_)) && (w as usize != FACE_SIDE || h as usize != FACE_SIDE) {
            return Err(AiError::invalid("The face restorer takes one aligned face of 512 × 512 pixels."));
        }
        let rgb = image.convert(ChannelLayout::Rgb, codecs::SampleType::U8).into_data();
        // The denoise strength the request asks for (the General model only); without one, as published.
        let strength = request.params.get(crate::DENOISE_PARAM).and_then(|v| v.as_f64()).map_or(1.0, |v| v as f32);
        self.set_denoise(strength)?;
        ctx.progress(10);
        let out = self.upscale_rgb(&rgb, w, h)?;
        ctx.check_cancelled()?;
        let scale = self.scale();
        let result = Image::from_u8(w * scale, h * scale, ChannelLayout::Rgb, out).map_err(|e| AiError::invalid(e.to_string()))?;
        let options = EncodeOptions { png_compression: PngCompression::Fast, ..EncodeOptions::default() };
        let png = codecs::encode(&result, Format::Png, &options).map_err(|e| AiError::invalid(e.to_string()))?;
        ctx.progress(100);
        Ok(vec![Output { payload: Payload::inline("image/png", png)?, label: None }])
    }
}
