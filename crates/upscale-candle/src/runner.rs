//! The runner on the Craft AI engine contract: `ModelRunner` describes and loads, `LoadedModel` runs one request.

use crate::net::Srvgg;
use crate::{ENGINE, MODEL_ID, MODEL_LABEL};
use candle_core::{DType, Device, Tensor};
use craft::image_codecs::{self as codecs, ChannelLayout, EncodeOptions, Format, Image, PngCompression};
use craft_ai_core::{AiError, CapabilityId, CapabilitySpec, InputRole, ModelId, ModelInfo, Output, Payload, Request};
use craft_ai_engine::{LoadedModel, ModelRunner, RunContext};
use craft_ai_features::GpuVendor;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// The largest weights file the runner loads.
const MAX_WEIGHTS_BYTES: u64 = 256 << 20;
/// Five live 256 MiB activations at the published width. Convolutions share this budget.
const TILE_WORKING_BYTES: u64 = 5 * MAX_INPUT_PIXELS * 64 * 4;
/// The largest input the runner takes in one request, in pixels: a tile, not a whole photo (RePixel tiles).
pub const MAX_INPUT_PIXELS: u64 = 1024 * 1024;

/// Real-ESRGAN's compact network (General v3, or another model of the same network) on Candle.
pub struct SrvggRunner {
    info: ModelInfo,
}

impl SrvggRunner {
    /// The General model's runner: capability `image.upscale`, one `Source` picture in.
    pub fn new() -> Result<Self, AiError> {
        SrvggRunner::named(MODEL_ID, MODEL_LABEL)
    }

    /// The runner of another model of the same network, under its own id and name, so each model is logged as
    /// itself. The network's size is read from the weights file.
    pub fn named(id: &str, label: &str) -> Result<Self, AiError> {
        let id = ModelId::new(id).map_err(|e| AiError::invalid(e.to_string()))?;
        let capability = CapabilityId::parse("image.upscale").map_err(|e| AiError::invalid(e.to_string()))?;
        let info = ModelInfo::new(id, label).with(CapabilitySpec::new(capability).accepting(InputRole::Source, 1).requiring(InputRole::Source));
        Ok(SrvggRunner { info })
    }
}

impl ModelRunner for SrvggRunner {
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
        Ok(Box::new(LoadedSrvgg::load_on(weights, &devices())?))
    }

    fn memory_needed(&self, weights: &Path) -> Option<u64> {
        // Admission runs before loading. Reserve room for half weights expanded to f32 and a packed kernel.
        let file = weights.metadata().ok()?.len().min(MAX_WEIGHTS_BYTES);
        let companion = denoise_file(weights).and_then(|p| p.metadata().ok()).map_or(0, |m| m.len().min(MAX_WEIGHTS_BYTES));
        let copies = devices().len() as u64;
        Some((TILE_WORKING_BYTES + 4 * file) * copies + file + 2 * companion)
    }
}

/// The GPU when there is one (Metal on macOS), else the processor.
pub fn device() -> Device {
    #[cfg(target_os = "macos")]
    if let Ok(d) = Device::new_metal(0) {
        return d;
    }
    Device::Cpu
}

/// The devices a loaded model runs on, which share each tile between them: the GPU and the processor where there
/// is a GPU, the processor alone otherwise. `REPIXEL_DEVICES` set to `cpu`, `gpu` or `both` overrides it (for
/// measuring and for diagnosing a device); `gpu` without a GPU is the processor.
pub fn devices() -> Vec<Device> {
    let gpu = device();
    let has_gpu = !matches!(gpu, Device::Cpu);
    match std::env::var("REPIXEL_DEVICES").as_deref() {
        Ok("cpu") => vec![Device::Cpu],
        Ok("gpu") => vec![gpu],
        _ if has_gpu => vec![gpu, Device::Cpu],
        _ => vec![Device::Cpu],
    }
}

/// Tile limits for a validated compact network.
#[derive(Clone, Copy, Debug)]
pub struct SrvggLayout {
    /// Input pixels needed around each tile.
    pub context: u32,
    /// Largest Candle tile, including context.
    pub max_pixels: u64,
    /// Native enlargement factor.
    pub scale: u32,
    parameters: u64,
}

impl SrvggLayout {
    fn from_net(net: &Srvgg) -> Self {
        let features = net.features as u64;
        let output = 3 * (net.scale as u64).pow(2);
        // Candle 0.11 packs 3×3 patches in parallel. Budget all patches, both input layouts and both outputs.
        let convolution = 11 * features.max(3) + 2 * features.max(output);
        // The activation and final shuffle can each keep several full tensors alive.
        let floats = convolution.max(5 * features.max(output));
        let max_pixels = MAX_INPUT_PIXELS.min(TILE_WORKING_BYTES / (4 * floats));
        Self { context: net.radius() as u32, max_pixels, scale: net.scale as u32, parameters: net.parameters() as u64 }
    }
}

fn denoise_file(weights: &Path) -> Option<std::path::PathBuf> {
    (weights.file_name()? == crate::GENERAL_WEIGHTS).then(|| weights.with_file_name(crate::WEAK_DENOISE_WEIGHTS))
}

/// Validate the primary file on the processor before choosing a device.
pub fn check_weights(weights: &Path) -> Result<SrvggLayout, AiError> {
    let net =
        Srvgg::from_tensors(&read_weights(weights)?, &Device::Cpu).map_err(|e| AiError::unsupported(format!("This is not Real-ESRGAN General v3: {e}")))?;
    Ok(SrvggLayout::from_net(&net))
}

fn read_weights(weights: &Path) -> Result<HashMap<String, Tensor>, AiError> {
    let len = std::fs::metadata(weights).map_err(|_| AiError::unsupported("The model file is not readable."))?.len();
    if len > MAX_WEIGHTS_BYTES {
        return Err(AiError::unsupported("The model file is far larger than Real-ESRGAN General v3."));
    }
    let bytes = std::fs::read(weights).map_err(|_| AiError::unsupported("The model file is not readable."))?;
    candle_core::safetensors::load_buffer(&bytes, &Device::Cpu).map_err(|e| AiError::unsupported(format!("The model file is not a safetensors file: {e}")))
}

/// Where a model on `devices` runs, in a few words for a status bar: "Metal GPU + CPU".
pub fn devices_label(devices: &[Device]) -> String {
    let names: Vec<&str> = devices.iter().map(|d| if d.is_metal() { "Metal GPU" } else { "CPU" }).collect();
    names.join(" + ")
}

/// What a person reads about where the model runs.
pub fn device_label(device: &Device) -> &'static str {
    if device.is_metal() { "Apple GPU (Metal)" } else { "processor (CPU)" }
}

/// The fewest rows of its own a part of a split tile gets; below this the tile runs on the fastest device alone.
const MIN_PART_ROWS: u32 = 16;

/// One device's copy of the network and how fast it has been.
struct Lane {
    net: Srvgg,
    device: Device,
    /// Seconds per input pixel, as an `f64`'s bits; 0 until measured.
    cost: AtomicU64,
}

impl Lane {
    fn cost(&self) -> f64 {
        f64::from_bits(self.cost.load(Ordering::Relaxed))
    }

    /// Folds a run of `pixels` input pixels that took `seconds` into the estimate.
    fn record(&self, pixels: u64, seconds: f64) {
        if pixels == 0 || seconds <= 0.0 {
            return;
        }
        let now = seconds / pixels as f64;
        let before = self.cost();
        let next = if before > 0.0 { 0.5 * before + 0.5 * now } else { now };
        self.cost.store(next.to_bits(), Ordering::Relaxed);
    }
}

/// The loaded network, on one or more devices.
pub struct LoadedSrvgg {
    lanes: Vec<Lane>,
    layout: SrvggLayout,
    /// For the General model with its weak-denoise sibling beside it: both sets of weights (on the processor), and the
    /// denoise strength the lanes were last built at (1: as published).
    denoise: Option<Denoise>,
}

/// What a denoise strength is blended from, and the strength the lanes have.
struct Denoise {
    strong: HashMap<String, Tensor>,
    weak: Option<HashMap<String, Tensor>>,
    strength: f32,
}

/// `strong` and `weak` blended at `strength`, parameter by parameter (Deep Network Interpolation, Wang et al. 2019);
/// `None` when they are not the same network.
fn blend(strong: &HashMap<String, Tensor>, weak: &HashMap<String, Tensor>, strength: f32) -> Option<HashMap<String, Tensor>> {
    if strong.len() != weak.len() {
        return None;
    }
    let t = f64::from(strength.clamp(0.0, 1.0));
    strong
        .iter()
        .map(|(name, a)| {
            let b = weak.get(name).filter(|b| b.dims() == a.dims())?;
            let a = a.to_dtype(DType::F32).ok()?;
            let b = b.to_dtype(DType::F32).ok()?;
            let mixed = a.affine(t, 0.0).and_then(|x| b.affine(1.0 - t, 0.0).and_then(|y| x + y)).ok()?;
            Some((name.clone(), mixed))
        })
        .collect()
}

impl LoadedSrvgg {
    /// Loads the safetensors file at `weights` onto `device`, checking that it is this network.
    pub fn load(weights: &Path, device: Device) -> Result<Self, AiError> {
        LoadedSrvgg::load_on(weights, &[device])
    }

    /// Loads the network onto each of `devices`; a tile is then shared between them in proportion to their speed.
    pub fn load_on(weights: &Path, devices: &[Device]) -> Result<Self, AiError> {
        let tensors = read_weights(weights)?;
        let lanes = lanes_for(&tensors, devices)?;
        let first = lanes.first().ok_or_else(|| AiError::invalid("no device to run the model on"))?;
        let layout = SrvggLayout::from_net(&first.net);
        // Only the General model's file has the weak-denoise sibling the denoise strength blends with.
        let denoise = denoise_file(weights).filter(|p| p.is_file()).map(|sibling| {
            let weak = sibling
                .metadata()
                .ok()
                .filter(|m| m.len() <= MAX_WEIGHTS_BYTES)
                .and_then(|_| std::fs::read(sibling).ok())
                .and_then(|bytes| candle_core::safetensors::load_buffer(&bytes, &Device::Cpu).ok())
                .filter(|tensors| tensors.iter().all(|(name, tensor)| crate::net::finite_f32(tensor, name).is_ok()));
            Denoise { strong: tensors, weak, strength: 1.0 }
        });
        Ok(LoadedSrvgg { lanes, layout, denoise })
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
                .and_then(|weak| blend(&denoise.strong, weak, strength))
                .ok_or_else(|| AiError::unsupported("The weak-denoise weights are not the General model's network."))?;
            &blended
        };
        let devices: Vec<Device> = self.lanes.iter().map(|l| l.device.clone()).collect();
        self.lanes = lanes_for(weights, &devices)?;
        denoise.strength = strength;
        Ok(())
    }

    /// The devices it runs on, in the order given.
    pub fn devices(&self) -> Vec<Device> {
        self.lanes.iter().map(|l| l.device.clone()).collect()
    }

    /// Upscales one RGB8 picture (`w × h × 3` bytes) by the model's scale. With several devices the rows are
    /// shared out in proportion to each device's measured speed (equally at first); each part carries the
    /// network's receptive radius of real rows around it, so the parts join exactly as one run would.
    pub fn upscale_rgb(&self, rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>, AiError> {
        if u64::from(w) * u64::from(h) > self.layout.max_pixels {
            return Err(AiError::invalid("The picture is larger than one tile; send it in tiles."));
        }
        let (wu, hu) = (w as usize, h as usize);
        if rgb.len() != wu * hu * 3 || w == 0 || h == 0 {
            return Err(AiError::invalid("The picture's size and its pixels do not match."));
        }
        let parts = self.parts(h);
        if parts.len() <= 1 {
            let lane = parts.first().and_then(|p| self.lanes.get(p.lane)).ok_or_else(|| AiError::invalid("no device to run the model on"))?;
            return self.run_lane(lane, rgb, w, h);
        }
        let row = wu * 3;
        let outputs: Vec<Result<Vec<u8>, AiError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = parts
                .iter()
                .map(|part| {
                    let input = rgb.get(part.input.0 as usize * row..part.input.1 as usize * row).unwrap_or_default();
                    let lane = self.lanes.get(part.lane);
                    scope.spawn(move || match lane {
                        Some(lane) => self.run_lane(lane, input, w, part.input.1 - part.input.0),
                        None => Err(AiError::invalid("no device to run the model on")),
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(AiError::invalid("a device's worker stopped")))).collect()
        });
        let s = self.layout.scale as usize;
        let out_row = wu * s * 3;
        let mut result = Vec::with_capacity(rgb.len() * s * s);
        for (part, output) in parts.iter().zip(outputs) {
            let output = output?;
            let from = (part.core.0 - part.input.0) as usize * s * out_row;
            let to = (part.core.1 - part.input.0) as usize * s * out_row;
            result.extend_from_slice(output.get(from..to).ok_or_else(|| AiError::invalid("a device's output is the wrong size"))?);
        }
        Ok(result)
    }

    /// How the rows of an `h`-row picture are shared out: each part's lane, its own rows and the rows it is run on.
    fn parts(&self, h: u32) -> Vec<Part> {
        let costs: Vec<f64> = self.lanes.iter().map(Lane::cost).collect();
        let fastest = (0..self.lanes.len()).min_by(|&a, &b| costs[a].total_cmp(&costs[b])).unwrap_or(0);
        let alone = vec![Part { lane: fastest, core: (0, h), input: (0, h) }];
        if self.lanes.len() < 2 || h < MIN_PART_ROWS * self.lanes.len() as u32 {
            return alone;
        }
        // Speed is 1 / cost; a device not measured yet counts as fast as the others, so every device gets measured.
        let known: Vec<f64> = costs.iter().copied().filter(|c| *c > 0.0).collect();
        let typical = if known.is_empty() { 1.0 } else { known.iter().sum::<f64>() / known.len() as f64 };
        let speeds: Vec<f64> = costs.iter().map(|&c| 1.0 / if c > 0.0 { c } else { typical }).collect();
        let total: f64 = speeds.iter().sum();
        let mut parts = Vec::new();
        let mut start = 0u32;
        let mut share = 0.0;
        for (lane, speed) in speeds.iter().enumerate() {
            share += speed / total;
            let end = if lane + 1 == speeds.len() { h } else { ((f64::from(h) * share).round() as u32).min(h) };
            if end > start {
                parts.push(Part { lane, core: (start, end), input: (start.saturating_sub(self.layout.context), (end + self.layout.context).min(h)) });
            }
            start = end;
        }
        // A part too small to be worth its context runs with its neighbour on the fastest device.
        if parts.iter().any(|p| p.core.1 - p.core.0 < MIN_PART_ROWS) { alone } else { parts }
    }

    /// Runs the whole of `rgb` on one lane and records how long it took.
    fn run_lane(&self, lane: &Lane, rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>, AiError> {
        let started = Instant::now();
        let out = run_on(&lane.net, &lane.device, rgb, w, h)?;
        lane.record(u64::from(w) * u64::from(h), started.elapsed().as_secs_f64());
        Ok(out)
    }

    /// The network's scale.
    pub fn scale(&self) -> u32 {
        self.layout.scale
    }

    /// The parameter count.
    pub fn parameters(&self) -> usize {
        self.layout.parameters as usize
    }
}

/// A share of a split tile: its lane, its own rows `[core.0, core.1)` and the rows it is run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Part {
    lane: usize,
    core: (u32, u32),
    input: (u32, u32),
}

/// One run of the network on one device: RGB8 in, RGB8 at the network's scale out.
fn run_on(net: &Srvgg, device: &Device, rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>, AiError> {
    let (wu, hu) = (w as usize, h as usize);
    let fail = |e: candle_core::Error| AiError::unsupported(format!("The model could not run: {e}"));
    let x = Tensor::from_vec(rgb.to_vec(), (hu, wu, 3), &Device::Cpu)
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.affine(1.0 / 255.0, 0.0))
        .and_then(|t| t.permute((2, 0, 1)))
        .and_then(|t| t.unsqueeze(0))
        .and_then(|t| t.to_device(device))
        .map_err(fail)?;
    net.forward(&x)
        .and_then(|t| t.clamp(0.0f32, 1.0f32))
        .and_then(|t| t.affine(255.0, 0.5))
        .and_then(|t| t.squeeze(0))
        .and_then(|t| t.permute((1, 2, 0)))
        .and_then(|t| t.to_device(&Device::Cpu))
        .and_then(|t| t.to_dtype(DType::U8))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<u8>())
        .map_err(fail)
}

/// The network built from `tensors` on each of `devices`.
fn lanes_for(tensors: &HashMap<String, Tensor>, devices: &[Device]) -> Result<Vec<Lane>, AiError> {
    devices
        .iter()
        .map(|device| {
            let net = Srvgg::from_tensors(tensors, device).map_err(|e| AiError::unsupported(format!("This is not Real-ESRGAN General v3: {e}")))?;
            Ok(Lane { net, device: device.clone(), cost: AtomicU64::new(0) })
        })
        .collect()
}

impl LoadedModel for LoadedSrvgg {
    fn run(&mut self, request: &Request, ctx: &RunContext) -> Result<Vec<Output>, AiError> {
        ctx.check_cancelled()?;
        let bytes = match request.inputs.iter().find(|i| i.role == InputRole::Source).map(|i| &i.payload) {
            Some(Payload::Inline { data, .. }) => data,
            _ => return Err(AiError::invalid("The picture must be sent inline.")),
        };
        let image = codecs::decode(bytes).map_err(|e| AiError::invalid(format!("The picture could not be read: {e}")))?;
        let (w, h) = image.dimensions();
        if u64::from(w) * u64::from(h) > self.layout.max_pixels {
            return Err(AiError::invalid("The picture is larger than one tile; send it in tiles."));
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

#[test]
fn a_wide_tile_leaves_room_for_convolution_scratch() {
    let channels = 2048;
    let tensors = crate::net::tests::tensors(channels, 0, 4, 0.0, 0.0, 0.25);
    let net = Srvgg::from_tensors(&tensors, &Device::Cpu).unwrap();
    let layout = SrvggLayout::from_net(&net);
    let input = layout.max_pixels * channels as u64 * 4;
    let patches = input * 3 * 3;
    assert!(input > 0 && patches + 2 * input < TILE_WORKING_BYTES);
}

#[test]
fn admission_counts_the_companion_before_decoding_either_file() {
    let dir = tempfile::tempdir().unwrap();
    let primary = dir.path().join(crate::GENERAL_WEIGHTS);
    let companion = dir.path().join(crate::WEAK_DENOISE_WEIGHTS);
    let runner = SrvggRunner::new().unwrap();
    std::fs::write(&primary, b"invalid").unwrap();
    let alone = runner.memory_needed(&primary).unwrap();
    assert!(alone >= TILE_WORKING_BYTES);
    std::fs::copy(&primary, &companion).unwrap();
    assert!(runner.memory_needed(&primary).unwrap() > alone);
    assert!(runner.load(&primary).is_err());
}
