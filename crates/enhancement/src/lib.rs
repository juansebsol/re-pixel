//! The upscale pipeline (L3): a whole picture in, the enlarged picture out.
//!
//! 1. The picture is cut into overlapped tiles (`repixel-tiling`), each small enough for the model and carrying the
//!    model's receptive radius of real context, so the kept parts join without seams or blending.
//! 2. Each tile runs through a [`TileRunner`] — the shared AI client in the app ([`ModelTiles`]), a stand-in in
//!    tests — one at a time, with progress after each and a cancel check while it runs.
//! 3. The kept parts are placed at the model's scale; the model's output is then resampled to the size asked for
//!    when that differs (Lanczos, from craft-develop), and alpha, which the model does not see, is enlarged from
//!    the source and put back. An output larger than a picture may be, on the way to a size that is allowed, is
//!    resampled strip by strip as its tiles finish and never held whole.
//!
//! Faces can then be restored ([`restore_faces`]): found in the source, restored one by one by a face model, and put
//! back into the enlargement.
//!
//! A picture that was enlarged before holds its detail at a coarser scale than its pixels, which a model cannot use
//! ([`SourceDetail`]). The pipeline can shrink it to its real detail size first ([`detail_scale`] measures it) and
//! then run the model in chained passes up to the size asked for; a model that draws detail of its own takes the
//! picture as it is when the real detail is measured ([`TileRunner::shrinks_to_real_detail`]). A model whose output
//! depends on the whole tile (a normalisation) cannot be tiled exactly; its tiles are blended
//! ([`TileRunner::blends`]), and a picture that fits in one tile runs whole. A model that takes one tile size and
//! draws detail of its own (a diffusion model) runs on fixed windows that overlap by a quarter
//! ([`TileRunner::windows`]): a picture smaller than a window is padded past its edge (a narrow mirrored band, then
//! repeated) and cropped after, and the windows are blended by a Hann window kept at full weight on the picture's
//! border, so a picture that fits one window gives the same result tiled and whole. Such a model can also shift the
//! colours of whole tiles; each tile is then brought back to its input's colours first ([`TileRunner::tints_tiles`]).

#![forbid(unsafe_code)]
// No panic path in production code: malformed input reports an error (Craft house rules).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod colorize;
mod dust;
mod faces;
mod sharpen;
mod strips;
mod tint;

pub use colorize::colorize;
pub use dust::{Cleaned, remove_dust};
pub use faces::{FaceRestorer, ModelFaces, restore_faces};
pub use sharpen::sharpen;

use craft::develop::raster::Image as Plane;
use craft::develop::raster::resample::{Filter, resize};
use repixel_core::{CoreError, Dimensions, NativeScale, ScalePlan, ScaleRequest, SourceDetail};
pub use repixel_inference::TilePoll;
use repixel_inference::{Inference, ModelRun, TileJob, Tiling, UpscaleModel, UpscaleStatus};
use repixel_tiling::TileError;
pub use repixel_tiling::Windows;
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use thiserror::Error;

/// The largest tile core, in pixels per edge. Larger cores waste less on overlapping context; this keeps one
/// tile's activations within a modest GPU budget.
pub const MAX_CORE: u32 = 512;

/// How long to wait between polls of a running tile.
const POLL: Duration = Duration::from_millis(4);

/// The most model passes one enhancement runs (a 4× model reaches 64× in three).
pub const MAX_PASSES: usize = 3;

/// How much a picture may lose, in RMS grey levels, when shrunk and enlarged back for its detail to count as
/// coarser than its pixels. Sharp pictures lose 5 or more at a 1.5× shrink; an enlarged one loses under 1.5.
const DETAIL_TOLERANCE: f64 = 1.5;

/// The largest centre region [`detail_scale`] measures, per edge, to stay quick on large pictures.
const DETAIL_SAMPLE: usize = 1024;

/// The smallest picture edge [`detail_scale`] measures; a smaller picture is taken as it is.
const DETAIL_MIN: u32 = 64;

/// Runs one tile of an image-to-image model.
pub trait TileRunner: Send + Sync {
    /// The model's name when it can run, or a sentence saying why it cannot.
    fn ready(&self) -> Result<String, String>;
    /// The context, in pixels, a tile needs around the part it keeps (the model's receptive radius).
    fn context(&self) -> u32;
    /// The largest tile the model takes, in pixels, context included.
    fn max_tile_pixels(&self) -> u64;
    /// The model's enlargement factor (its output is this many times wider and taller than a tile).
    fn scale(&self) -> u32;
    /// Whether tiles must be blended: the model's output depends on more than [`TileRunner::context`] around a pixel
    /// (a normalisation over the tile), so tiles never join exactly. A picture that fits in one tile then runs whole.
    fn blends(&self) -> bool {
        false
    }
    /// Fixed square windows, for a model that takes only one tile size: the window's side and the step between
    /// windows, in input pixels. Its tiles are then blended by a Hann window, and a picture smaller than a window is
    /// padded past its edge (a narrow mirrored band, then repeated) and cropped after. `None` (the default) tiles by
    /// [`TileRunner::context`] and [`TileRunner::max_tile_pixels`].
    fn windows(&self) -> Option<Windows> {
        None
    }
    /// The scales the model runs at natively. Most have one, [`TileRunner::scale`]; for a model with several, the
    /// pipeline picks the smallest that reaches the size asked for (the largest, in chained passes, beyond it).
    fn scales(&self) -> Vec<u32> {
        vec![self.scale()]
    }
    /// The windows the model takes at `scale`, for a model with several scales; [`TileRunner::windows`] otherwise.
    fn windows_at(&self, scale: u32) -> Option<Windows> {
        let _ = scale;
        self.windows()
    }
    /// Whether a picture whose real detail is measured ([`SourceDetail::Auto`]) is shrunk to it first for this model,
    /// as for most (the default). A model that draws detail of its own (a generative one) answers `false` and takes
    /// the picture as it is: it draws from a soft picture anyway, and a shrink would chain passes that redraw its own
    /// drawing. A shrink asked for ([`SourceDetail::Shrink`]) still applies.
    fn shrinks_to_real_detail(&self) -> bool {
        true
    }
    /// Whether the model shifts the colours of a whole tile, by an amount that depends on what the tile shows. Each
    /// tile is then brought back to its input's colours before it joins the others, detail finer than about 64 output
    /// pixels kept as the model drew it. Without that, smooth areas show the tiles as rectangles of different tints.
    fn tints_tiles(&self) -> bool {
        false
    }
    /// Starts `w × h` RGB8 pixels.
    fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn RunningTile>, String>;

    /// Starts one tile with `options`; a runner that takes none starts it as [`TileRunner::start`] does.
    fn start_with(&self, rgb: Vec<u8>, w: u32, h: u32, options: &TileOptions) -> Result<Box<dyn RunningTile>, String> {
        let _ = options;
        self.start(rgb, w, h)
    }

    /// Options to carry into a file-backed run.
    fn tile_options(&self) -> TileOptions {
        TileOptions::default()
    }

    /// Keep a file-backed model unchanged until the whole image finishes.
    fn begin_run(&self) -> Result<Option<ModelRun<'_>>, String> {
        Ok(None)
    }

    /// Check resources that can change between choosing a model and starting its first tile.
    fn before_run(&self) -> Result<(), String> {
        Ok(())
    }
}

/// What one job asks of every tile it runs.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TileOptions {
    /// The General model's denoise strength, 0 to 1 (1 as published); `None` leaves the model as it is.
    pub denoise: Option<f32>,
    /// The fine-detail model's strength, 0 to 8; `None` leaves it at its default.
    pub creativity: Option<u32>,
}

/// `runner` with `options` on every tile it starts.
pub struct WithOptions<'a> {
    runner: &'a dyn TileRunner,
    options: TileOptions,
}

impl<'a> WithOptions<'a> {
    /// `runner`, starting each tile with `options`.
    pub fn new(runner: &'a dyn TileRunner, options: TileOptions) -> Self {
        WithOptions { runner, options }
    }
}

impl TileRunner for WithOptions<'_> {
    fn tile_options(&self) -> TileOptions {
        self.options
    }

    fn begin_run(&self) -> Result<Option<ModelRun<'_>>, String> {
        self.runner.begin_run()
    }

    fn ready(&self) -> Result<String, String> {
        self.runner.ready()
    }

    fn before_run(&self) -> Result<(), String> {
        self.runner.before_run()
    }

    fn context(&self) -> u32 {
        self.runner.context()
    }

    fn max_tile_pixels(&self) -> u64 {
        self.runner.max_tile_pixels()
    }

    fn scale(&self) -> u32 {
        self.runner.scale()
    }

    fn blends(&self) -> bool {
        self.runner.blends()
    }

    fn windows(&self) -> Option<Windows> {
        self.runner.windows()
    }

    fn scales(&self) -> Vec<u32> {
        self.runner.scales()
    }

    fn windows_at(&self, scale: u32) -> Option<Windows> {
        self.runner.windows_at(scale)
    }

    fn shrinks_to_real_detail(&self) -> bool {
        self.runner.shrinks_to_real_detail()
    }

    fn tints_tiles(&self) -> bool {
        self.runner.tints_tiles()
    }

    fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn RunningTile>, String> {
        self.runner.start_with(rgb, w, h, &self.options)
    }
}

/// A started tile.
pub trait RunningTile: Send {
    /// Where it stands.
    fn poll(&mut self) -> TilePoll;
    /// Asks it to stop.
    fn cancel(&self);
}

impl RunningTile for TileJob {
    fn poll(&mut self) -> TilePoll {
        TileJob::poll(self)
    }

    fn cancel(&self) {
        TileJob::cancel(self);
    }
}

/// The compression-repair model (1×) through the shared AI client, as a [`TileRunner`].
pub struct RepairTiles {
    inference: std::sync::Arc<Inference>,
}

impl RepairTiles {
    /// The repair model's tiles, run by `inference`.
    pub fn new(inference: std::sync::Arc<Inference>) -> Self {
        RepairTiles { inference }
    }
}

impl TileRunner for RepairTiles {
    fn ready(&self) -> Result<String, String> {
        match self.inference.repair_status() {
            UpscaleStatus::Ready { model, .. } => Ok(model),
            UpscaleStatus::Unavailable { reason } => Err(reason),
        }
    }

    fn context(&self) -> u32 {
        self.inference.repair_tiling().context
    }

    fn max_tile_pixels(&self) -> u64 {
        self.inference.repair_tiling().max_pixels
    }

    fn scale(&self) -> u32 {
        1
    }

    fn blends(&self) -> bool {
        self.inference.repair_tiling().blends
    }

    fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn RunningTile>, String> {
        self.inference.start_repair_tile(rgb, w, h).map(|job| Box::new(job) as Box<dyn RunningTile>).map_err(|e| e.to_string())
    }
}

/// The dust model through the shared AI client, as the [`TileRunner`] [`remove_dust`] takes.
pub struct DustTiles {
    inference: std::sync::Arc<Inference>,
}

impl DustTiles {
    /// The dust model's tiles, run by `inference`.
    pub fn new(inference: std::sync::Arc<Inference>) -> Self {
        DustTiles { inference }
    }
}

impl TileRunner for DustTiles {
    fn ready(&self) -> Result<String, String> {
        match self.inference.dust_status() {
            UpscaleStatus::Ready { model, .. } => Ok(model),
            UpscaleStatus::Unavailable { reason } => Err(reason),
        }
    }

    fn context(&self) -> u32 {
        0
    }

    fn max_tile_pixels(&self) -> u64 {
        let side = u64::from(self.inference.dust_tile());
        side * side
    }

    fn scale(&self) -> u32 {
        1
    }

    fn blends(&self) -> bool {
        true
    }

    fn windows(&self) -> Option<Windows> {
        Some(Windows::quarter_overlap(self.inference.dust_tile()))
    }

    fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn RunningTile>, String> {
        self.inference.start_dust_tile(rgb, w, h).map(|job| Box::new(job) as Box<dyn RunningTile>).map_err(|e| e.to_string())
    }
}

/// The dust model through the shared AI client, told to draw in colour: the [`TileRunner`] [`colorize`] takes.
pub struct ColorTiles {
    inference: std::sync::Arc<Inference>,
}

impl ColorTiles {
    /// The model's one tile in colour, run by `inference`.
    pub fn new(inference: std::sync::Arc<Inference>) -> Self {
        ColorTiles { inference }
    }
}

impl TileRunner for ColorTiles {
    fn ready(&self) -> Result<String, String> {
        match self.inference.dust_status() {
            UpscaleStatus::Ready { model, .. } => Ok(model),
            UpscaleStatus::Unavailable { reason } => Err(reason),
        }
    }

    fn context(&self) -> u32 {
        0
    }

    fn max_tile_pixels(&self) -> u64 {
        let side = u64::from(self.inference.dust_tile());
        side * side
    }

    fn scale(&self) -> u32 {
        1
    }

    fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn RunningTile>, String> {
        self.inference.start_colorize_tile(rgb, w, h).map(|job| Box::new(job) as Box<dyn RunningTile>).map_err(|e| e.to_string())
    }
}

/// One of RePixel's models through the shared AI client, as a [`TileRunner`].
pub struct ModelTiles {
    inference: std::sync::Arc<Inference>,
    model: UpscaleModel,
}

impl ModelTiles {
    /// `model`'s tiles, run by `inference`.
    pub fn new(inference: std::sync::Arc<Inference>, model: UpscaleModel) -> Self {
        ModelTiles { inference, model }
    }
}

impl TileRunner for ModelTiles {
    fn begin_run(&self) -> Result<Option<ModelRun<'_>>, String> {
        self.inference.begin_run(self.model).map(Some)
    }

    fn ready(&self) -> Result<String, String> {
        match self.inference.status(self.model) {
            UpscaleStatus::Ready { model, .. } => Ok(model),
            UpscaleStatus::Unavailable { reason } => Err(reason),
        }
    }

    fn before_run(&self) -> Result<(), String> {
        self.inference.before_run(self.model)
    }

    fn context(&self) -> u32 {
        self.inference.tiling(self.model).context
    }

    fn max_tile_pixels(&self) -> u64 {
        self.inference.tiling(self.model).max_pixels
    }

    fn scale(&self) -> u32 {
        self.inference.native_scale(self.model)
    }

    fn blends(&self) -> bool {
        self.inference.tiling(self.model).blends
    }

    fn windows(&self) -> Option<Windows> {
        self.windows_at(self.scale())
    }

    fn scales(&self) -> Vec<u32> {
        self.inference.native_scales(self.model)
    }

    fn windows_at(&self, scale: u32) -> Option<Windows> {
        self.inference.windows(self.model, scale).map(Windows::quarter_overlap)
    }

    /// The fine-detail model draws detail of its own: it takes a picture as it is unless a shrink is asked for.
    fn shrinks_to_real_detail(&self) -> bool {
        !self.model.is_fine_detail()
    }

    /// The fine-detail model does, up to tens of levels on a plain, blurred background.
    fn tints_tiles(&self) -> bool {
        self.model.is_fine_detail()
    }

    fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn RunningTile>, String> {
        self.start_with(rgb, w, h, &TileOptions::default())
    }

    fn start_with(&self, rgb: Vec<u8>, w: u32, h: u32, options: &TileOptions) -> Result<Box<dyn RunningTile>, String> {
        self.inference
            .start_tile_with(self.model, rgb, w, h, options.denoise, options.creativity)
            .map(|job| Box::new(job) as Box<dyn RunningTile>)
            .map_err(|e| e.to_string())
    }
}

/// A runner with several native scales held at one of them for a run: its scale, windows and tiles are that
/// scale's (a fixed-window model's tile size says the scale).
struct AtScale<'a> {
    run: Option<&'a ModelRun<'a>>,
    runner: &'a dyn TileRunner,
    scale: u32,
}

impl TileRunner for AtScale<'_> {
    fn ready(&self) -> Result<String, String> {
        self.runner.ready()
    }

    fn before_run(&self) -> Result<(), String> {
        self.runner.before_run()
    }

    fn context(&self) -> u32 {
        self.runner.context()
    }

    fn max_tile_pixels(&self) -> u64 {
        self.runner.max_tile_pixels()
    }

    fn scale(&self) -> u32 {
        self.scale
    }

    fn blends(&self) -> bool {
        self.runner.blends()
    }

    fn windows(&self) -> Option<Windows> {
        self.runner.windows_at(self.scale)
    }

    fn scales(&self) -> Vec<u32> {
        vec![self.scale]
    }

    fn windows_at(&self, scale: u32) -> Option<Windows> {
        self.runner.windows_at(scale)
    }

    fn shrinks_to_real_detail(&self) -> bool {
        self.runner.shrinks_to_real_detail()
    }

    fn tints_tiles(&self) -> bool {
        self.runner.tints_tiles()
    }

    fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn RunningTile>, String> {
        if self.run.is_none() {
            return self.runner.start(rgb, w, h);
        }
        self.start_with(rgb, w, h, &self.runner.tile_options())
    }

    fn start_with(&self, rgb: Vec<u8>, w: u32, h: u32, options: &TileOptions) -> Result<Box<dyn RunningTile>, String> {
        let Some(run) = self.run else { return self.runner.start_with(rgb, w, h, options) };
        run.start_tile_with(rgb, w, h, options.denoise, options.creativity).map(|job| Box::new(job) as Box<dyn RunningTile>).map_err(|e| e.to_string())
    }
}

/// Of `scales`, the smallest that takes `start` to at least `target` in one pass; the largest when none does
/// (chained passes then reach it).
fn pick_scale(scales: &[u32], start: (u32, u32), target: (u32, u32)) -> u32 {
    let need = (f64::from(target.0) / f64::from(start.0.max(1))).max(f64::from(target.1) / f64::from(start.1.max(1)));
    let mut sorted = scales.to_vec();
    sorted.sort_unstable();
    sorted.iter().copied().find(|&s| f64::from(s) >= need - 1e-9).or_else(|| sorted.last().copied()).unwrap_or(1)
}

/// A picture to enlarge: interleaved RGBA8, sRGB.
#[derive(Debug, Clone, Copy)]
pub struct Picture<'a> {
    pub dimensions: Dimensions,
    pub rgba: &'a [u8],
}

/// The enlarged picture.
#[derive(Debug, Clone, PartialEq)]
pub struct Enhanced {
    /// Its size: the plan's target.
    pub dimensions: Dimensions,
    /// Interleaved RGBA8, sRGB.
    pub rgba: Vec<u8>,
    /// How the size asked for was reached.
    pub plan: ScalePlan,
    /// The model's name.
    pub model: String,
    /// How many tiles ran, over every pass.
    pub tiles: u32,
    /// How many times the picture was shrunk to its real detail first (1: not shrunk).
    pub detail: u32,
    /// How many model passes ran.
    pub passes: u32,
}

/// Why a picture was not enlarged.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EnhanceError {
    /// No model can run; the runner's reason.
    #[error("{0}")]
    NotReady(String),
    /// Stopped on request.
    #[error("cancelled")]
    Cancelled,
    /// The model failed or gave something unusable.
    #[error("the model failed: {0}")]
    Model(String),
    /// The picture or the request is not valid.
    #[error("{0}")]
    Invalid(String),
}

impl From<CoreError> for EnhanceError {
    fn from(e: CoreError) -> Self {
        EnhanceError::Invalid(e.to_string())
    }
}

impl From<TileError> for EnhanceError {
    fn from(e: TileError) -> Self {
        EnhanceError::Invalid(e.to_string())
    }
}

/// Enlarges `picture` to the size `request` gives it, starting from the detail `detail` says the picture holds.
/// `progress(done, total)` is called with tiles done over every pass, first with none; `cancel` is read before each
/// tile and while one runs.
pub fn upscale(
    runner: &dyn TileRunner,
    picture: Picture<'_>,
    request: ScaleRequest,
    detail: SourceDetail,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(u32, u32),
) -> Result<Enhanced, EnhanceError> {
    let model = runner.ready().map_err(EnhanceError::NotReady)?;
    let run = runner.begin_run().map_err(EnhanceError::NotReady)?;
    // A request the source cannot take is refused before any model work.
    let Run { plan, detail: k, passes: Passes { sizes, plans } } = plan_run(runner, picture, request, detail)?;
    let (w, h) = (picture.dimensions.width(), picture.dimensions.height());
    let (tw, th) = (plan.target.width(), plan.target.height());
    let scale = plan.native.get();
    let at = AtScale { runner, scale, run: run.as_ref() };
    let runner: &dyn TileRunner = &at;
    let total = u32::try_from(plans.iter().map(|p| p.tiles.len()).sum::<usize>()).map_err(|_| EnhanceError::Invalid("too many tiles".to_owned()))?;
    // Asked last, just before the first tile: what it reads (free graphics-card memory) is the state now.
    runner.before_run().map_err(EnhanceError::NotReady)?;
    let mut counter = Counter { done: 0, total, report: progress };
    (counter.report)(0, total);
    let mut current: Vec<u8> = picture.rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
    let mut size = (w, h);
    // What each pass's output is resampled to: the next pass's input, and the size asked for after the last.
    let next = sizes.iter().copied().skip(1).chain([(tw, th)]);
    for ((&(pw, ph), pass_plan), to) in sizes.iter().zip(&plans).zip(next) {
        if size != (pw, ph) {
            current = resample(&current, 3, (size.0 as usize, size.1 as usize), (pw as usize, ph as usize), Filter::Lanczos3);
        }
        let pass = Pass { rgb: &current, size: (pw, ph), plan: pass_plan };
        (current, size) = if strips::oversized((pw, ph), scale) {
            (strips::run_pass(runner, pass, to, &mut counter, cancel)?, to)
        } else {
            (run_pass(runner, pass, &mut counter, cancel)?, (pw * scale, ph * scale))
        };
    }
    if let Some(run) = &run {
        run.check().map_err(EnhanceError::Model)?;
    }
    let rgb = if size == (tw, th) { current } else { resample(&current, 3, (size.0 as usize, size.1 as usize), (tw as usize, th as usize), Filter::Lanczos3) };
    let alpha = translucent(picture.rgba).then(|| {
        let source: Vec<u8> = picture.rgba.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
        resample(&source, 1, (w as usize, h as usize), (tw as usize, th as usize), Filter::Mitchell)
    });
    let rgba = match alpha {
        Some(alpha) => rgb.as_chunks::<3>().0.iter().zip(&alpha).flat_map(|(p, a)| [p[0], p[1], p[2], *a]).collect(),
        None => rgb.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
    };
    let passes = u32::try_from(sizes.len()).unwrap_or(u32::MAX);
    Ok(Enhanced { dimensions: plan.target, rgba, plan, model, tiles: total, detail: k, passes })
}

/// Refuses what [`upscale`] would refuse before its first tile: a size that is not allowed, or one that needs more
/// memory than this computer has. For a caller with other work to do on the picture first.
pub fn check(runner: &dyn TileRunner, picture: Picture<'_>, request: ScaleRequest, detail: SourceDetail) -> Result<(), EnhanceError> {
    plan_run(runner, picture, request, detail).map(drop)
}

/// How [`upscale`] makes a picture, worked out before its first tile.
struct Run {
    plan: ScalePlan,
    /// How many times the picture is shrunk to its real detail first.
    detail: u32,
    passes: Passes,
}

fn plan_run(runner: &dyn TileRunner, picture: Picture<'_>, request: ScaleRequest, detail: SourceDetail) -> Result<Run, EnhanceError> {
    let (w, h) = (picture.dimensions.width(), picture.dimensions.height());
    if picture.rgba.len() != repixel_tiling::buffer_len(w, h, 4)? {
        return Err(EnhanceError::Invalid(format!("{} bytes of pixels for a {} picture", picture.rgba.len(), picture.dimensions)));
    }
    let target = request.target_for(picture.dimensions)?;
    detail.validate()?;
    if runner.scales().iter().any(|s| !(1..=8).contains(s)) {
        return Err(EnhanceError::Model(format!("a model scale of {:?}", runner.scales())));
    }
    let k = match detail {
        SourceDetail::Auto if runner.shrinks_to_real_detail() => detail_scale(picture.rgba, w, h),
        SourceDetail::Auto | SourceDetail::Full => 1,
        SourceDetail::Shrink { factor } => factor,
    };
    let start = (w.div_ceil(k).max(1), h.div_ceil(k).max(1));
    let to = (target.width(), target.height());
    let at = AtScale { runner, run: None, scale: pick_scale(&runner.scales(), start, to) };
    let plan = ScalePlan::new(picture.dimensions, request, NativeScale::new(at.scale)?)?;
    let passes = plan_passes(&at, start, to)?;
    if let Some(strips) = strips::memory(&at, &passes, to) {
        // The source is held throughout, and at the end the result twice, without and with its alpha.
        let need = picture.dimensions.pixels() * 4 + strips.max(target.pixels() * 7);
        fits(need, repixel_inference::computer_memory(), target)?;
    }
    Ok(Run { plan, detail: k, passes })
}

/// Refuses a run that holds at least `need` bytes on a computer with less memory; an unknown memory refuses nothing.
fn fits(need: u64, memory: Option<u64>, target: Dimensions) -> Result<(), EnhanceError> {
    let gb = |bytes: u64| bytes as f64 / f64::from(1u32 << 30);
    match memory {
        Some(memory) if memory < need => {
            Err(EnhanceError::Invalid(format!("making {target} needs at least {:.1} GB of memory, and this computer has {:.1} GB", gb(need), gb(memory))))
        }
        _ => Ok(()),
    }
}

/// Each pass's input size and how it is cut, from `start` to `target` with `runner` at its one scale.
struct Passes {
    sizes: Vec<(u32, u32)>,
    plans: Vec<PassPlan>,
}

fn plan_passes(runner: &dyn TileRunner, start: (u32, u32), target: (u32, u32)) -> Result<Passes, EnhanceError> {
    let sizes = passes(start, target, runner.scale());
    let plans = sizes.iter().map(|&size| plan_pass(runner, size)).collect::<Result<Vec<_>, _>>()?;
    Ok(Passes { sizes, plans })
}

/// What a run would do, worked out before it starts: the native scale `runner` would run at, how many passes and how
/// many tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Workload {
    pub scale: u32,
    pub passes: u32,
    pub tiles: u32,
}

/// The [`Workload`] of enlarging a `source`-sized picture to `request` with `detail` as [`upscale`] takes it. A
/// picture whose real detail is measured ([`SourceDetail::Auto`]) is counted at the shrink that makes the most work
/// (the most tiles, then passes) of those the measure can find, none included, since its pixels are not read here:
/// a shrink can add a pass and tiles as well as take them away. A model that takes such a picture as it is
/// ([`TileRunner::shrinks_to_real_detail`]) is counted at its size.
pub fn workload(runner: &dyn TileRunner, source: Dimensions, request: ScaleRequest, detail: SourceDetail) -> Result<Workload, EnhanceError> {
    detail.validate()?;
    let measurable = source.width() >= DETAIL_MIN && source.height() >= DETAIL_MIN;
    let shrinks = match detail {
        SourceDetail::Auto if runner.shrinks_to_real_detail() && measurable => 1..=repixel_core::MAX_SHRINK,
        SourceDetail::Auto | SourceDetail::Full => 1..=1,
        SourceDetail::Shrink { factor } => factor..=factor,
    };
    let mut most: Option<Workload> = None;
    for k in shrinks {
        let work = workload_at(runner, source, request, k)?;
        if most.is_none_or(|m| (work.tiles, work.passes) > (m.tiles, m.passes)) {
            most = Some(work);
        }
    }
    most.ok_or_else(|| EnhanceError::Invalid("no real-detail shrink to count".to_owned()))
}

/// The [`Workload`] of enlarging a `source`-sized picture to `request` from one `k`th of its size.
fn workload_at(runner: &dyn TileRunner, source: Dimensions, request: ScaleRequest, k: u32) -> Result<Workload, EnhanceError> {
    let target = request.target_for(source)?;
    let k = k.max(1);
    let start = (source.width().div_ceil(k).max(1), source.height().div_ceil(k).max(1));
    let (tw, th) = (target.width(), target.height());
    let at = AtScale { runner, run: None, scale: pick_scale(&runner.scales(), start, (tw, th)) };
    let Passes { sizes, plans } = plan_passes(&at, start, (tw, th))?;
    let tiles = u32::try_from(plans.iter().map(|p| p.tiles.len()).sum::<usize>()).map_err(|_| EnhanceError::Invalid("too many tiles".to_owned()))?;
    Ok(Workload { scale: at.scale, passes: u32::try_from(sizes.len()).unwrap_or(u32::MAX), tiles })
}

/// The input size of each model pass: the first at the picture's real detail size, more while one more full pass
/// would still fall short of the target, the last shrunk so its output just reaches the target. A picture whose
/// first pass reaches the target runs once, then is resampled to it. Every one is within the [`Dimensions`] limits when
/// `start` and `target` are, since it is held whole.
fn passes(start: (u32, u32), target: (u32, u32), scale: u32) -> Vec<(u32, u32)> {
    let mut sizes = vec![start];
    let mut current = start;
    if scale < 2 {
        return sizes;
    }
    while (current.0 * scale < target.0 || current.1 * scale < target.1) && sizes.len() < MAX_PASSES {
        let out = (current.0 * scale, current.1 * scale);
        let reaches = out.0.saturating_mul(scale) >= target.0 && out.1.saturating_mul(scale) >= target.1;
        let next = if reaches {
            (target.0.div_ceil(scale).min(out.0), target.1.div_ceil(scale).min(out.1))
        } else if Dimensions::new(out.0, out.1).is_ok() {
            out
        } else {
            // Far along one edge and short on the other: the first is brought back to the target.
            (out.0.min(target.0), out.1.min(target.1))
        };
        sizes.push(next);
        current = next;
    }
    sizes
}

/// The tile window: for a model that tiles exactly, a core of at most [`MAX_CORE`] with its context around it; for
/// one whose tiles are blended, the largest tile it takes, so most pictures run whole.
/// Runs a 1× restoring model (compression repair) over `picture`, tile by tile, and blends its result with the
/// picture at `strength` (0 to 1; 0 leaves it as it is). Alpha is kept. Returns the repaired RGBA8 pixels at the
/// picture's size.
pub fn repair(
    runner: &dyn TileRunner,
    picture: Picture<'_>,
    strength: f32,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(u32, u32),
) -> Result<Vec<u8>, EnhanceError> {
    runner.ready().map_err(EnhanceError::NotReady)?;
    let (w, h) = (picture.dimensions.width(), picture.dimensions.height());
    if picture.rgba.len() != repixel_tiling::buffer_len(w, h, 4)? {
        return Err(EnhanceError::Invalid(format!("{} bytes of pixels for a {} picture", picture.rgba.len(), picture.dimensions)));
    }
    if runner.scale() != 1 {
        return Err(EnhanceError::Model(format!("a repair model must keep the size, not scale by {}", runner.scale())));
    }
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 0.0 {
        return Ok(picture.rgba.to_vec());
    }
    let plan = plan_pass(runner, (w, h))?;
    let total = u32::try_from(plan.tiles.len()).map_err(|_| EnhanceError::Invalid("too many tiles".to_owned()))?;
    let mut counter = Counter { done: 0, total, report: progress };
    (counter.report)(0, total);
    let rgb: Vec<u8> = picture.rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
    let cleaned = run_pass(runner, Pass { rgb: &rgb, size: (w, h), plan: &plan }, &mut counter, cancel)?;
    let mix = |original: u8, repaired: u8| (strength * f32::from(repaired) + (1.0 - strength) * f32::from(original)).round().clamp(0.0, 255.0) as u8;
    Ok(picture
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cleaned.as_chunks::<3>().0)
        .flat_map(|(p, q)| [mix(p[0], q[0]), mix(p[1], q[1]), mix(p[2], q[2]), p[3]])
        .collect())
}

fn tile_window(runner: &dyn TileRunner, context: u32) -> Result<u32, EnhanceError> {
    if runner.blends() {
        return Tiling { context, max_pixels: runner.max_tile_pixels(), blends: true }
            .usable_edge()
            .ok_or_else(|| EnhanceError::Invalid("the model's tiles are too small for their overlap".to_owned()));
    }
    Ok(tile_core(runner.max_tile_pixels(), context)? + 2 * context)
}

/// How one pass is cut: its tiles, over the picture padded to `padded` (the picture's own size unless the model takes
/// whole windows larger than it).
struct PassPlan {
    context: u32,
    tiles: Vec<repixel_tiling::Tile>,
    padded: (u32, u32),
}

/// The tiles for a pass over a picture of `size`: fixed windows over the picture padded to at least one window for a
/// model that takes them, otherwise cores with their context.
fn plan_pass(runner: &dyn TileRunner, size: (u32, u32)) -> Result<PassPlan, EnhanceError> {
    match runner.windows() {
        Some(windows) => {
            let padded = (size.0.max(windows.side), size.1.max(windows.side));
            Ok(PassPlan { tiles: repixel_tiling::plan_windows(padded.0, padded.1, windows)?, padded, context: 0 })
        }
        None => {
            let context = runner.context();
            let tiles = repixel_tiling::plan_uniform(size.0, size.1, tile_window(runner, context)?, context)?;
            Ok(PassPlan { tiles, padded: size, context })
        }
    }
}

/// One pass's input: RGB8 pixels of `size`, and how to cut them.
struct Pass<'a> {
    rgb: &'a [u8],
    size: (u32, u32),
    plan: &'a PassPlan,
}

/// Tiles done over every pass, and where to report them.
struct Counter<'a> {
    done: u32,
    total: u32,
    report: &'a mut dyn FnMut(u32, u32),
}

impl Counter<'_> {
    /// One more tile is done.
    fn tile(&mut self) {
        self.done += 1;
        (self.report)(self.done, self.total);
    }
}

/// A pass's pixels, padded as its plan says.
fn padded<'a>(pass: &Pass<'a>) -> Result<Cow<'a, [u8]>, EnhanceError> {
    let ((sw, sh), (w, h)) = (pass.size, pass.plan.padded);
    if (w, h) == (sw, sh) {
        return Ok(Cow::Borrowed(pass.rgb));
    }
    Ok(Cow::Owned(repixel_tiling::pad_edges(pass.rgb, sw, sh, 3, w, h)?.0))
}

/// The model's output for one tile of the `w × h` picture `rgb`, at the model's scale.
fn run_tile(runner: &dyn TileRunner, rgb: &[u8], (w, h): (u32, u32), tile: &repixel_tiling::Tile, cancel: &AtomicBool) -> Result<Vec<u8>, EnhanceError> {
    if cancel.load(Ordering::Acquire) {
        return Err(EnhanceError::Cancelled);
    }
    let scale = runner.scale();
    let input = repixel_tiling::extract(rgb, w, h, 3, tile.input)?;
    let tones = runner.tints_tiles().then(|| tint::Tones::of(&input, tile.input.w, tile.input.h, scale));
    let job = runner.start(input, tile.input.w, tile.input.h).map_err(EnhanceError::Model)?;
    let (mut out, ow, oh) = finish(job, cancel)?;
    if tile_scale(tile.input.w, tile.input.h, ow, oh)? != scale {
        return Err(EnhanceError::Model(format!("the model said {scale}× and gave {}×", ow / tile.input.w.max(1))));
    }
    if let Some(tones) = tones {
        tones.restore(&mut out)?;
    }
    Ok(out)
}

/// One model pass, tile by tile; returns the output at the model's scale.
fn run_pass(runner: &dyn TileRunner, pass: Pass<'_>, counter: &mut Counter<'_>, cancel: &AtomicBool) -> Result<Vec<u8>, EnhanceError> {
    let (sw, sh) = pass.size;
    let (w, h) = pass.plan.padded;
    let rgb = padded(&pass)?;
    let scale = runner.scale();
    let windowed = runner.windows().is_some();
    let (rw, rh) = (w.checked_mul(scale).ok_or(TileError::TooLarge)?, h.checked_mul(scale).ok_or(TileError::TooLarge)?);
    let mut blend = if windowed || runner.blends() { Some(repixel_tiling::Blend::new(rw, rh, 3)?) } else { None };
    let mut result = if blend.is_none() { vec![0u8; repixel_tiling::buffer_len(rw, rh, 3)?] } else { Vec::new() };
    for tile in &pass.plan.tiles {
        let out = run_tile(runner, &rgb, (w, h), tile, cancel)?;
        match blend.as_mut() {
            Some(blend) if windowed => blend.add_hann(tile, scale, (w, h), &out)?,
            Some(blend) => blend.add(tile, scale, pass.plan.context, (w, h), &out)?,
            None => repixel_tiling::place(&mut result, w, h, 3, scale, tile, &out)?,
        }
        counter.tile();
    }
    let out = blend.map_or(result, repixel_tiling::Blend::finish);
    if (w, h) == (sw, sh) {
        return Ok(out);
    }
    // The padding's output is cut away.
    Ok(repixel_tiling::extract(&out, rw, rh, 3, repixel_tiling::Rect { x: 0, y: 0, w: sw * scale, h: sh * scale })?)
}

/// How many times larger a picture is than the detail it holds: 1 for a sharp picture, up to
/// [`repixel_core::MAX_SHRINK`] for one that was enlarged before. Shrinking by k and enlarging back loses almost
/// nothing (under [`DETAIL_TOLERANCE`] grey levels, RMS) from a picture with no detail finer than k pixels; the answer
/// is the largest k from 2 that does, or 1 when even halving loses more. Measured on the centre region's luminance.
pub fn detail_scale(rgba: &[u8], width: u32, height: u32) -> u32 {
    let (w, h) = (width as usize, height as usize);
    if width < DETAIL_MIN || height < DETAIL_MIN || rgba.len() != w * h * 4 {
        return 1;
    }
    let (sw, sh) = (w.min(DETAIL_SAMPLE), h.min(DETAIL_SAMPLE));
    let (x0, y0) = ((w - sw) / 2, (h - sh) / 2);
    let mut luma = Vec::with_capacity(sw * sh);
    for y in y0..y0 + sh {
        let row = rgba.get((y * w + x0) * 4..(y * w + x0 + sw) * 4).unwrap_or_default();
        luma.extend(row.as_chunks::<4>().0.iter().map(|p| 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])));
    }
    let plane = Plane { width: sw, height: sh, data: luma };
    let loss = |k: u32| -> f64 {
        let small = resize(&plane, sw.div_ceil(k as usize), sh.div_ceil(k as usize), Filter::Lanczos3);
        let back = resize(&small, sw, sh, Filter::Lanczos3);
        let m = 8.min(sw / 4).min(sh / 4);
        let (mut sum, mut n) = (0.0f64, 0usize);
        for y in m..sh - m {
            let (a, b) = (back.data.get(y * sw + m..y * sw + sw - m), plane.data.get(y * sw + m..y * sw + sw - m));
            for (p, q) in a.unwrap_or_default().iter().zip(b.unwrap_or_default()) {
                let d = f64::from(p - q);
                sum += d * d;
                n += 1;
            }
        }
        (sum / n.max(1) as f64).sqrt()
    };
    (2..=repixel_core::MAX_SHRINK).take_while(|&k| loss(k) <= DETAIL_TOLERANCE).last().unwrap_or(1)
}

/// The tile core edge for a model taking `max_pixels` with `context` around each core.
fn tile_core(max_pixels: u64, context: u32) -> Result<u32, EnhanceError> {
    let edge = Tiling { context, max_pixels, blends: false }
        .usable_edge()
        .ok_or_else(|| EnhanceError::Invalid("the model's tiles are too small for its own context".to_owned()))?;
    Ok((edge - 2 * context).min(MAX_CORE))
}

/// Waits for a tile, cancelling it when asked.
fn finish(mut job: Box<dyn RunningTile>, cancel: &AtomicBool) -> Result<(Vec<u8>, u32, u32), EnhanceError> {
    loop {
        if cancel.load(Ordering::Acquire) {
            job.cancel();
            return Err(EnhanceError::Cancelled);
        }
        match job.poll() {
            TilePoll::Running(_) => std::thread::sleep(POLL),
            TilePoll::Done { rgb, width, height } => return Ok((rgb, width, height)),
            TilePoll::Failed(e) => return Err(EnhanceError::Model(e)),
            TilePoll::Cancelled => return Err(EnhanceError::Cancelled),
        }
    }
}

/// The whole-number scale between a tile and the model's output for it.
fn tile_scale(w: u32, h: u32, ow: u32, oh: u32) -> Result<u32, EnhanceError> {
    let s = ow.checked_div(w).unwrap_or(0);
    if s == 0 || s > 8 || ow != w * s || oh != h.saturating_mul(s) {
        return Err(EnhanceError::Model(format!("a {w}×{h} tile came back {ow}×{oh}")));
    }
    Ok(s)
}

/// Whether any pixel is less than opaque.
fn translucent(rgba: &[u8]) -> bool {
    rgba.as_chunks::<4>().0.iter().any(|p| p[3] != 255)
}

/// Resamples interleaved 8-bit `channels` from `from` to `to`, one channel at a time (so only one channel's floats
/// are held at once).
fn resample(src: &[u8], channels: usize, from: (usize, usize), to: (usize, usize), filter: Filter) -> Vec<u8> {
    let mut out = vec![0u8; to.0 * to.1 * channels];
    for c in 0..channels {
        let plane = Plane { width: from.0, height: from.1, data: src.iter().skip(c).step_by(channels).map(|&v| f32::from(v)).collect() };
        let resized = resize(&plane, to.0, to.1, filter);
        for (pixel, v) in out.chunks_exact_mut(channels).zip(resized.data) {
            if let Some(slot) = pixel.get_mut(c) {
                *slot = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_cores_leave_room_for_context_and_refuse_too_little() {
        let core = tile_core(1024 * 1024, 34).unwrap();
        assert!(u64::from(core + 68).pow(2) <= 1024 * 1024);
        assert!(tile_core(40 * 40, 20).is_err());
    }

    #[test]
    fn passes_start_at_the_real_detail_and_end_at_the_target() {
        assert_eq!(passes((100, 80), (400, 320), 4), vec![(100, 80)], "a sharp picture at 4×: one pass");
        assert_eq!(passes((100, 80), (200, 160), 4), vec![(100, 80)], "2×: one pass, then resampled down");
        assert_eq!(passes((156, 156), (2496, 2496), 4), vec![(156, 156), (624, 624)], "shrunk 4×, asked 4×: two full passes");
        assert_eq!(passes((100, 80), (800, 640), 4), vec![(100, 80), (200, 160)], "8×: the second pass starts from a shrunk first output");
        assert_eq!(passes((156, 156), (624, 624), 4), vec![(156, 156)], "restored at its own size: one pass");
        assert!(passes((10, 10), (100_000, 100_000), 4).len() <= MAX_PASSES);
        // A pass's input is held whole, so it stays within the limits, however much the shape changes.
        for (start, target) in [((17_000, 10), (9_000, 900)), ((65_535, 1_000), (100, 65_535)), ((1, 65_535), (65_535, 15_000))] {
            let sizes = passes(start, target, 4);
            assert!(sizes.iter().all(|&(w, h)| Dimensions::new(w, h).is_ok()), "{start:?} to {target:?}: {sizes:?}");
        }
    }

    #[test]
    fn outputs_of_the_wrong_shape_are_refused() {
        assert_eq!(tile_scale(10, 5, 40, 20), Ok(4));
        assert!(tile_scale(10, 5, 40, 21).is_err());
        assert!(tile_scale(10, 5, 5, 2).is_err());
    }
}
