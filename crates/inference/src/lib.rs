//! RePixel's inference adapter (L2) over the shared Craft AI layer.
//!
//! RePixel keeps no model registry, downloader or provider framework of its own: those belong to
//! `craft-ai-integrations` (the client, the engines, the catalogue and the shared model storage). This crate holds
//! the [`AiClient`], declares the role RePixel asks it for — upscaling an image, capability `image.upscale` — and
//! turns the client's answers into RePixel's terms.
//!
//! The client is built with the Candle engine registered, running `repixel-upscale-candle`'s Real-ESRGAN runner.
//! [`Inference::install_upscaler`] makes a weights file the model the role uses (through the shared `ToolDesk`,
//! as the launcher would), and [`Inference::start_tile`] runs one tile as a job of the shared client, which loads
//! the model once, runs it on a worker thread and reports progress and cancellation.

#![forbid(unsafe_code)]
// No panic path in production code: malformed input reports an error (Craft house rules).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod card;
mod chosen;
mod download;
mod faces;
mod facts;
mod feature;
mod folder;
mod reach;
mod room;
mod tile;

pub use card::Card;
pub use download::{Download, Downloadable, Downloaded, Terms, download_room, download_terms};
pub use faces::FacesInstalled;
pub use facts::{ModelFacts, ModelPart, model_facts};
pub use feature::{
    ART_FILE, ART_LABEL, ART_WEIGHTS_FILE, FACE_DETECTOR_FILE, FACE_FILE, FACE_FOLDER, FACE_WEIGHTS_FILE, REPAIR_FILE, REPAIR_LABEL, SOURCE_BYTES, SOURCE_FILE,
    SOURCE_SHA256, TEXT_FILE, TEXT_LABEL, TEXT_WEIGHTS_FILE, WEB_PHOTO_BYTES, WEB_PHOTO_FILE, WEB_PHOTO_SHA256, WEIGHTS_FILE, WEIGHTS_FOLDER, art_feature,
    face_feature, repair_feature, text_feature, upscale_feature, web_photo_feature,
};
pub use feature::{DUST_LABEL, FINE_DETAIL_LABEL, FINE_DETAIL_LIGHT_REVISION, FINE_DETAIL_Q8_BYTES, FINE_DETAIL_REVISION, dust_feature, fine_detail_feature};
pub use folder::{InstalledElsewhere, ModelsFolder};
pub use repixel_core::{FineDetailVersion, UpscaleModel};
pub use room::{FINE_DETAIL_LIGHT_MIN_PC_MEMORY, FINE_DETAIL_MIN_CARD_MEMORY, FINE_DETAIL_MIN_MEMORY, Room, UnreadCard, computer_memory, reported_gib};
pub use tile::{TileJob, TilePoll};

pub use craft_ai_client::RoleStatus;
use craft_ai_client::{AiClient, EngineRegistry, LocalEnabled, LocalRoute, Plan, ProviderFactory, ToolDesk};
use craft_ai_core::{AppId, Binding, CapabilityId, ConsentLedger, InputRole, Payload, Request, Role, RoleId};
use craft_ai_features::Feature;
use craft_ai_native::secrets::EnvStore;
use craft_ai_native::shared::SharedStore;
use repixel_upscale_burn::PhotoLayout;
use repixel_upscale_diffusion::Edit;
use room::Large;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard};
use thiserror::Error;

/// The id RePixel uses with the shared AI layer (`[a-z0-9-]`, also the agents' app id).
pub const APP_ID: &str = "repixel";

/// The role id of image upscaling in RePixel (the General model).
pub const UPSCALE_ROLE: &str = "upscale-image";

/// The role id of the web-photo model.
pub const WEB_PHOTO_ROLE: &str = "upscale-web-photo";
/// The role id of the photo model. Its own id since the model behind it changed (Real-ESRGAN x4plus before), so a
/// tool chosen for the earlier model does not answer for it.
pub const PHOTO_ROLE: &str = "upscale-photo-dat";
/// The role id of the photo model's faster version (Real-ESRGAN x4plus; the photo model's own id before).
pub const PHOTO_FAST_ROLE: &str = "upscale-photo";
/// The role id of the art model.
pub const ART_ROLE: &str = "upscale-art";
/// The role id of the text model.
pub const TEXT_ROLE: &str = "upscale-text";
/// The role id of compression repair.
pub const REPAIR_ROLE: &str = "repair-compression";
/// The role id of removing dust and scratches.
pub const DUST_ROLE: &str = "remove-dust";

/// The role id of face restoration.
pub const FACE_ROLE: &str = "restore-faces";
/// The fine-detail tool's role: a generative model that draws new detail while enlarging (Kandinsky ImageSR 2.0).
pub const FINE_DETAIL_ROLE: &str = "upscale-fine-detail";
/// The role of the fine-detail tool's light version (Kandinsky ImageSR 2.0 Flash).
pub const FINE_DETAIL_LIGHT_ROLE: &str = "upscale-fine-detail-light";
/// The fine-detail model's output tile side, in pixels.
const FINE_DETAIL_TILE: u32 = 1024;

/// The side of the aligned face the face tool takes and gives.
pub const FACE_SIDE: u32 = repixel_upscale_burn::FACE_SIDE as u32;

/// The well-known capability the upscale role asks for (craft-ai-core `capability::WELL_KNOWN`).
pub const UPSCALE_CAPABILITY: &str = "image.upscale";

/// The largest tile the runner takes, in pixels (core and context together).
pub const MAX_TILE_PIXELS: u64 = repixel_upscale_candle::MAX_INPUT_PIXELS;

/// Why the AI layer could not be set up or a model installed.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum InferenceError {
    /// The shared AI layer refused a value or its store could not be opened.
    #[error("the shared AI layer could not be set up: {0}")]
    Setup(String),
    /// A model file could not be installed.
    #[error("the model could not be installed: {0}")]
    Install(String),
    /// The model's files did not all arrive from their publishers, or the files chosen by hand are not all it needs.
    #[error("{0}")]
    Files(repixel_core::DownloadProblem),
    /// A tile could not be started.
    #[error("{0}")]
    Run(String),
}

/// Whether RePixel can upscale right now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpscaleStatus {
    /// A model is bound and can run; `model` is its label for display.
    Ready { connection: String, model: String },
    /// It cannot, with a sentence the interface can show as it is.
    Unavailable { reason: String },
}

/// How a model's tiles are cut (see [`Inference::tiling`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tiling {
    /// Pixels of context around each tile's kept part (exact models) or the overlap tiles fade across (blended).
    pub context: u32,
    /// The largest tile, in pixels, context included.
    pub max_pixels: u64,
    /// Whether tiles are blended rather than joined exactly.
    pub blends: bool,
}

impl Tiling {
    /// Leave enough pixels between the two margins to make progress across the image.
    pub fn usable_edge(self) -> Option<u32> {
        let edge = self.max_pixels.isqrt();
        let minimum_core = if self.blends { 17 } else { 16 };
        (edge >= 2 * u64::from(self.context) + minimum_core).then_some(edge as u32)
    }

    fn srvgg(layout: repixel_upscale_candle::SrvggLayout, path: &Path, gpu: bool) -> Self {
        let max_pixels = if layout.scale != 4 {
            0
        } else if gpu {
            repixel_upscale_burn::srvgg_max_pixels(path)
        } else {
            layout.max_pixels
        };
        Self { context: layout.context, max_pixels, blends: false }
    }

    fn web_photo(max_pixels: u64) -> Self {
        Self { context: repixel_upscale_burn::WEB_PHOTO_OVERLAP, max_pixels, blends: true }
    }
}

/// What an install did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Installed {
    /// Which of RePixel's models the file is.
    pub which: UpscaleModel,
    /// The model's name for people.
    pub model: String,
    /// The weights file the runner loads.
    pub weights: PathBuf,
    /// Whether the upscale role now uses it. False when another model was already chosen, which is left alone.
    pub bound: bool,
}

/// The upscale role: capability `image.upscale`, one source image in.
pub fn upscale_role() -> Result<Role, InferenceError> {
    let id = RoleId::new(UPSCALE_ROLE).map_err(|e| InferenceError::Setup(e.to_string()))?;
    let capability = CapabilityId::parse(UPSCALE_CAPABILITY).map_err(|e| InferenceError::Setup(e.to_string()))?;
    Ok(Role { id, label: "Upscale image".to_owned(), capability, inputs: vec![InputRole::Source] })
}

/// The web-photo role: capability `image.upscale`, one source image in.
pub fn web_photo_role() -> Result<Role, InferenceError> {
    let id = RoleId::new(WEB_PHOTO_ROLE).map_err(|e| InferenceError::Setup(e.to_string()))?;
    let capability = CapabilityId::parse(UPSCALE_CAPABILITY).map_err(|e| InferenceError::Setup(e.to_string()))?;
    Ok(Role { id, label: "Upscale web photo".to_owned(), capability, inputs: vec![InputRole::Source] })
}

/// The role of an upscale tool: capability `image.upscale`, one source image in.
fn upscale_tool_role(id: &str, label: &str) -> Result<Role, InferenceError> {
    let id = RoleId::new(id).map_err(|e| InferenceError::Setup(e.to_string()))?;
    let capability = CapabilityId::parse(UPSCALE_CAPABILITY).map_err(|e| InferenceError::Setup(e.to_string()))?;
    Ok(Role { id, label: label.to_owned(), capability, inputs: vec![InputRole::Source] })
}

/// The photo model's role.
pub fn photo_role() -> Result<Role, InferenceError> {
    upscale_tool_role(PHOTO_ROLE, "Upscale photo")
}

/// The faster photo model's role.
pub fn photo_fast_role() -> Result<Role, InferenceError> {
    upscale_tool_role(PHOTO_FAST_ROLE, "Upscale photo (faster)")
}

/// The art model's role.
pub fn art_role() -> Result<Role, InferenceError> {
    upscale_tool_role(ART_ROLE, "Upscale art")
}

/// The text model's role.
pub fn text_role() -> Result<Role, InferenceError> {
    upscale_tool_role(TEXT_ROLE, "Upscale text")
}

/// The fine-detail role: one tile in, the model's 1024-px tile out (at 1×, 2× or 4×).
pub fn fine_detail_role() -> Result<Role, InferenceError> {
    upscale_tool_role(FINE_DETAIL_ROLE, "Upscale with fine detail")
}

/// The role of the fine-detail model's light version: the same tiles.
pub fn fine_detail_light_role() -> Result<Role, InferenceError> {
    upscale_tool_role(FINE_DETAIL_LIGHT_ROLE, "Upscale with fine detail (light)")
}

/// The role id of the tool that runs `version` of Fine detail.
pub(crate) fn fine_detail_role_id(version: FineDetailVersion) -> &'static str {
    match version {
        FineDetailVersion::Full => FINE_DETAIL_ROLE,
        FineDetailVersion::Light => FINE_DETAIL_LIGHT_ROLE,
    }
}

/// The compression-repair role: one picture in, the same size out.
pub fn repair_role() -> Result<Role, InferenceError> {
    upscale_tool_role(REPAIR_ROLE, "Repair compression")
}

/// The dust role: one tile in, the same tile redrawn without dust and scratches. The model behind it also draws black and
/// white pictures in colour ([`Inference::start_colorize_tile`]), so one tool, and one download, does both.
pub fn dust_role() -> Result<Role, InferenceError> {
    let capability = CapabilityId::parse(repixel_upscale_diffusion::KLEIN_CAPABILITY).map_err(|e| InferenceError::Setup(e.to_string()))?;
    Ok(Role { capability, ..upscale_tool_role(DUST_ROLE, "Remove dust and scratches")? })
}

/// The face role: capability `image.restore-face`, one aligned face in.
pub fn face_role() -> Result<Role, InferenceError> {
    let id = RoleId::new(FACE_ROLE).map_err(|e| InferenceError::Setup(e.to_string()))?;
    let capability = CapabilityId::parse(repixel_upscale_burn::FACE_CAPABILITY).map_err(|e| InferenceError::Setup(e.to_string()))?;
    Ok(Role { id, label: "Restore faces".to_owned(), capability, inputs: vec![InputRole::Source] })
}

/// RePixel's Candle, Burn and diffusion runners, found by engine and model id.
fn engines() -> EngineRegistry {
    let mut registry = EngineRegistry::new();
    for runner in repixel_upscale_candle::runners().into_iter().chain(repixel_upscale_burn::runners()).chain(repixel_upscale_diffusion::runners()) {
        registry.register_arc(runner);
    }
    registry
}

/// The provider factory: everything the shared layer builds in, plus RePixel's runners.
fn factory() -> ProviderFactory {
    let mut factory = ProviderFactory::standard();
    factory.register_engines(engines());
    factory
}

#[derive(PartialEq, Eq)]
struct Weights {
    primary: FileStamp,
    denoise: Option<FileStamp>,
    fine_detail: Option<(FileStamp, FileStamp)>,
}

impl Weights {
    fn read(model: UpscaleModel, path: &Path) -> Option<Self> {
        let primary = FileStamp::read(path)?;
        let denoise = denoise_path(path).and_then(|p| FileStamp::read(&p));
        let fine_detail = if let Some(version) = FineDetailVersion::of(model) {
            let files = feature::fine_detail_files(version);
            if repixel_upscale_diffusion::Version::of(path) != files {
                return None;
            }
            let (original, packed, config_size) = match version {
                FineDetailVersion::Full => (feature::FINE_DETAIL_TRANSFORMER_BYTES, feature::FINE_DETAIL_Q8_BYTES, feature::FINE_DETAIL_CONFIG_BYTES),
                FineDetailVersion::Light => {
                    (feature::FINE_DETAIL_LIGHT_TRANSFORMER_BYTES, feature::FINE_DETAIL_LIGHT_Q8_BYTES, feature::FINE_DETAIL_LIGHT_CONFIG_BYTES)
                }
            };
            // Only RePixel's standard filenames identify the precision.
            let size_matches = if path.ends_with(files.transformer_file()) {
                primary.len == original
            } else if path.ends_with(files.quantized_file()) {
                primary.len == packed
            } else {
                primary.len == original || primary.len == packed
            };
            if !size_matches {
                return None;
            }
            let decoder = path.with_file_name(repixel_upscale_diffusion::VAE_FILE);
            let config = path.with_file_name(files.config_file());
            let stamps = (FileStamp::read(&decoder)?, FileStamp::read(&config)?);
            if stamps.0.len != feature::FINE_DETAIL_VAE_BYTES || stamps.1.len != config_size {
                return None;
            }
            // Metadata can be visible even when the model loader cannot open the file.
            for file in [path, &decoder, &config] {
                std::fs::File::open(file).ok()?;
            }
            Some(stamps)
        } else {
            None
        };
        Some(Self { primary, denoise, fine_detail })
    }
}

fn denoise_path(weights: &Path) -> Option<PathBuf> {
    (weights.file_name()? == repixel_upscale_candle::GENERAL_WEIGHTS).then(|| weights.with_file_name(repixel_upscale_candle::WEAK_DENOISE_WEIGHTS))
}

#[derive(PartialEq, Eq)]
struct FileStamp {
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
    modified: std::time::SystemTime,
    len: u64,
}

impl FileStamp {
    fn read(path: &Path) -> Option<Self> {
        let meta = path.metadata().ok()?;
        if !meta.is_file() {
            return None;
        }
        #[cfg(unix)]
        let identity = {
            use std::os::unix::fs::MetadataExt;
            (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec())
        };
        Some(Self {
            modified: meta.modified().ok()?,
            len: meta.len(),
            #[cfg(unix)]
            identity,
        })
    }
}

struct TileLimit {
    route: LocalRoute,
    weights: Weights,
    limit: ModelLimit,
}

#[derive(Clone, Copy)]
enum ModelLimit {
    Pixels(u64),
    Photo(PhotoLayout),
    Srvgg { tiling: Tiling, denoise: bool },
}

impl ModelLimit {
    fn published(model: UpscaleModel) -> Self {
        match model {
            UpscaleModel::General | UpscaleModel::Art => Self::Pixels(MAX_TILE_PIXELS),
            UpscaleModel::Photo => Self::Photo(PhotoLayout::published()),
            UpscaleModel::WebPhoto | UpscaleModel::Text => Self::Pixels(repixel_upscale_burn::plksr_max_pixels(None)),
            UpscaleModel::PhotoFast => Self::Pixels(repixel_upscale_burn::rrdb_max_pixels()),
            UpscaleModel::FineDetail | UpscaleModel::FineDetailLight => Self::Pixels(u64::from(FINE_DETAIL_TILE * FINE_DETAIL_TILE)),
        }
    }

    fn pixels(self) -> u64 {
        match self {
            Self::Pixels(n) => n,
            Self::Srvgg { tiling, .. } => tiling.max_pixels,
            Self::Photo(layout) => layout.max_pixels(),
        }
    }
}

/// Track the route and files across every tile and pass of one image.
pub struct ModelRun<'a> {
    _guard: RwLockReadGuard<'a, ()>,
    inference: &'a Inference,
    model: UpscaleModel,
    selection: (LocalRoute, Weights),
}

const MODEL_CHANGED: &str = "The model changed during enhancement. Run the image again.";

impl ModelRun<'_> {
    /// Other processes can replace a file or change the selected route.
    pub fn check(&self) -> Result<(), String> {
        if self.inference.selection(self.model).as_ref() != Some(&self.selection) {
            return Err(MODEL_CHANGED.to_owned());
        }
        Ok(())
    }

    /// Submit only a plan for the device and model chosen at the start of the image.
    pub fn start_tile_with(&self, rgb: Vec<u8>, w: u32, h: u32, denoise: Option<f32>, creativity: Option<u32>) -> Result<TileJob, InferenceError> {
        let store = self.checked_store()?;
        self.inference.submit_tile(self.model, rgb, (w, h), denoise, creativity, Some((self, store)))
    }

    fn checked_store(&self) -> Result<FileStamp, InferenceError> {
        let store = FileStamp::read(&self.inference.store).ok_or_else(|| InferenceError::Run(MODEL_CHANGED.to_owned()))?;
        self.check().map_err(InferenceError::Run)?;
        Ok(store)
    }

    fn checked_plan(&self, store: FileStamp, mut plan: impl FnMut() -> Result<Plan, InferenceError>) -> Result<Plan, InferenceError> {
        let mut candidate = plan();
        // The plan hides the weights path. Discard it even if the original choice was restored.
        if FileStamp::read(&self.inference.store) != Some(store) {
            drop(candidate);
            let retry = self.checked_store()?;
            candidate = plan();
            if FileStamp::read(&self.inference.store) != Some(retry) {
                return Err(InferenceError::Run("AI settings kept changing. Run the image again.".to_owned()));
            }
        }
        let candidate = candidate?;
        let route = &self.selection.0;
        if candidate.provider() != route.provider || candidate.disclosure().connection != route.connection || candidate.model() != &route.model {
            return Err(InferenceError::Run(MODEL_CHANGED.to_owned()));
        }
        Ok(candidate)
    }
}

/// RePixel's handle on the shared AI client.
pub struct Inference {
    app: AppId,
    client: AiClient,
    upscale: Role,
    photo: Role,
    photo_fast: Role,
    web_photo: Role,
    tile_limits: Mutex<std::collections::HashMap<UpscaleModel, TileLimit>>,
    upscaler_use: [RwLock<()>; UpscaleModel::EVERY.len()],
    art: Role,
    text: Role,
    repair: Role,
    dust: Role,
    faces: Role,
    fine_detail: Role,
    fine_detail_light: Role,
    /// The shared store file, for installs and the models folder chosen in it.
    store: PathBuf,
    /// The models folder when none is chosen in the shared store (the one the shared layer suggests); also where the
    /// acceptance of an unread graphics card is kept, whichever folder models go to ([`folder`]).
    default_models: PathBuf,
}

impl Inference {
    /// The usual setup: the shared store at its standard per-OS location (shared with the other Craft apps and
    /// the launcher), keys from the standard secret chain, installed models in the models folder chosen in it, or the
    /// suggested one. Touches no network.
    pub fn standard() -> Result<Self, InferenceError> {
        let app = AppId::new(APP_ID).map_err(|e| InferenceError::Setup(e.to_string()))?;
        let store = craft_ai_native::paths::store_path().ok_or_else(|| InferenceError::Setup("this system reports no settings folder".to_owned()))?;
        let default_models =
            craft_ai_native::paths::suggested_models_dir().ok_or_else(|| InferenceError::Setup("this system reports no settings folder".to_owned()))?;
        let client = AiClient::standard(app.clone()).map_err(|e| InferenceError::Setup(e.to_string()))?.with_factory(factory());
        Ok(Inference {
            app,
            client,
            upscale: upscale_role()?,
            photo: photo_role()?,
            photo_fast: photo_fast_role()?,
            web_photo: web_photo_role()?,
            tile_limits: Mutex::default(),
            upscaler_use: Default::default(),
            art: art_role()?,
            text: text_role()?,
            repair: repair_role()?,
            dust: dust_role()?,
            faces: face_role()?,
            fine_detail: fine_detail_role()?,
            fine_detail_light: fine_detail_light_role()?,
            store,
            default_models,
        })
    }

    /// A client over the shared store file at `store`, with secrets read only from the environment and installed
    /// models in the folder chosen in that store, or `models` beside it: for tests, the CLI's `--ai-store` and
    /// isolated sessions.
    pub fn with_store(store: impl Into<PathBuf>) -> Result<Self, InferenceError> {
        let app = AppId::new(APP_ID).map_err(|e| InferenceError::Setup(e.to_string()))?;
        let store = store.into();
        let default_models = store.parent().map_or_else(|| PathBuf::from("models"), |p| p.join("models"));
        let client = AiClient::new(app.clone(), SharedStore::new(&store), Arc::new(EnvStore::new())).with_factory(factory());
        Ok(Inference {
            app,
            client,
            upscale: upscale_role()?,
            photo: photo_role()?,
            photo_fast: photo_fast_role()?,
            web_photo: web_photo_role()?,
            tile_limits: Mutex::default(),
            upscaler_use: Default::default(),
            art: art_role()?,
            text: text_role()?,
            repair: repair_role()?,
            dust: dust_role()?,
            faces: face_role()?,
            fine_detail: fine_detail_role()?,
            fine_detail_light: fine_detail_light_role()?,
            store,
            default_models,
        })
    }

    /// The role of `model`.
    pub fn role(&self, model: UpscaleModel) -> &Role {
        match model {
            UpscaleModel::General => &self.upscale,
            UpscaleModel::Photo => &self.photo,
            UpscaleModel::PhotoFast => &self.photo_fast,
            UpscaleModel::WebPhoto => &self.web_photo,
            UpscaleModel::Art => &self.art,
            UpscaleModel::Text => &self.text,
            UpscaleModel::FineDetail => &self.fine_detail,
            UpscaleModel::FineDetailLight => &self.fine_detail_light,
        }
    }

    fn selection(&self, model: UpscaleModel) -> Option<(LocalRoute, Weights)> {
        let route = self.client.local_route_for(self.role(model)).ok()??;
        let weights = Weights::read(model, Path::new(route.file.as_deref()?))?;
        Some((route, weights))
    }

    fn installing(&self, model: UpscaleModel) -> Result<std::sync::RwLockWriteGuard<'_, ()>, InferenceError> {
        self.upscaler_use[model as usize].try_write().map_err(|_| InferenceError::Install("Wait for enhancement or model installation to finish.".to_owned()))
    }

    /// Keep installs out of the interval between the first and last tiles.
    pub fn begin_run(&self, model: UpscaleModel) -> Result<ModelRun<'_>, String> {
        let guard = self.upscaler_use[model as usize].try_read().map_err(|_| "Wait for model installation to finish.")?;
        let selection = self.selection(model).ok_or("Cannot read the selected model file.")?;
        Ok(ModelRun { _guard: guard, inference: self, model, selection })
    }

    /// Check dedicated VRAM once per run. Shared GPUs use system memory.
    pub fn before_run(&self, model: UpscaleModel) -> Result<(), String> {
        if model.is_fine_detail()
            && room::System::here() == room::System::LinuxDedicated
            && let Some(card) = card::this_card()
        {
            return room::fine_detail_run_fits(&card.name, card::available_now());
        }
        Ok(())
    }

    /// Whether `model` can run now, as the shared client resolves its tool. Fine detail is unavailable where this
    /// computer does not meet its requirements, whatever the shared store holds ([`room`]).
    pub fn status(&self, model: UpscaleModel) -> UpscaleStatus {
        if let Some(reason) = refused_here(model, &self.default_models) {
            return UpscaleStatus::Unavailable { reason };
        }
        match self.client.status(self.role(model)) {
            RoleStatus::Ready(_) if model.is_fine_detail() && self.selection(model).is_none() => UpscaleStatus::Unavailable {
                reason: format!("{} has a missing, unreadable or incorrectly sized file. Download the model again.", model.label()),
            },
            RoleStatus::Ready(_)
                if matches!(model, UpscaleModel::Photo | UpscaleModel::WebPhoto | UpscaleModel::General | UpscaleModel::Art)
                    && self.tiling(model).usable_edge().is_none() =>
            {
                UpscaleStatus::Unavailable { reason: format!("{} needs valid 4× weights and enough memory for one tile.", model.label()) }
            }
            RoleStatus::Ready(ready) => UpscaleStatus::Ready { connection: model_name(ready.connection_label), model: model_name(ready.model_label) },
            RoleStatus::Unavailable { reason } => UpscaleStatus::Unavailable { reason },
        }
    }

    /// Whether compression can be repaired now, as the shared client resolves its tool.
    pub fn repair_status(&self) -> UpscaleStatus {
        match self.client.status(&self.repair) {
            RoleStatus::Ready(ready) => UpscaleStatus::Ready { connection: model_name(ready.connection_label), model: model_name(ready.model_label) },
            RoleStatus::Unavailable { reason } => UpscaleStatus::Unavailable { reason },
        }
    }

    /// How the repair model's tiles are cut: blended, as the other RealPLKSR models.
    pub fn repair_tiling(&self) -> Tiling {
        Tiling { context: repixel_upscale_burn::WEB_PHOTO_OVERLAP, max_pixels: repixel_upscale_burn::plksr_max_pixels(None), blends: true }
    }

    /// Starts one tile of compression repair (`w × h` RGB8 in, the same size out) as a job of the shared client.
    pub fn start_repair_tile(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<TileJob, InferenceError> {
        if u64::from(w) * u64::from(h) > self.repair_tiling().max_pixels {
            return Err(InferenceError::Run("the tile is larger than the model takes".to_owned()));
        }
        let png = tile::encode_rgb(rgb, w, h).map_err(InferenceError::Run)?;
        let payload = Payload::inline("image/png", png).map_err(|e| InferenceError::Run(e.to_string()))?;
        let request = Request::new(self.repair.capability.clone()).with_input(InputRole::Source, payload);
        let plan = self.client.plan(&self.repair, request).map_err(|e| InferenceError::Run(e.to_string()))?;
        let job = self.client.start(&plan, &ConsentLedger::default()).map_err(|e| InferenceError::Run(e.to_string()))?;
        Ok(TileJob::new(job))
    }

    /// Installs the compression-repair model from its published file (checked against it): kept in the models folder,
    /// checked by loading it on the graphics card, and registered for its own tool.
    pub fn install_repair(&self, file: &Path) -> Result<Downloaded, InferenceError> {
        self.install_repair_in(file, &self.models_for_writing()?)
    }

    /// [`Inference::install_repair`] into the models folder `models`.
    pub(crate) fn install_repair_in(&self, file: &Path, models: &Path) -> Result<Downloaded, InferenceError> {
        let install = |e: String| InferenceError::Install(e);
        let published = download::files(Downloadable::Repair)?.into_iter().next().ok_or_else(|| install("the repair tool lists no file".to_owned()))?;
        download::check(file, &published)?;
        if !repixel_upscale_burn::graphics_card_answers() {
            return Err(install("compression repair needs a graphics card, and none answered".to_owned()));
        }
        self.refuse_second_copy(Downloadable::Repair, models)?;
        let folder = models.join(WEIGHTS_FOLDER);
        std::fs::create_dir_all(&folder).map_err(|e| install(format!("the models folder could not be made: {}", e.kind())))?;
        let weights = std::path::absolute(folder.join(REPAIR_FILE)).map_err(|e| install(e.kind().to_string()))?;
        if std::path::absolute(file).ok().as_deref() != Some(weights.as_path()) {
            let partial = weights.with_extension("safetensors.partial");
            std::fs::copy(file, &partial).map_err(|e| install(format!("the model could not be copied: {}", e.kind())))?;
            std::fs::rename(&partial, &weights).map_err(|e| install(format!("the model could not be put in place: {}", e.kind())))?;
        }
        let loaded = repixel_upscale_burn::LoadedBurn::load_as(&weights, repixel_upscale_burn::Kind::RealPlksr).map_err(|e| install(e.to_string()))?;
        if loaded.scale() != 1 {
            return Err(install("this RealPLKSR model enlarges; compression repair keeps the size".to_owned()));
        }
        let feature = repair_feature().map_err(install)?;
        let enabled = self.register(&self.repair, &feature, repixel_upscale_burn::ENGINE, &weights).map_err(install)?;
        Ok(Downloaded { model: REPAIR_LABEL.to_owned(), bound: enabled.bound })
    }

    /// Whether dust and scratches can be removed now, and black and white pictures drawn in colour, as the shared client
    /// resolves the tool; not where this computer does not meet its requirements ([`room`]).
    pub fn dust_status(&self) -> UpscaleStatus {
        if let Err(reason) = Large::Dust.offered(&room::Computer::this_one(Some(&self.default_models))) {
            return UpscaleStatus::Unavailable { reason };
        }
        match self.client.status(&self.dust) {
            // The route names the smaller of the model's two files.
            RoleStatus::Ready(_) if self.running_file(&self.dust).is_some_and(|f| !f.with_file_name(repixel_upscale_diffusion::KLEIN_FILE).is_file()) => {
                UpscaleStatus::Unavailable { reason: "one of the model's files is gone; download it again".to_owned() }
            }
            RoleStatus::Ready(ready) => UpscaleStatus::Ready { connection: model_name(ready.connection_label), model: model_name(ready.model_label) },
            RoleStatus::Unavailable { reason } => UpscaleStatus::Unavailable { reason },
        }
    }

    /// The side, in pixels, of the square tiles the dust model takes: the only size it runs at.
    pub fn dust_tile(&self) -> u32 {
        repixel_upscale_diffusion::KLEIN_TILE
    }

    /// Starts one tile of removing dust and scratches ([`Inference::dust_tile`] square RGB8 in, the same size out,
    /// redrawn whole) as a job of the shared client.
    pub fn start_dust_tile(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<TileJob, InferenceError> {
        self.start_edit(Edit::RemoveDust, rgb, w, h)
    }

    /// Starts one tile of drawing a black and white picture in colour, of the same size as a dust tile and by the same
    /// model, redrawn whole.
    pub fn start_colorize_tile(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<TileJob, InferenceError> {
        self.start_edit(Edit::Colorize, rgb, w, h)
    }

    fn start_edit(&self, edit: Edit, rgb: Vec<u8>, w: u32, h: u32) -> Result<TileJob, InferenceError> {
        if let Err(reason) = Large::Dust.offered(&room::Computer::this_one(Some(&self.default_models))) {
            return Err(InferenceError::Run(reason));
        }
        let png = tile::encode_rgb(rgb, w, h).map_err(InferenceError::Run)?;
        let payload = Payload::inline("image/png", png).map_err(|e| InferenceError::Run(e.to_string()))?;
        let request = Request::new(self.dust.capability.clone())
            .with_input(InputRole::Source, payload)
            .with_param(repixel_upscale_diffusion::EDIT_PARAM, serde_json::json!(edit.name()));
        let plan = self.client.plan(&self.dust, request).map_err(|e| InferenceError::Run(e.to_string()))?;
        let job = self.client.start(&plan, &ConsentLedger::default()).map_err(|e| InferenceError::Run(e.to_string()))?;
        Ok(TileJob::new(job))
    }

    /// Installs the dust model from `folder`, where the download left its two files, both checked (as is the room for
    /// them, before anything is fetched): loads it once on the graphics card and registers it for its own tool.
    pub(crate) fn install_dust_in(&self, folder: &Path) -> Result<Downloaded, InferenceError> {
        let install = |e: String| InferenceError::Install(e);
        if !repixel_upscale_diffusion::graphics_card_answers() {
            return Err(install("the dust and color model needs a graphics card, and none answered".to_owned()));
        }
        let weights = std::path::absolute(folder.join(repixel_upscale_diffusion::KLEIN_VAE_FILE)).map_err(|e| install(e.kind().to_string()))?;
        let runner = repixel_upscale_diffusion::KleinRunner::new().map_err(|e| install(e.to_string()))?;
        drop(runner.load_taking_turns(&weights, repixel_upscale_diffusion::Turns::for_this_computer()).map_err(|e| install(e.to_string()))?);
        let enabled = self.register(&self.dust, &dust_feature().map_err(install)?, repixel_upscale_diffusion::ENGINE, &weights).map_err(install)?;
        Ok(Downloaded { model: DUST_LABEL.to_owned(), bound: enabled.bound })
    }

    /// Whether the fine-detail model can run now: [`Inference::status`] for it.
    pub fn fine_detail_status(&self) -> UpscaleStatus {
        self.status(UpscaleModel::FineDetail)
    }

    /// The version Fine detail runs before anyone chooses one: the full one where it is installed and this computer has the
    /// memory for it, or else the light one where that is installed; with neither, the one for this computer's memory.
    pub fn fine_detail_version(&self) -> FineDetailVersion {
        let recommended = recommended_fine_detail();
        let installed = |v: &FineDetailVersion| self.selection(v.model()).is_some();
        let fit = FineDetailVersion::ALL.into_iter().filter(|v| *v == FineDetailVersion::Light || *v == recommended);
        fit.into_iter().find(installed).unwrap_or(recommended)
    }

    /// Installs the fine-detail model from a copy of the publisher's transformer file at `transformer`, whose name says which
    /// version it is, with its configuration and VAE beside it under RePixel's names (`repixel_upscale_diffusion::Version`,
    /// `VAE_FILE`).
    /// Each file is checked against the pinned one; the transformer is converted to RePixel's 8-bit file in the models
    /// folder, which is checked in turn, loaded once on the graphics card and registered for its own tool. A copy
    /// outside the models folder is left where it is; RePixel's own downloaded copy is deleted once converted.
    pub fn install_fine_detail(&self, transformer: &Path) -> Result<Downloaded, InferenceError> {
        let version = match repixel_upscale_diffusion::Version::of(transformer) {
            repixel_upscale_diffusion::Version::Full => FineDetailVersion::Full,
            repixel_upscale_diffusion::Version::Light => FineDetailVersion::Light,
        };
        self.install_fine_detail_in(version, transformer, false, &self.models_for_writing()?)
    }

    /// [`Inference::install_fine_detail`] into the models folder `models`; `checked`: the files were checked as they
    /// were downloaded. The free disk is read where `models` is.
    pub(crate) fn install_fine_detail_in(
        &self,
        version: FineDetailVersion,
        transformer: &Path,
        checked: bool,
        models: &Path,
    ) -> Result<Downloaded, InferenceError> {
        let _guard = self.installing(version.model())?;
        let install = |e: String| InferenceError::Install(e);
        let what = Downloadable::Upscaler(version.model());
        let its = feature::fine_detail_files(version);
        let q8_file = feature::fine_detail_q8_file(version);
        self.refuse_second_copy(what, models)?;
        let folder = models.join(WEIGHTS_FOLDER);
        std::fs::create_dir_all(&folder).map_err(|e| install(format!("the models folder could not be made: {}", e.kind())))?;
        let q8 = std::path::absolute(folder.join(its.quantized_file())).map_err(|e| install(e.kind().to_string()))?;
        let converted = download::check(&q8, &q8_file).is_ok();
        let writes = if converted { 0 } else { q8_file.size_bytes };
        if let Some(large) = Large::of(version.model()) {
            large.fits(&room::Computer::this_one(Some(&self.default_models)), room::free_disk(&folder), writes).map_err(install)?;
        }
        if !repixel_upscale_diffusion::graphics_card_answers() {
            let card = if cfg!(target_os = "macos") { "a Mac's graphics card" } else { "a graphics card" };
            return Err(install(format!("Fine detail needs {card}, and none answered")));
        }
        let published = download::files(what)?;
        for file in published.iter().filter(|f| f.filename != its.transformer_file()) {
            let from = transformer.with_file_name(&file.filename);
            let to = folder.join(&file.filename);
            if !checked {
                download::check(&from, file)?;
            }
            if std::path::absolute(&from).ok().as_deref() != std::path::absolute(&to).ok().as_deref() {
                let partial = to.with_extension("partial");
                std::fs::copy(&from, &partial).map_err(|e| install(format!("{} could not be copied: {}", file.filename, e.kind())))?;
                std::fs::rename(&partial, &to).map_err(|e| install(format!("{} could not be put in place: {}", file.filename, e.kind())))?;
            }
        }
        if !converted {
            if !checked {
                let publisher =
                    published.iter().find(|f| f.filename == its.transformer_file()).ok_or_else(|| install("the tool lists no transformer".to_owned()))?;
                download::check(transformer, publisher)?;
            }
            let partial = q8.with_extension("safetensors.partial");
            repixel_upscale_diffusion::quantize_transformer(transformer, &partial).map_err(|e| install(e.to_string()))?;
            if let Err(e) = download::check(&partial, &q8_file) {
                let _ = std::fs::remove_file(&partial);
                return Err(install(format!("the 8-bit file did not come out as this model's always does, so nothing was installed ({e})")));
            }
            std::fs::rename(&partial, &q8).map_err(|e| install(format!("the 8-bit file could not be put in place: {}", e.kind())))?;
        }
        drop(repixel_upscale_diffusion::LoadedDiffusion::load(&q8).map_err(|e| install(e.to_string()))?);
        // Only RePixel's own downloaded copy goes; a file the person pointed at stays theirs.
        let own = std::path::absolute(folder.join(its.transformer_file())).ok();
        if own.is_some() && std::path::absolute(transformer).ok() == own && transformer.is_file() {
            std::fs::remove_file(transformer).map_err(|e| install(format!("the publisher's original could not be deleted: {}", e.kind())))?;
        }
        let feature = fine_detail_feature(version).map_err(install)?;
        let desk_client = AiClient::new(self.app.clone(), SharedStore::new(&self.store), Arc::new(EnvStore::new()));
        let desk = ToolDesk::new(desk_client, SharedStore::new(&self.store), None);
        let enabled = desk.enable_native_with(&feature, repixel_upscale_diffusion::ENGINE, &q8).map_err(|e| install(e.to_string()))?;
        Ok(Downloaded { model: its.label().to_owned(), bound: enabled.bound })
    }

    /// Whether faces can be restored now, as the shared client resolves the face tool.
    pub fn face_status(&self) -> UpscaleStatus {
        match self.client.status(&self.faces) {
            RoleStatus::Ready(ready) => UpscaleStatus::Ready { connection: model_name(ready.connection_label), model: model_name(ready.model_label) },
            RoleStatus::Unavailable { reason } => UpscaleStatus::Unavailable { reason },
        }
    }

    /// Starts restoring one aligned face — [`FACE_SIDE`] square RGB8 pixels — as a job of the shared client.
    pub fn start_face(&self, rgb: Vec<u8>) -> Result<TileJob, InferenceError> {
        let png = tile::encode_rgb(rgb, FACE_SIDE, FACE_SIDE).map_err(InferenceError::Run)?;
        let payload = Payload::inline("image/png", png).map_err(|e| InferenceError::Run(e.to_string()))?;
        let request = Request::new(self.faces.capability.clone()).with_input(InputRole::Source, payload);
        let plan = self.client.plan(&self.faces, request).map_err(|e| InferenceError::Run(e.to_string()))?;
        let job = self.client.start(&plan, &ConsentLedger::default()).map_err(|e| InferenceError::Run(e.to_string()))?;
        Ok(TileJob::new(job))
    }

    /// Where `model` runs on this computer, in a few words ("Metal GPU").
    pub fn devices_for(&self, model: UpscaleModel) -> Option<String> {
        self.devices_of(self.role(model))
    }

    /// Whether General can blend the installed companion with its current weights.
    pub fn denoise_available(&self) -> bool {
        matches!(self.model_limit(UpscaleModel::General), ModelLimit::Srvgg { denoise: true, .. })
    }

    /// Where the face tool runs on this computer, in a few words ("Metal GPU").
    pub fn face_devices(&self) -> Option<String> {
        self.devices_of(&self.faces)
    }

    /// Where `role`'s chosen route runs.
    fn devices_of(&self, role: &Role) -> Option<String> {
        let route = self.client.local_route_for(role).ok().flatten()?;
        match route.provider.as_str() {
            p if p == repixel_upscale_burn::ENGINE => Some(if cfg!(target_os = "macos") { "Metal GPU" } else { "graphics card" }.to_owned()),
            p if p == repixel_upscale_candle::ENGINE => Some(repixel_upscale_candle::devices_label(&repixel_upscale_candle::devices())),
            p if p == repixel_upscale_diffusion::ENGINE => Some(if cfg!(target_os = "macos") { "Metal GPU" } else { "graphics card" }.to_owned()),
            _ => None,
        }
    }

    // The desktop keeps one runner across images. Reuse its limit until the selected file changes.
    fn model_limit(&self, model: UpscaleModel) -> ModelLimit {
        use ModelLimit::{Photo, Pixels};
        let route = match self.client.local_route_for(self.role(model)) {
            Ok(Some(route)) => route,
            Ok(None) => return ModelLimit::published(model),
            Err(_) => return Pixels(0),
        };
        let Some(path) = route.file.as_deref().map(Path::new) else { return Pixels(0) };
        let Some(weights) = Weights::read(model, path) else { return Pixels(0) };
        let mut cached = self.tile_limits.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(last) = cached.get(&model)
            && last.route == route
            && last.weights == weights
        {
            return last.limit;
        }
        // A failed check on another device can clear the limit while this model stays loaded.
        self.client.unload_model(&route.connection, &route.model);
        cached.remove(&model);
        let gpu = route.provider == repixel_upscale_burn::ENGINE;
        let limit = match model {
            UpscaleModel::Photo => PhotoLayout::from_weights(path).map_or(Pixels(0), Photo),
            UpscaleModel::WebPhoto => Pixels(repixel_upscale_burn::plksr_max_pixels(Some(path))),
            UpscaleModel::Text | UpscaleModel::PhotoFast | UpscaleModel::FineDetail | UpscaleModel::FineDetailLight => ModelLimit::published(model),
            UpscaleModel::General | UpscaleModel::Art => {
                // A file replaced outside RePixel can keep a valid header and contain NaNs.
                let Ok(layout) = repixel_upscale_candle::check_weights(path) else { return Pixels(0) };
                let tiling = Tiling::srvgg(layout, path, gpu);
                let denoise = model == UpscaleModel::General
                    && weights.denoise.is_some()
                    && tiling.usable_edge().is_some()
                    && repixel_upscale_burn::denoise_compatible(path, gpu);
                ModelLimit::Srvgg { tiling, denoise }
            }
        };
        if limit.pixels() > 0 {
            cached.insert(model, TileLimit { route, weights, limit });
        }
        limit
    }

    /// How tiles of `model` are cut: the context around each (exact for General, the blend overlap for the web-photo
    /// model), the largest tile, and whether tiles are blended (the web-photo model normalises over the whole tile).
    pub fn tiling(&self, model: UpscaleModel) -> Tiling {
        let limit = self.model_limit(model);
        let max_pixels = limit.pixels();
        match model {
            UpscaleModel::General | UpscaleModel::Art => match limit {
                ModelLimit::Srvgg { tiling, .. } => tiling,
                _ => Tiling { context: repixel_upscale_candle::RECEPTIVE_RADIUS, max_pixels, blends: false },
            },
            UpscaleModel::WebPhoto | UpscaleModel::Text => Tiling::web_photo(max_pixels),
            UpscaleModel::Photo | UpscaleModel::PhotoFast => Tiling { context: repixel_upscale_burn::PHOTO_OVERLAP, max_pixels, blends: true },
            UpscaleModel::FineDetail | UpscaleModel::FineDetailLight => Tiling { context: 0, max_pixels, blends: true },
        }
    }

    /// The side, in input pixels, of the fixed windows `model` takes at `scale`, for a model that takes only one tile
    /// size (the fine-detail model's 1024-px output tile, divided by the scale); `None` for the others.
    pub fn windows(&self, model: UpscaleModel, scale: u32) -> Option<u32> {
        (model.is_fine_detail() && self.native_scales(model).contains(&scale)).then(|| FINE_DETAIL_TILE / scale)
    }

    /// The scales `model` runs at natively: the fine-detail model's 1×, 2× and 4×, one for every other model.
    pub fn native_scales(&self, model: UpscaleModel) -> Vec<u32> {
        match model {
            UpscaleModel::FineDetail | UpscaleModel::FineDetailLight => repixel_upscale_diffusion::SCALES.to_vec(),
            other => vec![self.native_scale(other)],
        }
    }

    /// How many times larger `model` makes a picture.
    pub fn native_scale(&self, model: UpscaleModel) -> u32 {
        match model {
            UpscaleModel::Text => 2,
            // Its largest; [`Inference::native_scales`] lists them all.
            UpscaleModel::FineDetail | UpscaleModel::FineDetailLight => 4,
            UpscaleModel::General | UpscaleModel::Photo | UpscaleModel::PhotoFast | UpscaleModel::WebPhoto | UpscaleModel::Art => 4,
        }
    }

    /// The role RePixel asks the client for.
    pub fn upscale_role(&self) -> &Role {
        &self.upscale
    }

    /// The shared client's own answer for the upscale role, for the shared `craft-ai-egui` widgets.
    pub fn role_status(&self) -> RoleStatus {
        self.client.status(&self.upscale)
    }

    /// Whether upscaling can run now, as the shared client resolves it.
    pub fn upscale_status(&self) -> UpscaleStatus {
        self.status(UpscaleModel::General)
    }

    /// Where the General model runs on this computer, in a few words ("Metal GPU", "Metal GPU + CPU").
    pub fn devices_label(&self) -> Option<String> {
        self.devices_for(UpscaleModel::General)
    }

    /// How many pixels of real context a tile needs around the part it keeps, so tiles join without seams.
    pub fn tile_context(&self) -> u32 {
        self.tiling(UpscaleModel::General).context
    }

    /// Registers `feature`'s `engine` route, reading `weights`, for `role` through the shared tool desk. A choice that
    /// names this route under another model id follows it to the id it has now, so it still resolves: version 0.2.1
    /// and earlier registered the art, text and repair routes under the id of the model whose network they share.
    fn register(&self, role: &Role, feature: &Feature, engine: &str, weights: &Path) -> Result<LocalEnabled, String> {
        // A second client over the same store: the desk takes its client, and this one keeps serving.
        let desk_client = AiClient::new(self.app.clone(), SharedStore::new(&self.store), Arc::new(EnvStore::new()));
        let desk = ToolDesk::new(desk_client, SharedStore::new(&self.store), None);
        let enabled = desk.enable_native_with(feature, engine, weights).map_err(|e| e.to_string())?;
        let store = SharedStore::new(&self.store).load().map_err(|e| e.to_string())?;
        let stale = |b: &Binding| b.role == role.id && b.connection == enabled.connection && b.model != enabled.model;
        if store.defaults.iter().any(stale) {
            desk.choose(role, &enabled.connection, &enabled.model).map_err(|e| e.to_string())?;
        }
        if store.apps.get(&self.app).is_some_and(|app| app.overrides.iter().any(stale)) {
            self.client.bind(role, &enabled.connection, &enabled.model).map_err(|e| e.to_string())?;
        }
        self.client.unload_model(&enabled.connection, &enabled.model);
        Ok(enabled)
    }

    /// Carries the art, text and compression-repair routes that version 0.2.1 and earlier registered under another
    /// model's id (the General and web-photo models', whose networks they share) over to their own ids, with the same
    /// files, and the tools' choices with them, so the shared request log names the model that runs. Such a route is
    /// told by its engine, the old id and the route's own name; one whose file is gone is left as it is. Writes
    /// nothing when there is nothing to carry over.
    pub fn carry_over_model_ids(&self) -> Result<(), InferenceError> {
        let setup = |e: String| InferenceError::Setup(e);
        let store = SharedStore::new(&self.store).load().map_err(|e| setup(e.to_string()))?;
        let earlier = [
            (&self.art, art_feature(), repixel_upscale_burn::ENGINE, repixel_upscale_burn::MODEL_ID),
            (&self.art, art_feature(), repixel_upscale_candle::ENGINE, repixel_upscale_candle::MODEL_ID),
            (&self.text, text_feature(), repixel_upscale_burn::ENGINE, repixel_upscale_burn::WEB_PHOTO_MODEL_ID),
            (&self.repair, repair_feature(), repixel_upscale_burn::ENGINE, repixel_upscale_burn::WEB_PHOTO_MODEL_ID),
        ];
        for (role, feature, engine, old) in earlier {
            let feature = feature.map_err(setup)?;
            let Some(route) = feature.engine_recipe(engine).and_then(|r| r.native.iter().find(|n| n.provider == engine)) else {
                continue;
            };
            let file = store
                .connections
                .iter()
                .filter(|c| c.provider == engine)
                .flat_map(|c| &c.models)
                .find(|m| m.id.as_str() == old && m.label == route.label)
                .and_then(|m| m.local_file.as_deref())
                .map(PathBuf::from)
                .filter(|f| f.is_file());
            if let Some(file) = file {
                self.register(role, &feature, engine, &file).map_err(setup)?;
            }
        }
        Ok(())
    }

    /// Makes `file` the upscale model: the publisher's `.pth` checkpoint (converted to safetensors in the models
    /// folder, without executing it) or an already converted `.safetensors`. Checks that it is the network before
    /// registering it with the shared client. The role is bound to it only if nothing else was chosen.
    pub fn install_upscaler(&self, file: &Path) -> Result<Installed, InferenceError> {
        self.install_upscaler_in(file, &self.models_for_writing()?)
    }

    /// [`Inference::install_upscaler`] into the models folder `models`.
    pub(crate) fn install_upscaler_in(&self, file: &Path, models: &Path) -> Result<Installed, InferenceError> {
        let extension = file.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
        if download::files(Downloadable::Repair)?.first().is_some_and(|f| download::check(file, f).is_ok()) {
            return Err(InferenceError::Install(
                "this is the compression-repair model: download it with Compression repair's Download, or `repixel-cli models download compression`".to_owned(),
            ));
        }
        if extension.as_deref() == Some("gguf") {
            return Err(InferenceError::Install(
                "a .gguf file is not an upscale model. The model that removes dust and adds color installs with its own download in Dust and Scratches or Colorize, or `repixel-cli models download dust`"
                    .to_owned(),
            ));
        }
        // A file a model's download fetches is that model; any other is told apart by what it holds.
        match download::pinned_upscaler(file) {
            Some(UpscaleModel::WebPhoto) => return self.install_web_photo(file, models),
            Some(UpscaleModel::Text) => return self.install_text(file, models),
            Some(UpscaleModel::Photo) => return self.install_photo(file, models),
            Some(UpscaleModel::PhotoFast) => return self.install_photo_fast(file, models),
            Some(UpscaleModel::Art) => return self.install_srvgg(UpscaleModel::Art, file, models),
            Some(UpscaleModel::General) => return self.install_srvgg(UpscaleModel::General, file, models),
            Some(which @ (UpscaleModel::FineDetail | UpscaleModel::FineDetailLight)) => {
                let version = FineDetailVersion::of(which).unwrap_or_default();
                let done = self.install_fine_detail_in(version, file, false, models)?;
                let weights = models.join(WEIGHTS_FOLDER).join(feature::fine_detail_files(version).quantized_file());
                return Ok(Installed { which, model: done.model, weights, bound: done.bound });
            }
            None => {}
        }
        if extension.as_deref() == Some("safetensors") && repixel_upscale_burn::Kind::of_file(file) == Some(repixel_upscale_burn::Kind::Dat) {
            return self.install_photo(file, models);
        }
        if extension.as_deref() == Some("safetensors") && repixel_upscale_burn::Kind::of_file(file) == Some(repixel_upscale_burn::Kind::RealPlksr) {
            return self.install_web_photo(file, models);
        }
        self.install_srvgg(UpscaleModel::General, file, models)
    }

    /// Installs a compact Real-ESRGAN network (the General or the art model) from its checkpoint (converted into the
    /// models folder `models` without executing it) or a converted safetensors file, registered where it is, on both
    /// routes.
    fn install_srvgg(&self, which: UpscaleModel, file: &Path, models: &Path) -> Result<Installed, InferenceError> {
        let _guard = self.installing(which)?;
        let install = |e: String| InferenceError::Install(e);
        let extension = file.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
        let (weights_file, label, feature) = match which {
            UpscaleModel::Art => (ART_WEIGHTS_FILE, ART_LABEL, art_feature()),
            _ => (WEIGHTS_FILE, repixel_upscale_candle::MODEL_LABEL, upscale_feature()),
        };
        let card = repixel_upscale_burn::graphics_card_answers();
        let check = |path: &Path| {
            // Candle converts mixed precision to f32. Burn needs every active tensor stored as f32.
            let layout = repixel_upscale_candle::check_weights(path).map_err(|e| install(e.to_string()))?;
            let burn = card && Tiling::srvgg(layout, path, true).usable_edge().is_some();
            let candle = Tiling::srvgg(layout, path, false).usable_edge().is_some();
            if burn || candle { Ok((burn, candle)) } else { Err(install(format!("{} needs valid 4× weights and enough memory for one tile.", which.label()))) }
        };
        let (weights, (burn, candle)) = match extension.as_deref() {
            Some("pth") => {
                self.refuse_second_copy(Downloadable::Upscaler(which), models)?;
                let folder = models.join(WEIGHTS_FOLDER);
                std::fs::create_dir_all(&folder).map_err(|e| install(format!("the models folder could not be made: {}", e.kind())))?;
                let staging = tempfile::tempdir_in(&folder).map_err(|e| install(e.kind().to_string()))?;
                let staged = staging.path().join(weights_file);
                repixel_upscale_candle::pth_to_safetensors(file, &staged).map_err(|e| install(e.to_string()))?;
                let routes = check(&staged)?;
                let out = folder.join(weights_file);
                std::fs::rename(staged, &out).map_err(|e| install(e.kind().to_string()))?;
                (out, routes)
            }
            Some("safetensors") => (file.to_path_buf(), check(file)?),
            _ => return Err(install("choose the model's .pth or .safetensors file".to_owned())),
        };
        let weights = std::path::absolute(&weights).map_err(|e| install(e.kind().to_string()))?;
        if which == UpscaleModel::General {
            self.install_weak_denoise(file, &weights, models)?;
        }
        let feature = feature.map_err(install)?;
        let role = self.role(which);
        let gpu = !candle || room::System::here().prefers_gpu(burn);
        let (preferred, other) =
            if gpu { (repixel_upscale_burn::ENGINE, repixel_upscale_candle::ENGINE) } else { (repixel_upscale_candle::ENGINE, repixel_upscale_burn::ENGINE) };
        let enabled = self.register(role, &feature, preferred, &weights).map_err(install)?;
        let mut bound = enabled.bound;
        if burn && candle {
            self.register(role, &feature, other, &weights).map_err(install)?;
        }
        // ToolDesk names native connections local-<feature>-<provider>. Leave custom choices alone.
        if (gpu || !burn)
            && let Ok(Some(route)) = self.client.local_route_for(role)
            && route.connection.as_str() == format!("local-{}-{other}", feature.id)
        {
            self.client.bind(role, &enabled.connection, &enabled.model).map_err(|e| install(e.to_string()))?;
            bound = true;
        }
        self.tile_limits.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&which);
        Ok(Installed { which, model: label.to_owned(), weights, bound })
    }

    /// Converts the General model's weak-denoise sibling beside its installed `weights` when its published checkpoint
    /// is beside the `source` file or already in the models folder `models` (the download fetches both). Without it the
    /// denoise strength stays at the model as published.
    fn install_weak_denoise(&self, source: &Path, weights: &Path, models: &Path) -> Result<(), InferenceError> {
        let install = |e: String| InferenceError::Install(e);
        let Some(file) = download::files(Downloadable::Upscaler(UpscaleModel::General))?.into_iter().find(|f| f.filename == feature::WEAK_DENOISE_FILE) else {
            return Ok(());
        };
        let candidates = [source.with_file_name(&file.filename), models.join(&file.folder).join(&file.filename)];
        let Some(pth) = candidates.into_iter().find(|p| download::check(p, &file).is_ok()) else { return Ok(()) };
        let Some(out) = denoise_path(weights) else { return Ok(()) };
        repixel_upscale_candle::pth_to_safetensors(&pth, &out).map_err(|e| install(format!("{}: {e}", file.filename)))?;
        Ok(())
    }

    /// Installs the text model from its checkpoint: converted into the models folder (without executing it), checked
    /// by loading it on the graphics card, and registered for its own tool.
    fn install_text(&self, file: &Path, models: &Path) -> Result<Installed, InferenceError> {
        let _guard = self.installing(UpscaleModel::Text)?;
        let install = |e: String| InferenceError::Install(e);
        if !repixel_upscale_burn::graphics_card_answers() {
            return Err(install("the text model needs a graphics card, and none answered".to_owned()));
        }
        self.refuse_second_copy(Downloadable::Upscaler(UpscaleModel::Text), models)?;
        let folder = models.join(WEIGHTS_FOLDER);
        std::fs::create_dir_all(&folder).map_err(|e| install(format!("the models folder could not be made: {}", e.kind())))?;
        let weights = std::path::absolute(folder.join(TEXT_WEIGHTS_FILE)).map_err(|e| install(e.kind().to_string()))?;
        // The converter writes the checkpoint's tensors as they are; the runner checks every name and shape on load.
        repixel_upscale_candle::face_pth_to_safetensors(file, &weights).map_err(|e| install(e.to_string()))?;
        repixel_upscale_burn::LoadedBurn::load_as(&weights, repixel_upscale_burn::Kind::RealPlksr).map_err(|e| install(e.to_string()))?;
        let feature = text_feature().map_err(install)?;
        let enabled = self.register(&self.text, &feature, repixel_upscale_burn::ENGINE, &weights).map_err(install)?;
        Ok(Installed { which: UpscaleModel::Text, model: TEXT_LABEL.to_owned(), weights, bound: enabled.bound })
    }

    /// Installs the faster photo model from its checkpoint: converted into the models folder (without executing it),
    /// checked by loading it on the graphics card, and registered for its own tool.
    fn install_photo_fast(&self, file: &Path, models: &Path) -> Result<Installed, InferenceError> {
        let _guard = self.installing(UpscaleModel::PhotoFast)?;
        let install = |e: String| InferenceError::Install(e);
        if !repixel_upscale_burn::graphics_card_answers() {
            return Err(install("the photo model needs a graphics card, and none answered".to_owned()));
        }
        self.refuse_second_copy(Downloadable::Upscaler(UpscaleModel::PhotoFast), models)?;
        let folder = models.join(WEIGHTS_FOLDER);
        std::fs::create_dir_all(&folder).map_err(|e| install(format!("the models folder could not be made: {}", e.kind())))?;
        let weights = std::path::absolute(folder.join(feature::PHOTO_FAST_WEIGHTS_FILE)).map_err(|e| install(e.kind().to_string()))?;
        // The converter writes the checkpoint's tensors as they are; the runner checks every name and shape on load.
        repixel_upscale_candle::face_pth_to_safetensors(file, &weights).map_err(|e| install(e.to_string()))?;
        repixel_upscale_burn::LoadedBurn::load_as(&weights, repixel_upscale_burn::Kind::Rrdb).map_err(|e| install(e.to_string()))?;
        let feature = feature::photo_fast_feature().map_err(install)?;
        let enabled = self.register(&self.photo_fast, &feature, repixel_upscale_burn::ENGINE, &weights).map_err(install)?;
        Ok(Installed { which: UpscaleModel::PhotoFast, model: repixel_upscale_burn::RRDB_LABEL.to_owned(), weights, bound: enabled.bound })
    }

    /// Installs a DAT safetensors file as the photo model: checked by loading it on the graphics card, copied into
    /// the shared models folder and registered for its own tool.
    fn install_photo(&self, file: &Path, models: &Path) -> Result<Installed, InferenceError> {
        let _guard = self.installing(UpscaleModel::Photo)?;
        let install = |e: String| InferenceError::Install(e);
        if !repixel_upscale_burn::graphics_card_answers() {
            return Err(install("the photo model needs a graphics card, and none answered".to_owned()));
        }
        let max_pixels = PhotoLayout::from_weights(file).map_or(0, PhotoLayout::max_pixels);
        let tiling = Tiling { context: repixel_upscale_burn::PHOTO_OVERLAP, max_pixels, blends: true };
        if tiling.usable_edge().is_none() {
            return Err(install("Photo needs valid DAT weights and enough memory for one tile.".to_owned()));
        }
        repixel_upscale_burn::LoadedBurn::load_as(file, repixel_upscale_burn::Kind::Dat).map_err(|e| install(e.to_string()))?;
        self.refuse_second_copy(Downloadable::Upscaler(UpscaleModel::Photo), models)?;
        let folder = models.join(WEIGHTS_FOLDER);
        std::fs::create_dir_all(&folder).map_err(|e| install(format!("the models folder could not be made: {}", e.kind())))?;
        let weights = std::path::absolute(folder.join(feature::PHOTO_FILE)).map_err(|e| install(e.kind().to_string()))?;
        if std::path::absolute(file).ok().as_deref() != Some(weights.as_path()) {
            let partial = weights.with_extension("safetensors.partial");
            std::fs::copy(file, &partial).map_err(|e| install(format!("the model could not be copied: {}", e.kind())))?;
            std::fs::rename(&partial, &weights).map_err(|e| install(format!("the model could not be put in place: {}", e.kind())))?;
        }
        let feature = feature::photo_feature().map_err(install)?;
        let enabled = self.register(&self.photo, &feature, repixel_upscale_burn::ENGINE, &weights).map_err(install)?;
        Ok(Installed { which: UpscaleModel::Photo, model: repixel_upscale_burn::PHOTO_LABEL.to_owned(), weights, bound: enabled.bound })
    }

    /// Installs a RealPLKSR safetensors file as the web-photo model: checked by loading it on the graphics card,
    /// copied into the shared models folder (beside the General model) and registered for its own tool.
    fn install_web_photo(&self, file: &Path, models: &Path) -> Result<Installed, InferenceError> {
        let _guard = self.installing(UpscaleModel::WebPhoto)?;
        let install = |e: String| InferenceError::Install(e);
        if !repixel_upscale_burn::graphics_card_answers() {
            return Err(install("the web-photo model needs a graphics card, and none answered".to_owned()));
        }
        let scale = repixel_upscale_burn::LoadedBurn::load_as(file, repixel_upscale_burn::Kind::RealPlksr).map_err(|e| install(e.to_string()))?.scale();
        if scale != self.native_scale(UpscaleModel::WebPhoto) {
            return Err(install(format!("Web Photo needs a 4× model. This file contains a {scale}× model.")));
        }
        if Tiling::web_photo(repixel_upscale_burn::plksr_max_pixels(Some(file))).usable_edge().is_none() {
            return Err(install("Web Photo cannot fit a tile with enough overlap on this graphics card.".to_owned()));
        }
        self.refuse_second_copy(Downloadable::Upscaler(UpscaleModel::WebPhoto), models)?;
        let folder = models.join(WEIGHTS_FOLDER);
        std::fs::create_dir_all(&folder).map_err(|e| install(format!("the models folder could not be made: {}", e.kind())))?;
        let weights = std::path::absolute(folder.join(WEB_PHOTO_FILE)).map_err(|e| install(e.kind().to_string()))?;
        if std::path::absolute(file).ok().as_deref() != Some(weights.as_path()) {
            let partial = weights.with_extension("safetensors.partial");
            std::fs::copy(file, &partial).map_err(|e| install(format!("the model could not be copied: {}", e.kind())))?;
            std::fs::rename(&partial, &weights).map_err(|e| install(format!("the model could not be put in place: {}", e.kind())))?;
        }
        let feature = web_photo_feature().map_err(install)?;
        let enabled = self.register(&self.web_photo, &feature, repixel_upscale_burn::ENGINE, &weights).map_err(install)?;
        self.tile_limits.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&UpscaleModel::WebPhoto);
        Ok(Installed { which: UpscaleModel::WebPhoto, model: repixel_upscale_burn::WEB_PHOTO_LABEL.to_owned(), weights, bound: enabled.bound })
    }

    /// Starts one tile — `w × h` RGB8 pixels — as a job of the shared client. The tile must be at most
    /// [`MAX_TILE_PIXELS`]; poll the returned job until it is done.
    pub fn start_tile(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<TileJob, InferenceError> {
        self.start_tile_for(UpscaleModel::General, rgb, w, h)
    }

    /// Starts one tile of `model`, as [`Inference::start_tile`] does for the General model.
    pub fn start_tile_for(&self, model: UpscaleModel, rgb: Vec<u8>, w: u32, h: u32) -> Result<TileJob, InferenceError> {
        self.start_tile_with(model, rgb, w, h, None, None)
    }

    /// Starts one tile of `model` with the General model's denoise strength `denoise` (0 to 1; `None` or another
    /// model: as published) and the fine-detail model's strength `creativity` (0 to 8; `None`: its default).
    pub fn start_tile_with(
        &self,
        model: UpscaleModel,
        rgb: Vec<u8>,
        w: u32,
        h: u32,
        denoise: Option<f32>,
        creativity: Option<u32>,
    ) -> Result<TileJob, InferenceError> {
        self.submit_tile(model, rgb, (w, h), denoise, creativity, None)
    }

    fn submit_tile(
        &self,
        model: UpscaleModel,
        rgb: Vec<u8>,
        (w, h): (u32, u32),
        denoise: Option<f32>,
        creativity: Option<u32>,
        expected: Option<(&ModelRun<'_>, FileStamp)>,
    ) -> Result<TileJob, InferenceError> {
        if let Some(reason) = refused_here(model, &self.default_models) {
            return Err(InferenceError::Run(reason));
        }
        let limit = self.model_limit(model);
        if model == UpscaleModel::General && denoise.is_some_and(|v| v < 1.0) && !matches!(limit, ModelLimit::Srvgg { denoise: true, .. }) {
            return Err(InferenceError::Run(
                "General’s denoise weights are missing, damaged or incompatible. Reinstall them or set denoise to 100%.".to_owned(),
            ));
        }
        let fits = match limit {
            ModelLimit::Photo(layout) => layout.fits(w, h),
            _ => u64::from(w) * u64::from(h) <= limit.pixels(),
        };
        if !fits {
            return Err(InferenceError::Run("the tile is larger than the model takes".to_owned()));
        }
        let role = self.role(model);
        let png = tile::encode_rgb(rgb, w, h).map_err(InferenceError::Run)?;
        let payload = Payload::inline("image/png", png).map_err(|e| InferenceError::Run(e.to_string()))?;
        let mut request = Request::new(role.capability.clone()).with_input(InputRole::Source, payload);
        if let Some(strength) = denoise.filter(|_| model == UpscaleModel::General) {
            request = request.with_param(repixel_upscale_candle::DENOISE_PARAM, serde_json::json!(f64::from(strength.clamp(0.0, 1.0))));
        }
        if let Some(level) = creativity.filter(|_| model.is_fine_detail()) {
            request = request.with_param(repixel_upscale_diffusion::CREATIVITY_PARAM, serde_json::json!(level));
        }
        let plan = |request| self.client.plan(role, request).map_err(|e| InferenceError::Run(e.to_string()));
        let plan = match expected {
            Some((run, store)) => run.checked_plan(store, || plan(request.clone()))?,
            None => plan(request)?,
        };
        // A local model sends nothing anywhere; the default ledger is enough for it (a remote route would need the
        // person's agreement, which this adapter never assumes).
        let job = self.client.start(&plan, &ConsentLedger::default()).map_err(|e| InferenceError::Run(e.to_string()))?;
        Ok(TileJob::new(job))
    }
}

/// The version of Fine detail for this computer: the light one where its memory is enough for that one only.
pub fn recommended_fine_detail() -> FineDetailVersion {
    room::recommended_here()
}

/// Why `model` cannot run on this computer whatever is installed: Fine detail where this computer does not meet its
/// requirements ([`room`]), with what was accepted in the models folder `models`.
fn refused_here(model: UpscaleModel, models: &Path) -> Option<String> {
    Large::of(model).and_then(|large| large.offered(&room::Computer::this_one(Some(models))).err())
}

/// A route's label as people see the model: its name without where it runs (", graphics card", ", processor"),
/// which the shared store's route labels (and a local connection's label, the same) carry and RePixel reports apart,
/// as the devices a model runs on.
fn model_name(label: String) -> String {
    match label.strip_suffix(", graphics card").or_else(|| label.strip_suffix(", processor")) {
        Some(name) => name.to_owned(),
        None => label,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_settings_write_during_planning_discards_the_first_plan() {
        let dir = tempfile::tempdir().unwrap();
        let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
        let model = UpscaleModel::General;
        let role = inference.role(model);
        let feature = upscale_feature().unwrap();
        let register = |name: &str| {
            let file = dir.path().join(name);
            if !file.exists() {
                std::fs::write(&file, b"planning only").unwrap();
            }
            inference.register(role, &feature, "candle", &file).unwrap();
        };
        register("original.safetensors");
        let run = inference.begin_run(model).unwrap();
        let plan = || {
            let payload = Payload::inline("image/png", tile::encode_rgb(vec![0; 12], 2, 2).unwrap()).unwrap();
            let request = Request::new(role.capability.clone()).with_input(InputRole::Source, payload);
            Ok(inference.client.plan(role, request).unwrap())
        };
        let mut attempts = 0;
        run.checked_plan(run.checked_store().unwrap(), || {
            attempts += 1;
            if attempts == 1 {
                register("alternate.safetensors");
                let stale = plan();
                register("original.safetensors");
                stale
            } else {
                plan()
            }
        })
        .unwrap();
        assert_eq!(attempts, 2);

        let shared = SharedStore::new(&inference.store);
        let rename = || shared.update(|store| store.connections[0].label.push('!')).unwrap();
        let mut first = true;
        let fresh = run
            .checked_plan(run.checked_store().unwrap(), || {
                let candidate = plan();
                if first {
                    rename();
                    first = false;
                }
                candidate
            })
            .unwrap();
        assert_eq!(fresh.connection_label(), shared.load().unwrap().connections[0].label);

        let unstable = run.checked_plan(run.checked_store().unwrap(), || {
            rename();
            plan()
        });
        assert!(matches!(unstable, Err(InferenceError::Run(reason)) if reason.contains("kept changing")));

        let changed = run.checked_plan(run.checked_store().unwrap(), || {
            register("alternate.safetensors");
            plan()
        });
        assert!(matches!(changed, Err(InferenceError::Run(reason)) if reason.contains("model changed")));
    }

    #[test]
    fn the_role_asks_for_the_well_known_upscale_capability() {
        let role = upscale_role().unwrap();
        assert_eq!(role.capability.to_string(), UPSCALE_CAPABILITY);
        assert_eq!(role.inputs, vec![InputRole::Source]);
    }

    /// With an empty shared store nothing is bound: the client must say the role cannot run, never report it
    /// ready.
    #[test]
    fn an_empty_store_reports_upscaling_unavailable() {
        let dir = tempfile::tempdir().unwrap();
        let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
        match inference.upscale_status() {
            UpscaleStatus::Unavailable { reason } => assert!(!reason.is_empty()),
            ready => panic!("nothing is installed, got {ready:?}"),
        }
    }

    /// Each tool's routes name a model of that tool alone, so the shared request log names the model that ran, and a
    /// runner answers for every route (without one a route fails only when its model first runs).
    #[test]
    fn every_route_names_its_own_tools_model_and_a_runner_answers_for_it() {
        let registry = engines();
        let tools = [
            upscale_feature(),
            feature::photo_feature(),
            feature::photo_fast_feature(),
            web_photo_feature(),
            art_feature(),
            text_feature(),
            repair_feature(),
            dust_feature(),
            fine_detail_feature(FineDetailVersion::Full),
            fine_detail_feature(FineDetailVersion::Light),
            face_feature(),
        ];
        let mut tool_of = std::collections::HashMap::new();
        for tool in tools {
            let tool = tool.unwrap();
            for route in tool.locals.iter().flat_map(|recipe| &recipe.native) {
                assert!(registry.find(&route.provider, &route.model).is_some(), "no {} runner for {}'s {}", route.provider, tool.id, route.model);
                let first = tool_of.entry(route.model.clone()).or_insert_with(|| tool.id.clone());
                assert_eq!(*first, tool.id, "{first} and {} would both be logged as {}", tool.id, route.model);
            }
        }
    }

    #[test]
    fn custom_transformer_names_allow_both_published_sizes() {
        for version in FineDetailVersion::ALL {
            let dir = tempfile::tempdir().unwrap();
            let model = version.model();
            let files = feature::fine_detail_files(version);
            let published = download::files(Downloadable::Upscaler(model)).unwrap();
            let (transformer, companions) = published.split_first().unwrap();
            let original = transformer.size_bytes;
            for file in companions {
                std::fs::File::create(dir.path().join(&file.filename)).unwrap().set_len(file.size_bytes).unwrap();
            }
            let packed = feature::fine_detail_q8_file(version).size_bytes;
            let custom = match version {
                FineDetailVersion::Full => "diffusion_pytorch_model.safetensors",
                FineDetailVersion::Light => "kandinsky-imagesr-2.0-flash-custom.safetensors",
            };
            let accepts = |name: &str, size| {
                let path = dir.path().join(name);
                std::fs::File::create(&path).unwrap().set_len(size).unwrap();
                let valid = Weights::read(model, &path).is_some();
                std::fs::remove_file(path).unwrap();
                valid
            };
            for size in [original, packed] {
                assert!(accepts(custom, size));
                assert!(!accepts(custom, size - 1));
                assert!(!accepts(custom, size + 1));
            }
            assert!(!accepts(files.transformer_file(), packed));
            assert!(!accepts(files.quantized_file(), original));
        }
    }

    #[test]
    fn fine_detail_only_offers_complete_installations() {
        use FineDetailVersion::{Full, Light};
        let dir = tempfile::tempdir().unwrap();
        let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
        let decoder = dir.path().join(repixel_upscale_diffusion::VAE_FILE);
        let config = |v| dir.path().join(feature::fine_detail_files(v).config_file());
        let transformer = |v| dir.path().join(feature::fine_detail_files(v).quantized_file());
        let config_size = |v| match v {
            Full => feature::FINE_DETAIL_CONFIG_BYTES,
            Light => feature::FINE_DETAIL_LIGHT_CONFIG_BYTES,
        };
        // Sparse stand-ins exercise file checks without loading model data.
        let resize = |file: &Path, bytes| std::fs::File::create(file).unwrap().set_len(bytes).unwrap();
        let ready = |v: FineDetailVersion| matches!(inference.status(v.model()), UpscaleStatus::Ready { .. });
        let supported = |v: FineDetailVersion| refused_here(v.model(), &inference.default_models).is_none();
        for v in [Full, Light] {
            let transformer = transformer(v);
            resize(&transformer, feature::fine_detail_q8_file(v).size_bytes);
            resize(&config(v), config_size(v));
            let feature = fine_detail_feature(v).unwrap();
            inference.register(inference.role(v.model()), &feature, repixel_upscale_diffusion::ENGINE, &transformer).unwrap();
        }

        assert!(!ready(Full) && !ready(Light));
        resize(&decoder, feature::FINE_DETAIL_VAE_BYTES);
        for v in [Full, Light] {
            assert_eq!(ready(v), supported(v));
            std::fs::remove_file(config(v)).unwrap();
            assert!(!ready(v));
            if v == Full {
                assert_eq!(inference.fine_detail_version(), Light);
            }
            resize(&config(v), config_size(v));
            assert_eq!(ready(v), supported(v));
        }
        for (file, owner) in
            [(config(Full), Some(Full)), (transformer(Full), Some(Full)), (config(Light), Some(Light)), (transformer(Light), Some(Light)), (decoder, None)]
        {
            let check = |unavailable: bool| {
                for v in [Full, Light] {
                    let blocked = unavailable && owner.is_none_or(|version| version == v);
                    assert_eq!(ready(v), !blocked && supported(v));
                    assert_eq!(inference.begin_run(v.model()).is_err(), blocked);
                }
                if unavailable && owner == Some(Full) {
                    assert_eq!(inference.fine_detail_version(), Light);
                }
            };
            let size = file.metadata().unwrap().len();
            let run = inference.begin_run(owner.unwrap_or(Full).model()).unwrap();
            for invalid in [0, size - 1, size + 1] {
                resize(&file, invalid);
                check(true);
                assert!(run.check().is_err());
            }
            drop(run);
            resize(&file, size);
            check(false);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let permissions = file.metadata().unwrap().permissions();
                std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).unwrap();
                // Privileged users can still read a file with no permission bits.
                check(std::fs::File::open(&file).is_err());
                std::fs::set_permissions(file, permissions).unwrap();
                check(false);
            }
        }
        assert_eq!(inference.fine_detail_version(), recommended_fine_detail());
    }

    /// The shared client takes only some kinds of weight file, so a model whose file it refuses would fail once
    /// downloaded.
    #[test]
    fn the_dust_models_file_can_be_registered_and_a_missing_transformer_is_noticed() {
        let dir = tempfile::tempdir().unwrap();
        let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
        let [vae, transformer] = [repixel_upscale_diffusion::KLEIN_VAE_FILE, repixel_upscale_diffusion::KLEIN_FILE].map(|f| dir.path().join(f));
        std::fs::write(&vae, b"a stand-in").unwrap();
        std::fs::write(&transformer, b"a stand-in").unwrap();
        inference.register(&inference.dust, &dust_feature().unwrap(), repixel_upscale_diffusion::ENGINE, &vae).unwrap();
        assert_eq!(inference.running_file(&inference.dust), Some(vae));
        let ready = |i: &Inference| matches!(i.dust_status(), UpscaleStatus::Ready { .. });
        assert_eq!(ready(&inference), Large::Dust.offered(&room::Computer::this_one(None)).is_ok(), "{:?}", inference.dust_status());
        std::fs::remove_file(&transformer).unwrap();
        assert!(!ready(&inference), "half a model is not ready");
    }

    #[test]
    fn files_that_are_not_the_model_are_not_installed() {
        let dir = tempfile::tempdir().unwrap();
        let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
        let junk = dir.path().join("junk.pth");
        std::fs::write(&junk, b"not a checkpoint").unwrap();
        assert!(inference.install_upscaler(&junk).is_err());
        assert!(inference.install_upscaler(&dir.path().join("model.onnx")).is_err());
        assert!(matches!(inference.upscale_status(), UpscaleStatus::Unavailable { .. }), "nothing was registered");
    }
}
