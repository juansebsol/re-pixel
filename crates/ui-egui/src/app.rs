//! The desktop app: the engine, the framework shell and host around it, the menus and settings, and the run entry
//! point.

use crate::commands::{AppCommands, CompareCommands, EnhanceCommands, FileCommands, PanelCommands};
use crate::download_failed::{self, FailedDownload};
use crate::fine_detail::Offered;
use crate::loader::Loader;
use crate::menus::Menus;
use crate::panels;
use crate::preferences::{AppPreferences, FolderChange, FolderLink, FolderView};
use crate::settings::{self, Prefs};
use crate::tr::Tr;
use crate::viewport::Viewport;
use craft::behavior::IconId;
use craft::behavior::placement::Defaults;
use craft::dialogs::service::{FilePanels, FileService};
use craft::egui::{Context, Ui, ViewportCommand};
use craft::host::{AppInfo, Files, Host, Jobs, PickId, PickRequest, Picked, ThreadJobs, Wake};
use craft::menu::{CommandRef, ItemState};
use craft::settings::{Location, SettingsStore};
use craft::theme::ThemeId;
use craft::theme::TypeRole;
use craft::theme::variant::{Emphasis, Tone, Variant};
use craft::ui::bars::StatusItem;
use craft::ui::canvas::ViewCommands;
use craft::ui::choice::{Checkbox, Segmented};
use craft::ui::contract::{Bind, CommandSet as _, Entry, Props as _, Show as _, ShowContainer as _, Sizing, Tracked};
use craft::ui::display::{Badge, Divider, Icon, Shade, Text};
use craft::ui::form::{Field, FieldGroup, Help};
use craft::ui::layout::RowAlign;
use craft::ui::layout_components::{Row, Stack};
use craft::ui::notices::{Notice, NoticeAction};
use craft::ui::patterns::form_dialogs::{AboutDialog, AboutInfo, Credits};
use craft::ui::patterns::preferences::{PreferencesState, PreferencesWindow, SettingsDocument};
use craft::ui::primitives::IconSpec;
use craft::ui::runtime::access::{Politeness, announce};
use craft::ui::runtime::commands::{CommandInput, CommandState, CommandStates};
use craft::ui::runtime::env::{Label, RootEnv, WindowKey};
use craft::ui::runtime::frame::{FrameInput, FrameOutput};
use craft::ui::sections::GroupBox;
use craft::ui::shell::app::{AppSpec, ShellApp};
use craft::ui::shell::embed::CloseDecision;
use craft::ui::shell::{AppShell, Slot, SlotSize};
use craft::window::Prefix;
use craft::window::policy;
use craft::window::restore::Store;
use raw_window_handle::{DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle};
use repixel_core::{Colorize, ComparisonMode, DustRemoval, FineDetailVersion, ScaleRequest, UpscaleModel};
use repixel_engine::{Availability, Command, DownloadModel, Engine, EngineError, Event, JobKind, Outcome, Services, UnreadCard};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use web_time::Instant;

/// The app id: the Wayland app id and the name the window placement is stored under.
pub const APP_ID: &str = "repixel";

/// The theme RePixel draws with: near-black surfaces that keep the picture the brightest thing in the window, with
/// a blue accent. It has a light variant for the Light appearance.
const THEME: &str = "craft.graphite";

/// The first window's size and the smallest window, in points.
const WINDOW: [f32; 2] = [1440.0, 900.0];
const WINDOW_MIN: [f32; 2] = [960.0, 600.0];

/// The image types the Open dialog offers: the formats `repixel-image-io` opens.
const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "tif", "tiff"];

/// The weights files Install Model offers: the publisher's checkpoint and its converted form.
const MODEL_EXTENSIONS: &[&str] = &["pth", "safetensors"];

/// Which Open dialog an answer belongs to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pick {
    Images,
    Folder,
    Model,
    ExportFolder,
    /// The files of a model whose download failed.
    Downloaded(DownloadModel),
}

/// The open Preferences window: the settings model it edits, with the app's own part (the Models page), its own
/// state, and the link through which the Models page asks for a change of folder.
struct PrefsWindow {
    document: SettingsDocument<Prefs, AppPreferences>,
    state: PreferencesState,
    folder: Rc<FolderLink>,
}

/// The desktop app's state: the engine, the translator, the host services, settings and the presentation state.
pub struct RePixelApp {
    engine: Engine,
    tr: Tr,
    env: RootEnv,
    ctx: Option<Context>,
    host: Option<Arc<Host>>,
    files: Option<(Arc<FileService>, FilePanels)>,
    picks: Vec<(PickId, Pick)>,
    settings: SettingsStore<Prefs>,
    prefs_window: Option<PrefsWindow>,
    about_open: bool,
    menus: Option<Menus>,
    command_states: Tracked<CommandStates>,
    pub(crate) loader: Option<Loader>,
    pub(crate) viewport: Viewport,
    /// The readout the status bar shows next to the zoom.
    pub(crate) status_item: StatusItem,
    /// The last command error, shown in the status bar until the next command succeeds.
    last_error: Option<String>,
    /// The last thing that finished in the background ("Saved as …"), shown when there is no error.
    notice: Option<String>,
    /// The Enhancement panel's field drafts, kept between passes.
    pub(crate) drafts: panels::Drafts,
    /// The view bar's height as last drawn, so the image list's divider can be placed above it; 0 until drawn.
    pub(crate) view_bar_height: f32,
    /// What `models.status` reported at start: read once, since it reads the shared store from disk.
    models: BTreeMap<UpscaleModel, Availability>,
    /// Whether faces can be restored, as `models.status` last reported.
    faces: Availability,
    /// Whether the General model's denoise weights are installed, as `models.status` last reported.
    denoise: bool,
    /// Whether compression can be repaired, as `models.status` last reported.
    compression: Availability,
    /// Whether dust and scratches can be removed, and pictures colorized, as `models.status` last reported.
    dust: Availability,
    /// The download window of a model whose terms must be accepted first (the face model's), or that needs more of
    /// the computer than room for its files (the fine-detail model's), while it is open.
    pub(crate) download_window: Option<DownloadWindow>,
    /// The window of a download that failed, while it is open.
    pub(crate) failed_download: Option<FailedDownload>,
    /// The export window while it is open (Export at the panel's foot, or the menu's Export…).
    pub(crate) export_window: Option<ExportWindow>,
    /// Download jobs started from the window, and the model each makes the one in use when it is done.
    downloads_after: Vec<(repixel_core::JobId, DownloadModel)>,
    /// Whether the dust and color model's download was last opened to colorize, not to remove dust.
    colorize_after: bool,
    /// What each model's download fetches, in bytes, as the engine reported it at start.
    download_bytes: Vec<(DownloadModel, u64)>,
    /// Whether this computer has the memory for both versions of Fine detail, so there is one to choose.
    fine_detail_choice: bool,
    /// When a long enhancement's progress was last announced, so it is announced every so often, not every tile.
    progress_said: Option<Instant>,
}

/// A run with at least this much time left, in seconds, has its progress announced.
const ANNOUNCE_LONGER_THAN: f32 = 30.0;
/// The least time between two progress announcements, in seconds.
const ANNOUNCE_EVERY: f32 = 20.0;

/// A model a download window offers: its files' terms and what installing it needs, as the engine reports them.
struct Offer {
    model: DownloadModel,
    files: Vec<repixel_engine::FileTerms>,
    bytes: u64,
    needs: Option<repixel_engine::Needs>,
    /// What the model is, shown under the title and on the Model details tab.
    facts: repixel_engine::ModelFacts,
}

/// A download window: what it offers, whether the person accepted the terms and, on a PC whose graphics card's memory
/// cannot be read, whether they accepted that risk.
pub(crate) struct DownloadWindow {
    /// One model, or both versions of Fine detail.
    offers: Vec<Offer>,
    /// Which of `offers` is shown, and downloaded.
    shown: usize,
    /// Whether General is installed and only its denoise weights are fetched.
    denoise_only: bool,
    /// Whether the Model details tab is the one shown (the overview otherwise).
    details: bool,
    accepted: bool,
    risk_accepted: bool,
}

/// The export window's choices: a copy of the export settings, saved only when the person exports.
pub(crate) struct ExportWindow {
    pub(crate) prefs: settings::ExportPrefs,
    /// The JPEG quality as its number field edits it.
    pub(crate) quality: Option<f64>,
}

/// Whether each model can run, as the engine reports it.
pub(crate) struct ModelStatuses {
    models: BTreeMap<UpscaleModel, Availability>,
    faces: Availability,
    denoise: bool,
    compression: Availability,
    dust: Availability,
}

pub(crate) fn model_statuses(engine: &mut Engine) -> ModelStatuses {
    let reason = match engine.execute(Command::ModelsStatus) {
        Ok(Outcome::ModelsStatus { models, faces, denoise, compression, dust }) => return ModelStatuses { models, faces, denoise, compression, dust },
        Ok(_) => String::new(),
        Err(e) => e.to_string(),
    };
    let none = Availability::Unavailable { reason };
    let models = UpscaleModel::ALL.iter().map(|&m| (m, none.clone())).collect();
    ModelStatuses { models, faces: none.clone(), denoise: false, compression: none.clone(), dust: none }
}

impl RePixelApp {
    /// An app over `engine` with settings in memory and no host services: no dialogs, menus or background
    /// decoding (tests).
    pub fn new(mut engine: Engine, tr: Tr) -> Self {
        let statuses = model_statuses(&mut engine);
        Self::with_models(engine, tr, statuses)
    }

    fn with_models(engine: Engine, tr: Tr, statuses: ModelStatuses) -> Self {
        let ModelStatuses { models, faces, denoise, compression, dust } = statuses;
        let (settings, _) = SettingsStore::open(Location::Memory);
        let mut env = RootEnv::default();
        if let Ok(theme) = ThemeId::parse(THEME) {
            env.set_theme(theme);
        }
        let mut app = RePixelApp {
            engine,
            tr,
            env,
            ctx: None,
            host: None,
            files: None,
            picks: Vec::new(),
            settings,
            prefs_window: None,
            about_open: false,
            menus: None,
            command_states: Tracked::new(CommandStates::new()),
            loader: None,
            viewport: Viewport::new(),
            status_item: StatusItem::DocumentDimensions,
            last_error: None,
            notice: None,
            drafts: panels::Drafts::default(),
            view_bar_height: 0.0,
            models,
            faces,
            denoise,
            compression,
            dust,
            download_window: None,
            failed_download: None,
            export_window: None,
            downloads_after: Vec::new(),
            colorize_after: false,
            download_bytes: Vec::new(),
            fine_detail_choice: true,
            progress_said: None,
        };
        let others = [DownloadModel::Compression, DownloadModel::Dust, DownloadModel::Faces];
        for model in UpscaleModel::EVERY.map(DownloadModel::upscaler).into_iter().chain(others) {
            if let Some(bytes) = model.download_bytes() {
                app.download_bytes.push((model, bytes));
            }
        }
        // Full has the higher RAM requirement. Only offer switching when it fits.
        if let Ok(Outcome::Terms { needs: Some(needs), .. }) = app.engine.execute(Command::ModelsTerms { model: DownloadModel::FineDetail }) {
            app.fine_detail_choice = !needs.short_of_memory;
        }
        app.apply_settings(true);
        app
    }

    /// With `settings` (the stored ones): appearance, the session's starting scale and the dock layout.
    pub fn with_settings(mut self, settings: SettingsStore<Prefs>) -> Self {
        self.settings = settings;
        self.apply_settings(true);
        self
    }

    /// With the framework host installed on `ctx`: native file dialogs, background jobs and the menus.
    pub fn with_host(mut self, ctx: &Context) -> Self {
        let wake = {
            let ctx = ctx.clone();
            Wake::new(move || ctx.request_repaint())
        };
        let (service, panels) = FileService::new(wake.clone());
        let service = Arc::new(service);
        let jobs: Arc<dyn Jobs> = Arc::new(ThreadJobs);
        let info = AppInfo { id: APP_ID, name: "RePixel", version: env!("CARGO_PKG_VERSION") };
        let host = Arc::new(Host::builder(info).files(service.clone()).jobs(jobs.clone()).build());
        {
            // The engine's background jobs repaint the window when they have news.
            let ctx = ctx.clone();
            self.engine.set_waker(Arc::new(move || ctx.request_repaint()));
        }
        (*host).clone().install(ctx);
        self.loader = Some(Loader::new(jobs, wake));
        self.files = Some((service, panels));
        self.host = Some(host);
        self.menus = Some(Menus::new(ctx, &self.tr, false));
        self.ctx = Some(ctx.clone());
        self
    }

    /// With the menus in the system menu bar where the platform has one (macOS); the in-window bar otherwise.
    pub fn with_system_menus(mut self, ctx: &Context) -> Self {
        self.menus = Some(Menus::new(ctx, &self.tr, true));
        self
    }

    /// Applies the stored settings. `start` also applies what only a new session takes (the starting scale).
    fn apply_settings(&mut self, start: bool) {
        let prefs = self.settings.get().clone();
        self.env.mode = prefs.mode();
        self.dispatch(Command::ModelsSetPhotoVersion { version: prefs.photo_version() });
        // Only while it is installed: otherwise the engine's own choice for this computer stands.
        if let Some(version) = prefs.fine_detail_version().filter(|v| matches!(self.availability(v.model()), Availability::Ready { .. })) {
            self.dispatch(Command::ModelsSetFineDetailVersion { version });
        }
        if start {
            self.dispatch(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: prefs.default_scale() } });
        }
    }

    /// The engine (read only: change it with [`RePixelApp::dispatch`]).
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// The translator.
    pub fn tr(&self) -> &Tr {
        &self.tr
    }

    /// The last command error, if the last command failed.
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Whether AI upscaling can run, as the engine last reported (at start and after an install).
    pub fn upscale(&self) -> &Availability {
        let state = self.engine.state();
        self.availability(state.runs(state.current().model))
    }

    /// Whether Fine detail has another version to change to on this computer.
    pub(crate) fn fine_detail_choice(&self) -> bool {
        self.fine_detail_choice
    }

    /// Makes Fine detail run `version`, now and in later sessions.
    fn use_fine_detail_version(&mut self, version: FineDetailVersion) {
        self.dispatch(Command::ModelsSetFineDetailVersion { version });
        let _ = self.settings.update(|p| p.enhancement.set_fine_detail_version(version));
    }

    /// Whether `model` can run, as the engine last reported.
    pub fn availability(&self, model: UpscaleModel) -> &Availability {
        static NONE: Availability = Availability::Unavailable { reason: String::new() };
        self.models.get(&model).unwrap_or(&NONE)
    }

    /// Whether the General model's denoise strength can change (its denoise weights are installed).
    pub fn denoise_ready(&self) -> bool {
        self.denoise
    }

    /// Whether dust and scratches can be removed, and pictures colorized, as the engine last reported.
    pub fn dust(&self) -> &Availability {
        &self.dust
    }

    /// Whether switching on the removal of dust, or colorizing, asks for nothing else to be done: where the enlarging model
    /// cannot run, and where the other of the two already asks for that. Otherwise the picture is enhanced after it.
    pub fn restores_alone(&self) -> bool {
        !self.engine.state().current().enlarges() || !matches!(self.upscale(), Availability::Ready { .. })
    }

    /// Whether what the selected image's settings need most can run: its enlarging model, or the dust and color model when
    /// the picture is not enlarged.
    fn needed(&self) -> &Availability {
        if self.engine.state().current().enlarges() { self.upscale() } else { &self.dust }
    }

    /// Opens the dust and color model's download window, for colorizing or for removing dust: what is switched on when it
    /// is installed.
    pub(crate) fn open_dust_download(&mut self, colorize: bool) {
        self.colorize_after = colorize;
        self.open_download(DownloadModel::Dust);
    }

    /// Whether compression can be repaired, as the engine last reported.
    pub fn compression(&self) -> &Availability {
        &self.compression
    }

    /// Whether faces can be restored, as the engine last reported.
    pub fn faces(&self) -> &Availability {
        &self.faces
    }

    /// The last thing that finished in the background, when there is no error to show.
    pub fn notice(&self) -> Option<&str> {
        self.notice.as_deref()
    }

    /// Asks the engine again whether upscaling can run.
    pub(crate) fn refresh_upscale(&mut self) {
        ModelStatuses { models: self.models, faces: self.faces, denoise: self.denoise, compression: self.compression, dust: self.dust } =
            model_statuses(&mut self.engine);
    }

    /// What `model`'s download fetches, in bytes.
    pub(crate) fn download_size(&self, model: DownloadModel) -> Option<u64> {
        self.download_bytes.iter().find(|(m, _)| *m == model).map(|(_, b)| *b)
    }

    /// Opens `model`'s download window: what the model is, what is fetched and on what terms. The download starts when
    /// the person confirms it there. Fine detail's window offers both its versions, `model` first shown.
    pub(crate) fn open_download(&mut self, model: DownloadModel) {
        // A full disk disables Download before installation gets a chance to recover space.
        let recover = Command::ModelsRecoverImports { model };
        if self.engine.check(&recover).is_ok() {
            self.dispatch(recover);
        }
        let models = match model.fine_detail_version() {
            Some(_) => FineDetailVersion::ALL.map(|v| DownloadModel::upscaler(v.model())).to_vec(),
            None => vec![model],
        };
        let denoise_only = model == DownloadModel::General && matches!(self.models.get(&UpscaleModel::General), Some(Availability::Ready { .. }));
        let mut offers = Vec::new();
        for model in models {
            match self.engine_query(Command::ModelsTerms { model }) {
                Ok(Outcome::Terms { mut files, mut bytes, needs, facts }) => {
                    if denoise_only && files.len() > 1 {
                        // The model's own file comes first.
                        bytes -= files.remove(0).bytes;
                    }
                    offers.push(Offer { model, files, bytes, needs, facts });
                }
                Ok(_) => {}
                Err(e) => {
                    self.last_error = Some(e);
                    return;
                }
            }
        }
        let shown = offers.iter().position(|o| o.model == model).unwrap_or(0);
        self.download_window = Some(DownloadWindow { offers, shown, denoise_only, details: false, accepted: false, risk_accepted: false });
    }

    /// Starts `model`'s download (`accepted`: its terms were accepted in the window; `risk`: the risk of a graphics
    /// card whose memory cannot be read was). When it is done the model is the one in use: the upscaler chosen, or
    /// face restoration on.
    fn start_download(&mut self, model: DownloadModel, accepted: bool, risk: bool) {
        self.start_install(model, Command::ModelsDownload { model, accept_terms: accepted, accept_unread_card: risk });
    }

    /// Runs `command`, which installs `model`, and remembers the job so the model becomes the one in use.
    fn start_install(&mut self, model: DownloadModel, command: Command) -> Option<repixel_core::JobId> {
        let mut started = None;
        match self.engine.execute(command) {
            Ok(Outcome::Started { job }) => {
                self.downloads_after.push((job.id, model));
                self.last_error = None;
                started = Some(job.id);
            }
            Ok(_) => self.last_error = None,
            Err(e) => self.last_error = Some(e.to_string()),
        }
        self.take_events();
        started
    }

    /// Downloads `model` again after it failed. Its terms, and the risk of an unread graphics card, were accepted
    /// before it started the first time.
    pub(crate) fn retry_download(&mut self, model: DownloadModel) {
        self.start_download(model, true, false);
    }

    /// Installs `model`, whose download failed, from the files the person chose. The window stays until that ends.
    fn install_downloaded(&mut self, model: DownloadModel, paths: Vec<PathBuf>) {
        let job = self.start_install(model, Command::ModelsInstallFiles { model, paths, accept_terms: true });
        match (job, self.failed_download.as_mut()) {
            (Some(_), Some(window)) => window.installing = job,
            _ => self.failed_download = None,
        }
    }

    /// Opens a model's file in the person's browser.
    pub(crate) fn open_in_browser(&mut self, address: &str) {
        if let Err(why) = craft::platform::open::open_external(address) {
            self.last_error = Some(format!("{} {why}", self.tr.t("The browser could not be opened:")));
        }
    }

    /// Whether a window other than a failed download's is open, which that one waits for.
    pub(crate) fn other_window_open(&self) -> bool {
        self.prefs_window.is_some() || self.about_open || self.download_window.is_some() || self.export_window.is_some()
    }

    /// Takes in the engine's news (background progress and results, installs) and answers it: a fresh model
    /// status, the comparison shown when a result arrives, and the result of an export.
    fn take_events(&mut self) {
        let events = self.engine.drain_events();
        let mut show_result = false;
        for event in events {
            match event {
                Event::ModelsChanged => self.refresh_upscale(),
                Event::ResultReady { image } if self.engine.state().selected == Some(image) => show_result = true,
                Event::JobChanged { job } => {
                    let Some(entry) = self.engine.state().job(job).cloned() else { continue };
                    if entry.kind == JobKind::Download {
                        // A download's job is named after its model.
                        let model = self.download_bytes.iter().map(|(model, _)| *model).find(|model| model.label() == entry.name);
                        download_failed::follow(&mut self.failed_download, &entry, model);
                    }
                    match (&entry.kind, &entry.state) {
                        (JobKind::Download, repixel_core::JobState::Finished) => {
                            self.refresh_upscale();
                            let after = self.downloads_after.iter().position(|(job, _)| *job == entry.id).map(|at| self.downloads_after.remove(at).1);
                            match after {
                                Some(DownloadModel::Faces) => {
                                    let strength = self.engine.state().current().faces.strength;
                                    let _ = self.engine.execute(Command::EnhanceSetFaces { faces: repixel_core::FaceRestore { restore: true, strength } });
                                }
                                Some(DownloadModel::General) => {
                                    let _ = self.engine.execute(Command::EnhanceSetModel { model: UpscaleModel::General });
                                }
                                Some(DownloadModel::PhotoFast) => {
                                    let _ = self.engine.execute(Command::EnhanceSetModel { model: UpscaleModel::Photo });
                                }
                                Some(DownloadModel::Photo) => {
                                    let _ = self.engine.execute(Command::EnhanceSetModel { model: UpscaleModel::Photo });
                                }
                                Some(DownloadModel::WebPhoto) => {
                                    let _ = self.engine.execute(Command::EnhanceSetModel { model: UpscaleModel::WebPhoto });
                                }
                                Some(DownloadModel::Art) => {
                                    let _ = self.engine.execute(Command::EnhanceSetModel { model: UpscaleModel::Art });
                                }
                                Some(DownloadModel::Text) => {
                                    let _ = self.engine.execute(Command::EnhanceSetModel { model: UpscaleModel::Text });
                                }
                                Some(model @ (DownloadModel::FineDetail | DownloadModel::FineDetailLight)) => {
                                    let _ = self.engine.execute(Command::EnhanceSetModel { model: UpscaleModel::FineDetail });
                                    if let Some(version) = model.fine_detail_version() {
                                        let _ = self.settings.update(|p| p.enhancement.set_fine_detail_version(version));
                                    }
                                }
                                Some(DownloadModel::Compression) => {
                                    // Downloaded to be used: the selected image's repair starts at half strength.
                                    let _ = self.engine.execute(Command::EnhanceSetCompression { amount: 50 });
                                }
                                Some(DownloadModel::Dust) => {
                                    let only = self.restores_alone();
                                    let _ = self.engine.execute(if self.colorize_after {
                                        Command::EnhanceSetColorize { colorize: if only { Colorize::Only } else { Colorize::First } }
                                    } else {
                                        Command::EnhanceSetDust { dust: if only { DustRemoval::Only } else { DustRemoval::First } }
                                    });
                                }
                                None => {}
                            }
                            let text = format!("{} {}", self.tr.t("Installed"), entry.output.clone().unwrap_or_default());
                            self.say(&text);
                            self.notice = Some(text);
                        }
                        // A long run's progress, now and then: tiles done and the time left.
                        (JobKind::Enhance, repixel_core::JobState::Running { done, .. })
                            if *done > 0
                                && entry.seconds_left.is_some_and(|left| left >= ANNOUNCE_LONGER_THAN)
                                && self.progress_said.is_none_or(|said| said.elapsed().as_secs_f32() >= ANNOUNCE_EVERY) =>
                        {
                            self.progress_said = Some(Instant::now());
                            self.say(&panels::job_label(&self.tr, &entry));
                        }
                        (JobKind::Export, repixel_core::JobState::Finished) => {
                            let mut text = format!("{} {}", self.tr.t("Saved as"), entry.output.clone().unwrap_or_default());
                            for warning in &entry.warnings {
                                text.push_str(&format!(" \u{b7} {}", panels::export_note(&self.tr, warning)));
                            }
                            self.say(&text);
                            self.notice = Some(text);
                        }
                        (_, repixel_core::JobState::Failed { message }) => {
                            if entry.kind == JobKind::Enhance && self.denoise {
                                self.refresh_upscale();
                            }
                            self.say(message);
                            self.last_error = Some(message.clone());
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        if show_result {
            let text = self.tr.t("Enhanced result ready");
            self.say(&text);
            if self.engine.state().comparison == ComparisonMode::Original {
                let _ = self.engine.execute(Command::ViewSetComparison { mode: ComparisonMode::Split });
                let _ = self.engine.drain_events();
            }
        }
    }

    /// Announces `text` to assistive technology (a change away from where the focus is).
    fn say(&self, text: &str) {
        if let Some(ctx) = &self.ctx {
            announce(ctx, text.to_owned(), Politeness::Polite);
        }
    }

    /// Whether the window command `command` can run now (the menus and buttons grey out the rest).
    pub(crate) fn command_enabled(&self, command: EnhanceCommands) -> bool {
        let reference: CommandRef = command.into();
        self.command_states().iter().any(|(c, enabled, _)| *c == reference && *enabled)
    }

    /// Why Enhance cannot run for the selected image, when it cannot.
    pub(crate) fn run_refusal(&self) -> Option<String> {
        if let Availability::Unavailable { reason } = self.needed() {
            return Some(reason.clone());
        }
        self.unavailable(&Command::EnhanceRunSelection { save: None })
    }

    /// How many images are selected, and how many of them have a result to export.
    pub(crate) fn selection_counts(&self) -> (usize, usize) {
        let selection = &self.engine.state().selection;
        (selection.len(), selection.iter().filter(|id| self.engine.result(**id).is_some()).count())
    }

    /// The stored settings.
    pub fn settings(&self) -> &Prefs {
        self.settings.get()
    }

    /// Where a result is saved when Enhance or Enhance All saves it, if the settings ask for that.
    fn save_to(&self) -> Option<repixel_engine::SaveTo> {
        let prefs = self.settings.get();
        prefs.export.save_automatically.then(|| repixel_engine::SaveTo { spec: prefs.export_spec(), folder: prefs.export_folder() })
    }

    /// Runs `command` on the engine; the one way the interface changes application state.
    pub fn dispatch(&mut self, command: Command) {
        let reset_denoise = !self.denoise && matches!(command, Command::EnhanceSetDenoise { amount: 100 });
        match self.engine.execute(command) {
            Ok(_) if reset_denoise => {
                self.last_error = None;
                let text = self.tr.t("Denoise reset to 100%");
                self.say(&text);
                self.notice = Some(text);
            }
            Ok(Outcome::Opened { images, skipped }) => {
                // Images just added show in the image list, which opens for them.
                if !images.is_empty() {
                    let _ = self.settings.update(|p| p.interface.queue = true);
                }
                self.last_error = (!skipped.is_empty()).then(|| {
                    let names: Vec<String> = skipped.iter().map(|s| s.name.clone()).collect();
                    format!("{} {}", self.tr.t("Not opened:"), names.join(", "))
                });
            }
            Ok(Outcome::Installed { which, model, bound }) => {
                self.last_error = None;
                // The model just installed is the one the person means to use next.
                let _ = self.engine.execute(Command::EnhanceSetModel { model: which });
                let text = if bound {
                    format!("{} {model}", self.tr.t("Installed"))
                } else {
                    format!("{} {model}; {}", self.tr.t("Installed"), self.tr.t("upscaling keeps the model already chosen"))
                };
                self.say(&text);
                self.notice = Some(text);
            }
            Ok(_) => self.last_error = None,
            Err(e) => self.last_error = Some(e.to_string()),
        }
        // The panels redraw from the state every pass; the events that need an answer get one.
        self.take_events();
    }

    /// Runs a query command (one that reads state only) and returns its outcome or the error text. Refuses a
    /// change command, which must go through [`RePixelApp::dispatch`].
    pub fn engine_query(&mut self, command: Command) -> Result<Outcome, String> {
        if command.info().kind != repixel_engine::CommandKind::Query {
            return Err(format!("{} changes state; dispatch it", command.id()));
        }
        self.engine.execute(command).map_err(|e| e.to_string())
    }

    /// Why `command` cannot run now, or `None` when it can.
    pub fn unavailable(&self, command: &Command) -> Option<String> {
        self.engine.check(command).err().map(|e: EngineError| e.to_string())
    }

    /// Runs a window command, from a menu, a key, the command palette or a button.
    pub fn run_command(&mut self, command: &CommandRef) {
        if let Some(c) = FileCommands::from_ref(command) {
            match c {
                FileCommands::OpenImages => self.pick(false),
                FileCommands::OpenFolder => self.pick(true),
                FileCommands::RemoveImage => {
                    if let Some(id) = self.engine.state().selected {
                        self.dispatch(Command::ImageRemove { id });
                    }
                }
                FileCommands::Quit => {
                    if let Some(ctx) = &self.ctx {
                        ctx.send_viewport_cmd(ViewportCommand::Close);
                    }
                }
            }
        } else if let Some(c) = AppCommands::from_ref(command) {
            match c {
                AppCommands::Preferences => self.open_preferences(),
                AppCommands::About => self.about_open = true,
            }
        } else if let Some(c) = CompareCommands::from_ref(command) {
            let mode = match c {
                CompareCommands::Original => ComparisonMode::Original,
                CompareCommands::Enhanced => ComparisonMode::Enhanced,
                CompareCommands::Split => ComparisonMode::Split,
                CompareCommands::SideBySide => ComparisonMode::SideBySide,
            };
            if !mode.needs_result() || self.has_result() {
                self.dispatch(Command::ViewSetComparison { mode });
            }
        } else if let Some(c) = EnhanceCommands::from_ref(command) {
            match c {
                EnhanceCommands::Run => self.dispatch(Command::EnhanceRunSelection { save: self.save_to() }),
                EnhanceCommands::RunAll => self.dispatch(Command::EnhanceRunAll { save: self.save_to(), again: false }),
                EnhanceCommands::CancelAll => self.dispatch(Command::JobCancelAll),
                EnhanceCommands::ChooseExportFolder => self.pick_export_folder(),
                EnhanceCommands::Cancel => {
                    // Every selected image's enhancement.
                    let state = self.engine.state();
                    let jobs: Vec<_> = state.selection.iter().filter_map(|id| state.active_job(*id, JobKind::Enhance)).map(|j| j.id).collect();
                    for id in jobs {
                        self.dispatch(Command::JobCancel { id });
                    }
                }
                EnhanceCommands::Export => self.open_export_window(),
                EnhanceCommands::InstallModel => self.pick_model(),
            }
        } else if let Some(c) = PanelCommands::from_ref(command) {
            match c {
                PanelCommands::Enhancement => {
                    let _ = self.settings.update(|p| p.interface.side_panel = !p.interface.side_panel);
                }
                PanelCommands::Queue => {
                    let _ = self.settings.update(|p| p.interface.queue = !p.interface.queue);
                }
                PanelCommands::Reset => {
                    let _ = self.settings.update(|p| {
                        p.interface.side_panel = true;
                        p.interface.queue = true;
                    });
                }
            }
        } else if let Some(c) = ViewCommands::from_ref(command) {
            self.viewport.request(c);
        }
    }

    /// Whether the selected image has an enhanced result to compare with.
    pub(crate) fn has_result(&self) -> bool {
        self.engine.state().selected.is_some_and(|id| self.engine.result(id).is_some())
    }

    /// Whether the settings column at the end edge shows: while images are open and it was not hidden. With no image
    /// open it stays hidden, so the empty window is all viewport; opening images shows it again.
    pub(crate) fn side_shown(&self) -> bool {
        self.settings.get().interface.side_panel && !self.engine.state().images.is_empty()
    }

    /// Whether the image list under the viewport shows: while images are open and it was not hidden. With no image
    /// open it stays hidden; opening images shows it again.
    pub(crate) fn queue_shown(&self) -> bool {
        self.settings.get().interface.queue && !self.engine.state().images.is_empty()
    }

    /// The image list's height as its divider left it, if it was moved.
    pub(crate) fn queue_height(&self) -> Option<f32> {
        let height = self.settings.get().interface.queue_height;
        (height.is_finite() && height > 0.0).then_some(height)
    }

    /// Keeps the image list's height (saved shortly after, and on quit).
    pub(crate) fn set_queue_height(&mut self, height: f32) {
        if height.is_finite() && height > 0.0 {
            self.settings.update(|p| p.interface.queue_height = height);
        }
    }

    /// Each command's enabled and checked state, for the menus and the command palette.
    fn command_states(&self) -> Vec<(CommandRef, bool, Option<bool>)> {
        let state = self.engine.state();
        let mut states = vec![(FileCommands::RemoveImage.into(), state.selected.is_some(), None)];
        for (command, mode) in [
            (CompareCommands::Original, ComparisonMode::Original),
            (CompareCommands::Enhanced, ComparisonMode::Enhanced),
            (CompareCommands::Split, ComparisonMode::Split),
            (CompareCommands::SideBySide, ComparisonMode::SideBySide),
        ] {
            let enabled = state.selected.is_some() && (!mode.needs_result() || self.has_result());
            states.push((command.into(), enabled, Some(state.comparison == mode)));
        }
        let interface = &self.settings.get().interface;
        states.push((PanelCommands::Enhancement.into(), !state.images.is_empty(), Some(interface.side_panel && !state.images.is_empty())));
        states.push((PanelCommands::Queue.into(), !state.images.is_empty(), Some(interface.queue && !state.images.is_empty())));
        let ready = matches!(self.needed(), Availability::Ready { .. });
        let run = ready && self.engine.check(&Command::EnhanceRunSelection { save: None }).is_ok();
        let selected_active = |kind| state.selection.iter().any(|id| state.active_job(*id, kind).is_some());
        let export = self.engine.check(&Command::ExportRunSelection { spec: repixel_core::ExportSpec::default(), folder: None }).is_ok()
            && !selected_active(JobKind::Export);
        let install = self.can_pick() && self.engine.check(&Command::ModelsInstall { path: PathBuf::new() }).is_ok();
        // Enhance All has work when some image has no result and is not being enhanced.
        let todo = state.images.iter().any(|i| i.result.is_none() && state.active_job(i.id, JobKind::Enhance).is_none());
        let run_all = ready && todo && self.engine.check(&Command::EnhanceRunAll { save: None, again: false }).is_ok();
        let unfinished = state.jobs.iter().any(|j| !j.state.is_final() && !j.cancel_requested);
        states.push((EnhanceCommands::Run.into(), run, None));
        states.push((EnhanceCommands::RunAll.into(), run_all, None));
        states.push((EnhanceCommands::Cancel.into(), selected_active(JobKind::Enhance), None));
        states.push((EnhanceCommands::CancelAll.into(), unfinished, None));
        states.push((EnhanceCommands::Export.into(), export, None));
        states.push((EnhanceCommands::ChooseExportFolder.into(), self.can_pick(), None));
        states.push((EnhanceCommands::InstallModel.into(), install, None));
        states
    }

    /// Opens the export window over the export settings, when the selection has something to export.
    fn open_export_window(&mut self) {
        let exportable = self.engine.check(&Command::ExportRunSelection { spec: repixel_core::ExportSpec::default(), folder: None }).is_ok();
        if self.export_window.is_none() && exportable {
            let prefs = self.settings.get().export.clone();
            let quality = Some(prefs.quality.clamp(1, 100) as f64);
            self.export_window = Some(ExportWindow { prefs, quality });
        }
    }

    /// Keeps the export window's choices (format, quality, suffix, folder and what to keep of the originals) and
    /// exports the selected images' results with them.
    pub(crate) fn export_with(&mut self, chosen: settings::ExportPrefs) {
        self.settings.update(|p| {
            p.export.format = chosen.format;
            p.export.quality = chosen.quality.clamp(1, 100);
            p.export.suffix = chosen.suffix;
            p.export.folder = chosen.folder;
            p.export.keep_file_date = chosen.keep_file_date;
            p.export.keep_photo_info = chosen.keep_photo_info;
            p.export.keep_location = chosen.keep_location;
        });
        let prefs = self.settings.get();
        let (spec, folder) = (prefs.export_spec(), prefs.export_folder());
        self.dispatch(Command::ExportRunSelection { spec, folder });
    }

    fn open_preferences(&mut self) {
        self.open_preferences_on("");
    }

    /// Opens Preferences on the page `page` (its first page for an empty id), unless it is open already.
    fn open_preferences_on(&mut self, page: &str) {
        if self.prefs_window.is_some() {
            return;
        }
        let folder = Rc::new(FolderLink::default());
        let custom = AppPreferences::new(self.tr.clone(), folder.clone(), FolderView::of(self.engine_query(Command::ModelsFolder)));
        if let Some(document) = settings::document(self.settings.get().clone()) {
            let mut state = PreferencesState::default();
            if !page.is_empty() {
                state.selected = page.to_owned();
            }
            self.prefs_window = Some(PrefsWindow { document: document.custom(custom), state, folder });
        }
    }

    /// Runs the change of models folder the Models page asked for, says how it went, and gives the page what the engine
    /// reports now.
    fn change_models_folder(&mut self, change: FolderChange, link: &FolderLink) {
        self.dispatch(match change {
            FolderChange::Set(path) => Command::ModelsSetFolder { path },
            FolderChange::Default => Command::ModelsResetFolder,
        });
        let refused = self.last_error.clone();
        let mut view = FolderView::of(self.engine_query(Command::ModelsFolder));
        match refused {
            Some(why) => {
                self.say(&why);
                view.error = Some(why);
            }
            None => {
                let text = format!("{} {}", self.tr.t("Models download to"), crate::preferences::shown_path(&view.folder));
                self.say(&text);
                self.notice = Some(text);
            }
        }
        link.view.set(Some(view));
    }

    /// Whether native file dialogs are available (they need the host).
    pub(crate) fn can_pick(&self) -> bool {
        self.files.is_some()
    }

    /// Shows the Open dialog for images (several at once) or for a folder. The answer is taken on a later pass.
    pub(crate) fn pick(&mut self, folder: bool) {
        let Some((service, _)) = &self.files else { return };
        let request = if folder {
            PickRequest::folder("images").title(self.tr.t("Open Folder"))
        } else {
            PickRequest::open_many("images").title(self.tr.t("Open Images")).filter(self.tr.t("Images"), IMAGE_EXTENSIONS)
        };
        let id = service.pick(request);
        self.picks.push((id, if folder { Pick::Folder } else { Pick::Images }));
    }

    /// Shows the Open dialog for the model's weights file. The answer is taken on a later pass.
    fn pick_model(&mut self) {
        let Some((service, _)) = &self.files else { return };
        let request = PickRequest::open("models").title(self.tr.t("Install Model")).filter(self.tr.t("Model weights"), MODEL_EXTENSIONS);
        let id = service.pick(request);
        self.picks.push((id, Pick::Model));
    }

    /// Shows the Open dialog for the files of `model` that a browser downloaded, starting where browsers save them. Any
    /// type: they are recognised by content. The answer is taken on a later pass.
    pub(crate) fn pick_downloaded_files(&mut self, model: DownloadModel) {
        let Some((service, _)) = &self.files else { return };
        let mut request = PickRequest::open_many("downloaded-models").title(self.tr.t("Choose the Downloaded Files"));
        if let Some(downloads) = std::env::home_dir().map(|home| home.join("Downloads")).filter(|d| d.is_dir()) {
            request = request.default_directory(downloads);
        }
        let id = service.pick(request);
        self.picks.push((id, Pick::Downloaded(model)));
    }

    /// Shows the folder dialog for where results are saved. The answer is taken on a later pass.
    fn pick_export_folder(&mut self) {
        let Some((service, _)) = &self.files else { return };
        let id = service.pick(PickRequest::folder("export").title(self.tr.t("Choose Export Folder")));
        self.picks.push((id, Pick::ExportFolder));
    }

    /// Opens dropped files: folders as folders, everything else as image files, each on its own so one bad file
    /// does not keep the others out.
    pub(crate) fn open_dropped(&mut self, paths: Vec<PathBuf>) {
        let mut errors = Vec::new();
        for path in paths {
            let command = if path.is_dir() { Command::FileOpenFolder { path } } else { Command::FileOpen { paths: vec![path] } };
            self.dispatch(command);
            if let Some(e) = self.last_error.take() {
                errors.push(e);
            }
        }
        self.last_error = (!errors.is_empty()).then(|| errors.join("; "));
    }

    fn take_picks(&mut self) {
        let Some((service, _)) = &self.files else { return };
        let mut answered = Vec::new();
        self.picks.retain(|&(id, kind)| match service.take_answer(id) {
            Some(answer) => {
                answered.push((kind, answer));
                false
            }
            None => true,
        });
        for (kind, answer) in answered {
            match (kind, &answer) {
                (_, Picked::Cancelled) => {}
                (_, Picked::Unavailable(why) | Picked::Failed(why)) => self.last_error = Some(why.clone()),
                (Pick::Images, _) => {
                    let paths = answer.paths();
                    if !paths.is_empty() {
                        self.dispatch(Command::FileOpen { paths });
                    }
                }
                (Pick::Folder, _) => {
                    if let Some(path) = answer.first_path() {
                        self.dispatch(Command::FileOpenFolder { path });
                    }
                }
                (Pick::Model, _) => {
                    if let Some(path) = answer.first_path() {
                        self.dispatch(Command::ModelsInstall { path });
                    }
                }
                (Pick::Downloaded(model), _) => {
                    let paths = answer.paths();
                    if !paths.is_empty() {
                        self.install_downloaded(model, paths);
                    }
                }
                (Pick::ExportFolder, _) => {
                    if let Some(path) = answer.first_path() {
                        // Into the export window while it is open, kept when the person exports.
                        let folder = path.to_string_lossy().into_owned();
                        match self.export_window.as_mut() {
                            Some(window) => window.prefs.folder = folder,
                            None => {
                                self.settings.update(|p| p.export.folder = folder);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Shows the window's shell and its contents, then the Preferences, About, download, export and failed-download
    /// windows when open.
    pub fn show(&mut self, ui: &mut Ui) {
        if self.engine.poll() {
            self.take_events();
        }
        self.hold_space(ui);
        if let Some(loader) = self.loader.as_mut() {
            loader.update(ui.ctx(), self.engine.state());
        }
        let body_label = self.tr.t("Workspace");
        let in_window_menu = self.menus.as_ref().is_some_and(|m| m.wants_bar(ui));
        AppShell::new(WindowKey::main())
            .window_title("RePixel")
            .body_label(body_label)
            .title_bar(|ui, _, app: &mut RePixelApp| {
                if crate::title_bar::show(ui) {
                    app.run_command(&FileCommands::Quit.into());
                }
            })
            .top(Slot::new("menu").size(SlotSize::Content).visible(in_window_menu), |ui, _, app: &mut RePixelApp| {
                if let Some(menus) = app.menus.as_mut() {
                    menus.show_bar(ui);
                }
            })
            .status(true, |ui, _, app: &mut RePixelApp| panels::status(ui, app))
            .body(|ui, _, app: &mut RePixelApp| panels::body(ui, app))
            .show(ui, self);
        self.show_preferences(ui);
        self.show_about(ui);
        self.show_download_window(ui);
        panels::export_window(ui, self);
        download_failed::show(ui, self);
    }

    /// Space held shows the original in place of the comparison, while the pointer is over the image or no control
    /// has the keyboard; not while a text field takes typing. The press is taken before the window is drawn, so a
    /// button that has the focus is not pressed by it as well.
    fn hold_space(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let space = ctx.input(|i| i.key_down(craft::egui::Key::Space));
        let over_image = ctx.pointer_hover_pos().is_some_and(|p| self.viewport.contains(p));
        let free = ctx.memory(|m| m.focused()).is_none();
        let hold = space && !ctx.text_edit_focused() && (over_image || free) && self.engine.state().selected.is_some();
        if hold {
            ctx.input_mut(|i| {
                let _ = i.consume_key(craft::egui::Modifiers::NONE, craft::egui::Key::Space);
            });
            if !self.viewport.holding_original() {
                self.say(&self.tr.t("Showing the original"));
            }
        }
        self.viewport.hold_original(hold);
    }

    /// The download window. A line says what the model does; Fine detail's two versions are chosen between under it
    /// ([`crate::fine_detail`]). The model's name, maker, size and precision follow. Two tabs then split the rest. Overview: a checklist of what the download fetches and,
    /// for the fine-detail model, what installing it needs of this computer (each row's tag says what this computer
    /// has, in words and its tone) and how long it takes; one notice says why it cannot be installed here, with the
    /// fix RePixel offers for a full disk (another models folder, in Preferences). Model details: what the model is.
    /// Each file's terms are folded away unless they must be accepted. Download stays off until the terms are accepted
    /// and while this computer cannot take the model; where the only thing missing is that the graphics card's memory
    /// cannot be read, a box accepts that risk and turns Download on (a card known to be too small has no such box).
    /// For a version of Fine detail that is installed the button uses it instead, and what it would need is left out.
    fn show_download_window(&mut self, ui: &mut Ui) {
        use craft::ui::sections::{DialogRole, FooterButton, Section};
        let tr = self.tr.clone();
        let is_ready = |model: UpscaleModel| matches!(self.models.get(&model), Some(Availability::Ready { .. }));
        let installed = FineDetailVersion::ALL.map(|v| (v, is_ready(v.model())));
        let in_use = self.engine.state().fine_detail_version;
        let Some(window) = self.download_window.as_mut() else { return };
        let Some(offer) = window.offers.get(window.shown) else { return };
        let model = offer.model;
        let version = model.fine_detail_version();
        let is_installed = |version: FineDetailVersion| installed.iter().any(|(v, ready)| *v == version && *ready);
        let installed_version = version.filter(|v| is_installed(*v));
        let title = match model {
            DownloadModel::FineDetail | DownloadModel::FineDetailLight if installed.iter().any(|(_, ready)| *ready) => tr.t("Fine Detail Version"),
            DownloadModel::FineDetail | DownloadModel::FineDetailLight => format!("{} {}", tr.t("Download"), tr.t(UpscaleModel::FineDetail.label())),
            DownloadModel::Faces => tr.t("Download Face Model"),
            DownloadModel::Dust => tr.t("Download Dust and Color Model"),
            DownloadModel::Compression => tr.t("Download Compression Repair Model"),
            DownloadModel::General if window.denoise_only => tr.t("Download Denoise Weights"),
            // The model's name in the panel, in our own words; the facts and files below credit its publisher.
            _ => format!("{} {}", tr.t("Download"), tr.t(panel_name(model))),
        };
        let must_accept = offer.files.iter().any(|f| f.accept_required);
        let refusal = offer.needs.as_ref().and_then(|n| n.refusal.clone());
        let card_memory = offer.needs.as_ref().and_then(|n| n.card_memory);
        let may_accept = offer.needs.as_ref().is_some_and(|n| n.unread_card == Some(UnreadCard::MayAccept));
        let risk = may_accept && window.risk_accepted;
        let ready = (window.accepted || !must_accept) && (refusal.is_none() || risk);
        let why_not = match refusal.clone() {
            Some(_) if may_accept => tr.t("Confirm the graphics card's memory first"),
            Some(refusal) => refusal,
            None => tr.t("Accept the terms first"),
        };
        let accept = match installed_version {
            Some(version) => {
                FooterButton::new(tr.t("Use This Version"), DialogRole::Accept).enabled(version != in_use).disabled_reason(tr.t("This version is in use"))
            }
            None => FooterButton::new(tr.t("Download"), DialogRole::Accept).enabled(ready).disabled_reason(why_not),
        };
        let buttons = [accept, FooterButton::new(tr.t("Cancel"), DialogRole::Cancel)];
        let mut other_version = None;
        let mut open = true;
        let mut choose_folder = false;
        let out = craft::ui::dialog::Dialog::new(title).opened(Bind::bound(&mut open)).buttons(buttons).show(ui, |ui, _| {
            let summary = if window.denoise_only { "Lets you choose how much noise the General model removes." } else { model_summary(model) };
            let _ = Text::new(tr.t(summary)).shade(Shade::Muted).show(ui);
            if let Some(version) = version {
                let offered: Vec<Offered<'_>> = window
                    .offers
                    .iter()
                    .filter_map(|o| o.model.fine_detail_version().map(|version| Offered { version, needs: o.needs.as_ref(), installed: is_installed(version) }))
                    .collect();
                other_version = crate::fine_detail::choice(ui, &tr, version, &offered);
            }
            identity_row(ui, &tr, &offer.facts);
            let tabs = [Entry::new("overview", tr.t("Overview")), Entry::new("model", tr.t("Model details"))];
            let shown = if window.details { "model" } else { "overview" };
            if let Some(picked) =
                Segmented::new(tr.t("Download details"), Bind::given(shown), &tabs).sizing(Sizing::FillWidth).show(ui).events.committed().copied()
            {
                window.details = picked == "model";
            }
            if window.details {
                model_details(ui, &tr, &offer.facts, &offer.files);
            } else if installed_version.is_some() {
                let _ = Text::new(tr.t("This version is installed.")).show(ui);
            } else {
                overview(ui, &tr, offer);
                if let Some(needs) = &offer.needs {
                    if let (true, Some(card_memory)) = (may_accept, card_memory) {
                        let card = needs.card.clone().unwrap_or_else(|| tr.t("This graphics card"));
                        let unread = format!("{} {card} {}", tr.t("RePixel cannot read how much memory"), tr.t("has of its own."));
                        let _ = Notice::new(Tone::Warn, unread).show(ui);
                        let label = format!(
                            "{} {} GB {}",
                            tr.t("My graphics card has at least"),
                            card_memory >> 30,
                            tr.t("of its own memory; install and run this model on it at my own risk")
                        );
                        let _ = Checkbox::new(Bind::bound(&mut window.risk_accepted)).label(label).show(ui);
                    } else if let Some(refusal) = &needs.refusal {
                        // The resource rows can show several shortages. Keep the driver's specific reason too.
                        let mut notice = Notice::new(Tone::Bad, refusal.clone());
                        if let Some(free) = needs.disk_free.filter(|free| *free < needs.disk) {
                            let extra = size_text(needs.disk - free);
                            notice = notice.lines(vec![tr.t("Free up {}, or keep models on another drive.").replace("{}", &extra)]);
                            notice = notice.action(NoticeAction::new(tr.t("Choose Folder\u{2026}")));
                        }
                        if notice.show(ui).action.is_some() {
                            choose_folder = true;
                        }
                    }
                }
            }
            // The terms: folded away unless they must be accepted, then open beside the box that accepts them.
            let _ = Section::new(tr.t("Files and licences")).id_salt(("repixel-download-files", must_accept)).initially_open(must_accept).show(ui, |ui, _| {
                let _ = Text::new(tr.t("RePixel downloads each file from its publisher and checks it before installing.")).shade(Shade::Muted).show(ui);
                for file in &offer.files {
                    ui.add_space(ui.spacing().item_spacing.y);
                    let _ = Text::new(file.file.clone()).role(TypeRole::BodyStrong).show(ui);
                    let _ = Text::new(format!("{} \u{b7} {} \u{b7} {}", file.licence, size_text(file.bytes), file.host)).shade(Shade::Muted).show(ui);
                    if let Some(note) = &file.note {
                        let _ = Text::new(note.clone()).shade(Shade::Muted).show(ui);
                    }
                    if let Some(url) = &file.url {
                        let _ = Text::new(url.clone()).shade(Shade::Faint).show(ui);
                    }
                }
            });
            if must_accept {
                let _ = Checkbox::new(Bind::bound(&mut window.accepted)).label(tr.t("I accept these terms for my own use")).show(ui);
            }
        });
        if let Some(other) = other_version.and_then(|v| window.offers.iter().position(|o| o.model.fine_detail_version() == Some(v))) {
            window.shown = other;
        }
        let accepted = out.picked == Some(0) && (ready || installed_version.is_some());
        if out.closed.is_some() || !open || accepted || choose_folder {
            self.download_window = None;
        }
        match installed_version {
            Some(version) if accepted => self.use_fine_detail_version(version),
            None if accepted => self.start_download(model, must_accept, risk),
            _ => {}
        }
        if choose_folder {
            self.open_preferences_on(crate::preferences::MODELS_PAGE);
        }
    }

    fn show_preferences(&mut self, ui: &mut Ui) {
        let Some(window) = self.prefs_window.as_mut() else { return };
        let mut preferences = PreferencesWindow::new(Bind::bound(&mut window.state));
        if cfg!(target_os = "macos") {
            // On a Mac the window's own buttons sit where its title would be drawn, so it has none.
            preferences = preferences.title(String::new());
        }
        let out = preferences.show(ui, &mut window.document);
        let folder = window.folder.clone();
        if out.applied || out.closed.is_some_and(|c| c == craft::ui::patterns::preferences::Closed::Ok) {
            let saved = window.document.saved().clone();
            self.settings.set(saved);
            self.apply_settings(false);
        }
        if let Some(change) = folder.change.take() {
            self.change_models_folder(change, &folder);
        }
        if out.closed.is_some() {
            self.prefs_window = None;
        }
    }

    fn show_about(&mut self, ui: &mut Ui) {
        if !self.about_open {
            return;
        }
        let info = AboutInfo::new(
            "RePixel",
            self.tr.t("Open-source AI image upscaling and restoration, built on the Craft libraries. An independent project."),
            env!("CARGO_PKG_VERSION"),
        );
        let credits = Credits::new(Vec::new(), Vec::new(), 0);
        if AboutDialog::new(&info, &credits).show(ui).closed.is_some() {
            self.about_open = false;
        }
    }
}

/// Memory as it is sold, in whole gigabytes to the nearest: Windows shows a 16 GB PC a little less.
fn whole_gb(bytes: u64) -> u64 {
    bytes.saturating_add(512 << 20) >> 30
}

/// The name the panel gives `model`, for its download window's title.
fn panel_name(model: DownloadModel) -> &'static str {
    match UpscaleModel::EVERY.into_iter().find(|&m| DownloadModel::upscaler(m) == model) {
        Some(upscaler) => upscaler.label(),
        None => model.label(),
    }
}

/// What `model` does, in a line.
fn model_summary(model: DownloadModel) -> &'static str {
    match model {
        DownloadModel::General => "Enlarges most photos and pictures, fast.",
        DownloadModel::Photo => "Enlarges photos with fine natural texture, such as fur, foliage and landscapes. Slower than General.",
        DownloadModel::PhotoFast => "Enlarges photos with fine natural texture. Faster and softer than the detailed Photo model.",
        DownloadModel::WebPhoto => "Enlarges photos that were shrunk or recompressed for the web, and cleans them up.",
        DownloadModel::Art => "Enlarges drawings, anime and cartoons.",
        DownloadModel::Text => "Enlarges screenshots, scans and graphics so text stays legible.",
        DownloadModel::Compression => "Removes JPEG blocks and ringing before enlarging.",
        DownloadModel::FineDetail | DownloadModel::FineDetailLight => "Draws new detail as it enlarges: the most detailed model, and the slowest.",
        DownloadModel::Faces => "Restores faces after enlarging.",
        DownloadModel::Dust => {
            "Removes dust spots, hairs and scratches, as on scanned film, and redraws only those places. Also colorizes black and white pictures."
        }
    }
}

/// The sites `files` come from, each once, in order: "huggingface.co".
fn hosts_of(files: &[repixel_engine::FileTerms]) -> String {
    let mut hosts: Vec<&str> = Vec::new();
    for file in files {
        if !hosts.contains(&file.host.as_str()) {
            hosts.push(&file.host);
        }
    }
    hosts.join(", ")
}

/// A row of the download window's summary: `label` beside `value`, and `help` under it.
fn summary_row(ui: &mut Ui, label: String, value: String, help: Option<Help>) {
    let mut field = Field::new(label).value(value.clone());
    if let Some(help) = help {
        field = field.help(help);
    }
    let _ = field.show(ui, |ui, _| {
        let _ = Text::new(value.clone()).show(ui);
    });
}

/// The model's name, maker, size and precision in one line: "Kandinsky ImageSR 2.0  by Kandinsky Lab  [4B] [8-bit]".
fn identity_row(ui: &mut Ui, tr: &Tr, facts: &repixel_engine::ModelFacts) {
    let _ = Row::new().show(ui, |ui, _| {
        let _ = Icon::new(IconSpec::svg(IconId::new("sparkles"))).show(ui);
        let _ = Text::new(facts.name.clone()).role(TypeRole::BodyStrong).show(ui);
        let _ = Text::new(tr.t("by {}").replace("{}", &facts.maker)).shade(Shade::Muted).show(ui);
        if let Some(parameters) = facts.parameters {
            let _ = Badge::new(short_count(parameters)).variant(Variant::look(Emphasis::Soft, Tone::Accent)).show(ui);
        }
        if let Some(precision) = &facts.precision {
            let _ = Badge::new(precision.clone()).show(ui);
        }
    });
}

/// A parameter count as a tag: "4B", "84M", "1.2M", "621K".
fn short_count(n: u64) -> String {
    match n {
        1_000_000_000.. => format!("{:.0}B", n as f64 / 1e9),
        10_000_000.. => format!("{:.0}M", n as f64 / 1e6),
        1_000_000.. => format!("{:.1}M", n as f64 / 1e6),
        _ => format!("{:.0}K", n as f64 / 1e3),
    }
}

/// One row of the overview's checklist, as a line across the box: `icon` (what the row is, or whether this computer
/// has enough), `label` with `detail` under it, and at the far end `tag`, what this computer has in words and in the
/// tone that says whether it is enough.
fn check_row(ui: &mut Ui, icon: &'static str, label: String, detail: Option<String>, tag: Option<(String, Tone)>) {
    let _ = Row::new().fill_width().align(RowAlign::SpaceBetween).show(ui, |ui, _| {
        let _ = Row::new().show(ui, |ui, _| {
            let _ = Icon::new(IconSpec::svg(IconId::new(icon))).show(ui);
            let _ = Stack::new().show(ui, |ui, _| {
                let _ = Text::new(label.clone()).role(TypeRole::BodyStrong).show(ui);
                if let Some(detail) = &detail {
                    let _ = Text::new(detail.clone()).role(TypeRole::Caption).shade(Shade::Muted).show(ui);
                }
            });
        });
        if let Some((tag, tone)) = &tag {
            let _ = Badge::new(tag.clone()).variant(Variant::look(Emphasis::Soft, *tone)).show(ui);
        }
    });
}

/// The overview's checklist, in a box: what the download fetches, then for a large model the disk, the graphics card
/// (a PC's), the memory and the speed. A figure this computer falls short of says so in words, with a cross and the
/// failure tone, and only while the engine refuses the install; one that is enough has a tick and the success tone.
fn overview(ui: &mut Ui, tr: &Tr, offer: &Offer) {
    let (bytes, files, needs) = (offer.bytes, &offer.files, offer.needs.as_ref());
    let this = match needs.and_then(|n| n.card_memory) {
        Some(_) => tr.t("This PC"),
        None if cfg!(target_os = "macos") => tr.t("This Mac"),
        None => tr.t("This computer"),
    };
    let title = if needs.is_some() { tr.t("What it needs") } else { tr.t("Download") };
    let _ = GroupBox::new(title, None).show(ui, |ui, _| {
        let from = format!("{} {}", tr.t("From"), hosts_of(files));
        check_row(ui, "cloud", tr.t("Download"), Some(from), Some((size_text(bytes), Tone::Neutral)));
        let Some(needs) = needs else { return };
        let gb = |bytes: u64| format!("{:.1} GB", bytes as f64 / 1e9);
        let refused = needs.refusal.is_some();
        let mark = |short: bool| if short && refused { ("x_circle", Tone::Bad) } else { ("success", Tone::Good) };
        Divider::horizontal().show(ui);
        let (icon, disk) = match needs.disk_free {
            Some(free) => {
                let short = free < needs.disk;
                let words = if short && refused { tr.t("Only {} free") } else { tr.t("{} free") };
                let (icon, tone) = mark(short);
                (icon, Some((words.replace("{}", &gb(free)), tone)))
            }
            None => ("info", None),
        };
        check_row(ui, icon, tr.t("Disk space"), Some(tr.t("Needs {} while installing").replace("{}", &gb(needs.disk))), disk);
        if let Some(card_memory) = needs.card_memory {
            let wanted = card_memory >> 30;
            let card = needs.card.clone().unwrap_or_else(|| tr.t("This graphics card"));
            let (icon, tag) = match (needs.unread_card, needs.card_memory_here) {
                (Some(UnreadCard::Accepted), _) => ("warning", Some((format!("{card}: {}", tr.t("accepted at your own risk")), Tone::Warn))),
                (Some(UnreadCard::MayAccept), _) => ("warning", Some((format!("{card}: {}", tr.t("memory not read")), Tone::Warn))),
                (None, Some(here)) => {
                    let short = whole_gb(here) < wanted;
                    let words = if short && refused { tr.t("only {} GB") } else { tr.t("{} GB") };
                    let (icon, tone) = mark(short);
                    (icon, Some((format!("{card}: {}", words.replace("{}", &whole_gb(here).to_string())), tone)))
                }
                (None, None) => ("info", None),
            };
            Divider::horizontal().show(ui);
            check_row(ui, icon, tr.t("Graphics card"), Some(tr.t("Needs {} GB of its own").replace("{}", &wanted.to_string())), tag);
        }
        let wanted = needs.memory >> 30;
        let (icon, memory) = match needs.reported_memory_gib() {
            Some(here) => {
                let short = needs.short_of_memory;
                let words = if short && refused { tr.t("only {} GiB") } else { tr.t("{} GiB") };
                let (icon, tone) = mark(short);
                let shown = format!("{here:.2}");
                (icon, Some((format!("{this}: {}", words.replace("{}", &shown)), tone)))
            }
            None => ("info", None),
        };
        Divider::horizontal().show(ui);
        check_row(ui, icon, tr.t("Memory"), Some(tr.t("Needs {} GiB reported").replace("{}", &wanted.to_string())), memory);
        if let Some(tile) = needs.seconds_per_tile {
            let speed = tr.t("About {} per 1024-pixel square").replace("{}", &crate::panels::duration_text(tr, tile));
            let mut on = match (offer.model, cfg!(target_os = "macos")) {
                (DownloadModel::FineDetailLight, true) => tr.t("Measured with the full version on an Apple M4"),
                (DownloadModel::FineDetailLight, false) => tr.t("Measured with the full version on an RTX 3070"),
                (_, true) => tr.t("Measured on an Apple M4"),
                (_, false) => tr.t("Measured on an RTX 3070"),
            };
            if let Some(setup) = needs.setup_seconds {
                on.push_str(&tr.t("; the first run takes {} more").replace("{}", &crate::panels::duration_text(tr, setup)));
            }
            Divider::horizontal().show(ui);
            check_row(ui, "clock", speed, Some(on), None);
        }
    });
}

/// The Model details tab: what the model is, as aligned rows. The licences are the files' own, each once.
fn model_details(ui: &mut Ui, tr: &Tr, facts: &repixel_engine::ModelFacts, files: &[repixel_engine::FileTerms]) {
    let count = |n: u64| match n {
        1_000_000_000.. => tr.t("About {} billion").replace("{}", &format!("{:.0}", n as f64 / 1e9)),
        10_000_000.. => tr.t("About {} million").replace("{}", &format!("{:.0}", n as f64 / 1e6)),
        1_000_000.. => tr.t("About {} million").replace("{}", &format!("{:.1}", n as f64 / 1e6)),
        _ => tr.t("About {} thousand").replace("{}", &format!("{:.0}", n as f64 / 1e3)),
    };
    let mut licences: Vec<&str> = Vec::new();
    for file in files {
        if !licences.contains(&file.licence.as_str()) {
            licences.push(&file.licence);
        }
    }
    let _ = FieldGroup::new(tr.t("Model details")).show(ui, |ui, _| {
        summary_row(ui, tr.t("Model"), facts.name.clone(), None);
        summary_row(ui, tr.t("Made by"), facts.maker.clone(), None);
        if let Some(parameters) = facts.parameters {
            summary_row(ui, tr.t("Parameters"), count(parameters), None);
        }
        if let Some(decoder) = &facts.decoder {
            let help = format!("{} {} \u{b7} {}", tr.t("By"), decoder.maker, tr.t("{} parameters").replace("{}", &count(decoder.parameters).to_lowercase()));
            summary_row(ui, tr.t("Decoder"), decoder.name.clone(), Some(Help::Text(Label::from(help))));
        }
        if let Some(precision) = &facts.precision {
            let help = facts.published_precision.as_ref().map(|p| Help::Text(Label::from(tr.t("Converted from {} when installing").replace("{}", p))));
            summary_row(ui, tr.t("Precision"), tr.t("{} weights").replace("{}", precision), help);
        }
        if let Some(method) = &facts.method {
            summary_row(ui, tr.t("How it works"), tr.t(method), None);
        }
        if !facts.scales.is_empty() {
            let scales: Vec<String> = facts.scales.iter().map(|s| format!("{s}\u{d7}")).collect();
            summary_row(ui, tr.t("Scales"), scales.join(", "), None);
        }
        summary_row(ui, tr.t("Licences"), licences.join(" \u{b7} "), None);
        if let Some(training) = &facts.training {
            summary_row(ui, tr.t("Training data"), tr.t(training), None);
        }
    });
}

/// A size in decimal units: "8.1 GB", "349 MB", "233 KB".
pub(crate) fn size_text(bytes: u64) -> String {
    match bytes {
        1_000_000_000.. => format!("{:.1} GB", bytes as f64 / 1e9),
        1_000_000.. => format!("{:.0} MB", bytes as f64 / 1e6),
        _ => format!("{:.0} KB", bytes as f64 / 1e3),
    }
}

/// The parent window the dialogs are given: none. `ShellApp::ui` gets no native window, so Open shows as a
/// free-standing panel, which craft-dialogs supports.
struct NoParent;

impl HasWindowHandle for NoParent {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        Err(HandleError::Unavailable)
    }
}

impl HasDisplayHandle for NoParent {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Err(HandleError::Unavailable)
    }
}

impl ShellApp for RePixelApp {
    fn frame_input(&mut self) -> FrameInput {
        let states = self.command_states();
        self.command_states.edit(|all| {
            for (command, enabled, checked) in &states {
                let mut state = CommandState::new().enabled(*enabled);
                if let Some(checked) = checked {
                    state = state.checked(*checked);
                }
                all.set(command.clone(), state);
            }
        });
        let input = FrameInput::new(self.env.clone()).commands(CommandInput::new().states(&self.command_states));
        match &self.host {
            Some(host) => input.host(host.clone()),
            None => input,
        }
    }

    fn logic(&mut self, ctx: &Context) {
        let states = self.command_states();
        let modal = self.prefs_window.is_some() || self.about_open;
        let clicks = match self.menus.as_mut() {
            Some(menus) => menus.frame(ctx, modal, |command| match states.iter().find(|(c, ..)| c == command) {
                Some((_, enabled, checked)) => ItemState::default().enabled(*enabled).checked(*checked),
                None => ItemState::default(),
            }),
            None => Vec::new(),
        };
        for command in clicks {
            self.run_command(&command);
        }
    }

    fn tick(&mut self, now: Instant) -> Option<Instant> {
        self.settings.tick(now).next_deadline
    }

    fn close_requested(&mut self) -> CloseDecision {
        if let Err(e) = self.settings.flush() {
            log::warn!("settings were not saved: {e}");
        }
        CloseDecision::Close
    }

    fn output(&mut self, output: FrameOutput) {
        for fired in output.fired {
            self.run_command(&fired.command);
        }
    }

    fn ui(&mut self, ui: &mut Ui) {
        self.show(ui);
        if let Some((_, panels)) = self.files.as_mut() {
            panels.pump(None::<&NoParent>);
        }
        self.take_picks();
    }
}

/// Opens the RePixel window and runs until it closes. `services` are the engine's lower-layer services; the
/// desktop binary installs what this build has. `open` are files or folders to open at start (the command line),
/// opened as drops are: each on its own, folders as folders.
pub fn run(services: Services, open: Vec<PathBuf>) -> Result<(), String> {
    let tr = Tr::english();
    let (settings, report) = SettingsStore::<Prefs>::open(Location::Auto);
    if report.has_problems() {
        log::warn!("the settings file had problems and was partly reset; see the backup next to it");
    }
    // Window placement lives beside the settings; in memory when settings are (REPIXEL_CONFIG_DIR set and empty).
    let placement = match settings.dir() {
        Some(dir) => Store::at(&dir.join("windows.toml")),
        None => Store::in_memory(),
    };
    // The app draws its own title bar (the cube and the name); `REPIXEL_TITLEBAR=system` gives the system's back.
    let frame = policy::decide_for(Prefix::new("REPIXEL"), policy::Backend::from_env(), policy::TitleBarPref::Integrated);
    let spec = AppSpec::new(APP_ID, "RePixel", Defaults::new(WINDOW, WINDOW_MIN)).placement(Arc::new(Mutex::new(placement))).frame(frame);
    crate::start::run(spec, services, open, move |ctx: &Context, engine, statuses, open| {
        let mut app = RePixelApp::with_models(engine, tr, statuses).with_settings(settings).with_host(ctx).with_system_menus(ctx);
        if !open.is_empty() {
            app.open_dropped(open);
        }
        app
    })
}
