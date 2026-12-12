//! The desktop app: the engine, the framework shell and host around it, the menus and settings, and the run entry
//! point.

use crate::commands::{AppCommands, CompareCommands, EnhanceCommands, FileCommands, PanelCommands};
use crate::loader::Loader;
use crate::menus::Menus;
use crate::panels;
use crate::settings::{self, Prefs};
use crate::tr::Tr;
use crate::viewport::Viewport;
use craft::behavior::placement::Defaults;
use craft::dialogs::service::{FilePanels, FileService};
use craft::egui::{Context, Ui, ViewportCommand};
use craft::host::{AppInfo, Files, Host, Jobs, PickId, PickRequest, Picked, ThreadJobs, Wake};
use craft::menu::{CommandRef, ItemState};
use craft::settings::{Location, SettingsStore};
use craft::theme::ThemeId;
use craft::theme::TypeRole;
use craft::ui::bars::StatusItem;
use craft::ui::canvas::ViewCommands;
use craft::ui::choice::Checkbox;
use craft::ui::contract::{Bind, CommandSet as _, Props as _, Show as _, ShowContainer as _, Tracked};
use craft::ui::display::{Shade, Text};
use craft::ui::patterns::form_dialogs::{AboutDialog, AboutInfo, Credits};
use craft::ui::patterns::preferences::{PreferencesState, PreferencesWindow, SettingsDocument};
use craft::ui::runtime::access::{Politeness, announce};
use craft::ui::runtime::commands::{CommandInput, CommandState, CommandStates};
use craft::ui::runtime::env::{RootEnv, WindowKey};
use craft::ui::runtime::frame::{FrameInput, FrameOutput};
use craft::ui::shell::app::{AppSpec, ShellApp};
use craft::ui::shell::embed::CloseDecision;
use craft::ui::shell::{AppShell, Slot, SlotSize};
use craft::window::Prefix;
use craft::window::policy;
use craft::window::restore::Store;
use raw_window_handle::{DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle};
use repixel_core::{ComparisonMode, ScaleRequest, UpscaleModel};
use repixel_engine::{Availability, Command, DownloadModel, Engine, EngineError, Event, JobKind, Outcome, Services, UnreadCard};
use std::collections::BTreeMap;
use std::path::PathBuf;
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
}

/// The open Preferences window: the settings model it edits and its own state.
struct PrefsWindow {
    document: SettingsDocument<Prefs>,
    state: PreferencesState,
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
    /// The download window of a model whose terms must be accepted first (the face model's), or that needs more of
    /// the computer than room for its files (the fine-detail model's), while it is open.
    pub(crate) download_window: Option<DownloadWindow>,
    /// The export window while it is open (Export at the panel's foot, or the menu's Export…).
    pub(crate) export_window: Option<ExportWindow>,
    /// Download jobs started from the window, and the model each makes the one in use when it is done.
    downloads_after: Vec<(repixel_core::JobId, DownloadModel)>,
    /// What each model's download fetches, in bytes, as the engine reported it at start.
    download_bytes: Vec<(DownloadModel, u64)>,
    /// When a long enhancement's progress was last announced, so it is announced every so often, not every tile.
    progress_said: Option<Instant>,
}

/// A run with at least this much time left, in seconds, has its progress announced.
const ANNOUNCE_LONGER_THAN: f32 = 30.0;
/// The least time between two progress announcements, in seconds.
const ANNOUNCE_EVERY: f32 = 20.0;

/// A download window: the model, its files' terms and what installing it needs as the engine reports them, whether
/// the person accepted the terms and, on a PC whose graphics card's memory cannot be read, whether they accepted that
/// risk.
pub(crate) struct DownloadWindow {
    model: DownloadModel,
    files: Vec<repixel_engine::FileTerms>,
    bytes: u64,
    needs: Option<repixel_engine::Needs>,
    accepted: bool,
    risk_accepted: bool,
}

/// The export window's choices: a copy of the export settings, saved only when the person exports.
pub(crate) struct ExportWindow {
    pub(crate) prefs: settings::ExportPrefs,
    /// The JPEG quality as its number field edits it.
    pub(crate) quality: Option<f64>,
}

/// Whether each model can run, and whether faces can be restored, as the engine reports it.
fn model_statuses(engine: &mut Engine) -> (BTreeMap<UpscaleModel, Availability>, Availability, bool, Availability) {
    let none = |reason: String| Availability::Unavailable { reason };
    match engine.execute(Command::ModelsStatus) {
        Ok(Outcome::ModelsStatus { models, faces, denoise, compression }) => (models, faces, denoise, compression),
        Ok(_) => (UpscaleModel::ALL.iter().map(|&m| (m, none(String::new()))).collect(), none(String::new()), false, none(String::new())),
        Err(e) => (UpscaleModel::ALL.iter().map(|&m| (m, none(e.to_string()))).collect(), none(e.to_string()), false, none(e.to_string())),
    }
}

impl RePixelApp {
    /// An app over `engine` with settings in memory and no host services: no dialogs, menus or background
    /// decoding (tests).
    pub fn new(mut engine: Engine, tr: Tr) -> Self {
        let (models, faces, denoise, compression) = model_statuses(&mut engine);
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
            download_window: None,
            export_window: None,
            downloads_after: Vec::new(),
            download_bytes: Vec::new(),
            progress_said: None,
        };
        app.download_bytes = UpscaleModel::EVERY
            .map(DownloadModel::upscaler)
            .into_iter()
            .chain([DownloadModel::Compression, DownloadModel::Faces])
            .filter_map(|m| match app.engine.execute(Command::ModelsTerms { model: m }) {
                Ok(Outcome::Terms { bytes, .. }) => Some((m, bytes)),
                _ => None,
            })
            .collect();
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
        self.availability(state.current().model.resolve(state.photo_version))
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
    fn refresh_upscale(&mut self) {
        (self.models, self.faces, self.denoise, self.compression) = model_statuses(&mut self.engine);
    }

    /// What `model`'s download fetches, in bytes.
    pub(crate) fn download_size(&self, model: DownloadModel) -> Option<u64> {
        self.download_bytes.iter().find(|(m, _)| *m == model).map(|(_, b)| *b)
    }

    /// Downloads `model`: at once when its files come with no terms to accept and it needs no more than room for its
    /// files (one click), otherwise after its download window shows the terms and needs and the person confirms.
    pub(crate) fn open_download(&mut self, model: DownloadModel) {
        match self.engine_query(Command::ModelsTerms { model }) {
            Ok(Outcome::Terms { files, bytes, needs }) if needs.is_some() || files.iter().any(|f| f.accept_required) => {
                self.download_window = Some(DownloadWindow { model, files, bytes, needs, accepted: false, risk_accepted: false });
            }
            Ok(_) => self.start_download(model, false, false),
            Err(e) => self.last_error = Some(e),
        }
    }

    /// Starts `model`'s download (`accepted`: its terms were accepted in the window; `risk`: the risk of a graphics
    /// card whose memory cannot be read was). When it is done the model is the one in use: the upscaler chosen, or
    /// face restoration on.
    fn start_download(&mut self, model: DownloadModel, accepted: bool, risk: bool) {
        match self.engine.execute(Command::ModelsDownload { model, accept_terms: accepted, accept_unread_card: risk }) {
            Ok(Outcome::Started { job }) => {
                self.downloads_after.push((job.id, model));
                self.last_error = None;
            }
            Ok(_) => self.last_error = None,
            Err(e) => self.last_error = Some(e.to_string()),
        }
        self.take_events();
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
                                Some(DownloadModel::FineDetail) => {
                                    let _ = self.engine.execute(Command::EnhanceSetModel { model: UpscaleModel::FineDetail });
                                }
                                Some(DownloadModel::Compression) => {
                                    // Downloaded to be used: the selected image's repair starts at half strength.
                                    let _ = self.engine.execute(Command::EnhanceSetCompression { amount: 50 });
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
                            let text = format!("{} {}", self.tr.t("Saved as"), entry.output.clone().unwrap_or_default());
                            self.say(&text);
                            self.notice = Some(text);
                        }
                        (_, repixel_core::JobState::Failed { message }) => {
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
        if let Availability::Unavailable { reason } = self.upscale() {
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
        match self.engine.execute(command) {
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
        let ready = matches!(self.upscale(), Availability::Ready { .. });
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

    /// Keeps the export window's choices (format, quality, suffix, folder) and exports the selected images' results
    /// with them.
    pub(crate) fn export_with(&mut self, chosen: settings::ExportPrefs) {
        self.settings.update(|p| {
            p.export.format = chosen.format;
            p.export.quality = chosen.quality.clamp(1, 100);
            p.export.suffix = chosen.suffix;
            p.export.folder = chosen.folder;
        });
        let prefs = self.settings.get();
        let (spec, folder) = (prefs.export_spec(), prefs.export_folder());
        self.dispatch(Command::ExportRunSelection { spec, folder });
    }

    fn open_preferences(&mut self) {
        if self.prefs_window.is_some() {
            return;
        }
        if let Some(document) = settings::document(self.settings.get().clone()) {
            self.prefs_window = Some(PrefsWindow { document, state: PreferencesState::default() });
        }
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

    /// Shows the window's shell and its contents, then the Preferences, About, download and export windows when open.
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

    /// The download window: what it fetches and from where, each file's terms, what installing it needs of this
    /// computer and how long the model takes (the fine-detail model's), the box that accepts terms that must be
    /// accepted, and Download (off until they are accepted, and while this computer cannot take the model). Where the
    /// only thing missing is that the graphics card's memory cannot be read, a box accepts that risk and turns
    /// Download on; a card known to be too small has no such box.
    fn show_download_window(&mut self, ui: &mut Ui) {
        use craft::ui::sections::{DialogRole, FooterButton};
        let tr = self.tr.clone();
        let Some(window) = self.download_window.as_mut() else { return };
        let model = window.model;
        let title = match model {
            DownloadModel::Faces => tr.t("Download Face Model"),
            // The model's name in the panel, in our own words; the files below credit its publisher.
            DownloadModel::FineDetail => format!("{} {}", tr.t("Download"), tr.t(UpscaleModel::FineDetail.label())),
            _ => format!("{} {}", tr.t("Download"), model.label()),
        };
        let must_accept = window.files.iter().any(|f| f.accept_required);
        let refusal = window.needs.as_ref().and_then(|n| n.refusal.clone());
        let card_memory = window.needs.as_ref().and_then(|n| n.card_memory);
        let may_accept = window.needs.as_ref().is_some_and(|n| n.unread_card == Some(UnreadCard::MayAccept));
        let risk = may_accept && window.risk_accepted;
        let ready = (window.accepted || !must_accept) && (refusal.is_none() || risk);
        let why_not = match refusal.clone() {
            Some(_) if may_accept => tr.t("Confirm the graphics card's memory first"),
            Some(refusal) => refusal,
            None => tr.t("Accept the terms first"),
        };
        let buttons = [
            FooterButton::new(tr.t("Download"), DialogRole::Accept).enabled(ready).disabled_reason(why_not),
            FooterButton::new(tr.t("Cancel"), DialogRole::Cancel),
        ];
        let mut open = true;
        let out = craft::ui::dialog::Dialog::new(title).opened(Bind::bound(&mut open)).buttons(buttons).show(ui, |ui, _| {
            let intro = format!("{} ({}):", tr.t("RePixel downloads these files from their publishers and checks each one"), size_text(window.bytes));
            let _ = Text::new(intro).show(ui);
            for file in &window.files {
                ui.add_space(ui.spacing().item_spacing.y);
                let _ = Text::new(format!("{} \u{b7} {} \u{b7} {}", file.file, size_text(file.bytes), file.host)).role(TypeRole::BodyStrong).show(ui);
                let _ = Text::new(file.licence.clone()).show(ui);
                if let Some(note) = &file.note {
                    let _ = Text::new(note.clone()).shade(Shade::Muted).show(ui);
                }
                if let Some(url) = &file.url {
                    let _ = Text::new(url.clone()).shade(Shade::Muted).show(ui);
                }
            }
            if let Some(needs) = &window.needs {
                ui.add_space(ui.spacing().item_spacing.y);
                for line in needs_lines(&tr, needs) {
                    let _ = Text::new(line).show(ui);
                }
                if let Some(refusal) = &needs.refusal {
                    let _ = Text::new(refusal.clone()).role(TypeRole::BodyStrong).show(ui);
                }
                if let (true, Some(card_memory)) = (may_accept, card_memory) {
                    let label = format!(
                        "{} {} GB {}",
                        tr.t("My graphics card has at least"),
                        card_memory >> 30,
                        tr.t("of its own memory; install and run Fine detail on it at my own risk")
                    );
                    let _ = Checkbox::new(Bind::bound(&mut window.risk_accepted)).label(label).show(ui);
                }
            }
            if must_accept {
                ui.add_space(ui.spacing().item_spacing.y);
                let _ = Checkbox::new(Bind::bound(&mut window.accepted)).label(tr.t("I accept these terms for my own use")).show(ui);
            }
        });
        let download = out.picked == Some(0) && ready;
        if out.closed.is_some() || !open || download {
            self.download_window = None;
        }
        if download {
            self.start_download(model, must_accept, risk);
        }
    }

    fn show_preferences(&mut self, ui: &mut Ui) {
        let Some(window) = self.prefs_window.as_mut() else { return };
        let out = PreferencesWindow::new(Bind::bound(&mut window.state)).show(ui, &mut window.document);
        if out.applied || out.closed.is_some_and(|c| c == craft::ui::patterns::preferences::Closed::Ok) {
            let saved = window.document.saved().clone();
            self.settings.set(saved);
            self.apply_settings(false);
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

/// What installing a large model needs, what this computer has, and how long the model takes, in sentences.
fn needs_lines(tr: &Tr, needs: &repixel_engine::Needs) -> Vec<String> {
    let gb = |bytes: u64| format!("{:.1} GB", bytes as f64 / 1e9);
    let mut disk = format!(
        "{} {} {}",
        tr.t("Installing needs about"),
        gb(needs.disk),
        tr.t("free on the disk that holds the models, while the model is converted to 8 bits")
    );
    if let Some(free) = needs.disk_free {
        disk.push_str(&format!("; {} {}", gb(free), tr.t("is free now")));
    }
    disk.push('.');
    let mut lines = vec![disk];
    match needs.card_memory {
        // A PC: the card's own memory and the PC's, which holds the model while the card works on another part.
        Some(card_memory) => {
            let mut card = format!("{} {} GB {}", tr.t("It runs on a graphics card with at least"), card_memory >> 30, tr.t("of its own memory"));
            if let (Some(name), Some(here)) = (&needs.card, needs.card_memory_here) {
                card.push_str(&format!("; {name} {} {} GB", tr.t("has"), whole_gb(here)));
            }
            card.push('.');
            if let (Some(UnreadCard::Accepted), Some(name)) = (needs.unread_card, &needs.card) {
                card.push_str(&format!(
                    " {} {name} {}",
                    tr.t("RePixel cannot read how much memory"),
                    tr.t("has of its own; you accepted running Fine detail on it at your own risk.")
                ));
            }
            let mut memory = format!("{} {} GB {}", tr.t("It also needs at least"), needs.memory >> 30, tr.t("of memory in the PC"));
            if let Some(here) = needs.memory_here {
                memory.push_str(&format!("; {} {} GB", tr.t("this PC has"), whole_gb(here)));
            }
            memory.push('.');
            lines.extend([card, memory]);
            if needs.refusal.is_none() && needs.unread_card.is_none() {
                lines.push(tr.t("This PC meets these requirements."));
            }
        }
        None => {
            let mut memory = format!("{} {} GB {}", tr.t("It runs on the graphics card and needs"), needs.memory >> 30, tr.t("of memory"));
            if let Some(here) = needs.memory_here {
                memory.push_str(&format!("; {} {} GB", tr.t("this computer has"), here >> 30));
            }
            memory.push('.');
            lines.push(memory);
        }
    }
    if let Some(tile) = needs.seconds_per_tile {
        let on = if cfg!(target_os = "macos") {
            tr.t("on an Apple M4")
        } else if cfg!(target_os = "linux") {
            tr.t("on an RTX 3090")
        } else {
            tr.t("on an RTX 3070")
        };
        let mut time = format!("{} {} {on}", tr.t("Each 1024-pixel square of the result takes about"), crate::panels::duration_text(tr, tile));
        if let Some(setup) = needs.setup_seconds {
            time.push_str(&format!(
                ", {} {} {}",
                tr.t("and its first run after RePixel starts takes about"),
                crate::panels::duration_text(tr, setup),
                tr.t("more to prepare")
            ));
        }
        time.push('.');
        lines.push(time);
    }
    lines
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
            eprintln!("repixel: settings were not saved: {e}");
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
        eprintln!("repixel: the settings file had problems and was partly reset; see the backup next to it");
    }
    // Window placement lives beside the settings; in memory when settings are (REPIXEL_CONFIG_DIR set and empty).
    let placement = match settings.dir() {
        Some(dir) => Store::at(&dir.join("windows.toml")),
        None => Store::in_memory(),
    };
    // The app draws its own title bar (the cube and the name); `REPIXEL_TITLEBAR=system` gives the system's back.
    let frame = policy::decide_for(Prefix::new("REPIXEL"), policy::Backend::from_env(), policy::TitleBarPref::Integrated);
    let spec = AppSpec::new(APP_ID, "RePixel", Defaults::new(WINDOW, WINDOW_MIN)).placement(Arc::new(Mutex::new(placement))).frame(frame);
    crate::start::run(spec, move |ctx: &Context| {
        let mut app = RePixelApp::new(Engine::new(services), tr).with_settings(settings).with_host(ctx).with_system_menus(ctx);
        if !open.is_empty() {
            app.open_dropped(open);
        }
        app
    })
}
