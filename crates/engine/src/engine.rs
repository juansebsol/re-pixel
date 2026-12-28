//! The engine: state, services, the command dispatcher and the event queue.

use crate::commands::{
    Availability, ColorizeEstimate, Command, DownloadModel, DustEstimate, FileTerms, ModelElsewhere, ModelFacts, ModelPart, Needs, Outcome, SaveTo, Skipped,
    UnreadCard,
};
use crate::error::EngineError;
use crate::events::Event;
use crate::jobs::{EnhanceTask, Runners, Task, Timing, Update, Work, Worker};
use crate::services::{ProbedImage, Services};
use crate::state::{ImageEntry, JobEntry, JobKind, ResultInfo, State};
use repixel_core::{
    Colorize, ComparisonMode, Dimensions, DustRemoval, EnhanceSettings, ExportSpec, FaceRestore, FineDetailVersion, ImageId, JobId, JobState, Orientation,
    Region, ScaleRequest, SourceDetail, Straighten, UpscaleModel,
};
use repixel_image_io::DisplayImage;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// The most entries `file.open_folder` looks at, so a huge folder cannot stall the session.
const MAX_FOLDER_ENTRIES: usize = 10_000;

const NO_DECODER: &str = "this build has no image decoder installed";
const NO_UPSCALER: &str = "this build has no upscaler installed";
const NO_AI: &str = "the shared AI layer is not set up in this session";
const NO_FACES: &str = "this build cannot restore faces";

/// How many bytes of enhanced pixels a session keeps before it releases saved results (oldest first).
pub const DEFAULT_RESULT_BUDGET: u64 = 4 << 30;

/// The application engine. One per session (one desktop window, one CLI invocation, one MCP server).
pub struct Engine {
    state: State,
    services: Services,
    events: Vec<Event>,
    next_image: u64,
    next_job: u64,
    worker: Worker,
    /// The stop flag of each unfinished job.
    cancels: HashMap<JobId, Arc<AtomicBool>>,
    /// The models each queued or running enhancement chose, even if settings change later.
    enhancing: HashMap<JobId, Vec<DownloadModel>>,
    /// Each image's enhanced pixels.
    results: HashMap<ImageId, Arc<DisplayImage>>,
    /// The images with pixels held, least recently made or selected first.
    result_order: Vec<ImageId>,
    /// The bytes of results held before saved ones are released.
    result_budget: u64,
    /// Where to save each enhancement's result once it is made.
    saves: HashMap<JobId, SaveTo>,
    /// The enhancement job whose result each export job writes.
    exported_from: HashMap<JobId, JobId>,
    /// Each model's tile times measured in this session, for estimates.
    timings: HashMap<UpscaleModel, Timing>,
    /// What a tile of removing dust and scratches took, once measured in this session.
    dust_timing: Option<Timing>,
    /// What colorizing a picture last took in this session.
    color_seconds: Option<f32>,
}

/// What the fine-detail model takes before anything is measured here, in seconds: a tile, sustained, and what the first
/// tile after the app starts adds. On a Mac as a base Apple M4 takes them (docs/design/kandinsky-imagesr.md, steps 1
/// and 2); on a PC as an RTX 3070 takes them, the model taking turns on its card: 44–47 s a tile, and 124 s for the
/// first, loading included (docs/progress/2026-12-09-fine-detail-on-pcs.md). The light version is given the same: on an
/// Apple M5 Pro its tiles took a little less, and neither an M4 nor an RTX 3070 has been timed with it.
const FINE_DETAIL_TILE_SECONDS: f32 = if cfg!(target_os = "macos") { 40.0 } else { 45.0 };
const FINE_DETAIL_SETUP_SECONDS: f32 = if cfg!(target_os = "macos") { 60.0 } else { 80.0 };

impl Engine {
    /// An engine with an empty queue and default settings.
    pub fn new(services: Services) -> Self {
        let worker = Worker::new(Runners {
            upscalers: services.upscalers.clone(),
            faces: services.faces.clone(),
            repair: services.repair.clone(),
            dust: services.dust.clone(),
            colorize: services.colorize.clone(),
        });
        let fine_detail_version = services.inference.as_ref().map(|i| i.fine_detail_version()).unwrap_or_default();
        Engine {
            state: State { fine_detail_version, ..State::default() },
            services,
            events: Vec::new(),
            next_image: 1,
            next_job: 1,
            worker,
            cancels: HashMap::new(),
            enhancing: HashMap::new(),
            results: HashMap::new(),
            result_order: Vec::new(),
            result_budget: DEFAULT_RESULT_BUDGET,
            saves: HashMap::new(),
            exported_from: HashMap::new(),
            timings: HashMap::new(),
            dust_timing: None,
            color_seconds: None,
        }
    }

    /// Keeps at most `bytes` of enhanced pixels before releasing saved results, oldest first; the selected image's
    /// result and unsaved results are never released.
    pub fn set_result_budget(&mut self, bytes: u64) {
        self.result_budget = bytes;
        self.release_results();
    }

    /// Calls `waker` (from the worker thread) whenever a background job has news for [`Engine::poll`].
    pub fn set_waker(&mut self, waker: crate::jobs::Waker) {
        self.worker.set_waker(waker);
    }

    /// The current state.
    pub fn state(&self) -> &State {
        &self.state
    }

    /// The enhanced pixels of `image`, once its result is ready.
    pub fn result(&self, image: ImageId) -> Option<Arc<DisplayImage>> {
        self.results.get(&image).cloned()
    }

    /// Takes in the background worker's news: progress, results, failures. Returns whether anything changed.
    pub fn poll(&mut self) -> bool {
        let updates = self.worker.drain();
        let changed = !updates.is_empty();
        for update in updates {
            self.apply(update);
        }
        changed
    }

    /// Polls until `job` ends or `timeout` passes, and returns where it stands (`None` for an unknown job).
    pub fn wait(&mut self, job: JobId, timeout: Duration) -> Option<&JobEntry> {
        let deadline = Instant::now() + timeout;
        loop {
            self.poll();
            match self.state.job(job) {
                Some(j) if !j.state.is_final() && Instant::now() < deadline => std::thread::sleep(Duration::from_millis(5)),
                _ => break,
            }
        }
        self.state.job(job)
    }

    /// Whether `command` can run now; `Err` says why not. The interface greys out what this refuses.
    pub fn check(&self, command: &Command) -> Result<(), EngineError> {
        if command.info().needs_selection && self.state.selected_image().is_none() {
            return Err(EngineError::NoSelection);
        }
        if matches!(command, Command::FileOpen { .. } | Command::FileOpenFolder { .. }) && self.services.probe.is_none() {
            return Err(EngineError::Unavailable { command: command.id(), reason: NO_DECODER });
        }
        match command {
            Command::EnhanceRun { id, .. } => {
                let image = self.target_image(*id)?;
                if image.settings.enlarges() && self.runner(image.settings.model).is_none() {
                    return Err(EngineError::Unavailable { command: command.id(), reason: NO_UPSCALER });
                }
                if self.state.active_job(image.id, JobKind::Enhance).is_some() {
                    return Err(EngineError::Busy(image.id));
                }
            }
            Command::EnhanceRunSelection { .. } if self.services.upscalers.is_empty() && self.services.dust.is_none() && self.services.colorize.is_none() => {
                return Err(EngineError::Unavailable { command: command.id(), reason: NO_UPSCALER });
            }
            Command::EnhanceRunSelection { .. } if self.state.selection.iter().all(|id| self.state.active_job(*id, JobKind::Enhance).is_some()) => {
                return Err(self.state.selected.map_or(EngineError::NoSelection, EngineError::Busy));
            }
            Command::ExportRunSelection { .. } if !self.state.selection.iter().any(|id| self.results.contains_key(id)) => {
                let first = self.state.selection.first().copied().ok_or(EngineError::NoSelection)?;
                let image = self.state.image(first).ok_or(EngineError::UnknownImage(first))?;
                return Err(if image.result.is_some() { EngineError::Released(first) } else { EngineError::NoResult(first) });
            }
            Command::EnhanceRunAll { .. } if self.services.upscalers.is_empty() && self.services.dust.is_none() && self.services.colorize.is_none() => {
                return Err(EngineError::Unavailable { command: command.id(), reason: NO_UPSCALER });
            }
            Command::ModelsDownload { .. } | Command::ModelsInstallFiles { .. } | Command::ModelsRecoverImports { .. } if self.services.inference.is_none() => {
                return Err(EngineError::Unavailable { command: command.id(), reason: NO_AI });
            }
            Command::ExportRun { id, .. } => {
                let image = self.target_image(*id)?;
                if !self.results.contains_key(&image.id) {
                    return Err(if image.result.is_some() { EngineError::Released(image.id) } else { EngineError::NoResult(image.id) });
                }
            }
            Command::ModelsInstall { .. } if self.services.inference.is_none() => {
                return Err(EngineError::Unavailable { command: command.id(), reason: NO_AI });
            }
            Command::ModelsInstall { .. } if !self.enhancing.is_empty() => {
                return Err(EngineError::NotReady("Wait for enhancement to finish or cancel it before installing a model.".to_owned()));
            }
            Command::ModelsInstallFiles { model, .. } | Command::ModelsDownload { model, .. }
                if self.enhancing.values().any(|models| models.contains(model)) =>
            {
                return Err(EngineError::NotReady("Wait for enhancement to finish or cancel it before installing this model.".to_owned()));
            }
            Command::ModelsFolder | Command::ModelsSetFolder { .. } | Command::ModelsResetFolder if self.services.inference.is_none() => {
                return Err(EngineError::Unavailable { command: command.id(), reason: NO_AI });
            }
            // A download reads the folder when it starts and writes there to the end: the folder waits for it.
            Command::ModelsSetFolder { .. } | Command::ModelsResetFolder
                if self.state.jobs.iter().any(|j| j.kind == JobKind::Download && !j.state.is_final()) =>
            {
                return Err(EngineError::NotReady("A model is downloading. Wait for it to finish, or stop it, before changing the models folder.".to_owned()));
            }
            _ => {}
        }
        Ok(())
    }

    /// The runner of the model `choice` runs now ("Photo" and "Fine detail" are the version chosen of each).
    fn runner(&self, choice: UpscaleModel) -> Option<&Arc<dyn repixel_enhancement::TileRunner>> {
        self.services.upscalers.get(&self.state.runs(choice))
    }

    fn set_fine_detail_version(&mut self, version: FineDetailVersion) {
        if self.state.fine_detail_version != version {
            self.state.fine_detail_version = version;
            self.events.push(Event::ModelsChanged);
        }
    }

    /// A version of Fine detail is installed to be used: once `model` is installed, "Fine detail" runs it.
    fn run_what_was_installed(&mut self, model: UpscaleModel) {
        if let Some(version) = FineDetailVersion::of(model) {
            self.set_fine_detail_version(version);
        }
    }

    /// The image `id` names, or the selected one.
    fn target_image(&self, id: Option<ImageId>) -> Result<&ImageEntry, EngineError> {
        match id {
            Some(id) => self.state.image(id).ok_or(EngineError::UnknownImage(id)),
            None => self.state.selected_image().ok_or(EngineError::NoSelection),
        }
    }

    /// Runs `command`. On `Err` the state is unchanged and no event is emitted.
    pub fn execute(&mut self, command: Command) -> Result<Outcome, EngineError> {
        self.check(&command)?;
        match command {
            Command::FileOpen { paths } => self.open(paths),
            Command::FileOpenFolder { path } => self.open_folder(&path),
            Command::ImageInspect { id } => self.state.image(id).map(|i| Outcome::Image { image: i.summary() }).ok_or(EngineError::UnknownImage(id)),
            Command::ImageList => Ok(Outcome::Images {
                images: self.state.images.iter().map(ImageEntry::summary).collect(),
                selected: self.state.selected,
                selection: self.state.selection.clone(),
            }),
            Command::ImageSelect { id } => self.select(id),
            Command::ImageSelectMany { ids, lead } => self.select_many(ids, lead),
            Command::EnhanceRunSelection { save } => self.enhance_selection(save),
            Command::ExportRunSelection { spec, folder } => self.export_selection(spec, folder),
            Command::ImageRemove { id } => self.remove(id),
            Command::ImageSetCrop { id, region } => self.set_crop(id, region),
            Command::ImageOrient { id, by } => self.orient(id, by),
            Command::ImageStraighten { id, degrees } => self.straighten(id, degrees),
            Command::ImageFitCrop { id, ratio } => {
                let image = self.target_image(id)?;
                let region = Region::with_ratio(image.picture(), ratio, image.crop)?;
                let id = image.id;
                self.set_crop(Some(id), Some(region))
            }
            Command::EnhanceSetScale { request } => self.set_scale(request),
            Command::EnhanceSetDetail { detail } => self.set_detail(detail),
            // An image keeps the choice offered ("Photo"); which version runs is decided when it is enhanced.
            Command::EnhanceSetModel { model } => Ok(self.change(|s| s.model = model.offered())),
            Command::EnhanceSetFaces { faces } => self.set_faces(faces),
            Command::EnhanceSetSharpen { amount } => self.set_sharpen(amount),
            Command::EnhanceApplyToAll => Ok(self.apply_to_all()),
            Command::EnhanceSetCompression { amount } => {
                if amount > 100 {
                    return Err(repixel_core::CoreError::InvalidCompression(amount).into());
                }
                Ok(self.change(|s| s.compression = amount))
            }
            Command::EnhanceSetDust { dust } => Ok(self.change(|s| s.dust = dust)),
            Command::EnhanceSetColorize { colorize } => Ok(self.change(|s| s.colorize = colorize)),
            Command::EnhanceSetColorStrength { amount } => {
                if amount > 100 {
                    return Err(repixel_core::CoreError::InvalidColorStrength(amount).into());
                }
                Ok(self.change(|s| s.color_strength = amount))
            }
            Command::EnhanceSetCreativity { level } => {
                if level > repixel_core::MAX_CREATIVITY {
                    return Err(repixel_core::CoreError::InvalidCreativity(level).into());
                }
                Ok(self.change(|s| s.creativity = Some(level)))
            }
            Command::EnhanceEstimate => self.estimate(),
            Command::EnhanceSetDenoise { amount } => {
                if amount > 100 {
                    return Err(repixel_core::CoreError::InvalidDenoise(amount).into());
                }
                Ok(self.change(|s| s.denoise = amount))
            }
            Command::EnhanceOutputSize => self.output_size(),
            Command::EnhanceRun { id, save } => self.enhance(id, save),
            Command::EnhanceRunAll { save, again } => self.enhance_all(save, again),
            Command::JobCancel { id } => self.cancel(id),
            Command::JobCancelAll => Ok(self.cancel_all()),
            Command::JobList => Ok(Outcome::Jobs { jobs: self.state.jobs.clone() }),
            Command::ExportRun { id, spec, folder } => self.export(id, spec, folder),
            Command::ModelsStatus => Ok(self.models_status()),
            Command::ModelsInstall { path } => self.install(&path),
            Command::ModelsDownload { model, accept_terms, accept_unread_card } => self.download(model, accept_terms, accept_unread_card),
            Command::ModelsInstallFiles { model, paths, accept_terms } => self.install_files(model, paths, accept_terms),
            Command::ModelsRecoverImports { model } => {
                let inference = self.services.inference.as_ref().ok_or(EngineError::Unavailable { command: "models.recover_imports", reason: NO_AI })?;
                inference.recover_imports(model.what()).map_err(|e| EngineError::NotReady(e.to_string()))?;
                Ok(Outcome::Done)
            }
            Command::ModelsTerms { model } => self.terms(model),
            Command::ViewSetComparison { mode } => self.set_comparison(mode),
            Command::ModelsSetPhotoVersion { version } => {
                if self.state.photo_version != version {
                    self.state.photo_version = version;
                    self.events.push(Event::ModelsChanged);
                }
                Ok(Outcome::Done)
            }
            Command::ModelsSetFineDetailVersion { version } => {
                self.set_fine_detail_version(version);
                Ok(Outcome::Done)
            }
            Command::ModelsFolder => self.models_folder(),
            Command::ModelsSetFolder { path } => self.set_models_folder(Some(&path)),
            Command::ModelsResetFolder => self.set_models_folder(None),
        }
    }

    /// Parses a command's JSON form and runs it.
    pub fn execute_json(&mut self, json: &str) -> Result<Outcome, EngineError> {
        self.execute(Command::from_json(json)?)
    }

    /// The events since the last call, oldest first.
    pub fn drain_events(&mut self) -> Vec<Event> {
        std::mem::take(&mut self.events)
    }

    /// Probes every path first and adds them only if all can be opened, so a failed open changes nothing.
    fn open(&mut self, paths: Vec<PathBuf>) -> Result<Outcome, EngineError> {
        let Some(probe) = self.services.probe.as_deref() else {
            return Err(EngineError::Unavailable { command: "file.open", reason: NO_DECODER });
        };
        let mut probed = Vec::with_capacity(paths.len());
        for path in paths {
            let info = probe.probe(&path).map_err(|e| EngineError::Open { file: file_name(&path), reason: e.0 })?;
            probed.push((path, info));
        }
        Ok(Outcome::Opened { images: self.add(probed), skipped: Vec::new() })
    }

    /// Opens the supported images directly inside `folder`, in file-name order, and reports the rest.
    fn open_folder(&mut self, folder: &Path) -> Result<Outcome, EngineError> {
        let Some(probe) = self.services.probe.as_deref() else {
            return Err(EngineError::Unavailable { command: "file.open_folder", reason: NO_DECODER });
        };
        let entries = std::fs::read_dir(folder).map_err(|e| EngineError::Open { file: file_name(folder), reason: e.kind().to_string() })?;
        let mut files: Vec<PathBuf> = entries.filter_map(Result::ok).take(MAX_FOLDER_ENTRIES).map(|e| e.path()).filter(|p| p.is_file()).collect();
        files.sort();
        let mut probed = Vec::new();
        let mut skipped = Vec::new();
        for path in files {
            match probe.probe(&path) {
                Ok(info) => probed.push((path, info)),
                Err(e) => skipped.push(Skipped { name: file_name(&path), reason: e.0 }),
            }
        }
        Ok(Outcome::Opened { images: self.add(probed), skipped })
    }

    /// Adds probed images to the queue and selects the first when nothing was selected.
    fn add(&mut self, probed: Vec<(PathBuf, ProbedImage)>) -> Vec<crate::state::ImageSummary> {
        let mut opened = Vec::with_capacity(probed.len());
        for (path, info) in probed {
            let id = ImageId::new(self.next_image);
            self.next_image += 1;
            let entry = ImageEntry {
                id,
                path,
                dimensions: info.dimensions,
                format: info.format,
                file_bytes: info.file_bytes,
                bits_per_sample: info.bits_per_sample,
                color_model: info.color_model,
                has_alpha: info.has_alpha,
                result: None,
                settings: self.state.settings,
                crop: None,
                orientation: Orientation::default(),
                straighten: Straighten::default(),
            };
            opened.push(entry.summary());
            self.state.images.push(entry);
        }
        if !opened.is_empty() {
            self.events.push(Event::ImagesChanged);
            if self.state.selected.is_none() {
                self.state.selected = opened.first().map(|s| s.id);
                self.state.selection = self.state.selected.into_iter().collect();
                self.events.push(Event::SelectionChanged { selected: self.state.selected });
            }
        }
        opened
    }

    fn select(&mut self, id: ImageId) -> Result<Outcome, EngineError> {
        self.select_many(vec![id], Some(id))
    }

    /// Selects `ids` (in the queue's order), `lead` the one shown and edited (the first when it is not among them).
    fn select_many(&mut self, ids: Vec<ImageId>, lead: Option<ImageId>) -> Result<Outcome, EngineError> {
        if let Some(unknown) = ids.iter().find(|id| self.state.image(**id).is_none()) {
            return Err(EngineError::UnknownImage(*unknown));
        }
        let selection: Vec<ImageId> = self.state.images.iter().map(|i| i.id).filter(|id| ids.contains(id)).collect();
        let lead = lead.filter(|l| selection.contains(l)).or_else(|| ids.first().copied());
        if self.state.selection != selection || self.state.selected != lead {
            self.state.selection = selection;
            let moved = self.state.selected != lead;
            self.state.selected = lead;
            self.events.push(Event::SelectionChanged { selected: lead });
            if let (true, Some(id)) = (moved, lead) {
                self.touch_result(id);
            }
        }
        Ok(Outcome::Done)
    }

    /// Removes `id`. If it was selected, its successor in the queue is selected, else its predecessor.
    fn remove(&mut self, id: ImageId) -> Result<Outcome, EngineError> {
        let Some(index) = self.state.images.iter().position(|i| i.id == id) else {
            return Err(EngineError::UnknownImage(id));
        };
        self.state.images.remove(index);
        self.results.remove(&id);
        self.result_order.retain(|i| *i != id);
        // Its unfinished jobs have nothing left to work for.
        for job in self.state.jobs.iter_mut().filter(|j| j.image == Some(id) && !j.state.is_final()) {
            if let Some(flag) = self.cancels.get(&job.id) {
                flag.store(true, Ordering::Release);
                job.cancel_requested = true;
            }
        }
        self.events.push(Event::ImagesChanged);
        self.state.selection.retain(|i| *i != id);
        if self.state.selected == Some(id) {
            // The lead moves to another selected image, or to the image beside the removed one.
            let next = self
                .state
                .selection
                .first()
                .copied()
                .or_else(|| self.state.images.get(index).or_else(|| index.checked_sub(1).and_then(|i| self.state.images.get(i))).map(|i| i.id));
            self.state.selected = next;
            if self.state.selection.is_empty() {
                self.state.selection = next.into_iter().collect();
            }
            self.events.push(Event::SelectionChanged { selected: self.state.selected });
        }
        Ok(Outcome::Done)
    }

    /// Crops `id` (the selected image when left out) to `region`, or uncrops it. A crop of the whole image is no crop.
    fn set_crop(&mut self, id: Option<ImageId>, region: Option<Region>) -> Result<Outcome, EngineError> {
        let image = self.target_image(id)?;
        let (target, dimensions) = (image.id, image.picture());
        if let Some(region) = region {
            region.check_within(dimensions)?;
        }
        let crop = region.filter(|r| !r.is_whole(dimensions));
        if let Some(entry) = self.state.images.iter_mut().find(|i| i.id == target).filter(|i| i.crop != crop) {
            entry.crop = crop;
            self.events.push(Event::SettingsChanged);
        }
        Ok(Outcome::Done)
    }

    /// Turns and mirrors `id` (the selected image when left out) further by `by`. Its crop moves with the picture, so
    /// the same pixels stay inside it.
    fn orient(&mut self, id: Option<ImageId>, by: Orientation) -> Result<Outcome, EngineError> {
        let image = self.target_image(id)?;
        let target = image.id;
        let crop = image.crop.map(|c| by.region(c, image.picture())).transpose()?;
        let orientation = image.orientation.then(by);
        // A mirror turns the fine turn the other way; quarter turns leave it as it is.
        let straighten = if by.mirrored() { image.straighten.mirrored() } else { image.straighten };
        if let Some(entry) = self.state.images.iter_mut().find(|i| i.id == target).filter(|_| !by.is_identity()) {
            entry.orientation = orientation;
            entry.straighten = straighten;
            entry.crop = crop;
            self.events.push(Event::SettingsChanged);
        }
        Ok(Outcome::Done)
    }

    /// Levels `id` (the selected image when left out) by a fine turn of `degrees`. The picture keeps its size, so its
    /// crop stays where it is.
    fn straighten(&mut self, id: Option<ImageId>, degrees: Straighten) -> Result<Outcome, EngineError> {
        let target = self.target_image(id)?.id;
        if let Some(entry) = self.state.images.iter_mut().find(|i| i.id == target).filter(|i| i.straighten != degrees) {
            entry.straighten = degrees;
            self.events.push(Event::SettingsChanged);
        }
        Ok(Outcome::Done)
    }

    /// Changes every selected image's settings and the ones the next image opened starts with (only those when
    /// nothing is selected). Other images keep their own.
    fn change(&mut self, edit: impl Fn(&mut EnhanceSettings)) -> Outcome {
        let mut changed = false;
        let mut apply = |settings: &mut EnhanceSettings| {
            let before = *settings;
            edit(settings);
            changed |= *settings != before;
        };
        apply(&mut self.state.settings);
        let selection = self.state.selection.clone();
        for image in self.state.images.iter_mut().filter(|i| selection.contains(&i.id)) {
            apply(&mut image.settings);
        }
        if changed {
            self.events.push(Event::SettingsChanged);
        }
        Outcome::Done
    }

    /// Gives every open image the selected image's settings.
    fn apply_to_all(&mut self) -> Outcome {
        let settings = self.state.current();
        let mut changed = false;
        for image in &mut self.state.images {
            changed |= image.settings != settings;
            image.settings = settings;
        }
        if changed {
            self.events.push(Event::SettingsChanged);
        }
        Outcome::Done
    }

    fn set_scale(&mut self, request: ScaleRequest) -> Result<Outcome, EngineError> {
        request.validate()?;
        Ok(self.change(|s| s.scale = request))
    }

    fn set_detail(&mut self, detail: repixel_core::SourceDetail) -> Result<Outcome, EngineError> {
        detail.validate()?;
        Ok(self.change(|s| s.detail = detail))
    }

    fn set_faces(&mut self, faces: FaceRestore) -> Result<Outcome, EngineError> {
        faces.validate()?;
        Ok(self.change(|s| s.faces = faces))
    }

    fn set_sharpen(&mut self, amount: u8) -> Result<Outcome, EngineError> {
        if amount > 100 {
            return Err(repixel_core::CoreError::InvalidSharpen(amount).into());
        }
        Ok(self.change(|s| s.sharpen = amount))
    }

    /// The face restoration strength `settings` ask for, refused when faces are to be restored and cannot be.
    fn faces_for_run(&self, settings: &EnhanceSettings) -> Result<Option<f32>, EngineError> {
        let Some(strength) = settings.faces.fraction() else { return Ok(None) };
        let restorer = self.services.faces.as_ref().ok_or(EngineError::Unavailable { command: "enhance.run", reason: NO_FACES })?;
        restorer.ready().map_err(|reason| EngineError::NotReady(format!("Restore faces is on, but the face model cannot run: {reason}")))?;
        Ok(Some(strength))
    }

    fn output_size(&self) -> Result<Outcome, EngineError> {
        let image = self.state.selected_image().ok_or(EngineError::NoSelection)?;
        let target = image.settings.target_for(image.input())?;
        Ok(Outcome::OutputSize { source: image.input(), target })
    }

    /// What enlarging the selected image would take: the plan the pipeline would make, and the time where a tile's
    /// time is known (measured here, or typical for the fine-detail model).
    fn estimate(&self) -> Result<Outcome, EngineError> {
        let image = self.state.selected_image().ok_or(EngineError::NoSelection)?;
        let settings = image.settings;
        let model = self.state.runs(settings.model);
        let dust = self.dust_estimate(&settings, image.input())?;
        let colorize = settings.color_fraction().map(|_| ColorizeEstimate { seconds: self.color_expected() });
        if !settings.enlarges() {
            // The enlarging model does not run.
            return Ok(Outcome::Estimate {
                model,
                scale: 1,
                passes: 0,
                tiles: 0,
                seconds_per_tile: None,
                measured: false,
                setup_seconds: 0.0,
                seconds: None,
                dust,
                colorize,
            });
        }
        let runner = self.runner(settings.model).ok_or(EngineError::Unavailable { command: "enhance.estimate", reason: NO_AI })?;
        // A request the picture cannot take is refused as `enhance.run` refuses it; anything else is the model's. A
        // measured real detail is counted at its most work: the pixels are not read here.
        let _ = settings.scale.target_for(image.input())?;
        let work =
            repixel_enhancement::workload(runner.as_ref(), image.input(), settings.scale, settings.detail).map_err(|e| EngineError::NotReady(e.to_string()))?;
        let expected = self.expected(model);
        let setup_seconds = expected.map_or(0.0, |t| t.setup);
        Ok(Outcome::Estimate {
            model,
            scale: work.scale,
            passes: work.passes,
            tiles: work.tiles,
            seconds_per_tile: expected.map(|t| t.tile),
            measured: self.timings.contains_key(&model),
            setup_seconds,
            seconds: expected.map(|t| t.tile * work.tiles as f32 + setup_seconds),
            dust,
            colorize,
        })
    }

    /// What removing dust and scratches from a picture of `source`'s size would take, when `settings` ask for it.
    fn dust_estimate(&self, settings: &EnhanceSettings, source: Dimensions) -> Result<Option<DustEstimate>, EngineError> {
        if settings.dust == DustRemoval::Off {
            return Ok(None);
        }
        let runner = self.services.dust.as_ref().ok_or(EngineError::Unavailable { command: "enhance.estimate", reason: NO_AI })?;
        let same_size = ScaleRequest::Factor { factor: 1.0 };
        let work = repixel_enhancement::workload(runner.as_ref(), source, same_size, SourceDetail::Full).map_err(|e| EngineError::NotReady(e.to_string()))?;
        Ok(Some(DustEstimate { tiles: work.tiles, seconds_per_tile: self.dust_timing.map(|t| t.tile) }))
    }

    /// What colorizing a picture is expected to take: as it last did in this session, or else as a tile of dust removal,
    /// which is the same work for the same model.
    fn color_expected(&self) -> Option<f32> {
        self.color_seconds.or(self.dust_timing.map(|t| t.tile))
    }

    /// What a tile of `model` is expected to take: as measured in this session, where it is loaded already and so
    /// needs no preparing, or else the fine-detail model's typical time and preparing. `None` when unknown.
    fn expected(&self, model: UpscaleModel) -> Option<Timing> {
        match self.timings.get(&model) {
            Some(measured) => Some(Timing { setup: 0.0, tile: measured.tile }),
            None => (model.is_fine_detail() && cfg!(any(windows, target_os = "macos")))
                .then_some(Timing { setup: FINE_DETAIL_SETUP_SECONDS, tile: FINE_DETAIL_TILE_SECONDS }),
        }
    }

    /// What downloading `model` fetches, on what terms, and for a large model what installing it needs of this
    /// computer and how long its tiles typically take.
    fn terms(&self, model: DownloadModel) -> Result<Outcome, EngineError> {
        let not_ready = |e: repixel_inference::InferenceError| EngineError::NotReady(e.to_string());
        let download = repixel_inference::download_terms(model.what()).map_err(not_ready)?;
        let files = download
            .files
            .into_iter()
            .map(|t| FileTerms { file: t.file, bytes: t.bytes, host: t.host, licence: t.licence, url: t.url, note: t.note, accept_required: t.accept_required })
            .collect();
        let room = match self.services.inference.as_ref() {
            Some(inference) => inference.download_room(model.what()),
            None => repixel_inference::download_room(model.what()),
        }
        .map_err(not_ready)?;
        let fine_detail = model.fine_detail_version();
        let typical = fine_detail
            .filter(|_| cfg!(any(windows, target_os = "macos")))
            .map(|_| Timing { setup: FINE_DETAIL_SETUP_SECONDS, tile: FINE_DETAIL_TILE_SECONDS });
        let needs = room.map(|room| Needs {
            disk: room.disk,
            disk_free: room.disk_free,
            folder: room.folder,
            memory: room.memory,
            memory_here: room.memory_here,
            short_of_memory: room.short_of_memory,
            recommended: fine_detail.map(|v| v == repixel_inference::recommended_fine_detail()),
            card_memory: room.card_memory,
            card_memory_here: room.card_here.as_ref().and_then(|c| c.memory),
            unread_card: room.unread_card.map(|u| match u {
                repixel_inference::UnreadCard::MayAccept => UnreadCard::MayAccept,
                repixel_inference::UnreadCard::Accepted => UnreadCard::Accepted,
            }),
            card: room.card_here.map(|c| c.name),
            refusal: room.refusal,
            seconds_per_tile: typical.map(|t| t.tile),
            setup_seconds: typical.map(|t| t.setup),
        });
        let f = download.facts;
        let facts = ModelFacts {
            name: f.name,
            maker: f.maker,
            parameters: f.parameters,
            decoder: f.decoder.map(|d| ModelPart { name: d.name, maker: d.maker, parameters: d.parameters }),
            published_precision: f.published_precision,
            precision: f.precision,
            method: f.method,
            scales: f.scales,
            training: f.training,
        };
        Ok(Outcome::Terms { files, bytes: download.bytes, needs, facts })
    }

    /// Where models download and install to, and the models RePixel runs from another folder.
    fn models_folder(&self) -> Result<Outcome, EngineError> {
        let inference = self.services.inference.as_ref().ok_or(EngineError::Unavailable { command: "models.folder", reason: NO_AI })?;
        let not_ready = |e: repixel_inference::InferenceError| EngineError::NotReady(e.to_string());
        let now = inference.models_folder().map_err(not_ready)?;
        let elsewhere = inference
            .installed_elsewhere()
            .map_err(not_ready)?
            .into_iter()
            .map(|m| ModelElsewhere {
                model: model_label(m.what).to_owned(),
                folder: m.file.parent().map(Path::to_path_buf).unwrap_or_default(),
                bytes: m.bytes,
            })
            .collect();
        Ok(Outcome::ModelsFolder { folder: now.folder, default: now.default, chosen: now.chosen, missing: now.missing, elsewhere })
    }

    /// Makes `path` the folder models download and install to, or (`None`) the default one again, and reports where
    /// they go now.
    fn set_models_folder(&mut self, path: Option<&Path>) -> Result<Outcome, EngineError> {
        let command = if path.is_some() { "models.set_folder" } else { "models.reset_folder" };
        let inference = self.services.inference.clone().ok_or(EngineError::Unavailable { command, reason: NO_AI })?;
        match path {
            Some(path) => inference.set_models_folder(path),
            None => inference.use_default_models_folder(),
        }
        .map_err(|e| EngineError::NotReady(e.to_string()))?;
        // What a download needs of the disk depends on where it goes.
        self.events.push(Event::ModelsChanged);
        self.models_folder()
    }

    fn models_status(&self) -> Outcome {
        Outcome::ModelsStatus {
            models: UpscaleModel::EVERY.iter().map(|&m| (m, self.availability(m))).collect(),
            faces: self.face_availability(),
            denoise: self.services.inference.as_ref().is_some_and(|i| i.denoise_available()),
            compression: self.repair_availability(),
            dust: self.dust_availability(),
        }
    }

    /// Whether dust and scratches can be removed, and pictures colorized, now.
    fn dust_availability(&self) -> Availability {
        use repixel_inference::UpscaleStatus;
        match (self.services.inference.as_ref(), self.services.dust.as_ref()) {
            (Some(inference), _) => match inference.dust_status() {
                UpscaleStatus::Ready { connection, model } => Availability::Ready { connection, model, devices: None },
                UpscaleStatus::Unavailable { reason } => Availability::Unavailable { reason },
            },
            (None, Some(dust)) => match dust.ready() {
                Ok(model) => Availability::Ready { connection: "this session".to_owned(), model, devices: None },
                Err(reason) => Availability::Unavailable { reason },
            },
            (None, None) => Availability::Unavailable { reason: NO_AI.to_owned() },
        }
    }

    fn enhancement_models(&self, settings: &EnhanceSettings) -> Vec<DownloadModel> {
        let mut models = Vec::new();
        if settings.enlarges() {
            models.push(DownloadModel::upscaler(self.state.runs(settings.model)));
            if settings.faces.fraction().is_some() {
                models.push(DownloadModel::Faces);
            }
            if settings.compression_fraction().is_some() {
                models.push(DownloadModel::Compression);
            }
        }
        if settings.dust != DustRemoval::Off || settings.colorize != Colorize::Off {
            models.push(DownloadModel::Dust);
        }
        models
    }

    fn check_run_models(&self, settings: &EnhanceSettings) -> Result<(), EngineError> {
        if self.enhancement_models(settings).into_iter().any(|model| self.active_download(model).is_some()) {
            return Err(EngineError::NotReady("Wait for this model to finish downloading or cancel its download before enhancing.".to_owned()));
        }
        let wanted = [
            (settings.dust != DustRemoval::Off, &self.services.dust, "Remove dust and scratches"),
            (settings.colorize != Colorize::Off, &self.services.colorize, "Colorize"),
        ];
        for (_, runner, what) in wanted.into_iter().filter(|(on, ..)| *on) {
            let runner = runner.as_ref().ok_or(EngineError::Unavailable { command: "enhance.run", reason: NO_AI })?;
            runner.ready().map_err(|reason| EngineError::NotReady(format!("{what} is on, but its model cannot run: {reason}")))?;
        }
        Ok(())
    }

    /// Whether compression can be repaired now.
    fn repair_availability(&self) -> Availability {
        use repixel_inference::UpscaleStatus;
        match (self.services.inference.as_ref(), self.services.repair.as_ref()) {
            (Some(inference), _) => match inference.repair_status() {
                UpscaleStatus::Ready { connection, model } => Availability::Ready { connection, model, devices: None },
                UpscaleStatus::Unavailable { reason } => Availability::Unavailable { reason },
            },
            (None, Some(repair)) => match repair.ready() {
                Ok(model) => Availability::Ready { connection: "this session".to_owned(), model, devices: None },
                Err(reason) => Availability::Unavailable { reason },
            },
            (None, None) => Availability::Unavailable { reason: NO_AI.to_owned() },
        }
    }

    /// The compression repair `settings` ask for, refused when it is on and cannot run.
    fn repair_for_run(&self, settings: &EnhanceSettings) -> Result<Option<f32>, EngineError> {
        let Some(strength) = settings.compression_fraction() else { return Ok(None) };
        let repair = self.services.repair.as_ref().ok_or(EngineError::Unavailable { command: "enhance.run", reason: NO_AI })?;
        repair.ready().map_err(|reason| EngineError::NotReady(format!("Compression repair is on, but its model cannot run: {reason}")))?;
        Ok(Some(strength))
    }

    /// Whether faces can be restored now.
    fn face_availability(&self) -> Availability {
        use repixel_inference::UpscaleStatus;
        match (self.services.inference.as_ref(), self.services.faces.as_ref()) {
            (Some(inference), _) => match inference.face_status() {
                UpscaleStatus::Ready { connection, model } => Availability::Ready { connection, model, devices: inference.face_devices() },
                UpscaleStatus::Unavailable { reason } => Availability::Unavailable { reason },
            },
            (None, Some(restorer)) => match restorer.ready() {
                Ok(model) => Availability::Ready { connection: "this session".to_owned(), model, devices: None },
                Err(reason) => Availability::Unavailable { reason },
            },
            (None, None) => Availability::Unavailable { reason: NO_AI.to_owned() },
        }
    }

    /// Queues `model`'s download; one whose terms must be accepted (the face model's) is refused until they are. A
    /// download of the same model already waiting or running is returned instead of a second one.
    fn download(&mut self, model: DownloadModel, accepted: bool, unread_card: bool) -> Result<Outcome, EngineError> {
        let inference = self.services.inference.clone().ok_or(EngineError::Unavailable { command: "models.download", reason: NO_AI })?;
        // The risk of an unread graphics card is the two large models', and is accepted (and remembered for this card)
        // before anything downloads; where there is nothing to accept it says why and nothing starts.
        if unread_card {
            if !matches!(model, DownloadModel::FineDetail | DownloadModel::FineDetailLight | DownloadModel::Dust) {
                return Err(EngineError::NotReady("accept_unread_card applies only to the fine-detail model and the dust and color model.".to_owned()));
            }
            inference.accept_unread_card_for(model.what()).map_err(|e| EngineError::NotReady(e.to_string()))?;
            self.events.push(Event::ModelsChanged);
        }
        check_terms(model, accepted)?;
        if let Some(job) = self.active_download(model) {
            return Ok(Outcome::Started { job: job.clone() });
        }
        self.queue_install(inference, model, accepted, None)
    }

    /// Queues installing `model` from files the person downloaded themselves, on the same terms as its download.
    fn install_files(&mut self, model: DownloadModel, paths: Vec<PathBuf>, accepted: bool) -> Result<Outcome, EngineError> {
        let inference = self.services.inference.clone().ok_or(EngineError::Unavailable { command: "models.install_files", reason: NO_AI })?;
        check_terms(model, accepted)?;
        if self.active_download(model).is_some() {
            return Err(EngineError::NotReady("This model is downloading. Stop the download before installing it from files.".to_owned()));
        }
        self.queue_install(inference, model, accepted, Some(paths))
    }

    /// `model`'s download (or install from files) that is waiting or running.
    fn active_download(&self, model: DownloadModel) -> Option<&JobEntry> {
        self.state.jobs.iter().find(|j| j.kind == JobKind::Download && j.name == model.label() && !j.state.is_final())
    }

    /// Queues `model`'s install, from its publishers or the files `chosen` by hand.
    fn queue_install(
        &mut self,
        inference: Arc<repixel_inference::Inference>,
        model: DownloadModel,
        accepted: bool,
        chosen: Option<Vec<PathBuf>>,
    ) -> Result<Outcome, EngineError> {
        // Refused now rather than as a failed job: a chosen folder that is missing, or the model in use from another
        // folder (downloading it again would keep it twice).
        inference.check_download(model.what()).map_err(|e| EngineError::NotReady(e.to_string()))?;
        self.queue(JobKind::Download, None, model.label().to_owned(), Task::Download { inference, what: model.what(), accepted, chosen })
    }

    /// Whether `model` can run now, from the shared client (or the stand-in runner a test installed).
    fn availability(&self, model: UpscaleModel) -> Availability {
        use repixel_inference::UpscaleStatus;
        match self.services.inference.as_ref().map(|i| (i.status(model), i.devices_for(model))) {
            Some((UpscaleStatus::Ready { connection, model }, devices)) => Availability::Ready { connection, model, devices },
            Some((UpscaleStatus::Unavailable { reason }, _)) => Availability::Unavailable { reason },
            None => match self.services.upscalers.get(&model).map(|u| u.ready()) {
                Some(Ok(model)) => Availability::Ready { connection: "this session".to_owned(), model, devices: None },
                Some(Err(reason)) => Availability::Unavailable { reason },
                None => Availability::Unavailable { reason: NO_AI.to_owned() },
            },
        }
    }

    fn install(&mut self, path: &Path) -> Result<Outcome, EngineError> {
        let inference = self.services.inference.as_ref().ok_or(EngineError::Unavailable { command: "models.install", reason: NO_AI })?;
        // The published GFPGAN checkpoint (told apart by its size) installs the face model; anything else an upscaler.
        let face_checkpoint = repixel_inference::download_terms(repixel_inference::Downloadable::Faces).map_or(0, |d| d.files.first().map_or(0, |f| f.bytes));
        if std::fs::metadata(path).is_ok_and(|m| m.len() == face_checkpoint) {
            let installed = inference.install_faces_from(path).map_err(|e| EngineError::Install(format!("{}: {e}", file_name(path))))?;
            self.events.push(Event::ModelsChanged);
            return Ok(Outcome::FacesInstalled { model: installed.model, bound: installed.bound });
        }
        // The file name only: errors and reports carry no paths.
        let installed = inference.install_upscaler(path).map_err(|e| EngineError::Install(format!("{}: {e}", file_name(path))))?;
        self.events.push(Event::ModelsChanged);
        self.run_what_was_installed(installed.which);
        Ok(Outcome::Installed { which: installed.which, model: installed.model, bound: installed.bound })
    }

    /// Queues a job for the worker and records it.
    fn queue(&mut self, kind: JobKind, image: Option<ImageId>, name: String, task: Task) -> Result<Outcome, EngineError> {
        let id = JobId::new(self.next_job);
        let cancel = Arc::new(AtomicBool::new(false));
        self.worker.send(Work { job: id, image, task, cancel: cancel.clone() }).map_err(EngineError::NotReady)?;
        self.next_job += 1;
        self.cancels.insert(id, cancel);
        let entry = JobEntry {
            id,
            kind,
            image,
            name,
            state: JobState::Queued,
            cancel_requested: false,
            output: None,
            output_bytes: None,
            warnings: Vec::new(),
            seconds_left: None,
            problem: None,
        };
        self.state.jobs.push(entry.clone());
        self.events.push(Event::JobChanged { job: id });
        Ok(Outcome::Started { job: entry })
    }

    fn enhance(&mut self, id: Option<ImageId>, save: Option<SaveTo>) -> Result<Outcome, EngineError> {
        let image = self.target_image(id)?.clone();
        // Refused now, not after a decode: a malformed request or a model that cannot run.
        let _ = image.settings.target_for(image.input())?;
        self.check_run_models(&image.settings)?;
        if !image.settings.enlarges() {
            return self.queue_enhance(&image, save, None);
        }
        if let Some(Err(reason)) = self.runner(image.settings.model).map(|u| u.ready()) {
            return Err(EngineError::NotReady(reason));
        }
        let faces = self.faces_for_run(&image.settings)?;
        self.repair_for_run(&image.settings)?;
        self.queue_enhance(&image, save, faces)
    }

    /// Queues `image` with its own settings.
    fn queue_enhance(&mut self, image: &ImageEntry, save: Option<SaveTo>, faces: Option<f32>) -> Result<Outcome, EngineError> {
        let limits = repixel_image_io::ImportLimits::default();
        let settings = image.settings;
        // The version that runs is fixed here, so a change of version while the job waits does not change it.
        let model = self.state.runs(settings.model);
        let (path, request, detail) = (image.path.clone(), settings.scale, settings.detail);
        let (sharpen, denoise, repair) = (settings.sharpen_fraction(), settings.denoise_fraction(), settings.compression_fraction());
        let creativity = settings.creativity_level(model);
        let task = Task::Enhance(EnhanceTask {
            path,
            request,
            detail,
            model,
            limits,
            faces,
            sharpen,
            denoise,
            creativity,
            expected: self.expected(model),
            repair,
            dust: settings.dust,
            dust_expected: self.dust_timing.map(|t| Timing { setup: 0.0, tile: t.tile }),
            color: settings.color_fraction(),
            color_expected: self.color_expected().map(|tile| Timing { setup: 0.0, tile }),
            enlarge: settings.enlarges(),
            crop: image.crop,
            orientation: image.orientation,
            straighten: image.straighten,
        });
        let outcome = self.queue(JobKind::Enhance, Some(image.id), image.file_name(), task)?;
        if let Outcome::Started { job } = &outcome {
            self.enhancing.insert(job.id, self.enhancement_models(&settings));
            if let Some(save) = save {
                self.saves.insert(job.id, save);
            }
        }
        Ok(outcome)
    }

    /// Queues every selected image with its own settings (again when it has a result), except those being enlarged
    /// already. Refused, with nothing started, when one of them cannot run.
    fn enhance_selection(&mut self, save: Option<SaveTo>) -> Result<Outcome, EngineError> {
        let selection = self.state.selection.clone();
        let todo: Vec<ImageEntry> =
            self.state.images.iter().filter(|i| selection.contains(&i.id) && self.state.active_job(i.id, JobKind::Enhance).is_none()).cloned().collect();
        self.enhance_these(todo, save)
    }

    /// Queues every image without a result (all with `again`) that is not being enlarged already, each with its own
    /// settings. An image whose size its request cannot make is skipped and the rest still run; the outcome lists the
    /// jobs started. Refused, with nothing started, when an image's model or face setting cannot run.
    fn enhance_all(&mut self, save: Option<SaveTo>, again: bool) -> Result<Outcome, EngineError> {
        let todo: Vec<ImageEntry> = self
            .state
            .images
            .iter()
            .filter(|i| (again || i.result.is_none()) && self.state.active_job(i.id, JobKind::Enhance).is_none())
            .filter(|i| i.settings.target_for(i.input()).is_ok())
            .cloned()
            .collect();
        self.enhance_these(todo, save)
    }

    /// Queues `todo`, each with its own settings; refused, with nothing started, when one of them cannot run.
    fn enhance_these(&mut self, todo: Vec<ImageEntry>, save: Option<SaveTo>) -> Result<Outcome, EngineError> {
        for image in &todo {
            image.settings.target_for(image.input()).map_err(|e| EngineError::NotReady(format!("{}: {e}", image.file_name())))?;
        }
        let mut planned = Vec::with_capacity(todo.len());
        for image in todo {
            self.check_run_models(&image.settings)?;
            if !image.settings.enlarges() {
                planned.push((image, None));
                continue;
            }
            match self.runner(image.settings.model).map(|u| u.ready()) {
                Some(Err(reason)) => return Err(EngineError::NotReady(format!("{}: {reason}", image.file_name()))),
                None => return Err(EngineError::Unavailable { command: "enhance.run_all", reason: NO_UPSCALER }),
                Some(Ok(_)) => {}
            }
            let faces = self.faces_for_run(&image.settings)?;
            self.repair_for_run(&image.settings)?;
            planned.push((image, faces));
        }
        let mut jobs = Vec::with_capacity(planned.len());
        for (image, faces) in &planned {
            if let Outcome::Started { job } = self.queue_enhance(image, save.clone(), *faces)? {
                jobs.push(job);
            }
        }
        Ok(Outcome::Jobs { jobs })
    }

    /// Asks every unfinished job to stop.
    fn cancel_all(&mut self) -> Outcome {
        let ids: Vec<JobId> = self.state.jobs.iter().filter(|j| !j.state.is_final() && !j.cancel_requested).map(|j| j.id).collect();
        for id in ids {
            let _ = self.cancel(id);
        }
        Outcome::Done
    }

    /// Moves `image`'s result to the back of the release order (it was just made or looked at).
    fn touch_result(&mut self, image: ImageId) {
        if let Some(at) = self.result_order.iter().position(|i| *i == image) {
            let id = self.result_order.remove(at);
            self.result_order.push(id);
        }
    }

    /// Releases saved results, least recently made or selected first, until the held pixels fit the budget. The
    /// selected image's result and results not saved yet are kept.
    fn release_results(&mut self) {
        let mut held: u64 = self.results.values().map(|r| r.rgba.len() as u64).sum();
        let mut at = 0;
        while held > self.result_budget && at < self.result_order.len() {
            let image = self.result_order[at];
            let saved = self.state.image(image).and_then(|i| i.result.as_ref()).is_some_and(|r| r.saved_as.is_some());
            if Some(image) == self.state.selected || !saved {
                at += 1;
                continue;
            }
            self.result_order.remove(at);
            if let Some(pixels) = self.results.remove(&image) {
                held = held.saturating_sub(pixels.rgba.len() as u64);
            }
            if let Some(info) = self.state.images.iter_mut().find(|i| i.id == image).and_then(|i| i.result.as_mut()) {
                info.in_memory = false;
            }
            self.events.push(Event::ResultReleased { image });
        }
    }

    /// Exports every selected image that has a result in memory; refused when none has.
    fn export_selection(&mut self, spec: ExportSpec, folder: Option<PathBuf>) -> Result<Outcome, EngineError> {
        let ready: Vec<ImageId> = self.state.selection.iter().copied().filter(|id| self.results.contains_key(id)).collect();
        if ready.is_empty() {
            let first = self.state.selection.first().copied().ok_or(EngineError::NoSelection)?;
            return Err(EngineError::NoResult(first));
        }
        let mut jobs = Vec::with_capacity(ready.len());
        for id in ready {
            if let Outcome::Started { job } = self.export(Some(id), spec.clone(), folder.clone())? {
                jobs.push(job);
            }
        }
        Ok(Outcome::Jobs { jobs })
    }

    fn export(&mut self, id: Option<ImageId>, spec: ExportSpec, folder: Option<PathBuf>) -> Result<Outcome, EngineError> {
        let image = self.target_image(id)?.clone();
        let Some(result) = self.results.get(&image.id).cloned() else {
            return Err(if image.result.is_some() { EngineError::Released(image.id) } else { EngineError::NoResult(image.id) });
        };
        let folder = match (folder, image.path.parent()) {
            (Some(folder), _) => folder,
            // A bare file name's parent is the empty path: the picture is in the current folder.
            (None, Some(beside)) if beside.as_os_str().is_empty() => PathBuf::from("."),
            (None, Some(beside)) => beside.to_path_buf(),
            (None, None) => return Err(EngineError::NotReady("the source has no folder to export beside".to_owned())),
        };
        let from = image.result.as_ref().map(|r| r.job);
        let task = Task::Export { image: result, spec, source: image.path.clone(), folder };
        let outcome = self.queue(JobKind::Export, Some(image.id), image.file_name(), task)?;
        if let (Outcome::Started { job }, Some(from)) = (&outcome, from) {
            self.exported_from.insert(job.id, from);
        }
        Ok(outcome)
    }

    fn cancel(&mut self, id: JobId) -> Result<Outcome, EngineError> {
        let job = self.state.jobs.iter_mut().find(|j| j.id == id).ok_or(EngineError::UnknownJob(id))?;
        if job.state.is_final() || job.cancel_requested {
            return Ok(Outcome::Done);
        }
        if let Some(flag) = self.cancels.get(&id) {
            flag.store(true, Ordering::Release);
        }
        job.cancel_requested = true;
        self.events.push(Event::JobChanged { job: id });
        Ok(Outcome::Done)
    }

    /// One update from the worker.
    fn apply(&mut self, update: Update) {
        let (id, state, left) = match &update {
            Update::Progress { job, done, total, left } => (*job, JobState::Running { done: *done, total: *total }, *left),
            Update::Enhanced { job, .. } | Update::Exported { job, .. } | Update::Downloaded { job, .. } => (*job, JobState::Finished, None),
            Update::Failed { job, message } => (*job, JobState::Failed { message: message.clone() }, None),
            Update::Undelivered { job, problem } => (*job, JobState::Failed { message: problem.to_string() }, None),
            Update::Cancelled { job } => (*job, JobState::Cancelled, None),
        };
        let Some(job) = self.state.jobs.iter_mut().find(|j| j.id == id) else { return };
        job.state = state;
        job.seconds_left = left;
        let finished = job.state.is_final();
        let image_of_job = job.image;
        let mut save = None;
        match update {
            Update::Enhanced {
                image,
                result,
                which,
                model,
                scale,
                creativity,
                first_tile_seconds,
                tile_seconds,
                seconds,
                detail,
                passes,
                faces,
                dust,
                color,
                crop,
                orientation,
                straighten,
                ..
            } => {
                if let Some(seconds) = color.and_then(|c| c.seconds) {
                    self.color_seconds = Some(seconds);
                }
                if let Some(tile) = dust.and_then(|d| d.tile_seconds.or(d.first_tile_seconds)) {
                    self.dust_timing = Some(Timing { setup: 0.0, tile });
                }
                // The first run's first tile carries the preparing; later runs keep that and refresh the tile time.
                if let Some(tile) = tile_seconds {
                    let setup = self.timings.get(&which).map_or_else(|| first_tile_seconds.map_or(0.0, |f| (f - tile).max(0.0)), |t| t.setup);
                    self.timings.insert(which, Timing { setup, tile });
                }
                // An image removed while its job ran keeps no result.
                if let Some(entry) = self.state.images.iter_mut().find(|i| i.id == image) {
                    let (width, height) = (result.dimensions.width(), result.dimensions.height());
                    entry.result = Some(ResultInfo {
                        job: id,
                        width,
                        height,
                        model,
                        scale,
                        creativity: creativity.and_then(|c| u8::try_from(c).ok()),
                        seconds,
                        detail,
                        passes,
                        faces,
                        dust_pixels: dust.map(|d| d.pixels),
                        color_strength: color.map(|c| (c.strength * 100.0).round() as u8),
                        crop,
                        orientation,
                        straighten,
                        saved_as: None,
                        in_memory: true,
                    });
                    self.results.insert(image, result);
                    self.result_order.retain(|i| *i != image);
                    self.result_order.push(image);
                    self.events.push(Event::ResultReady { image });
                    save = self.saves.remove(&id).map(|s| (image, s));
                }
            }
            Update::Exported { name, bytes, warnings, .. } => {
                job.output = Some(name.clone());
                job.output_bytes = Some(bytes);
                job.warnings = warnings;
                let from = self.exported_from.remove(&id);
                if let Some(info) = self.state.images.iter_mut().find(|i| Some(i.id) == image_of_job).and_then(|i| i.result.as_mut())
                    && Some(info.job) == from
                {
                    info.saved_as = Some(name);
                }
            }
            Update::Downloaded { model, bound, .. } => {
                let installed = UpscaleModel::EVERY.into_iter().find(|m| DownloadModel::upscaler(*m).label() == job.name);
                job.output = Some(model);
                if !bound {
                    job.warnings = vec!["its tool keeps the model already chosen for it".to_owned()];
                }
                self.events.push(Event::ModelsChanged);
                if let Some(installed) = installed {
                    self.run_what_was_installed(installed);
                }
            }
            Update::Undelivered { problem, .. } => job.problem = Some(problem),
            _ => {}
        }
        if finished {
            self.cancels.remove(&id);
            self.enhancing.remove(&id);
            self.saves.remove(&id);
            self.exported_from.remove(&id);
        }
        self.events.push(Event::JobChanged { job: id });
        if let Some((image, save)) = save {
            // The job's own failure to queue is reported as a failed export, so a batch says what it could not save.
            if let Err(e) = self.export(Some(image), save.spec, save.folder) {
                self.record_failed_save(image, e.to_string());
            }
        }
        self.release_results();
    }

    /// Records an export that could not even be queued as a failed export job, so the window and the CLI see it.
    fn record_failed_save(&mut self, image: ImageId, message: String) {
        let Some(entry) = self.state.image(image) else { return };
        let id = JobId::new(self.next_job);
        self.next_job += 1;
        let job = JobEntry {
            id,
            kind: JobKind::Export,
            image: Some(image),
            name: entry.file_name(),
            state: JobState::Failed { message },
            cancel_requested: false,
            output: None,
            output_bytes: None,
            warnings: Vec::new(),
            seconds_left: None,
            problem: None,
        };
        self.state.jobs.push(job);
        self.events.push(Event::JobChanged { job: id });
    }

    fn set_comparison(&mut self, mode: ComparisonMode) -> Result<Outcome, EngineError> {
        if self.state.comparison != mode {
            self.state.comparison = mode;
            self.events.push(Event::ViewChanged);
        }
        Ok(Outcome::Done)
    }
}

/// A model's name as RePixel shows it: the panel's names for the upscalers.
fn model_label(what: repixel_inference::Downloadable) -> &'static str {
    match what {
        repixel_inference::Downloadable::Upscaler(model) => model.label(),
        repixel_inference::Downloadable::Faces => "Faces",
        repixel_inference::Downloadable::Repair => "Compression repair",
        repixel_inference::Downloadable::Dust => "Dust and color",
    }
}

/// Refuses `model` while it has terms that must be accepted first and they are not.
fn check_terms(model: DownloadModel, accepted: bool) -> Result<(), EngineError> {
    let terms = repixel_inference::download_terms(model.what()).map_err(|e| EngineError::NotReady(e.to_string()))?;
    if terms.needs_acceptance() && !accepted {
        return Err(EngineError::NotReady(
            "The face model's terms must be accepted first (accept_terms). GFPGAN's weights come with no licence of their own and were trained \
             on a collection licensed for non-commercial use only; models.terms shows the details."
                .to_owned(),
        ));
    }
    Ok(())
}

/// The file name for reports; never the full path.
fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(|| "(no file name)".to_owned(), |n| n.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::{ImageProbe, ProbeError, ProbedImage};
    use repixel_core::{CropRatio, Dimensions};
    use std::path::Path;
    use std::sync::atomic::AtomicUsize;

    /// Probes by file name: `w x h.png` opens at that size, anything else fails.
    struct NameProbe;

    impl ImageProbe for NameProbe {
        fn probe(&self, path: &Path) -> Result<ProbedImage, ProbeError> {
            let stem = path.file_stem().and_then(|s| s.to_str()).ok_or_else(|| ProbeError("no name".into()))?;
            let (w, h) = stem.split_once('x').ok_or_else(|| ProbeError("not an image".into()))?;
            let w: u32 = w.parse().map_err(|_| ProbeError("bad width".into()))?;
            let h: u32 = h.parse().map_err(|_| ProbeError("bad height".into()))?;
            let dimensions = Dimensions::new(w, h).map_err(|e| ProbeError(e.to_string()))?;
            Ok(ProbedImage::new(dimensions, "png"))
        }
    }

    fn engine_with(names: &[&str]) -> Engine {
        let mut e = Engine::new(Services::none().with_probe(NameProbe));
        e.execute(Command::FileOpen { paths: names.iter().map(|n| PathBuf::from(format!("/photos/{n}"))).collect() }).unwrap();
        e.drain_events();
        e
    }

    /// Writes a real `w × h` PNG named `<stem>-t.png` into `dir` through the shared encoder.
    fn real_png(dir: &Path, stem: &str, w: u32, h: u32) -> PathBuf {
        let pixels = repixel_image_io::DisplayImage::from_rgba(Dimensions::new(w, h).unwrap(), vec![90; (w * h * 4) as usize]).unwrap();
        let spec = repixel_core::ExportSpec { suffix: "-t".into(), ..Default::default() };
        repixel_image_io::write_export(&pixels, &spec, &dir.join(format!("{stem}.png")), dir).unwrap().path
    }

    #[test]
    fn a_folder_opens_its_images_in_name_order_and_reports_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        real_png(dir.path(), "b", 3, 2);
        real_png(dir.path(), "a", 5, 4);
        std::fs::write(dir.path().join("notes.txt"), "hello").unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        let mut e = Engine::new(Services::standard(None));
        let Outcome::Opened { images, skipped } = e.execute(Command::FileOpenFolder { path: dir.path().into() }).unwrap() else { panic!() };
        assert_eq!(images.iter().map(|i| i.name.as_str()).collect::<Vec<_>>(), ["a-t.png", "b-t.png"]);
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].name, "notes.txt");
        assert!(!skipped[0].reason.contains(&*dir.path().to_string_lossy()), "reports carry no paths");
    }

    #[test]
    fn inspect_reports_what_the_header_says() {
        let dir = tempfile::tempdir().unwrap();
        let path = real_png(dir.path(), "x", 7, 3);
        let mut e = Engine::new(Services::standard(None));
        let Outcome::Opened { images, .. } = e.execute(Command::FileOpen { paths: vec![path.clone()] }).unwrap() else { panic!() };
        let Outcome::Image { image } = e.execute(Command::ImageInspect { id: images[0].id }).unwrap() else { panic!() };
        assert_eq!((image.width, image.height, image.format.as_str()), (7, 3, "png"));
        assert_eq!(image.file_bytes, std::fs::metadata(&path).unwrap().len());
        assert_eq!(image.has_alpha, Some(true));
        assert!(matches!(e.execute(Command::ImageInspect { id: ImageId::new(99) }), Err(EngineError::UnknownImage(_))));
    }

    #[test]
    fn open_without_a_decoder_is_unavailable_not_faked() {
        let mut e = Engine::new(Services::none());
        let r = e.execute(Command::FileOpen { paths: vec!["a.png".into()] });
        assert!(matches!(r, Err(EngineError::Unavailable { command: "file.open", .. })));
        assert!(e.state().images.is_empty());
    }

    #[test]
    fn open_adds_and_selects_the_first() {
        let mut e = Engine::new(Services::none().with_probe(NameProbe));
        let out = e.execute(Command::FileOpen { paths: vec!["/p/100x50.png".into(), "/p/20x10.png".into()] }).unwrap();
        let Outcome::Opened { images, .. } = out else { panic!("{out:?}") };
        assert_eq!(images.len(), 2);
        assert_eq!(images[0].name, "100x50.png");
        assert_eq!(e.state().selected, Some(images[0].id));
        assert_eq!(e.drain_events(), vec![Event::ImagesChanged, Event::SelectionChanged { selected: Some(images[0].id) }]);
    }

    #[test]
    fn a_failed_open_changes_nothing_and_names_only_the_file() {
        let mut e = engine_with(&["10x10.png"]);
        let before = e.state().clone();
        let r = e.execute(Command::FileOpen { paths: vec!["/secret/dir/4x4.png".into(), "/secret/dir/broken.png".into()] });
        let Err(err @ EngineError::Open { .. }) = r else { panic!("{r:?}") };
        assert!(matches!(&err, EngineError::Open { file, .. } if file == "broken.png"));
        assert!(!err.to_string().contains("/secret"));
        assert_eq!(e.state(), &before);
        assert!(e.drain_events().is_empty());
    }

    #[test]
    fn reports_never_contain_paths() {
        let mut e = engine_with(&["10x10.png"]);
        let json = serde_json::to_string(&e.execute(Command::ImageList).unwrap()).unwrap();
        assert!(!json.contains("/photos"), "{json}");
        assert!(json.contains("10x10.png"));
    }

    #[test]
    fn removing_the_selection_selects_a_neighbour() {
        let mut e = engine_with(&["1x1.png", "2x2.png", "3x3.png"]);
        let ids: Vec<_> = e.state().images.iter().map(|i| i.id).collect();
        e.execute(Command::ImageSelect { id: ids[1] }).unwrap();
        e.execute(Command::ImageRemove { id: ids[1] }).unwrap();
        assert_eq!(e.state().selected, Some(ids[2]));
        e.execute(Command::ImageRemove { id: ids[2] }).unwrap();
        assert_eq!(e.state().selected, Some(ids[0]));
        e.execute(Command::ImageRemove { id: ids[0] }).unwrap();
        assert_eq!(e.state().selected, None);
        assert!(matches!(e.execute(Command::ImageRemove { id: ids[0] }), Err(EngineError::UnknownImage(_))));
    }

    #[test]
    fn output_size_needs_a_selection_and_follows_the_request() {
        let mut e = Engine::new(Services::none().with_probe(NameProbe));
        assert_eq!(e.execute(Command::EnhanceOutputSize), Err(EngineError::NoSelection));
        e.execute(Command::FileOpen { paths: vec!["640x480.png".into()] }).unwrap();
        e.execute(Command::EnhanceSetScale { request: ScaleRequest::Width { width: 1280 } }).unwrap();
        let out = e.execute(Command::EnhanceOutputSize).unwrap();
        assert_eq!(out, Outcome::OutputSize { source: Dimensions::new(640, 480).unwrap(), target: Dimensions::new(1280, 960).unwrap() });
    }

    #[test]
    fn invalid_settings_are_refused_and_unchanged() {
        let mut e = Engine::new(Services::none());
        assert!(matches!(e.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: -2.0 } }), Err(EngineError::Invalid(_))));
        assert_eq!(e.state().current().scale, ScaleRequest::default());
        assert!(e.drain_events().is_empty());
    }

    #[test]
    fn unchanged_settings_emit_no_event() {
        let mut e = Engine::new(Services::none());
        e.execute(Command::ViewSetComparison { mode: ComparisonMode::default() }).unwrap();
        assert!(e.drain_events().is_empty());
        e.execute(Command::ViewSetComparison { mode: ComparisonMode::SideBySide }).unwrap();
        assert_eq!(e.drain_events(), vec![Event::ViewChanged]);
    }

    #[test]
    fn models_status_is_unavailable_without_the_ai_layer() {
        let mut e = Engine::new(Services::none());
        let out = e.execute(Command::ModelsStatus).unwrap();
        let Outcome::ModelsStatus { models, faces, .. } = out else { panic!("a status") };
        assert_eq!(models.len(), UpscaleModel::EVERY.len(), "every model is reported, the photo model's faster version too");
        assert!(models.values().chain([&faces]).all(|a| matches!(a, Availability::Unavailable { .. })));
    }

    #[test]
    fn models_status_relays_the_shared_client() {
        let dir = std::env::temp_dir().join(format!("repixel-engine-test-{}", std::process::id()));
        let inference = repixel_inference::Inference::with_store(dir.join("connections.json")).unwrap();
        let mut e = Engine::new(Services::none().with_inference(inference));
        // An empty shared store binds nothing: the client's reason comes through unchanged.
        let Outcome::ModelsStatus { models, faces, .. } = e.execute(Command::ModelsStatus).unwrap() else { panic!("a status") };
        for availability in models.values().chain([&faces]) {
            let Availability::Unavailable { reason } = availability else { panic!("an empty store cannot be ready") };
            assert!(!reason.contains("not set up in this session"), "{reason}");
        }
    }

    /// A stand-in model: nearest neighbour at `scale`. Tiles finish at once, or with `hold`, never until cancelled.
    struct Nearest {
        scale: u32,
        hold: bool,
        ready: Result<String, String>,
    }

    impl Nearest {
        fn new(scale: u32) -> Arc<Self> {
            Arc::new(Nearest { scale, hold: false, ready: Ok("Stand-in".into()) })
        }
    }

    struct Tile {
        out: Option<(Vec<u8>, u32, u32)>,
        hold: bool,
        cancelled: Arc<AtomicBool>,
    }

    impl repixel_enhancement::RunningTile for Tile {
        fn poll(&mut self) -> repixel_enhancement::TilePoll {
            use repixel_enhancement::TilePoll;
            if self.cancelled.load(Ordering::Acquire) {
                return TilePoll::Cancelled;
            }
            match (self.hold, self.out.take()) {
                (false, Some((rgb, width, height))) => TilePoll::Done { rgb, width, height },
                _ => TilePoll::Running(None),
            }
        }

        fn cancel(&self) {
            self.cancelled.store(true, Ordering::Release);
        }
    }

    impl repixel_enhancement::TileRunner for Nearest {
        fn ready(&self) -> Result<String, String> {
            self.ready.clone()
        }

        fn context(&self) -> u32 {
            0
        }

        fn max_tile_pixels(&self) -> u64 {
            64 * 64
        }

        fn scale(&self) -> u32 {
            self.scale
        }

        fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn repixel_enhancement::RunningTile>, String> {
            let s = self.scale;
            let mut out = Vec::with_capacity(rgb.len() * (s * s) as usize);
            for y in 0..h * s {
                for x in 0..w * s {
                    let i = (((y / s) * w + x / s) * 3) as usize;
                    out.extend_from_slice(&rgb[i..i + 3]);
                }
            }
            Ok(Box::new(Tile { out: Some((out, w * s, h * s)), hold: self.hold, cancelled: Arc::new(AtomicBool::new(false)) }))
        }
    }

    /// A stand-in for the fine-detail model: scales 1, 2 and 4 with one 24-px output tile (so windows of 24, 12 or 6
    /// px in), nearest neighbour, and the side and strength each tile was started with.
    #[derive(Default)]
    struct Windowed {
        seen: std::sync::Mutex<Vec<(u32, Option<u32>)>>,
    }

    impl repixel_enhancement::TileRunner for Windowed {
        fn ready(&self) -> Result<String, String> {
            Ok("Stand-in fine detail".into())
        }

        fn context(&self) -> u32 {
            0
        }

        fn max_tile_pixels(&self) -> u64 {
            24 * 24
        }

        fn scale(&self) -> u32 {
            4
        }

        fn blends(&self) -> bool {
            true
        }

        fn scales(&self) -> Vec<u32> {
            vec![1, 2, 4]
        }

        fn windows(&self) -> Option<repixel_enhancement::Windows> {
            self.windows_at(4)
        }

        fn windows_at(&self, scale: u32) -> Option<repixel_enhancement::Windows> {
            Some(repixel_enhancement::Windows::quarter_overlap(24 / scale))
        }

        fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn repixel_enhancement::RunningTile>, String> {
            self.start_with(rgb, w, h, &repixel_enhancement::TileOptions::default())
        }

        fn start_with(
            &self,
            rgb: Vec<u8>,
            w: u32,
            h: u32,
            options: &repixel_enhancement::TileOptions,
        ) -> Result<Box<dyn repixel_enhancement::RunningTile>, String> {
            self.seen.lock().unwrap().push((w, options.creativity));
            Nearest { scale: 24 / w, hold: false, ready: Ok(String::new()) }.start(rgb, w, h)
        }
    }

    #[test]
    fn the_fine_detail_strength_is_checked_carried_to_every_tile_and_recorded() {
        let dir = tempfile::tempdir().unwrap();
        let runner = Arc::new(Windowed::default());
        let mut e = Engine::new(Services::standard(None).with_upscaler_for(UpscaleModel::FineDetail, runner.clone()));
        e.execute(Command::FileOpen { paths: vec![real_png(dir.path(), "a", 20, 14)] }).unwrap();
        assert!(matches!(e.execute(Command::EnhanceSetCreativity { level: 9 }), Err(EngineError::Invalid(_))), "past the strongest level");
        e.execute(Command::EnhanceSetModel { model: UpscaleModel::FineDetail }).unwrap();
        e.execute(Command::EnhanceSetCreativity { level: 6 }).unwrap();
        e.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: 2.0 } }).unwrap();
        let Outcome::Estimate { scale, tiles, measured, setup_seconds, seconds, .. } = e.execute(Command::EnhanceEstimate).unwrap() else {
            panic!("an estimate")
        };
        assert_eq!(scale, 2, "the smallest native scale that reaches 2×");
        assert!(!measured);
        assert_eq!(seconds.is_some(), cfg!(any(windows, target_os = "macos")));
        assert_eq!(setup_seconds > 0.0, seconds.is_some());
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        let seen = runner.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), tiles as usize, "the estimate counted the tiles that ran");
        assert!(seen.iter().all(|&s| s == (12, Some(6))), "whole 2× windows, each with the strength: {seen:?}");
        let info = e.state().selected_image().and_then(|i| i.result.clone()).unwrap();
        assert_eq!((info.scale, info.creativity), (2, Some(6)), "the result says how it was made");
        let Outcome::Estimate { measured, setup_seconds, .. } = e.execute(Command::EnhanceEstimate).unwrap() else { panic!("an estimate") };
        assert!(measured && setup_seconds == 0.0, "after a run: measured here, and the model is ready");
    }

    /// A stand-in for the dust model: it draws every tile as the plain grey under the dust, or cannot run.
    struct Grey(Result<String, String>);

    impl repixel_enhancement::TileRunner for Grey {
        fn ready(&self) -> Result<String, String> {
            self.0.clone()
        }

        fn context(&self) -> u32 {
            0
        }

        fn max_tile_pixels(&self) -> u64 {
            64 * 64
        }

        fn scale(&self) -> u32 {
            1
        }

        fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn repixel_enhancement::RunningTile>, String> {
            Ok(Box::new(Tile { out: Some((vec![90; rgb.len()], w, h)), hold: false, cancelled: Arc::new(AtomicBool::new(false)) }))
        }
    }

    /// Writes a plain grey `40 × 30` PNG with a white speck in its middle.
    fn dusty_png(dir: &Path) -> PathBuf {
        let mut rgba = [90, 90, 90, 255].repeat(40 * 30);
        for (x, y) in (12..17).flat_map(|y| (18..23).map(move |x| (x, y))) {
            rgba[(y * 40 + x) * 4..][..3].fill(255);
        }
        let pixels = repixel_image_io::DisplayImage::from_rgba(Dimensions::new(40, 30).unwrap(), rgba).unwrap();
        let spec = repixel_core::ExportSpec { suffix: "-dusty".into(), ..Default::default() };
        repixel_image_io::write_export(&pixels, &spec, &dir.join("a.png"), dir).unwrap().path
    }

    #[test]
    fn changing_nothing_but_dust_keeps_the_size_and_needs_no_upscaler() {
        let dir = tempfile::tempdir().unwrap();
        let mut e = Engine::new(Services::standard(None).with_dust(Arc::new(Grey(Ok("Stand-in".into())))));
        e.execute(Command::FileOpen { paths: vec![dusty_png(dir.path())] }).unwrap();
        e.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: 4.0 } }).unwrap();
        assert!(e.check(&Command::EnhanceRun { id: None, save: None }).is_err(), "enlarging needs an upscaler");
        e.execute(Command::EnhanceSetDust { dust: DustRemoval::Only }).unwrap();
        let Outcome::OutputSize { source, target } = e.execute(Command::EnhanceOutputSize).unwrap() else { panic!("a size") };
        assert_eq!(target, source, "the size asked for is not used");
        assert!(e.check(&Command::EnhanceRun { id: None, save: None }).is_ok());
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        let image = e.state().selected.unwrap();
        let result = e.result(image).unwrap();
        assert_eq!(result.dimensions, source);
        assert!(result.rgba.as_chunks::<4>().0.iter().all(|p| *p == [90, 90, 90, 255]), "the speck is gone");
        let info = e.state().selected_image().and_then(|i| i.result.clone()).unwrap();
        assert!(info.dust_pixels.is_some_and(|n| n >= 25), "the result says how much was cleaned: {:?}", info.dust_pixels);
    }

    #[test]
    fn dust_is_removed_before_the_picture_is_enlarged() {
        let dir = tempfile::tempdir().unwrap();
        let services = Services::standard(None).with_upscaler(Nearest::new(2)).with_dust(Arc::new(Grey(Ok("Stand-in".into()))));
        let mut e = Engine::new(services);
        e.execute(Command::FileOpen { paths: vec![dusty_png(dir.path())] }).unwrap();
        e.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: 2.0 } }).unwrap();
        e.execute(Command::EnhanceSetDust { dust: DustRemoval::First }).unwrap();
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        let result = e.result(e.state().selected.unwrap()).unwrap();
        assert_eq!(result.dimensions, Dimensions::new(80, 60).unwrap());
        assert!(result.rgba.as_chunks::<4>().0.iter().all(|p| p[0].abs_diff(90) <= 1), "no trace of the speck was enlarged");
    }

    #[test]
    fn a_dust_model_that_cannot_run_refuses_the_run_and_says_why() {
        let dir = tempfile::tempdir().unwrap();
        let services = Services::standard(None).with_upscaler(Nearest::new(2)).with_dust(Arc::new(Grey(Err("not installed".into()))));
        let mut e = Engine::new(services);
        e.execute(Command::FileOpen { paths: vec![dusty_png(dir.path())] }).unwrap();
        for dust in [DustRemoval::First, DustRemoval::Only] {
            e.execute(Command::EnhanceSetDust { dust }).unwrap();
            let refused = e.execute(Command::EnhanceRun { id: None, save: None });
            assert!(matches!(&refused, Err(EngineError::NotReady(why)) if why.contains("not installed")), "{dust:?}: {refused:?}");
        }
        assert!(e.state().jobs.is_empty(), "nothing was started");
    }

    /// A stand-in for the colorizing model: it draws its square in one colour, or cannot run, and counts how often it ran.
    struct Paint(Result<String, String>, Arc<AtomicUsize>);

    impl Paint {
        fn new(ready: Result<&str, &str>) -> (Arc<Self>, Arc<AtomicUsize>) {
            let runs = Arc::new(AtomicUsize::new(0));
            (Arc::new(Paint(ready.map(str::to_owned).map_err(str::to_owned), runs.clone())), runs)
        }
    }

    impl repixel_enhancement::TileRunner for Paint {
        fn ready(&self) -> Result<String, String> {
            self.0.clone()
        }

        fn context(&self) -> u32 {
            0
        }

        fn max_tile_pixels(&self) -> u64 {
            64 * 64
        }

        fn scale(&self) -> u32 {
            1
        }

        fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn repixel_enhancement::RunningTile>, String> {
            self.1.fetch_add(1, Ordering::Relaxed);
            let out = [150, 110, 80].repeat(rgb.len() / 3);
            Ok(Box::new(Tile { out: Some((out, w, h)), hold: false, cancelled: Arc::new(AtomicBool::new(false)) }))
        }
    }

    #[test]
    fn colorizing_alone_keeps_the_size_and_needs_no_upscaler() {
        let dir = tempfile::tempdir().unwrap();
        let (paint, runs) = Paint::new(Ok("Stand-in"));
        let mut e = Engine::new(Services::standard(None).with_colorize(paint));
        e.execute(Command::FileOpen { paths: vec![dusty_png(dir.path())] }).unwrap();
        e.execute(Command::EnhanceSetColorize { colorize: Colorize::Only }).unwrap();
        assert!(e.execute(Command::EnhanceSetColorStrength { amount: 101 }).is_err());
        e.execute(Command::EnhanceSetColorStrength { amount: 60 }).unwrap();
        let Outcome::Estimate { tiles, colorize, .. } = e.execute(Command::EnhanceEstimate).unwrap() else { panic!("an estimate") };
        assert_eq!((tiles, colorize.map(|c| c.seconds)), (0, Some(None)), "nothing is enlarged, and the time is not known yet");
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        let result = e.result(e.state().selected.unwrap()).unwrap();
        assert_eq!(result.dimensions, Dimensions::new(40, 30).unwrap());
        assert!(result.rgba.as_chunks::<4>().0.first().is_some_and(|p| p[0] > p[2]), "it has the model's warm colour");
        assert_eq!(runs.load(Ordering::Relaxed), 1, "one run for the whole picture");
        let info = e.state().selected_image().and_then(|i| i.result.clone()).unwrap();
        assert_eq!((info.color_strength, info.dust_pixels), (Some(60), None), "the result says that its colours are not its own");
        let Outcome::Estimate { colorize, .. } = e.execute(Command::EnhanceEstimate).unwrap() else { panic!("an estimate") };
        assert!(colorize.is_some_and(|c| c.seconds.is_some()), "measured by the run");
    }

    #[test]
    fn dust_is_removed_before_a_picture_is_colorized_and_enlarged() {
        let dir = tempfile::tempdir().unwrap();
        let services = Services::standard(None).with_upscaler(Nearest::new(2)).with_dust(Arc::new(Grey(Ok("Stand-in".into()))));
        let mut e = Engine::new(services.with_colorize(Paint::new(Ok("Stand-in")).0));
        e.execute(Command::FileOpen { paths: vec![dusty_png(dir.path())] }).unwrap();
        e.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: 2.0 } }).unwrap();
        e.execute(Command::EnhanceSetDust { dust: DustRemoval::First }).unwrap();
        e.execute(Command::EnhanceSetColorize { colorize: Colorize::First }).unwrap();
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        let result = e.result(e.state().selected.unwrap()).unwrap();
        assert_eq!(result.dimensions, Dimensions::new(80, 60).unwrap());
        let first = result.rgba[..3].to_vec();
        assert!(first[0] > first[2], "it is colorized");
        assert!(result.rgba.as_chunks::<4>().0.iter().all(|p| p.iter().zip(&first).all(|(a, b)| a.abs_diff(*b) <= 1)), "and shows no trace of the speck");
        let info = e.state().selected_image().and_then(|i| i.result.clone()).unwrap();
        assert!(info.color_strength.is_some() && info.dust_pixels.is_some_and(|n| n > 0), "the result says both");
        // Asked for on its own, either one leaves the picture at its size, and both still run.
        e.execute(Command::EnhanceSetDust { dust: DustRemoval::Only }).unwrap();
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        let info = e.state().selected_image().and_then(|i| i.result.clone()).unwrap();
        assert_eq!((info.width, info.height), (40, 30));
        assert!(info.color_strength.is_some() && info.dust_pixels.is_some());
    }

    #[test]
    fn a_colorizing_model_that_cannot_run_refuses_the_run_and_says_why() {
        let dir = tempfile::tempdir().unwrap();
        let mut e = Engine::new(Services::standard(None).with_upscaler(Nearest::new(2)).with_colorize(Paint::new(Err("not installed")).0));
        e.execute(Command::FileOpen { paths: vec![dusty_png(dir.path())] }).unwrap();
        for colorize in [Colorize::First, Colorize::Only] {
            e.execute(Command::EnhanceSetColorize { colorize }).unwrap();
            let refused = e.execute(Command::EnhanceRun { id: None, save: None });
            assert!(
                matches!(&refused, Err(EngineError::NotReady(why)) if why.contains("Colorize") && why.contains("not installed")),
                "{colorize:?}: {refused:?}"
            );
        }
        assert!(e.state().jobs.is_empty(), "nothing was started");
    }

    #[test]
    fn a_wide_picture_is_enlarged_to_a_size_that_is_allowed() {
        // The stand-in makes 68000 pixels across, more than a picture may have, on the way to 34000.
        let dir = tempfile::tempdir().unwrap();
        let mut e = Engine::new(Services::standard(None).with_upscaler(Nearest::new(4)));
        e.execute(Command::FileOpen { paths: vec![real_png(dir.path(), "wide", 17_000, 3)] }).unwrap();
        e.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: 2.0 } }).unwrap();
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        let result = e.result(e.state().selected.unwrap()).unwrap();
        assert_eq!(result.dimensions, Dimensions::new(34_000, 6).unwrap());
    }

    /// A stand-in for a model whose tiles no computer has the memory for.
    struct Boundless;

    impl repixel_enhancement::TileRunner for Boundless {
        fn ready(&self) -> Result<String, String> {
            Ok("Stand-in".into())
        }

        fn context(&self) -> u32 {
            0
        }

        fn max_tile_pixels(&self) -> u64 {
            u64::MAX
        }

        fn scale(&self) -> u32 {
            4
        }

        fn windows(&self) -> Option<repixel_enhancement::Windows> {
            // More than an address space, so nothing can start filling it either.
            Some(repixel_enhancement::Windows::quarter_overlap(20_000_000))
        }

        fn start(&self, _rgb: Vec<u8>, _w: u32, _h: u32) -> Result<Box<dyn repixel_enhancement::RunningTile>, String> {
            Err("no tile should start".into())
        }
    }

    #[test]
    fn a_size_the_computer_has_no_memory_for_is_refused_before_the_picture_is_colorized() {
        let dir = tempfile::tempdir().unwrap();
        let (paint, runs) = Paint::new(Ok("Stand-in"));
        let mut e = Engine::new(Services::standard(None).with_upscaler(Arc::new(Boundless)).with_colorize(paint));
        e.execute(Command::FileOpen { paths: vec![real_png(dir.path(), "wide", 17_000, 3)] }).unwrap();
        e.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: 2.0 } }).unwrap();
        e.execute(Command::EnhanceSetColorize { colorize: Colorize::First }).unwrap();
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        let state = e.wait(job, WAIT).map(|j| j.state.clone());
        assert!(matches!(&state, Some(JobState::Failed { message }) if message.contains("34000 × 6") && message.contains("memory")), "{state:?}");
        assert_eq!(runs.load(Ordering::Relaxed), 0, "nothing ran on the picture");
    }

    fn started(outcome: Result<Outcome, EngineError>) -> JobId {
        match outcome {
            Ok(Outcome::Started { job }) => job.id,
            other => panic!("not started: {other:?}"),
        }
    }

    const WAIT: Duration = Duration::from_secs(20);

    #[test]
    fn a_cropped_image_enlarges_only_its_crop_and_the_result_says_which() {
        let dir = tempfile::tempdir().unwrap();
        let paths = vec![real_png(dir.path(), "x", 30, 20), real_png(dir.path(), "y", 30, 20)];
        let mut e = Engine::new(Services::standard(None).with_upscaler(Nearest::new(4)));
        e.execute(Command::FileOpen { paths }).unwrap();
        e.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: 2.0 } }).unwrap();
        let past = Region::new(20, 0, 11, 20).unwrap();
        assert!(e.execute(Command::ImageSetCrop { id: None, region: Some(past) }).is_err(), "a crop past the edge is refused");
        let crop = Region::new(10, 5, 12, 8).unwrap();
        e.execute(Command::ImageSetCrop { id: None, region: Some(crop) }).unwrap();
        let Ok(Outcome::OutputSize { target, .. }) = e.execute(Command::EnhanceOutputSize) else { panic!() };
        assert_eq!(target, Dimensions::new(24, 16).unwrap(), "the size follows the crop");
        let image = e.state().selected.unwrap();
        assert!(e.state().images.iter().filter(|i| i.id != image).all(|i| i.crop.is_none()), "other images keep their own");
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        assert_eq!(e.result(image).unwrap().dimensions, target);
        assert_eq!(e.state().image(image).unwrap().result.as_ref().unwrap().crop, Some(crop));
        // A crop of the whole picture is no crop.
        e.execute(Command::ImageSetCrop { id: None, region: Some(Region::new(0, 0, 30, 20).unwrap()) }).unwrap();
        assert_eq!(e.state().image(image).unwrap().crop, None);
        // A ratio gives the largest crop of its proportions; the picture's own gives no crop.
        e.execute(Command::ImageFitCrop { id: None, ratio: CropRatio::new(1, 1).unwrap() }).unwrap();
        let square = e.state().image(image).unwrap().crop.unwrap();
        assert!(square.size().width() == square.size().height() && square.check_within(Dimensions::new(30, 20).unwrap()).is_ok());
        e.execute(Command::ImageFitCrop { id: None, ratio: CropRatio::new(3, 2).unwrap() }).unwrap();
        assert_eq!(e.state().image(image).unwrap().crop, None);
    }

    #[test]
    fn a_turned_image_enlarges_turned_and_its_crop_moves_with_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = real_png(dir.path(), "x", 30, 20);
        let mut e = Engine::new(Services::standard(None).with_upscaler(Nearest::new(4)));
        e.execute(Command::FileOpen { paths: vec![path] }).unwrap();
        e.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: 2.0 } }).unwrap();
        let image = e.state().selected.unwrap();
        let crop = Region::new(0, 0, 12, 8).unwrap();
        e.execute(Command::ImageSetCrop { id: None, region: Some(crop) }).unwrap();
        e.execute(Command::ImageOrient { id: None, by: Orientation::RIGHT }).unwrap();
        let entry = e.state().image(image).unwrap();
        assert_eq!(entry.picture(), Dimensions::new(20, 30).unwrap(), "a quarter turn stands it upright");
        let moved = entry.crop.unwrap();
        assert!(moved.size() == crop.size().transposed() && moved.check_within(entry.picture()).is_ok(), "the crop turns with it: {moved:?}");
        // Turned back by mirroring twice and a quarter left, it is as it was.
        for by in [Orientation::FLIP_HORIZONTAL, Orientation::FLIP_HORIZONTAL, Orientation::LEFT] {
            e.execute(Command::ImageOrient { id: None, by }).unwrap();
        }
        assert!(e.state().image(image).unwrap().orientation.is_identity() && e.state().image(image).unwrap().crop == Some(crop));
        // Enhanced after a turn, the result is upright and says how it was turned.
        e.execute(Command::ImageSetCrop { id: None, region: None }).unwrap();
        e.execute(Command::ImageOrient { id: None, by: Orientation::LEFT }).unwrap();
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        assert_eq!(e.result(image).unwrap().dimensions, Dimensions::new(40, 60).unwrap());
        assert_eq!(e.state().image(image).unwrap().result.as_ref().unwrap().orientation, Orientation::LEFT);
        // Straightened, it keeps its size; a mirror turns the fine turn the other way.
        let tilt = Straighten::new(3.5).unwrap();
        e.execute(Command::ImageStraighten { id: None, degrees: tilt }).unwrap();
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        assert_eq!(e.result(image).unwrap().dimensions, Dimensions::new(40, 60).unwrap());
        assert_eq!(e.state().image(image).unwrap().result.as_ref().unwrap().straighten, tilt);
        e.execute(Command::ImageOrient { id: None, by: Orientation::FLIP_HORIZONTAL }).unwrap();
        assert_eq!(e.state().image(image).unwrap().straighten, tilt.mirrored());
    }

    #[test]
    fn an_enhancement_runs_in_the_background_and_its_result_exports_without_overwriting() {
        let dir = tempfile::tempdir().unwrap();
        let path = real_png(dir.path(), "x", 30, 20);
        let mut e = Engine::new(Services::standard(None).with_upscaler(Nearest::new(4)));
        e.execute(Command::FileOpen { paths: vec![path] }).unwrap();
        e.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: 2.0 } }).unwrap();
        e.drain_events();
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        let image = e.state().selected.unwrap();
        let result = e.result(image).expect("the result is kept");
        assert_eq!((result.dimensions.width(), result.dimensions.height()), (60, 40), "the size asked for, not the model's 4×");
        assert!(e.state().image(image).unwrap().result.is_some());
        assert!(e.drain_events().contains(&Event::ResultReady { image }));

        let mut names = Vec::new();
        for _ in 0..2 {
            let job = started(e.execute(Command::ExportRun { id: None, spec: ExportSpec::default(), folder: None }));
            let done = e.wait(job, WAIT).unwrap();
            assert_eq!(done.state, JobState::Finished);
            names.push(done.output.clone().unwrap());
        }
        assert_ne!(names[0], names[1], "a second export takes a new name");
        assert!(names.iter().all(|n| dir.path().join(n).is_file() && !n.contains(&*dir.path().to_string_lossy())));
    }

    #[test]
    fn a_picture_opened_by_its_bare_name_exports_beside_itself() {
        const IN_ITS_FOLDER: &str = "REPIXEL_TEST_IN_ITS_FOLDER";
        // The current folder is the whole process's, so this test runs itself again inside the picture's folder.
        if std::env::var_os(IN_ITS_FOLDER).is_none() {
            let dir = tempfile::tempdir().unwrap();
            real_png(dir.path(), "a", 8, 6);
            let again = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "engine::tests::a_picture_opened_by_its_bare_name_exports_beside_itself"])
                .current_dir(dir.path())
                .env(IN_ITS_FOLDER, "1")
                .output()
                .unwrap();
            assert!(dir.path().join("a-t-repixel.png").is_file(), "{}", String::from_utf8_lossy(&again.stdout));
            return;
        }
        let mut e = Engine::new(Services::standard(None).with_upscaler(Nearest::new(4)));
        e.execute(Command::FileOpen { paths: vec!["a-t.png".into()] }).unwrap();
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        let job = started(e.execute(Command::ExportRun { id: None, spec: ExportSpec::default(), folder: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
    }

    #[test]
    fn each_image_keeps_its_own_settings_and_enhance_all_uses_them() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (real_png(dir.path(), "a", 20, 10), real_png(dir.path(), "b", 20, 10));
        let mut e = Engine::new(Services::standard(None).with_upscaler(Nearest::new(4)));
        e.execute(Command::FileOpen { paths: vec![a, b] }).unwrap();
        let (first, second) = (e.state().images[0].id, e.state().images[1].id);
        // The first image (selected) at 2×; the second keeps the 4× it opened with.
        e.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: 2.0 } }).unwrap();
        e.execute(Command::ImageSelect { id: second }).unwrap();
        assert_eq!(e.state().current().scale, ScaleRequest::default(), "the second image kept its own size");
        // An image opened now starts with the last settings chosen.
        let c = real_png(dir.path(), "c", 20, 10);
        e.execute(Command::FileOpen { paths: vec![c] }).unwrap();
        assert_eq!(e.state().images[2].settings.scale, ScaleRequest::Factor { factor: 2.0 });
        let Ok(Outcome::Jobs { jobs }) = e.execute(Command::EnhanceRunAll { save: None, again: false }) else { panic!("Enhance All starts") };
        for job in &jobs {
            assert_eq!(e.wait(job.id, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        }
        let width = |id| e.state().image(id).and_then(|i| i.result.as_ref()).map(|r| r.width);
        assert!(width(first) < width(second), "each image was enlarged with its own settings");
        // Applied to all, every image has the selected one's settings.
        e.execute(Command::ImageSelect { id: first }).unwrap();
        e.execute(Command::EnhanceApplyToAll).unwrap();
        assert!(e.state().images.iter().all(|i| i.settings.scale == ScaleRequest::Factor { factor: 2.0 }));
    }

    #[test]
    fn the_selection_takes_setting_changes_and_runs_and_exports_together() {
        let dir = tempfile::tempdir().unwrap();
        let paths = ["a", "b", "c"].map(|n| real_png(dir.path(), n, 20, 10));
        let mut e = Engine::new(Services::standard(None).with_upscaler(Nearest::new(4)));
        e.execute(Command::FileOpen { paths: paths.to_vec() }).unwrap();
        let ids: Vec<ImageId> = e.state().images.iter().map(|i| i.id).collect();
        // The first and the last selected, the last shown; a change reaches both and not the middle one.
        e.execute(Command::ImageSelectMany { ids: vec![ids[2], ids[0]], lead: Some(ids[2]) }).unwrap();
        assert_eq!(e.state().selected, Some(ids[2]));
        assert_eq!(e.state().selection, vec![ids[0], ids[2]], "in the queue's order");
        e.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: 2.0 } }).unwrap();
        let scale = |e: &Engine, id| e.state().image(id).unwrap().settings.scale;
        assert_eq!(scale(&e, ids[0]), ScaleRequest::Factor { factor: 2.0 });
        assert_eq!(scale(&e, ids[1]), ScaleRequest::default(), "an image not selected keeps its own");
        let Ok(Outcome::Jobs { jobs }) = e.execute(Command::EnhanceRunSelection { save: None }) else { panic!("the selection starts") };
        assert_eq!(jobs.len(), 2);
        for job in &jobs {
            assert_eq!(e.wait(job.id, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        }
        assert!(e.state().image(ids[1]).unwrap().result.is_none(), "only the selection ran");
        let Ok(Outcome::Jobs { jobs }) = e.execute(Command::ExportRunSelection { spec: ExportSpec::default(), folder: None }) else { panic!("exports") };
        assert_eq!(jobs.len(), 2, "one file per selected result");
        // Removing the lead moves it to another selected image.
        e.execute(Command::ImageRemove { id: ids[2] }).unwrap();
        assert_eq!((e.state().selected, e.state().selection.clone()), (Some(ids[0]), vec![ids[0]]));
    }

    #[test]
    fn the_chosen_model_runs_at_the_chosen_real_detail() {
        let dir = tempfile::tempdir().unwrap();
        let path = real_png(dir.path(), "x", 16, 12);
        let web = Arc::new(Nearest { scale: 4, hold: false, ready: Ok("Web stand-in".into()) });
        let mut e = Engine::new(Services::standard(None).with_upscaler(Nearest::new(4)).with_upscaler_for(UpscaleModel::WebPhoto, web));
        e.execute(Command::FileOpen { paths: vec![path] }).unwrap();
        e.execute(Command::EnhanceSetModel { model: UpscaleModel::WebPhoto }).unwrap();
        e.execute(Command::EnhanceSetDetail { detail: repixel_core::SourceDetail::shrink(2).unwrap() }).unwrap();
        assert!(e.execute(Command::EnhanceSetDetail { detail: repixel_core::SourceDetail::Shrink { factor: 9 } }).is_err());
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        let result = e.state().selected_image().and_then(|i| i.result.clone()).unwrap();
        assert_eq!(result.model, "Web stand-in");
        assert_eq!(result.detail, 2, "shrunk as asked, not as the refused setting");
        assert_eq!((result.width, result.height), (64, 48), "back up to the size asked for");
    }

    #[test]
    fn photo_runs_the_version_chosen_and_an_image_keeps_photo_as_its_choice() {
        let dir = tempfile::tempdir().unwrap();
        let path = real_png(dir.path(), "x", 16, 12);
        let named = |name: &str| Arc::new(Nearest { scale: 4, hold: false, ready: Ok(name.into()) });
        let services = Services::standard(None)
            .with_upscaler(Nearest::new(4))
            .with_upscaler_for(UpscaleModel::Photo, named("Detailed stand-in"))
            .with_upscaler_for(UpscaleModel::PhotoFast, named("Faster stand-in"));
        let mut e = Engine::new(services);
        e.execute(Command::FileOpen { paths: vec![path] }).unwrap();
        // Naming the faster model directly still leaves the image on the choice offered.
        e.execute(Command::EnhanceSetModel { model: UpscaleModel::PhotoFast }).unwrap();
        assert_eq!(e.state().current().model, UpscaleModel::Photo);
        let run = |e: &mut Engine| {
            let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
            assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
            e.state().selected_image().and_then(|i| i.result.clone()).unwrap().model
        };
        assert_eq!(run(&mut e), "Detailed stand-in", "the detailed version by default");
        e.execute(Command::ModelsSetPhotoVersion { version: repixel_core::PhotoVersion::Faster }).unwrap();
        assert_eq!(run(&mut e), "Faster stand-in");
    }

    #[test]
    fn fine_detail_runs_the_version_chosen_and_an_image_keeps_fine_detail_as_its_choice() {
        let dir = tempfile::tempdir().unwrap();
        let path = real_png(dir.path(), "x", 16, 12);
        let named = |name: &str| Arc::new(Nearest { scale: 4, hold: false, ready: Ok(name.into()) });
        let services = Services::standard(None)
            .with_upscaler_for(UpscaleModel::FineDetail, named("Full stand-in"))
            .with_upscaler_for(UpscaleModel::FineDetailLight, named("Light stand-in"));
        let mut e = Engine::new(services);
        e.execute(Command::FileOpen { paths: vec![path] }).unwrap();
        e.execute(Command::EnhanceSetModel { model: UpscaleModel::FineDetailLight }).unwrap();
        for (version, stand_in) in [(FineDetailVersion::Light, "Light stand-in"), (FineDetailVersion::Full, "Full stand-in")] {
            e.execute(Command::ModelsSetFineDetailVersion { version }).unwrap();
            assert!(
                matches!(e.execute(Command::EnhanceEstimate), Ok(Outcome::Estimate { model, .. }) if model == version.model()),
                "the estimate is of {version:?}"
            );
            let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
            assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
            let result = e.state().selected_image().and_then(|i| i.result.clone()).unwrap();
            assert_eq!(result.model, stand_in);
            assert!(result.creativity.is_some(), "either version's result says its detail was drawn");
            assert_eq!(e.state().current().model, UpscaleModel::FineDetail);
        }
    }

    #[test]
    fn the_light_version_starts_at_more_new_detail_and_a_level_chosen_holds_for_both() {
        let dir = tempfile::tempdir().unwrap();
        let mut e = Engine::new(
            Services::standard(None)
                .with_upscaler_for(UpscaleModel::FineDetail, Nearest::new(4))
                .with_upscaler_for(UpscaleModel::FineDetailLight, Nearest::new(4)),
        );
        e.execute(Command::FileOpen { paths: vec![real_png(dir.path(), "x", 16, 12)] }).unwrap();
        e.execute(Command::EnhanceSetModel { model: UpscaleModel::FineDetail }).unwrap();
        let ran_at = |e: &mut Engine, version| {
            e.execute(Command::ModelsSetFineDetailVersion { version }).unwrap();
            let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
            assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
            e.state().selected_image().and_then(|i| i.result.as_ref()?.creativity).unwrap()
        };
        let (full, light) = (ran_at(&mut e, FineDetailVersion::Full), ran_at(&mut e, FineDetailVersion::Light));
        assert!(light > full, "not chosen, each runs at its own: {full} and {light}");
        assert_eq!(ran_at(&mut e, FineDetailVersion::Full), full, "back at its own");
        e.execute(Command::EnhanceSetCreativity { level: 1 }).unwrap();
        assert_eq!((ran_at(&mut e, FineDetailVersion::Full), ran_at(&mut e, FineDetailVersion::Light)), (1, 1), "chosen");
    }

    /// A stand-in face model: one face in the middle of any picture, restored as a white square.
    struct WhiteFaces {
        ready: Result<String, String>,
    }

    impl repixel_enhancement::FaceRestorer for WhiteFaces {
        fn ready(&self) -> Result<String, String> {
            self.ready.clone()
        }

        fn find(&self, _rgb: &[u8], w: u32, h: u32) -> Result<Vec<repixel_faces::Face>, String> {
            let (cx, cy, eye) = (w as f32 / 2.0, h as f32 / 2.0 - 4.0, w as f32 / 5.0);
            let landmarks = [(cx - eye / 2.0, cy), (cx + eye / 2.0, cy), (cx, cy + 6.0), (cx - eye / 3.0, cy + eye), (cx + eye / 3.0, cy + eye)];
            Ok(vec![repixel_faces::Face { bounds: [0.0, 0.0, w as f32, h as f32], score: 1.0, landmarks }])
        }

        fn start(&self, rgb: Vec<u8>) -> Result<Box<dyn repixel_enhancement::RunningTile>, String> {
            let side = repixel_inference::FACE_SIDE;
            assert_eq!(rgb.len(), (side * side * 3) as usize, "one aligned face");
            Ok(Box::new(Tile { out: Some((vec![255; rgb.len()], side, side)), hold: false, cancelled: Arc::new(AtomicBool::new(false)) }))
        }
    }

    #[test]
    fn restored_faces_are_put_back_into_the_result_at_the_chosen_strength() {
        let dir = tempfile::tempdir().unwrap();
        let path = real_png(dir.path(), "x", 64, 64);
        let faces = Arc::new(WhiteFaces { ready: Ok("Face stand-in".into()) });
        let mut e = Engine::new(Services::standard(None).with_upscaler(Nearest::new(4)).with_faces(faces));
        e.execute(Command::FileOpen { paths: vec![path] }).unwrap();
        assert!(e.execute(Command::EnhanceSetFaces { faces: FaceRestore { restore: true, strength: 101 } }).is_err());
        e.execute(Command::EnhanceSetFaces { faces: FaceRestore { restore: true, strength: 80 } }).unwrap();
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Finished));
        let image = e.state().selected.unwrap();
        assert_eq!(e.state().image(image).and_then(|i| i.result.as_ref()).map(|r| r.faces), Some(1));
        let result = e.result(image).unwrap();
        let (w, h) = (result.dimensions.width() as usize, result.dimensions.height() as usize);
        let at = |x: usize, y: usize| result.rgba[(y * w + x) * 4];
        // The face's middle moved most of the way to white (80%); a corner, outside it, kept the grey.
        assert!(at(w / 2, h / 2) > 200 && at(w / 2, h / 2) < 255, "{}", at(w / 2, h / 2));
        assert_eq!(at(0, 0), 90);
    }

    #[test]
    fn restoring_faces_without_a_face_model_refuses_to_start_and_downloads_need_the_terms_accepted() {
        let dir = tempfile::tempdir().unwrap();
        let path = real_png(dir.path(), "x", 16, 16);
        let unready = Arc::new(WhiteFaces { ready: Err("no model is chosen".into()) });
        let mut e = Engine::new(Services::standard(None).with_upscaler(Nearest::new(4)).with_faces(unready));
        e.execute(Command::FileOpen { paths: vec![path] }).unwrap();
        e.execute(Command::EnhanceSetFaces { faces: FaceRestore { restore: true, strength: 80 } }).unwrap();
        assert!(matches!(e.execute(Command::EnhanceRun { id: None, save: None }), Err(EngineError::NotReady(m)) if m.contains("face")));
        assert!(e.state().jobs.is_empty(), "nothing started");
        // Off again, the picture enlarges without faces.
        e.execute(Command::EnhanceSetFaces { faces: FaceRestore { restore: false, strength: 80 } }).unwrap();
        assert!(e.execute(Command::EnhanceRun { id: None, save: None }).is_ok());
        // The terms are there to read; a download needs the shared AI layer and the terms accepted.
        assert!(
            matches!(e.execute(Command::ModelsTerms { model: DownloadModel::Faces }), Ok(Outcome::Terms { files, .. }) if files.iter().any(|f| f.accept_required))
        );
        assert!(matches!(
            e.execute(Command::ModelsDownload { model: DownloadModel::Faces, accept_terms: true, accept_unread_card: false }),
            Err(EngineError::Unavailable { .. })
        ));
    }

    #[test]
    fn without_an_upscaler_or_a_ready_model_nothing_starts() {
        let mut none = engine_with(&["10x10.png"]);
        assert!(matches!(none.execute(Command::EnhanceRun { id: None, save: None }), Err(EngineError::Unavailable { command: "enhance.run", .. })));
        let unready = Arc::new(Nearest { scale: 4, hold: false, ready: Err("No model is installed.".into()) });
        let mut e = Engine::new(Services::none().with_probe(NameProbe).with_upscaler(unready));
        e.execute(Command::FileOpen { paths: vec!["/p/10x10.png".into()] }).unwrap();
        assert_eq!(e.execute(Command::EnhanceRun { id: None, save: None }), Err(EngineError::NotReady("No model is installed.".into())));
        assert!(e.state().jobs.is_empty());
        assert!(matches!(e.execute(Command::ExportRun { id: None, spec: ExportSpec::default(), folder: None }), Err(EngineError::NoResult(_))));
    }

    // A zero residual gives nearest-neighbour output. Change precision one layer at a time.
    fn write_srvgg(file: &std::path::Path, half: &str, width: usize) {
        let mut header = serde_json::Map::new();
        let mut end = 0;
        for (name, shape) in
            [("0.weight", vec![width, 3, 3, 3]), ("0.bias", vec![width]), ("1.weight", vec![width]), ("2.weight", vec![48, width, 3, 3]), ("2.bias", vec![48])]
        {
            let start = end;
            let small = half == "all" || half == name;
            let dtype = if small { "F16" } else { "F32" };
            end += shape.iter().product::<usize>() * if small { 2 } else { 4 };
            header.insert(format!("body.{name}"), serde_json::json!({"dtype":dtype,"shape":shape,"data_offsets":[start,end]}));
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.resize(bytes.len() + end, 0);
        std::fs::write(file, bytes).unwrap();
    }

    #[test]
    fn wider_half_weights_reduce_the_cpu_tile_before_allocation() {
        let dir = tempfile::tempdir().unwrap();
        let inference = repixel_inference::Inference::with_store(dir.path().join("connections.json")).unwrap();
        let file = dir.path().join(repixel_inference::WEIGHTS_FILE);
        write_srvgg(&file, "all", 64);
        inference.install_upscaler(&file).unwrap();
        let ordinary = inference.tiling(UpscaleModel::General);
        // Keep a full core and both margins for the published General model.
        assert!(ordinary.usable_edge().unwrap() >= repixel_enhancement::MAX_CORE + 2 * 34);
        write_srvgg(&file, "all", 256);
        let wide = inference.tiling(UpscaleModel::General);
        assert!(wide.usable_edge().is_some());
        assert!(wide.max_pixels * 256 <= ordinary.max_pixels * 64);
        let side = wide.max_pixels.isqrt() as u32 + 1;
        assert!(inference.start_tile(vec![0; (side * side * 3) as usize], side, side).is_err());
    }

    #[test]
    fn nonfinite_primary_weights_block_import_and_replaced_files() {
        let dir = tempfile::tempdir().unwrap();
        let inference = repixel_inference::Inference::with_store(dir.path().join("connections.json")).unwrap();
        let file = dir.path().join(repixel_inference::WEIGHTS_FILE);
        for main in ["all", "none"] {
            write_srvgg(&file, main, 4);
            inference.install_upscaler(&file).unwrap();
            assert!(matches!(inference.status(UpscaleModel::General), repixel_inference::UpscaleStatus::Ready { .. }));
            // Replace the installed primary without changing its header or precision.
            let mut broken = std::fs::read(&file).unwrap();
            let infinity: &[u8] = if main == "all" { &0x7c00u16.to_le_bytes() } else { &f32::INFINITY.to_le_bytes() };
            let last = broken.len() - infinity.len();
            broken[last..].copy_from_slice(infinity);
            std::fs::write(&file, broken).unwrap();
            assert!(matches!(inference.status(UpscaleModel::General), repixel_inference::UpscaleStatus::Unavailable { .. }));
            assert!(inference.start_tile_with(UpscaleModel::General, vec![80; 16 * 16 * 3], 16, 16, None, None).is_err());
            assert!(inference.install_upscaler(&file).is_err());
            write_srvgg(&file, main, 4);
            assert!(matches!(inference.status(UpscaleModel::General), repixel_inference::UpscaleStatus::Ready { .. }));
        }
    }

    #[test]
    fn imported_half_weights_stay_consistent_across_desktop_tiles() {
        use repixel_core::{ScaleRequest, SourceDetail};
        use repixel_enhancement::{ModelTiles, Picture, TileOptions, WithOptions, upscale};
        let dir = tempfile::tempdir().unwrap();
        let inference = Arc::new(repixel_inference::Inference::with_store(dir.path().join("connections.json")).unwrap());
        let file = dir.path().join(repixel_inference::WEIGHTS_FILE);
        let weak = dir.path().join("realesr-general-wdn-x4v3.safetensors");
        let write = |half: &str| write_srvgg(&file, half, 4);
        let model = ModelTiles::new(inference.clone(), UpscaleModel::General);
        let rgba = vec![80; 1200 * 8 * 4];
        let picture = Picture { dimensions: Dimensions::new(1200, 8).unwrap(), rgba: &rgba };
        let run = |denoise, progress: &mut dyn FnMut(u32, u32)| {
            let runner = WithOptions::new(&model, TileOptions { denoise, ..Default::default() });
            upscale(&runner, picture, ScaleRequest::Factor { factor: 4.0 }, SourceDetail::Full, &AtomicBool::new(false), progress)
        };
        for half in ["all", "none", "0.weight", "1.weight", "2.bias"] {
            write(half);
            inference.install_upscaler(&file).unwrap();
            let result = run(None, &mut |done, total| {
                if done == 1 {
                    assert!(total > 1);
                    assert!(inference.install_upscaler(&file).is_err());
                }
            })
            .unwrap();
            assert!(result.tiles > 1);
            assert!(result.rgba.iter().all(|&v| v == 80));
        }
        let changed = run(None, &mut |done, _| {
            if done == 1 {
                write("all");
            }
        });
        assert!(matches!(changed, Err(repixel_enhancement::EnhanceError::Model(_))));
        run(None, &mut |_, _| {}).unwrap();

        // Add a companion after loading the model, then replace only its output bias between tiles.
        for (main, companion) in [("all", "none"), ("none", "all")] {
            write(companion);
            let mut bytes = std::fs::read(&file).unwrap();
            write(main);
            inference.install_upscaler(&file).unwrap();
            run(None, &mut |_, _| {}).unwrap();
            std::fs::write(&weak, &bytes).unwrap();
            assert!(inference.denoise_available());
            let half: &[u8] = if companion == "all" { &0x3800u16.to_le_bytes() } else { &0.5f32.to_le_bytes() };
            let bias = bytes.len() - 48 * half.len();
            bytes[bias..].copy_from_slice(&half.repeat(48));
            let changed = run(Some(0.5), &mut |done, _| {
                if done == 1 {
                    std::fs::write(&weak, &bytes).unwrap();
                }
            });
            assert!(matches!(changed, Err(repixel_enhancement::EnhanceError::Model(_))));
            let retry = run(Some(0.5), &mut |_, _| {}).unwrap();
            assert!(retry.rgba.as_chunks::<4>().0.iter().all(|pixel| pixel[0] > 80));
            let full = run(Some(1.0), &mut |_, _| {}).unwrap();
            let adjacent = run(Some(0.99), &mut |_, _| {}).unwrap();
            assert_ne!(full.rgba[0], adjacent.rgba[0]);
            assert_eq!(run(Some(1.0), &mut |_, _| {}).unwrap().rgba, full.rgba);

            // A valid header can still describe a tensor containing NaN.
            let mut invalid = bytes.clone();
            let nan: &[u8] = if companion == "all" { &0x7e00u16.to_le_bytes() } else { &f32::NAN.to_le_bytes() };
            invalid[bias..].copy_from_slice(&nan.repeat(48));
            std::fs::write(&weak, invalid).unwrap();
            assert!(!inference.denoise_available());
            assert!(matches!(run(Some(0.5), &mut |_, _| {}), Err(repixel_enhancement::EnhanceError::Model(_))));
            assert_eq!(run(Some(1.0), &mut |_, _| {}).unwrap().rgba, full.rgba);

            std::fs::write(&weak, b"truncated").unwrap();
            assert!(!inference.denoise_available());
            assert!(matches!(run(Some(0.5), &mut |_, _| {}), Err(repixel_enhancement::EnhanceError::Model(_))));
            assert_eq!(run(Some(1.0), &mut |_, _| {}).unwrap().rgba, full.rgba);
            std::fs::write(&weak, &bytes).unwrap();
            assert!(inference.denoise_available());
            assert_eq!(run(Some(0.5), &mut |_, _| {}).unwrap().rgba, retry.rgba);

            std::fs::remove_file(&weak).unwrap();
            assert!(matches!(run(Some(0.5), &mut |_, _| {}), Err(repixel_enhancement::EnhanceError::Model(_))));
            let plain = run(Some(1.0), &mut |_, _| {}).unwrap();
            assert!(plain.rgba.iter().all(|&v| v == 80));
        }
    }

    #[test]
    fn enhancements_and_named_installs_only_block_each_other_for_the_same_model() {
        let dir = tempfile::tempdir().unwrap();
        let inference = repixel_inference::Inference::with_store(dir.path().join("connections.json")).unwrap();
        let held = Arc::new(Nearest { scale: 4, hold: true, ready: Ok("Stand-in".into()) });
        let mut e = Engine::new(Services::standard(Some(inference)).with_upscaler(held));
        let path = real_png(dir.path(), "input", 8, 8);
        e.execute(Command::FileOpen { paths: vec![path] }).unwrap();
        let install = Command::ModelsInstall { path: dir.path().join("model.safetensors") };
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert!(matches!(e.check(&install), Err(EngineError::NotReady(_))));
        let download = |model| Command::ModelsDownload { model, accept_terms: true, accept_unread_card: false };
        assert!(matches!(e.check(&download(DownloadModel::General)), Err(EngineError::NotReady(_))));
        e.check(&download(DownloadModel::WebPhoto)).unwrap();
        e.execute(Command::JobCancel { id: job }).unwrap();
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Cancelled));
        e.check(&install).unwrap();

        // Queue local files so the download worker never contacts a publisher.
        let files = |model| Command::ModelsInstallFiles { model, paths: vec![dir.path().join("missing")], accept_terms: true };
        let web = started(e.execute(files(DownloadModel::WebPhoto)));
        let general = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert!(matches!(e.check(&files(DownloadModel::General)), Err(EngineError::NotReady(_))));
        e.execute(Command::JobCancel { id: general }).unwrap();
        e.wait(general, WAIT).unwrap();
        e.wait(web, WAIT).unwrap();
        let install = started(e.execute(files(DownloadModel::General)));
        assert!(matches!(e.execute(Command::EnhanceRun { id: None, save: None }), Err(EngineError::NotReady(_))));
        e.wait(install, WAIT).unwrap();
    }

    #[test]
    fn a_cancelled_job_ends_cancelled_keeps_no_result_and_frees_the_image() {
        let dir = tempfile::tempdir().unwrap();
        let path = real_png(dir.path(), "x", 8, 8);
        let held = Arc::new(Nearest { scale: 4, hold: true, ready: Ok("Stand-in".into()) });
        let mut e = Engine::new(Services::standard(None).with_upscaler(held));
        e.execute(Command::FileOpen { paths: vec![path] }).unwrap();
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        assert!(matches!(e.execute(Command::EnhanceRun { id: None, save: None }), Err(EngineError::Busy(_))), "one enhancement per image at a time");
        e.execute(Command::JobCancel { id: job }).unwrap();
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Cancelled));
        assert!(e.result(e.state().selected.unwrap()).is_none());
        assert!(e.execute(Command::EnhanceRun { id: None, save: None }).is_ok(), "a stopped job no longer holds the image");
        assert!(matches!(e.execute(Command::JobCancel { id: JobId::new(99) }), Err(EngineError::UnknownJob(_))));
    }

    /// Waits for every job to end.
    fn settle(e: &mut Engine) {
        let ids: Vec<JobId> = e.state().jobs.iter().map(|j| j.id).collect();
        for id in ids {
            e.wait(id, WAIT);
        }
        // An enhancement's save is queued when it ends: wait for those too.
        let ids: Vec<JobId> = e.state().jobs.iter().filter(|j| !j.state.is_final()).map(|j| j.id).collect();
        for id in ids {
            e.wait(id, WAIT);
        }
    }

    fn three_pictures(dir: &Path) -> Engine {
        let paths = ["a", "b", "c"].map(|n| real_png(dir, n, 8, 6)).to_vec();
        let mut e = Engine::new(Services::standard(None).with_upscaler(Nearest::new(4)));
        e.execute(Command::FileOpen { paths }).unwrap();
        e
    }

    #[test]
    fn enhance_all_runs_what_has_no_result_and_saves_each_when_asked() {
        let dir = tempfile::tempdir().unwrap();
        let mut e = three_pictures(dir.path());
        let first = e.state().images[0].id;
        started(e.execute(Command::EnhanceRun { id: Some(first), save: None }));
        settle(&mut e);
        let Outcome::Jobs { jobs } = e.execute(Command::EnhanceRunAll { save: Some(SaveTo::default()), again: false }).unwrap() else { panic!() };
        assert_eq!(jobs.len(), 2, "the image with a result is left alone");
        settle(&mut e);
        let saved: Vec<_> = e.state().images.iter().map(|i| i.result.as_ref().and_then(|r| r.saved_as.clone())).collect();
        assert_eq!(saved[0], None, "only what the batch made is saved");
        assert!(saved[1..].iter().all(|s| s.as_ref().is_some_and(|n| dir.path().join(n).is_file())), "{saved:?}");
        let Outcome::Jobs { jobs } = e.execute(Command::EnhanceRunAll { save: None, again: true }).unwrap() else { panic!() };
        assert_eq!(jobs.len(), 3, "again runs every image");
        e.execute(Command::JobCancelAll).unwrap();
        settle(&mut e);
        assert!(e.state().jobs.iter().all(|j| j.state.is_final()));
    }

    #[test]
    fn saved_results_are_released_oldest_first_to_fit_the_budget() {
        let dir = tempfile::tempdir().unwrap();
        let mut e = three_pictures(dir.path());
        let ids: Vec<ImageId> = e.state().images.iter().map(|i| i.id).collect();
        // One result is 32 × 24 × 4 bytes: room for two.
        e.set_result_budget(2 * 32 * 24 * 4);
        e.execute(Command::EnhanceRun { id: Some(ids[2]), save: None }).unwrap();
        settle(&mut e);
        e.execute(Command::EnhanceRunAll { save: Some(SaveTo::default()), again: false }).unwrap();
        settle(&mut e);
        let held: Vec<bool> = ids.iter().map(|id| e.result(*id).is_some()).collect();
        assert!(held[0], "the selected image's result is kept, saved or not");
        assert!(!held[1], "the oldest saved result not selected is released");
        assert!(held[2], "an unsaved result is never released");
        let info = e.state().image(ids[1]).unwrap().result.clone().unwrap();
        assert!(!info.in_memory && info.saved_as.is_some());
        assert_eq!(e.execute(Command::ExportRun { id: Some(ids[1]), spec: ExportSpec::default(), folder: None }), Err(EngineError::Released(ids[1])));
        assert!(e.drain_events().contains(&Event::ResultReleased { image: ids[1] }));
    }

    #[test]
    fn removing_an_image_stops_its_job() {
        let dir = tempfile::tempdir().unwrap();
        let path = real_png(dir.path(), "x", 8, 8);
        let held = Arc::new(Nearest { scale: 4, hold: true, ready: Ok("Stand-in".into()) });
        let mut e = Engine::new(Services::standard(None).with_upscaler(held));
        e.execute(Command::FileOpen { paths: vec![path] }).unwrap();
        let job = started(e.execute(Command::EnhanceRun { id: None, save: None }));
        e.execute(Command::ImageRemove { id: e.state().selected.unwrap() }).unwrap();
        assert_eq!(e.wait(job, WAIT).map(|j| j.state.clone()), Some(JobState::Cancelled));
    }

    #[test]
    fn json_and_typed_dispatch_agree() {
        let mut a = engine_with(&["300x200.png"]);
        let mut b = engine_with(&["300x200.png"]);
        a.execute(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: 2.0 } }).unwrap();
        b.execute_json(r#"{"command":"enhance.set_scale","args":{"request":{"kind":"factor","factor":2.0}}}"#).unwrap();
        assert_eq!(a.state(), b.state());
        assert_eq!(a.execute(Command::EnhanceOutputSize).unwrap(), b.execute_json(r#"{"command":"enhance.output_size"}"#).unwrap());
    }
}
