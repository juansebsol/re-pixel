//! Background work: enhancement, export and model downloads run on one worker thread, one at a time (one model run at
//! a time keeps the GPU's memory to one job's), exports and downloads before enhancements and otherwise in the order
//! they were asked for. The engine sends work in and reads updates out with
//! [`crate::Engine::poll`]; nothing here touches the engine's state.

use repixel_core::{DustRemoval, ImageId, JobId, ScaleRequest, UpscaleModel};
use repixel_enhancement::{FaceRestorer, Picture, TileRunner};
use repixel_image_io::{DisplayImage, ImportLimits};
use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// Called from the worker after each update, so a window can repaint (and then call `poll`).
pub type Waker = Arc<dyn Fn() + Send + Sync>;

/// What a job does.
pub(crate) enum Task {
    /// Decode a source and enlarge it.
    Enhance(EnhanceTask),
    /// Write `image` beside (or instead into `folder`) the source at `source`, never over an existing file.
    Export { image: Arc<DisplayImage>, spec: repixel_core::ExportSpec, source: PathBuf, folder: PathBuf },
    /// Download a model from its publishers and install it, or install it from the files `chosen` by hand; `accepted`
    /// says the person accepted any terms it has.
    Download { inference: Arc<repixel_inference::Inference>, what: repixel_inference::Downloadable, accepted: bool, chosen: Option<Vec<PathBuf>> },
}

/// Decode the source at `path` and enlarge it as `request` asks.
pub(crate) struct EnhanceTask {
    pub path: PathBuf,
    pub request: ScaleRequest,
    pub detail: repixel_core::SourceDetail,
    pub model: UpscaleModel,
    pub limits: ImportLimits,
    /// The face restoration strength (0 to 1) when faces are restored.
    pub faces: Option<f32>,
    /// How much the enlarged picture is sharpened (0 to 1), before faces are put back.
    pub sharpen: f32,
    /// The General model's denoise strength (0 to 1), sent with each tile; `None` for other models.
    pub denoise: Option<f32>,
    /// The fine-detail model's strength (0 to 8), or `None` for another model.
    pub creativity: Option<u32>,
    /// What a tile is expected to take, and the preparing before the first, for the time left; `None` when unknown.
    pub expected: Option<Timing>,
    /// The compression repair's strength (0 to 1) before enlarging; `None` when it is off.
    pub repair: Option<f32>,
    /// Whether dust and scratches are removed first, and what a tile of it takes when known.
    pub dust: DustRemoval,
    pub dust_expected: Option<Timing>,
    /// How strong the colours are (0 to 1) when the picture is colorized, after its dust is removed, and what that takes when
    /// known.
    pub color: Option<f32>,
    pub color_expected: Option<Timing>,
    /// Whether the picture is enlarged after that, or nothing else is done.
    pub enlarge: bool,
    /// The part of the source that is enhanced, in the turned picture's pixels; the whole source when `None`.
    pub crop: Option<repixel_core::Region>,
    /// How the source is turned and mirrored before it is cropped.
    pub orientation: repixel_core::Orientation,
    /// The fine turn that levels it, after `orientation` and before the crop.
    pub straighten: repixel_core::Straighten,
}

/// A model's tile times on this computer, in seconds: the preparing its first tile adds (loading and measuring the
/// graphics card's work), and a tile after that.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Timing {
    pub setup: f32,
    pub tile: f32,
}

/// One job for the worker.
pub(crate) struct Work {
    pub job: JobId,
    pub image: Option<ImageId>,
    pub task: Task,
    pub cancel: Arc<AtomicBool>,
}

/// What the worker reports.
pub(crate) enum Update {
    /// Started or advanced: `done` of `total` units, and about how many seconds are left where that is known.
    Progress { job: JobId, done: u32, total: u32, left: Option<f32> },
    /// An enhancement finished.
    Enhanced {
        job: JobId,
        image: ImageId,
        result: Arc<DisplayImage>,
        /// The model that ran, and its name.
        which: UpscaleModel,
        model: String,
        /// The native scale it ran at, and its strength when it takes one.
        scale: u32,
        creativity: Option<u32>,
        /// The first tile's seconds (with any preparing), and the mean of the others, when there were.
        first_tile_seconds: Option<f32>,
        tile_seconds: Option<f32>,
        seconds: f32,
        detail: u32,
        passes: u32,
        faces: u32,
        /// What removing dust and scratches did, when it was on.
        dust: Option<Dusted>,
        /// How it was colorized, when it was.
        color: Option<Colored>,
        crop: Option<repixel_core::Region>,
        orientation: repixel_core::Orientation,
        straighten: repixel_core::Straighten,
    },
    /// A model was downloaded and installed: its name, and whether its tool now uses it.
    Downloaded { job: JobId, model: String, bound: bool },
    /// An export finished; the file's name (never its folder), size and what the format could not keep.
    Exported { job: JobId, name: String, bytes: u64, warnings: Vec<String> },
    /// It failed, in words a person can read.
    Failed { job: JobId, message: String },
    /// A download failed for a reason the person can do something about, or do by hand.
    Undelivered { job: JobId, problem: repixel_core::DownloadProblem },
    /// It stopped on request.
    Cancelled { job: JobId },
}

/// The work waiting for the worker. Exports (and downloads) go before enhancements, so a result saved as it is made
/// leaves memory before the next image is enlarged, and a batch never piles up unsaved results behind its own queue.
#[derive(Default)]
struct Pending {
    exports: VecDeque<Work>,
    enhances: VecDeque<Work>,
    /// The engine is gone: the thread ends once nothing is left.
    closed: bool,
}

#[derive(Default)]
struct Queue {
    pending: Mutex<Pending>,
    ready: Condvar,
}

impl Queue {
    fn lock(&self) -> MutexGuard<'_, Pending> {
        self.pending.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The next work, exports first; `None` once closed and empty.
    fn next(&self) -> Option<Work> {
        let mut pending = self.lock();
        loop {
            if let Some(work) = pending.exports.pop_front().or_else(|| pending.enhances.pop_front()) {
                return Some(work);
            }
            if pending.closed {
                return None;
            }
            pending = self.ready.wait(pending).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// The worker thread and its queue. The thread starts with the first job and ends when the engine is dropped.
pub(crate) struct Worker {
    queue: Arc<Queue>,
    started: bool,
    updates: Receiver<Update>,
    report: Sender<Update>,
    runners: Runners,
    waker: Option<Waker>,
}

/// What runs models for the worker.
#[derive(Clone)]
pub(crate) struct Runners {
    pub upscalers: BTreeMap<UpscaleModel, Arc<dyn TileRunner>>,
    pub faces: Option<Arc<dyn FaceRestorer>>,
    pub repair: Option<Arc<dyn TileRunner>>,
    pub dust: Option<Arc<dyn TileRunner>>,
    pub colorize: Option<Arc<dyn TileRunner>>,
}

impl Worker {
    pub(crate) fn new(runners: Runners) -> Self {
        let (report, updates) = mpsc::channel();
        Worker { queue: Arc::new(Queue::default()), started: false, updates, report, runners, waker: None }
    }

    pub(crate) fn set_waker(&mut self, waker: Waker) {
        self.waker = Some(waker);
    }

    /// Queues `work`. Errors when the worker thread could not be started.
    pub(crate) fn send(&mut self, work: Work) -> Result<(), String> {
        if !self.started {
            let (queue, report, runners, waker) = (self.queue.clone(), self.report.clone(), self.runners.clone(), self.waker.clone());
            std::thread::Builder::new()
                .name("repixel-jobs".to_owned())
                .spawn(move || {
                    while let Some(work) = queue.next() {
                        run(work, &runners, &report, waker.as_ref());
                    }
                })
                .map_err(|e| format!("the background worker could not start: {e}"))?;
            self.started = true;
        }
        {
            let mut pending = self.queue.lock();
            match work.task {
                Task::Export { .. } | Task::Download { .. } => pending.exports.push_back(work),
                Task::Enhance(_) => pending.enhances.push_back(work),
            }
        }
        self.queue.ready.notify_one();
        Ok(())
    }

    /// The updates since the last call, oldest first.
    pub(crate) fn drain(&self) -> Vec<Update> {
        self.updates.try_iter().collect()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.queue.lock().closed = true;
        self.queue.ready.notify_all();
    }
}

fn run(work: Work, runners: &Runners, report: &Sender<Update>, waker: Option<&Waker>) {
    let send = |update: Update| {
        let _ = report.send(update);
        if let Some(wake) = waker {
            wake();
        }
    };
    let job = work.job;
    if work.cancel.load(Ordering::Acquire) {
        send(Update::Cancelled { job });
        return;
    }
    send(Update::Progress { job, done: 0, total: 0, left: None });
    let update = match work.task {
        Task::Enhance(task) => match work.image {
            Some(image) => enhance(job, image, &task, runners, &work.cancel, &send),
            None => Update::Failed { job, message: "an enhancement needs an image".to_owned() },
        },
        Task::Download { inference, what, accepted, chosen } => {
            // Progress in KiB, so a large model fits the counters.
            let mut progress = |done: u64, total: u64| {
                send(Update::Progress {
                    job,
                    done: u32::try_from(done / 1024).unwrap_or(u32::MAX),
                    total: u32::try_from(total / 1024).unwrap_or(u32::MAX),
                    left: None,
                })
            };
            let installed = match &chosen {
                Some(files) => inference.install_files(what, files, accepted, &work.cancel, &mut progress),
                None => inference.download(what, accepted, &work.cancel, &mut progress),
            };
            match installed {
                Ok(installed) => Update::Downloaded { job, model: installed.model, bound: installed.bound },
                Err(_) if work.cancel.load(Ordering::Acquire) => Update::Cancelled { job },
                Err(repixel_inference::InferenceError::Files(problem)) => Update::Undelivered { job, problem },
                Err(e) => Update::Failed { job, message: e.to_string() },
            }
        }
        Task::Export { image, spec, source, folder } => match repixel_image_io::write_export(&image, &spec, &source, &folder) {
            Ok(file) => Update::Exported {
                job,
                name: file.path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
                bytes: file.bytes,
                warnings: file.warnings,
            },
            Err(e) => Update::Failed { job, message: e.to_string() },
        },
    };
    send(update);
}

/// What removing dust and scratches did to a picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Dusted {
    /// How many pixels changed.
    pub pixels: u64,
    /// The first tile's seconds (with any preparing), and the mean of the others, when there were.
    pub first_tile_seconds: Option<f32>,
    pub tile_seconds: Option<f32>,
}

/// How a picture was colorized.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Colored {
    /// How strong its colours are, 0 to 1.
    pub strength: f32,
    /// The model's seconds, with any preparing.
    pub seconds: Option<f32>,
}

/// Each tile's seconds as a run goes, for the time left and the estimate of the next run.
struct Clock {
    timed: Vec<f32>,
    last: Instant,
}

impl Clock {
    fn start() -> Self {
        Clock { timed: Vec::new(), last: Instant::now() }
    }

    /// Notes that `done` tiles of `total` are done, and gives about how long the rest takes.
    fn tick(&mut self, expected: Option<Timing>, done: u32, total: u32) -> Option<f32> {
        if done as usize > self.timed.len() {
            self.timed.push(self.last.elapsed().as_secs_f32());
        }
        self.last = Instant::now();
        time_left(&self.timed, expected, done, total)
    }

    fn first(&self) -> Option<f32> {
        self.timed.first().copied()
    }

    /// The mean of the tiles after the first.
    fn mean(&self) -> Option<f32> {
        (self.timed.len() > 1).then(|| self.timed.iter().skip(1).sum::<f32>() / (self.timed.len() - 1) as f32)
    }
}

/// The task's picture as it is enhanced: turned first, then levelled, then only its crop. Everything after this sees that
/// picture as the source.
fn prepared(task: &EnhanceTask) -> Result<DisplayImage, String> {
    let source = repixel_image_io::load_display(&task.path, &task.limits).map_err(|e| e.to_string())?;
    let source = source.oriented(task.orientation).ok_or("the picture could not be turned")?;
    let source = source.straightened(task.straighten).ok_or("the picture could not be straightened")?;
    match task.crop {
        Some(region) => source.cropped(region).ok_or_else(|| format!("the crop ({region}) reaches past the picture ({})", source.dimensions)),
        None => Ok(source),
    }
}

/// Why a job ended without a result.
enum Stopped {
    Cancelled,
    Failed(String),
}

impl Stopped {
    fn update(self, job: JobId) -> Update {
        match self {
            Stopped::Cancelled => Update::Cancelled { job },
            Stopped::Failed(message) => Update::Failed { job, message },
        }
    }
}

/// A source with what was wrong with it put right, before anything else is done to it.
struct Restored {
    image: DisplayImage,
    /// The name of the model that did it, when one ran.
    model: Option<String>,
    dust: Option<Dusted>,
    color: Option<Colored>,
}

/// `source` without its dust and scratches, then colorized, each as `task` asks. Dust goes first, so that no speck is given
/// a colour; both at the source's size, so that nothing after them sharpens or enlarges what they put right.
fn restored(job: JobId, source: DisplayImage, task: &EnhanceTask, runners: &Runners, cancel: &AtomicBool, send: &dyn Fn(Update)) -> Result<Restored, Stopped> {
    use repixel_enhancement::EnhanceError;
    let mut out = Restored { image: source, model: None, dust: None, color: None };
    let runner_of = |runner: &Option<Arc<dyn TileRunner>>, what: &str| {
        let runner = runner.clone().ok_or_else(|| Stopped::Failed(format!("this build cannot {what}")))?;
        let model = runner.ready().map_err(Stopped::Failed)?;
        Ok((runner, model))
    };
    let stopped = |doing: &str, e: EnhanceError| match e {
        EnhanceError::Cancelled => Stopped::Cancelled,
        e => Stopped::Failed(format!("{doing}: {e}")),
    };
    let image = |of: &DisplayImage, rgba: Vec<u8>| {
        DisplayImage::from_rgba(of.dimensions, rgba).ok_or_else(|| Stopped::Failed("the result's pixels do not match its size".to_owned()))
    };
    if task.dust != DustRemoval::Off {
        let (runner, model) = runner_of(&runners.dust, "remove dust and scratches")?;
        let mut clock = Clock::start();
        let mut progress = |done: u32, total: u32| {
            let left = clock.tick(task.dust_expected, done, total);
            send(Update::Progress { job, done, total, left });
        };
        let picture = Picture { dimensions: out.image.dimensions, rgba: &out.image.rgba };
        let clean = repixel_enhancement::remove_dust(runner.as_ref(), picture, cancel, &mut progress).map_err(|e| stopped("removing dust and scratches", e))?;
        out.image = image(&out.image, clean.rgba)?;
        out.dust = Some(Dusted { pixels: clean.changed, first_tile_seconds: clock.first(), tile_seconds: clock.mean() });
        out.model = Some(model);
    }
    if let Some(strength) = task.color {
        let (runner, model) = runner_of(&runners.colorize, "colorize")?;
        let mut clock = Clock::start();
        let mut progress = |done: u32, total: u32| {
            let left = clock.tick(task.color_expected, done, total);
            send(Update::Progress { job, done, total, left });
        };
        let picture = Picture { dimensions: out.image.dimensions, rgba: &out.image.rgba };
        let rgba = repixel_enhancement::colorize(runner.as_ref(), picture, strength, cancel, &mut progress).map_err(|e| stopped("colorizing", e))?;
        out.image = image(&out.image, rgba)?;
        out.color = Some(Colored { strength, seconds: clock.first() });
        out.model = Some(model);
    }
    Ok(out)
}

/// Removes dust and scratches, colorizes, or both, and does nothing else: the picture keeps its size.
fn restore_only(job: JobId, image: ImageId, task: &EnhanceTask, runners: &Runners, cancel: &AtomicBool, send: &dyn Fn(Update)) -> Update {
    let started = Instant::now();
    let source = match prepared(task) {
        Ok(source) => source,
        Err(message) => return Update::Failed { job, message },
    };
    match restored(job, source, task, runners, cancel, send) {
        Ok(done) => Update::Enhanced {
            job,
            image,
            result: Arc::new(done.image),
            which: task.model,
            model: done.model.unwrap_or_default(),
            scale: 1,
            creativity: None,
            first_tile_seconds: None,
            tile_seconds: None,
            seconds: started.elapsed().as_secs_f32(),
            detail: 1,
            passes: 0,
            faces: 0,
            dust: done.dust,
            color: done.color,
            crop: task.crop,
            orientation: task.orientation,
            straighten: task.straighten,
        },
        Err(stopped) => stopped.update(job),
    }
}

fn enhance(job: JobId, image: ImageId, task: &EnhanceTask, runners: &Runners, cancel: &AtomicBool, send: &dyn Fn(Update)) -> Update {
    if !task.enlarge {
        return restore_only(job, image, task, runners, cancel, send);
    }
    let Some(model) = runners.upscalers.get(&task.model).map(|r| r.as_ref()) else {
        return Update::Failed { job, message: "this build has no upscaler installed".to_owned() };
    };
    // Every tile of this job carries its options (the General model's denoise strength, the fine-detail strength).
    let tuned = repixel_enhancement::WithOptions::new(model, repixel_enhancement::TileOptions { denoise: task.denoise, creativity: task.creativity });
    let runner: &dyn TileRunner = &tuned;
    let faces = match (task.faces, runners.faces.as_deref()) {
        (Some(strength), Some(restorer)) => Some((strength, restorer)),
        (Some(_), None) => return Update::Failed { job, message: "this build cannot restore faces".to_owned() },
        (None, _) => None,
    };
    let started = Instant::now();
    let source = match prepared(task) {
        Ok(source) => source,
        Err(message) => return Update::Failed { job, message },
    };
    let Restored { image: source, dust, color, .. } = match restored(job, source, task, runners, cancel, send) {
        Ok(done) => done,
        Err(stopped) => return stopped.update(job),
    };
    // Compression repaired first, at the source's size, when it is on; its tiles count before the enlarging ones.
    let repaired = match (task.repair, runners.repair.as_deref()) {
        (Some(strength), Some(repairer)) => {
            let mut progress = |done: u32, total: u32| send(Update::Progress { job, done, total, left: None });
            match repixel_enhancement::repair(repairer, Picture { dimensions: source.dimensions, rgba: &source.rgba }, strength, cancel, &mut progress) {
                Ok(rgba) => Some(rgba),
                Err(repixel_enhancement::EnhanceError::Cancelled) => return Update::Cancelled { job },
                Err(e) => return Update::Failed { job, message: format!("compression repair: {e}") },
            }
        }
        (Some(_), None) => return Update::Failed { job, message: "this build cannot repair compression".to_owned() },
        (None, _) => None,
    };
    let picture = Picture { dimensions: source.dimensions, rgba: repaired.as_deref().unwrap_or(&source.rgba) };
    let mut tiles = 0;
    let mut clock = Clock::start();
    let expected = task.expected;
    let mut progress = |done: u32, total: u32| {
        tiles = total;
        let left = clock.tick(expected, done, total);
        send(Update::Progress { job, done, total, left })
    };
    let result = repixel_enhancement::upscale(runner, picture, task.request, task.detail, cancel, &mut progress).and_then(|mut out| {
        // Sharpened before faces go back, so a restored face is not sharpened as well.
        repixel_enhancement::sharpen(&mut out.rgba, out.dimensions.width(), out.dimensions.height(), task.sharpen);
        let restored = match faces {
            // Faces count after the tiles, one unit each.
            Some((strength, restorer)) => {
                let mut progress = |done: u32, total: u32| send(Update::Progress { job, done: tiles + done, total: tiles + total, left: None });
                // The fine-detail model would take minutes per face and could redraw it; restored faces are resampled
                // instead.
                let enlarger = (task.model != UpscaleModel::FineDetail).then_some(runner);
                repixel_enhancement::restore_faces(restorer, enlarger, picture, &mut out, strength, cancel, &mut progress)?
            }
            None => 0,
        };
        Ok((out, restored))
    });
    match result {
        Ok((out, faces)) => match DisplayImage::from_rgba(out.dimensions, out.rgba) {
            Some(result) => Update::Enhanced {
                job,
                image,
                result: Arc::new(result),
                which: task.model,
                scale: out.plan.native.get(),
                creativity: task.creativity,
                first_tile_seconds: clock.first(),
                tile_seconds: clock.mean(),
                model: out.model,
                seconds: started.elapsed().as_secs_f32(),
                detail: out.detail,
                passes: out.passes,
                faces,
                dust,
                color,
                crop: task.crop,
                orientation: task.orientation,
                straighten: task.straighten,
            },
            None => Update::Failed { job, message: "the result's pixels do not match its size".to_owned() },
        },
        Err(repixel_enhancement::EnhanceError::Cancelled) => Update::Cancelled { job },
        Err(e) => Update::Failed { job, message: e.to_string() },
    }
}

/// About how many seconds `total - done` tiles have left: the mean of the tiles timed so far after the first (which
/// carries the preparing), or else the expected time, plus the expected preparing while no tile is done.
fn time_left(timed: &[f32], expected: Option<Timing>, done: u32, total: u32) -> Option<f32> {
    let tile = match timed.get(1..) {
        Some(after) if !after.is_empty() => after.iter().sum::<f32>() / after.len() as f32,
        _ => expected?.tile,
    };
    let setup = if done == 0 { expected.map_or(0.0, |t| t.setup) } else { 0.0 };
    Some(total.saturating_sub(done) as f32 * tile + setup)
}

#[cfg(test)]
mod tests {
    use super::*;
    use repixel_core::{Dimensions, ExportSpec};

    fn work(job: u64, export: bool) -> Work {
        let task = if export {
            let image = DisplayImage::from_rgba(Dimensions::new(1, 1).unwrap(), vec![0; 4]).map(Arc::new);
            Task::Export { image: image.unwrap(), spec: ExportSpec::default(), source: PathBuf::from("a.png"), folder: PathBuf::from(".") }
        } else {
            Task::Enhance(EnhanceTask {
                path: PathBuf::from("a.png"),
                request: ScaleRequest::default(),
                detail: repixel_core::SourceDetail::Full,
                model: UpscaleModel::General,
                limits: ImportLimits::default(),
                faces: None,
                sharpen: 0.0,
                denoise: None,
                creativity: None,
                expected: None,
                repair: None,
                dust: DustRemoval::Off,
                dust_expected: None,
                color: None,
                color_expected: None,
                enlarge: true,
                crop: None,
                orientation: repixel_core::Orientation::default(),
                straighten: repixel_core::Straighten::default(),
            })
        };
        Work { job: JobId::new(job), image: Some(ImageId::new(1)), task, cancel: Arc::new(AtomicBool::new(false)) }
    }

    #[test]
    fn exports_go_before_waiting_enhancements() {
        let queue = Queue::default();
        {
            let mut pending = queue.lock();
            pending.enhances.extend([work(1, false), work(2, false)]);
            pending.exports.push_back(work(3, true));
            pending.closed = true;
        }
        let order: Vec<u64> = std::iter::from_fn(|| queue.next()).map(|w| w.job.get()).collect();
        assert_eq!(order, [3, 1, 2]);
    }

    #[test]
    fn the_time_left_counts_the_preparing_first_then_follows_the_tiles_measured() {
        let typical = Some(Timing { setup: 60.0, tile: 40.0 });
        let start = time_left(&[], typical, 0, 4);
        let after_one = time_left(&[100.0], typical, 1, 4);
        assert!(start > after_one, "the preparing counts only before the first tile");
        // Measured tiles faster than the typical one: the next estimate follows them, not the first tile's preparing.
        let measured = time_left(&[100.0, 20.0], typical, 2, 4);
        assert!(measured < time_left(&[], typical, 2, 4), "measured tiles replace the typical time");
        assert_eq!(time_left(&[1.0, 1.0], typical, 4, 4), Some(0.0));
        assert_eq!(time_left(&[1.0], None, 1, 4), None, "unknown until a second tile is timed");
    }
}
