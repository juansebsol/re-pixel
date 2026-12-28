//! Downloading a tool's files from their publishers: what a download fetches and on what terms, fetching each file
//! once any terms are accepted, checking it against its published size and SHA-256, and installing it.
//!
//! The files, their addresses, sizes and fingerprints are the tools' descriptions in [`crate::feature`]; the fetch
//! is the shared client's downloader. RePixel ships no model.

use crate::feature::{
    FACE_FILE, art_feature, dust_feature, face_feature, fine_detail_feature, fine_detail_files, fine_detail_q8_file, photo_fast_feature, photo_feature,
    repair_feature, text_feature, upscale_feature, web_photo_feature,
};
use crate::room::{Computer, Large, free_disk};
use crate::{Inference, InferenceError, WEIGHTS_FOLDER, chosen, reach};
use craft_ai_client::{ModelDownloadConfig, ModelDownloader, SetupPhase};
use craft_ai_core::{AiError, ErrorKind};
use craft_ai_features::ModelFile;
use repixel_core::{DownloadProblem, DownloadReason, FineDetailVersion, UpscaleModel, WantedFile};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

/// What RePixel can download from its publishers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Downloadable {
    /// One of the upscale models.
    Upscaler(UpscaleModel),
    /// The face restorer with its face finder.
    Faces,
    /// The compression-repair model.
    Repair,
    /// The model that removes dust and scratches, and colorizes.
    Dust,
}

/// The terms one file comes with, as its publisher states them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Terms {
    /// The file's name.
    pub file: String,
    /// Its size in bytes.
    pub bytes: u64,
    /// Where it comes from (the site, never more of the address than the person needs).
    pub host: String,
    /// The licence's name, as the publisher states it (or that none is stated).
    pub licence: String,
    /// Where to read it.
    pub url: Option<String>,
    /// What the person should know that the name does not say.
    pub note: Option<String>,
    /// Whether the person must accept these terms before the file is downloaded.
    pub accept_required: bool,
}

/// What a download fetches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Download {
    /// Each file and its terms.
    pub files: Vec<Terms>,
    /// The bytes to fetch in all.
    pub bytes: u64,
    /// What the model is.
    pub facts: crate::ModelFacts,
}

impl Download {
    /// Whether any file's terms must be accepted before the download.
    pub fn needs_acceptance(&self) -> bool {
        self.files.iter().any(|f| f.accept_required)
    }
}

/// What a download installed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Downloaded {
    /// The model's name for people.
    pub model: String,
    /// Whether its tool now uses it (false when another model was already chosen, which is left alone).
    pub bound: bool,
}

/// The site a download address names.
fn host(url: &str) -> String {
    url.split_once("://").map_or(url, |(_, rest)| rest).split('/').next().unwrap_or_default().to_owned()
}

/// `file` as a person gets it by hand: its publisher's name for it, its size and where it is.
pub(crate) fn wanted(file: &ModelFile) -> WantedFile {
    let address = file.source.url();
    let name = address.rsplit('/').next().filter(|n| !n.is_empty()).unwrap_or(&file.filename).to_owned();
    WantedFile { file: name, bytes: file.size_bytes, site: host(&address), address }
}

/// Why `file` was not fetched, from the downloader's `error`: a cause the person can do something about, with the
/// files still `missing`, or the error as it is (a full disk, a folder that cannot be written).
fn unfetched(error: &AiError, file: &ModelFile, missing: Vec<WantedFile>) -> InferenceError {
    let address = file.source.url();
    let (reason, site) = match error.kind {
        // The downloader does not say which obstacle it met; with none left, the transfer broke off.
        ErrorKind::Network => reach::obstacle(&address, false).unwrap_or_else(|| (DownloadReason::Interrupted, host(&address))),
        ErrorKind::Provider | ErrorKind::Auth | ErrorKind::RateLimited => (DownloadReason::NotServed, host(&address)),
        _ => return InferenceError::Install(format!("{}: {error}", file.filename)),
    };
    InferenceError::Files(DownloadProblem { reason, site: Some(site), files: missing })
}

/// Where the files of an install come from.
enum Supply<'a> {
    /// Their publishers.
    Publishers(ModelDownloader),
    /// Files the person downloaded themselves.
    Chosen(&'a [PathBuf]),
}

/// The files `what` downloads, from its tool's description.
pub(crate) fn files(what: Downloadable) -> Result<Vec<ModelFile>, InferenceError> {
    let feature = match what {
        Downloadable::Upscaler(UpscaleModel::General) => upscale_feature(),
        Downloadable::Upscaler(UpscaleModel::Photo) => photo_feature(),
        Downloadable::Upscaler(UpscaleModel::PhotoFast) => photo_fast_feature(),
        Downloadable::Upscaler(UpscaleModel::WebPhoto) => web_photo_feature(),
        Downloadable::Upscaler(UpscaleModel::Art) => art_feature(),
        Downloadable::Upscaler(UpscaleModel::Text) => text_feature(),
        // Its transformer, configuration and VAE; the transformer is then converted to RePixel's 8-bit file.
        Downloadable::Upscaler(UpscaleModel::FineDetail) => fine_detail_feature(FineDetailVersion::Full),
        Downloadable::Upscaler(UpscaleModel::FineDetailLight) => fine_detail_feature(FineDetailVersion::Light),
        Downloadable::Faces => face_feature(),
        Downloadable::Repair => repair_feature(),
        Downloadable::Dust => dust_feature(),
    }
    .map_err(InferenceError::Setup)?;
    feature.locals.into_iter().next().map(|l| l.models).ok_or_else(|| InferenceError::Setup(format!("the {} tool lists no files", feature.id)))
}

/// What downloading `what` fetches, and on what terms.
pub fn download_terms(what: Downloadable) -> Result<Download, InferenceError> {
    let files = files(what)?;
    let bytes = files.iter().map(|f| f.size_bytes).sum();
    let files = files
        .into_iter()
        .map(|f| Terms {
            host: host(&f.source.url()),
            file: f.filename,
            bytes: f.size_bytes,
            licence: f.licence.name,
            url: f.licence.url,
            note: f.licence.note,
            accept_required: f.licence.accept_required,
        })
        .collect();
    Ok(Download { files, bytes, facts: crate::model_facts(what) })
}

/// What installing `what` needs of this computer where the models folder is not known: every file fetched, and the
/// free disk not read. [`Inference::download_room`] knows the folder.
pub fn download_room(what: Downloadable) -> Result<Option<crate::Room>, InferenceError> {
    if large(what).is_none() {
        return Ok(None);
    }
    room_in(what, None, &Computer::this_one(None), None, None)
}

/// [`download_room`] for the models folder `models` when known: the files already there are not counted, and the free
/// disk is read where it is.
fn room_in(
    what: Downloadable,
    models: Option<&Path>,
    computer: &Computer,
    verified: Option<bool>,
    free: Option<u64>,
) -> Result<Option<crate::Room>, InferenceError> {
    let Some(large) = large(what) else { return Ok(None) };
    // Sizes only, so asking is quick: the download itself checks every file's SHA-256.
    let there =
        |file: &ModelFile| models.is_some_and(|m| std::fs::metadata(m.join(&file.folder).join(&file.filename)).is_ok_and(|f| f.len() == file.size_bytes));
    let writes = install_bytes(what, verified, there)?;
    let mut room = large.room(computer, free, writes);
    room.folder = models.map(Path::to_path_buf);
    Ok(Some(room))
}

fn install_bytes(what: Downloadable, verified: Option<bool>, there: impl Fn(&ModelFile) -> bool) -> Result<u64, InferenceError> {
    // Fine detail's transformer is converted as well as fetched, unless it was before.
    let q8 = fine_detail_version(what).map(fine_detail_q8_file);
    let converted = verified.unwrap_or_else(|| q8.as_ref().is_some_and(&there));
    let fetched = |f: &&ModelFile| !(converted && is_the_original(what, f)) && !there(f);
    Ok(files(what)?.iter().filter(fetched).map(|f| f.size_bytes).sum::<u64>() + q8.filter(|_| !converted).map_or(0, |f| f.size_bytes))
}

/// The rules `what` must meet on this computer, for a model that has any.
fn large(what: Downloadable) -> Option<Large> {
    match what {
        Downloadable::Upscaler(model) => Large::of(model),
        Downloadable::Dust => Some(Large::Dust),
        Downloadable::Faces | Downloadable::Repair => None,
    }
}

/// The version of Fine detail `what` downloads, if it does.
fn fine_detail_version(what: Downloadable) -> Option<FineDetailVersion> {
    match what {
        Downloadable::Upscaler(model) => FineDetailVersion::of(model),
        _ => None,
    }
}

/// Whether `file` is the publisher's transformer that installing `what` converts, and then neither needs nor keeps.
fn is_the_original(what: Downloadable, file: &ModelFile) -> bool {
    fine_detail_version(what).is_some_and(|v| file.filename == fine_detail_files(v).transformer_file())
}

/// The upscale model whose download fetches the file at `path` as its main file (the same size and SHA-256), if any.
pub(crate) fn pinned_upscaler(path: &Path) -> Option<UpscaleModel> {
    let len = std::fs::metadata(path).ok()?.len();
    let mut digest = None;
    for model in UpscaleModel::EVERY {
        // The first file is the model; any after it (the General model's weak-denoise sibling) go with it.
        if let Some(file) = files(Downloadable::Upscaler(model)).ok()?.into_iter().next() {
            if file.size_bytes != len {
                continue;
            }
            if digest.is_none() {
                digest = sha256(path).ok();
            }
            if digest.as_deref() == Some(file.sha256.as_str()) {
                return Some(model);
            }
        }
    }
    None
}

/// The SHA-256 of the file at `path`, lowercase hex.
fn sha256(path: &Path) -> Result<String, InferenceError> {
    let mut file = std::fs::File::open(path).map_err(|e| InferenceError::Install(format!("{} could not be read: {}", file_name(path), e.kind())))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buffer).map_err(|e| InferenceError::Install(format!("{} could not be read: {}", file_name(path), e.kind())))?;
        if n == 0 {
            break;
        }
        hasher.update(buffer.get(..n).unwrap_or_default());
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

pub(crate) fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

/// Checks `path` against `file`'s size and SHA-256.
pub(crate) fn check(path: &Path, file: &ModelFile) -> Result<(), InferenceError> {
    let len = std::fs::metadata(path).map_err(|_| InferenceError::Install(format!("{} is missing", file.filename)))?.len();
    if len != file.size_bytes {
        return Err(InferenceError::Install(format!("{} is {len} bytes, not the {} its publisher released", file.filename, file.size_bytes)));
    }
    if sha256(path)? != file.sha256 {
        return Err(InferenceError::Install(format!("{} is not the file its publisher released (its fingerprint differs)", file.filename)));
    }
    Ok(())
}

impl Inference {
    /// What installing `what` needs of this computer, for a model that needs more than room for its files (Fine detail,
    /// the dust model): free disk, on the disk of the folder models go into now, memory and, on a PC, its graphics
    /// card's. `None` for the others. Refused, with the reason, while a chosen folder is missing.
    pub fn download_room(&self, what: Downloadable) -> Result<Option<crate::Room>, InferenceError> {
        if large(what).is_none() {
            return Ok(None);
        }
        self.download_room_on(what, &Computer::this_one(Some(&self.default_models)), free_disk)
    }

    fn download_room_on(
        &self,
        what: Downloadable,
        computer: &Computer,
        available: impl FnOnce(&Path) -> Option<u64>,
    ) -> Result<Option<crate::Room>, InferenceError> {
        let now = self.models_folder()?;
        if now.missing {
            let mut room = room_in(what, None, computer, None, None)?;
            if let Some(room) = room.as_mut() {
                room.folder = Some(now.folder);
                room.refusal = Some(crate::folder::MISSING.to_owned());
                room.unread_card = None;
            }
            return Ok(room);
        }
        room_in(what, Some(&now.folder), computer, None, available(&now.folder))
    }

    /// Reclaim abandoned imports in the model's folder before the desktop checks available space.
    pub fn recover_imports(&self, what: Downloadable) -> Result<(), InferenceError> {
        let models = self.models_for_writing()?;
        if let Some(file) = files(what)?.first() {
            chosen::clear_interrupted(&models.join(&file.folder), &[])?;
        }
        Ok(())
    }

    /// Confirm unreadable VRAM for Fine detail.
    pub fn accept_unread_card(&self) -> Result<(), InferenceError> {
        self.accept_unread_card_for(Downloadable::Upscaler(UpscaleModel::FineDetail))
    }

    /// Only remember a confirmation when it clears the last obstacle to this download.
    pub fn accept_unread_card_for(&self, what: Downloadable) -> Result<(), InferenceError> {
        let missing = || InferenceError::Install("There is no unread graphics card to accept.".to_owned());
        let room = self.download_room(what)?.ok_or_else(missing)?;
        match room.unread_card {
            Some(crate::UnreadCard::Accepted) => return Ok(()),
            Some(crate::UnreadCard::MayAccept) => {}
            None => return Err(room.refusal.map(InferenceError::Install).unwrap_or_else(missing)),
        }
        let name = &room.card_here.ok_or_else(missing)?.name;
        crate::card::set_accepted_card(&self.default_models, Some(name))
            .map_err(|e| InferenceError::Install(format!("the acceptance could not be recorded: {}", e.kind())))
    }

    /// Whether `what` is a version of the fine-detail model and RePixel's 8-bit file is already in place and correct in the models
    /// folder `models`.
    fn fine_detail_converted(what: Downloadable, models: &Path) -> bool {
        fine_detail_version(what).map(fine_detail_q8_file).is_some_and(|q8| check(&models.join(&q8.folder).join(&q8.filename), &q8).is_ok())
    }

    /// Downloads `what`'s files from their publishers into the models folder, checks each against its size and
    /// SHA-256, and installs the model (as [`Inference::install_upscaler`] or [`Inference::install_faces_from`]).
    /// Refused unless `accepted` when a file's terms must be accepted (the face model's), while a chosen models folder
    /// is missing, and while the model is installed and in use from another folder ([`Inference::check_download`]).
    /// The folder is read once, here, and used to the end. Files already there and correct are not fetched again.
    /// `progress(done, total)` is in bytes over every file.
    pub fn download(&self, what: Downloadable, accepted: bool, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, u64)) -> Result<Downloaded, InferenceError> {
        self.install_from(&Supply::Publishers(ModelDownloader::new(ModelDownloadConfig::default())), what, accepted, cancel, progress)
    }

    /// Installs `what` from files the person downloaded themselves, as [`Inference::download`] does from the
    /// publishers, on the same terms and with the same checks. Each file is recognised by its size and SHA-256,
    /// whatever it is called, and copied; the person's own stays where it is. Files already in the models folder are
    /// not asked for again, and those found are kept there when others are still missing.
    pub fn install_files(
        &self,
        what: Downloadable,
        chosen: &[PathBuf],
        accepted: bool,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(u64, u64),
    ) -> Result<Downloaded, InferenceError> {
        self.install_from(&Supply::Chosen(chosen), what, accepted, cancel, progress)
    }

    fn install_from(
        &self,
        supply: &Supply<'_>,
        what: Downloadable,
        accepted: bool,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(u64, u64),
    ) -> Result<Downloaded, InferenceError> {
        let files = files(what)?;
        if files.iter().any(|f| f.licence.accept_required) && !accepted {
            return Err(InferenceError::Install("accept the model's terms before downloading it".to_owned()));
        }
        let models = self.models_for_writing()?;
        self.refuse_second_copy(what, &models)?;
        let paths = match supply {
            Supply::Chosen(paths) => *paths,
            Supply::Publishers(_) => &[],
        };
        // An unrelated copy may be read-only. Check the space left after recovery.
        if let Some(file) = files.first()
            && let Err(error) = chosen::clear_interrupted(&models.join(&file.folder), paths)
        {
            log::warn!("Import cleanup incomplete: {error}");
        }
        // A damaged 8-bit file can still have the expected size. Budget for its replacement before fetching anything.
        let converted = Inference::fine_detail_converted(what, &models);
        if large(what).is_some()
            && let Some(refusal) = room_in(what, Some(&models), &Computer::this_one(Some(&self.default_models)), Some(converted), free_disk(&models))?
                .and_then(|room| room.refusal)
        {
            return Err(InferenceError::Install(refusal));
        }
        // Fine detail: once RePixel's 8-bit file is in place the publisher's original is not needed (nor kept) again.
        let skip = |file: &ModelFile| converted && is_the_original(what, file);
        let total: u64 = files.iter().filter(|f| !skip(f)).map(|f| f.size_bytes).sum();
        let mut before = 0u64;
        let mut first = None;
        let mut missing = Vec::new();
        for (at, file) in files.iter().enumerate() {
            let folder = models.join(&file.folder);
            std::fs::create_dir_all(&folder).map_err(|e| InferenceError::Install(format!("the models folder could not be made: {}", e.kind())))?;
            let path = folder.join(&file.filename);
            if !skip(file) && check(&path, file).is_err() {
                let mut report = |done: u64| progress(before + done.min(file.size_bytes), total);
                match supply {
                    Supply::Publishers(downloader) => {
                        // A wrong file of the right size would be taken as it is; it goes first.
                        if path.is_file() {
                            std::fs::remove_file(&path)
                                .map_err(|e| InferenceError::Install(format!("{} could not be replaced: {}", file.filename, e.kind())))?;
                        }
                        let mut report = |p: craft_ai_client::SetupProgress| {
                            if p.phase == SetupPhase::Downloading {
                                report(p.done);
                            }
                        };
                        downloader.fetch(file, &folder, None, cancel, &mut report).map_err(|e| {
                            let there = |f: &ModelFile| std::fs::metadata(models.join(&f.folder).join(&f.filename)).is_ok_and(|m| m.len() == f.size_bytes);
                            unfetched(&e, file, files.iter().skip(at).filter(|f| !skip(f) && !there(f)).map(wanted).collect())
                        })?;
                    }
                    Supply::Chosen(chosen) => {
                        // The old file stays in place until the temporary copy passes verification.
                        let reserve = if large(what).is_some() { crate::room::DISK_MARGIN } else { 0 };
                        let available = free_disk(&folder).map(|free| free.saturating_sub(reserve));
                        if !chosen::bring(chosen, file, &path, available, cancel, &mut report)? {
                            missing.push(file);
                            continue;
                        }
                    }
                }
                check(&path, file)?;
            }
            if !skip(file) {
                before += file.size_bytes;
            }
            progress(before, total);
            first.get_or_insert(path);
        }
        if let (Supply::Chosen(chosen), false) = (supply, missing.is_empty()) {
            let found: Vec<&ModelFile> = files.iter().filter(|f| !missing.contains(f)).collect();
            let reason = if chosen::has_one_of(chosen, &found) { DownloadReason::FileMissing } else { DownloadReason::WrongFile };
            return Err(InferenceError::Files(DownloadProblem { reason, site: None, files: missing.into_iter().map(wanted).collect() }));
        }
        let first = first.ok_or_else(|| InferenceError::Setup("the download lists no files".to_owned()))?;
        match what {
            Downloadable::Faces => {
                let face = first.with_file_name(FACE_FILE);
                self.install_faces_in(&face, &models).map(|i| Downloaded { model: i.model, bound: i.bound })
            }
            // Refused before anything is fetched on a computer with too little memory or disk (above).
            Downloadable::Upscaler(model) if model.is_fine_detail() => {
                self.install_fine_detail_in(FineDetailVersion::of(model).unwrap_or_default(), &first, true, &models)
            }
            Downloadable::Upscaler(_) => self.install_upscaler_in(&first, &models).map(|i| Downloaded { model: i.model, bound: i.bound }),
            Downloadable::Repair => self.install_repair_in(&first, &models),
            Downloadable::Dust => self.install_dust_in(&models.join(WEIGHTS_FOLDER)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_distinguishes_absent_copies_from_a_failed_cleanup_or_disconnected_drive() {
        let dir = tempfile::tempdir().unwrap();
        let inference = Inference::with_store(dir.path().join("ai/connections.json")).unwrap();
        let drive = dir.path().join("drive");
        inference.set_models_folder(&drive).unwrap();
        let recover = || inference.recover_imports(Downloadable::Upscaler(UpscaleModel::FineDetail));
        recover().unwrap();
        let stage = drive.join(WEIGHTS_FOLDER).join(".repixel-import-0123456789ab");
        std::fs::create_dir_all(&stage).unwrap();
        recover().unwrap();
        // A nonempty directory cannot be removed, even when tests run as root.
        let other = stage.join("keep");
        std::fs::write(&other, b"unrelated").unwrap();
        std::fs::write(stage.join("weights.part"), b"partial").unwrap();
        assert!(recover().is_err());
        assert_eq!(std::fs::read(&other).unwrap(), b"unrelated");
        std::fs::rename(&drive, dir.path().join("disconnected")).unwrap();
        assert!(recover().is_err());
        assert!(!drive.exists());
    }

    #[test]
    fn recovery_visits_every_copy_even_when_a_directory_cannot_be_removed() {
        let dir = tempfile::tempdir().unwrap();
        let inference = Inference::with_store(dir.path().join("ai/connections.json")).unwrap();
        let folder = inference.models_folder().unwrap().folder.join(WEIGHTS_FOLDER);
        let stages = ["0123456789ab", "0123456789cd"].map(|id| folder.join(format!(".repixel-import-{id}")));
        // Both directories fail removal so the test is independent of directory order.
        for stage in &stages {
            std::fs::create_dir_all(stage).unwrap();
            std::fs::write(stage.join("keep"), b"unrelated").unwrap();
            std::fs::write(stage.join("weights.part"), b"partial").unwrap();
        }
        assert!(inference.recover_imports(Downloadable::Dust).is_err());
        for stage in stages {
            assert!(!stage.join("weights.part").exists());
            assert_eq!(std::fs::read(stage.join("keep")).unwrap(), b"unrelated");
        }
    }

    #[test]
    fn an_unrelated_cleanup_failure_still_allows_copying_and_verifying_a_model() {
        let dir = tempfile::tempdir().unwrap();
        let inference = Inference::with_store(dir.path().join("ai/connections.json")).unwrap();
        let folder = inference.models_folder().unwrap().folder.join(WEIGHTS_FOLDER);
        let stage = folder.join(".repixel-import-0123456789ab");
        std::fs::create_dir_all(&stage).unwrap();
        std::fs::write(stage.join("keep"), b"unrelated").unwrap();
        std::fs::write(stage.join("weights.part"), b"partial").unwrap();
        let source = dir.path().join("download");
        std::fs::File::create(&source).unwrap().set_len(crate::SOURCE_BYTES).unwrap();
        let mut copied = 0;
        let result =
            inference.install_files(Downloadable::Upscaler(UpscaleModel::General), &[source], false, &AtomicBool::new(false), &mut |done, _| copied = done);
        assert!(copied > 0);
        assert!(matches!(result, Err(InferenceError::Files(problem)) if problem.reason == DownloadReason::WrongFile));
        assert!(!folder.join(crate::SOURCE_FILE).exists());
    }

    #[test]
    fn the_download_dialog_recovers_space_before_deciding_if_a_retry_fits() {
        let dir = tempfile::tempdir().unwrap();
        let inference = Inference::with_store(dir.path().join("ai/connections.json")).unwrap();
        let models = inference.models_folder().unwrap().folder;
        let stage = models.join(WEIGHTS_FOLDER).join(".repixel-import-0123456789ab");
        std::fs::create_dir_all(&stage).unwrap();
        let partial = stage.join("weights.part");
        std::fs::write(&partial, b"x").unwrap();
        let what = Downloadable::Upscaler(UpscaleModel::FineDetail);
        let computer = Computer { system: crate::room::System::Mac, memory: Some(32 << 30), buffer: None, card: None, card_accepted: false };
        let needed = install_bytes(what, None, |_| false).unwrap() + crate::room::DISK_MARGIN;
        let available = |_: &Path| Some(needed - u64::from(partial.exists()));
        assert!(inference.download_room_on(what, &computer, available).unwrap().unwrap().refusal.is_some());
        assert!(partial.exists());
        inference.recover_imports(what).unwrap();
        let room = inference.download_room_on(what, &computer, available).unwrap().unwrap();
        assert!(room.refusal.is_none(), "{room:?}");
        assert!(!stage.exists());
    }

    #[test]
    fn a_failed_conversion_check_budgets_for_both_transformers() {
        let what = Downloadable::Upscaler(UpscaleModel::FineDetail);
        let q8 = fine_detail_q8_file(FineDetailVersion::Full);
        let disk = |verified| install_bytes(what, verified, |f| f.filename == q8.filename).unwrap();
        let original = files(what).unwrap().into_iter().find(|f| is_the_original(what, f)).unwrap();
        assert_eq!(disk(Some(false)), disk(None) + original.size_bytes + q8.size_bytes);
    }

    #[test]
    fn every_model_has_its_publishers_files_and_only_the_face_model_asks_for_terms() {
        for what in UpscaleModel::EVERY.map(Downloadable::Upscaler).into_iter().chain([Downloadable::Faces, Downloadable::Repair, Downloadable::Dust]) {
            let download = download_terms(what).unwrap();
            assert!(!download.files.is_empty() && download.bytes > 0, "{what:?} fetches something");
            assert!(download.files.iter().all(|f| !f.host.is_empty() && !f.host.contains('/')), "{what:?} names only the site");
            assert_eq!(download.needs_acceptance(), what == Downloadable::Faces, "{what:?}");
        }
    }

    #[test]
    fn only_a_failure_of_the_connection_or_the_site_names_the_files_to_get_by_hand() {
        let general = files(Downloadable::Upscaler(UpscaleModel::General)).unwrap();
        let told = |kind| unfetched(&AiError::new(kind, "why"), &general[0], general.iter().map(wanted).collect());
        let InferenceError::Files(problem) = told(ErrorKind::Provider) else { panic!("the site's failure") };
        assert_eq!((problem.reason, problem.site.as_deref(), problem.files.len()), (DownloadReason::NotServed, Some("github.com"), 2));
        assert!(matches!(told(ErrorKind::Internal), InferenceError::Install(_)), "a full disk is not a download to do by hand");
    }
}
