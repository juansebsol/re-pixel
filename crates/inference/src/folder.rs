//! Where models download and install to: the folder chosen for downloads in the shared AI store (in Preferences,
//! `repixel-cli models folder` or another Craft app), or the folder the shared layer suggests when none is chosen.
//! The choice is the shared store's, so every Craft app and the launcher use the same folder.
//!
//! A model already installed is never moved, copied or deleted when the folder changes: the store keeps each model's
//! file by its full path, so it keeps running from the folder it was installed in. RePixel refuses to put a second copy
//! of such a model into the new folder (docs/decisions/0008-choosing-the-models-folder.md).

use crate::download::Downloadable;
use crate::feature::{ART_WEIGHTS_FILE, FACE_WEIGHTS_FILE, PHOTO_FAST_WEIGHTS_FILE, PHOTO_FILE, REPAIR_FILE, TEXT_WEIGHTS_FILE, WEB_PHOTO_FILE, WEIGHTS_FILE};
use crate::{Inference, InferenceError};
use craft_ai_client::FolderDesk;
use craft_ai_core::Role;
use craft_ai_core::model_folders::FolderOrigin;
use craft_ai_native::shared::SharedStore;
use repixel_core::UpscaleModel;
use std::path::{Path, PathBuf};

/// Why a download or install waits: the chosen folder is not there. It names no path (errors carry none);
/// `models.folder` shows it.
pub(crate) const MISSING: &str = "The models folder chosen for downloads is not there now (is its drive connected?). Connect it, or choose another \
                       models folder.";

/// The name the shared layer gives the folder it suggests, used when RePixel adds it to the shared list.
const DEFAULT_LABEL: &str = "ArtCraft models";

/// Where models download and install to now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelsFolder {
    /// The folder new downloads and installs go into.
    pub folder: PathBuf,
    /// The folder they go into when none is chosen: the one the shared AI layer suggests.
    pub default: PathBuf,
    /// Whether `folder` was chosen in place of the default.
    pub chosen: bool,
    /// Whether the chosen folder is missing now (its drive not connected): downloads and installs wait for it.
    pub missing: bool,
}

/// A model RePixel runs from a folder other than the one models go into now. It stays there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstalledElsewhere {
    /// Which model it is.
    pub what: Downloadable,
    /// The file it runs from.
    pub file: PathBuf,
    /// That file's size in bytes.
    pub bytes: u64,
}

impl Inference {
    /// The shared store's list of model folders.
    fn folders(&self) -> FolderDesk {
        FolderDesk::new(SharedStore::new(&self.store))
    }

    /// The folder chosen for downloads in the shared store, if one is.
    fn chosen_folder(&self) -> Result<Option<PathBuf>, InferenceError> {
        let list = self.folders().list().map_err(|e| InferenceError::Setup(e.to_string()))?;
        Ok(list.into_iter().find(|f| f.default && f.origin == FolderOrigin::Chosen).map(|f| PathBuf::from(f.path)))
    }

    /// Where models download and install to now, read from the shared store each time (another Craft app may have
    /// changed it).
    pub fn models_folder(&self) -> Result<ModelsFolder, InferenceError> {
        let default = self.default_models.clone();
        Ok(match self.chosen_folder()?.filter(|f| !same_place(f, &default)) {
            Some(folder) => ModelsFolder { missing: !folder.is_dir(), folder, default, chosen: true },
            None => ModelsFolder { folder: default.clone(), default, chosen: false, missing: false },
        })
    }

    /// The folder a download or install writes into. Refused while a chosen folder is missing, so nothing is made in
    /// its place on another disk.
    pub(crate) fn models_for_writing(&self) -> Result<PathBuf, InferenceError> {
        let now = self.models_folder()?;
        if now.missing {
            return Err(InferenceError::Install(MISSING.to_owned()));
        }
        Ok(now.folder)
    }

    /// Makes `folder` the one models download and install to, for every Craft app (the shared store's choice). It is
    /// made when it is not there, and must take a file. Models already installed elsewhere stay where they are.
    pub fn set_models_folder(&self, folder: &Path) -> Result<(), InferenceError> {
        let setup = InferenceError::Setup;
        if !folder.is_absolute() {
            return Err(setup("give the folder's full path".to_owned()));
        }
        let folder = std::path::absolute(folder).map_err(|e| setup(format!("the folder could not be read: {}", e.kind())))?;
        if same_place(&folder, &self.default_models) {
            return self.use_default_models_folder();
        }
        std::fs::create_dir_all(&folder).map_err(|e| setup(format!("the folder could not be made: {}", e.kind())))?;
        takes_files(&folder)?;
        let desk = self.folders();
        let listed = desk.list().map_err(|e| setup(e.to_string()))?.into_iter().find(|f| same_place(Path::new(&f.path), &folder));
        let id = match listed {
            Some(f) if f.origin != FolderOrigin::Chosen => {
                return Err(setup("that folder belongs to another program, which RePixel only reads from; choose another".to_owned()));
            }
            Some(f) => f.id,
            None => desk.add_new(&folder, None).map_err(|e| setup(e.to_string()))?.folder.id,
        };
        desk.set_default(&id).map_err(|e| setup(e.to_string()))
    }

    /// Makes the suggested folder the one models download and install to again. Writes nothing when it already is.
    /// A folder chosen before stays in the shared list, its files untouched.
    pub fn use_default_models_folder(&self) -> Result<(), InferenceError> {
        let setup = InferenceError::Setup;
        let default = self.default_models.clone();
        if self.chosen_folder()?.is_none_or(|f| same_place(&f, &default)) {
            return Ok(());
        }
        let desk = self.folders();
        let listed = desk.list().map_err(|e| setup(e.to_string()))?.into_iter().find(|f| same_place(Path::new(&f.path), &default));
        let id = match listed {
            Some(f) => f.id,
            None => desk.add_new(&default, Some(DEFAULT_LABEL)).map_err(|e| setup(e.to_string()))?.folder.id,
        };
        desk.set_default(&id).map_err(|e| setup(e.to_string()))
    }

    /// The models RePixel runs from a folder other than the one models go into now.
    pub fn installed_elsewhere(&self) -> Result<Vec<InstalledElsewhere>, InferenceError> {
        let folder = self.models_folder()?.folder;
        Ok(self
            .tools()
            .into_iter()
            .filter_map(|(what, role, _)| {
                let file = self.running_file(role)?;
                let beside = (what == Downloadable::Dust).then(|| file.with_file_name(repixel_upscale_diffusion::KLEIN_FILE));
                let bytes = std::iter::once(&file).chain(&beside).filter_map(|f| std::fs::metadata(f).ok()).map(|m| m.len()).sum();
                (!inside(&file, &folder)).then_some(InstalledElsewhere { what, file, bytes })
            })
            .collect())
    }

    /// Refuses putting `what` into the models folder `models` while RePixel's own copy of it is installed and in use in
    /// another models folder (the default one, or one in the shared list: a folder chosen before), so a model is never
    /// kept twice without the person deciding it. A file kept anywhere else (the person's own) is not RePixel's copy.
    pub(crate) fn refuse_second_copy(&self, what: Downloadable, models: &Path) -> Result<(), InferenceError> {
        let Some((_, role, name)) = self.tools().into_iter().find(|(w, ..)| *w == what) else { return Ok(()) };
        let in_another = |file: &Path| !inside(file, models) && self.models_folders().iter().any(|folder| inside(file, folder));
        match self.running_file(role) {
            Some(file) if file.file_name().is_some_and(|n| n == name) && in_another(&file) => Err(InferenceError::Install(format!(
                "{} is already installed in another models folder, and RePixel keeps using it from there. To have it in this folder \
                 instead, delete it from the other folder first (the models folder setting lists where it is), then download it again.",
                model_name(what)
            ))),
            _ => Ok(()),
        }
    }

    /// Every models folder RePixel knows: the default one and those in the shared list.
    fn models_folders(&self) -> Vec<PathBuf> {
        let listed = self.folders().list().unwrap_or_default().into_iter().map(|f| PathBuf::from(f.path));
        std::iter::once(self.default_models.clone()).chain(listed).collect()
    }

    /// Refuses a download of `what` before it starts: the chosen folder is missing, or the model is in use from
    /// another folder. The download checks again when it runs.
    pub fn check_download(&self, what: Downloadable) -> Result<(), InferenceError> {
        let models = self.models_for_writing()?;
        self.refuse_second_copy(what, &models)
    }

    /// Each of RePixel's tools: what downloads it, its role, and the file its install writes into the models folder.
    fn tools(&self) -> [(Downloadable, &Role, &'static str); 10] {
        [
            (Downloadable::Upscaler(UpscaleModel::General), &self.upscale, WEIGHTS_FILE),
            (Downloadable::Upscaler(UpscaleModel::Photo), &self.photo, PHOTO_FILE),
            (Downloadable::Upscaler(UpscaleModel::PhotoFast), &self.photo_fast, PHOTO_FAST_WEIGHTS_FILE),
            (Downloadable::Upscaler(UpscaleModel::WebPhoto), &self.web_photo, WEB_PHOTO_FILE),
            (Downloadable::Upscaler(UpscaleModel::Art), &self.art, ART_WEIGHTS_FILE),
            (Downloadable::Upscaler(UpscaleModel::Text), &self.text, TEXT_WEIGHTS_FILE),
            (Downloadable::Upscaler(UpscaleModel::FineDetail), &self.fine_detail, repixel_upscale_diffusion::QUANTIZED_FILE),
            (Downloadable::Repair, &self.repair, REPAIR_FILE),
            (Downloadable::Dust, &self.dust, repixel_upscale_diffusion::KLEIN_VAE_FILE),
            (Downloadable::Faces, &self.faces, FACE_WEIGHTS_FILE),
        ]
    }

    /// The file `role`'s chosen route runs from, when it is there.
    pub(crate) fn running_file(&self, role: &Role) -> Option<PathBuf> {
        self.client.local_route_for(role).ok().flatten()?.file.map(PathBuf::from).filter(|f| f.is_file())
    }
}

/// A model's name, to begin a sentence.
fn model_name(what: Downloadable) -> &'static str {
    match what {
        Downloadable::Upscaler(model) => model.label(),
        Downloadable::Faces => "The face model",
        Downloadable::Repair => "The compression-repair model",
        Downloadable::Dust => "The dust and color model",
    }
}

/// Checks that a file can be made in `folder`, with a file of its own that is removed again.
fn takes_files(folder: &Path) -> Result<(), InferenceError> {
    let probe = folder.join(format!(".repixel-write-check-{}", std::process::id()));
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
        .map_err(|e| InferenceError::Setup(format!("RePixel cannot write in that folder: {}", e.kind())))?;
    std::fs::remove_file(&probe).map_err(|e| InferenceError::Setup(format!("RePixel cannot tidy up in that folder: {}", e.kind())))
}

/// `path` as places are compared: the deepest folder of it that exists resolved (links, `..`, a Mac's `/var` that is
/// `/private/var`) and the rest kept as given, in one case where the file system ignores case (macOS and Windows; on
/// Linux `/Models` and `/models` are two folders). Windows' `\\?\` prefix for a resolved path goes, so a folder that
/// exists and one that does not yet still meet.
fn place(path: &Path) -> PathBuf {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut rest = Vec::new();
    let mut base = absolute.as_path();
    let resolved = loop {
        if let Ok(resolved) = std::fs::canonicalize(base) {
            break resolved;
        }
        match (base.parent(), base.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_owned());
                base = parent;
            }
            _ => break base.to_path_buf(),
        }
    };
    let resolved = rest.iter().rev().fold(resolved, |path, name| path.join(name));
    let text = resolved.to_string_lossy();
    let text = text.strip_prefix(r"\\?\").unwrap_or(&text);
    PathBuf::from(if cfg!(any(windows, target_os = "macos")) { text.to_lowercase() } else { text.to_owned() })
}

/// Whether `a` and `b` are the same folder.
pub(crate) fn same_place(a: &Path, b: &Path) -> bool {
    place(a) == place(b)
}

/// Whether `file` is in `folder` or one of its subfolders.
pub(crate) fn inside(file: &Path, folder: &Path) -> bool {
    place(file).starts_with(place(folder))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(dir: &Path) -> Inference {
        Inference::with_store(dir.join("ai").join("connections.json")).unwrap()
    }

    /// A chosen folder is where models go, for every client over the same shared store; going back to the default
    /// brings the suggested folder back, and the folder chosen before keeps its files.
    #[test]
    fn a_chosen_folder_is_shared_and_the_default_comes_back() {
        let dir = tempfile::tempdir().unwrap();
        let inference = store(dir.path());
        let first = inference.models_folder().unwrap();
        assert!(!first.chosen && first.folder == first.default, "nothing chosen: the suggested folder");
        let big = dir.path().join("big disk").join("AI models");
        inference.set_models_folder(&big).unwrap();
        let now = inference.models_folder().unwrap();
        assert!(now.chosen && !now.missing && same_place(&now.folder, &big), "{now:?}");
        assert!(big.is_dir(), "the folder is made when chosen");
        // Another app, or the next run, reads the same choice from the shared store.
        assert!(same_place(&store(dir.path()).models_folder().unwrap().folder, &big));
        std::fs::write(big.join("kept.txt"), b"mine").unwrap();
        inference.use_default_models_folder().unwrap();
        let back = inference.models_folder().unwrap();
        assert!(!back.chosen && back.folder == first.default, "{back:?}");
        assert!(big.join("kept.txt").is_file(), "the folder chosen before keeps its files");
        // Choosing it again finds it in the list instead of adding it twice.
        inference.set_models_folder(&big).unwrap();
        assert!(inference.models_folder().unwrap().chosen);
        assert!(inference.set_models_folder(Path::new("relative/models")).is_err(), "a folder is given by its full path");
    }

    /// A chosen folder that has gone (its drive not connected) is reported, and downloads and installs are refused
    /// rather than made again on another disk.
    #[test]
    fn a_missing_chosen_folder_refuses_writing_and_is_not_made_again() {
        let dir = tempfile::tempdir().unwrap();
        let inference = store(dir.path());
        let drive = dir.path().join("drive");
        inference.set_models_folder(&drive).unwrap();
        std::fs::remove_dir(&drive).unwrap();
        assert!(inference.models_folder().unwrap().missing);
        assert!(inference.check_download(Downloadable::Upscaler(UpscaleModel::General)).is_err());
        let junk = dir.path().join("junk.pth");
        std::fs::write(&junk, b"not a checkpoint").unwrap();
        assert!(inference.install_upscaler(&junk).is_err());
        let room = inference.download_room(Downloadable::Upscaler(UpscaleModel::FineDetail)).unwrap().unwrap();
        assert!(room.refusal.is_some_and(|r| r.contains("not there")), "Fine detail's check says why");
        assert!(!drive.exists(), "nothing was made in its place");
    }

    /// Fine detail's room check before its download reads the chosen folder: its disk, and the files already there,
    /// which are not fetched again. A file in the default folder no longer counts.
    #[test]
    fn the_room_check_reads_the_chosen_folder() {
        let dir = tempfile::tempdir().unwrap();
        let inference = store(dir.path());
        let fine_detail = Downloadable::Upscaler(UpscaleModel::FineDetail);
        let big = dir.path().join("big disk");
        inference.set_models_folder(&big).unwrap();
        let empty = inference.download_room(fine_detail).unwrap().unwrap();
        assert!(empty.folder.as_deref().is_some_and(|f| same_place(f, &big)), "the disk of the chosen folder: {:?}", empty.folder);
        assert!(empty.disk_free.is_some(), "its free disk is read");
        // One of its files, of the published size, in the default folder: still to be fetched into the chosen one.
        let file = crate::download::files(fine_detail).unwrap().into_iter().min_by_key(|f| f.size_bytes).unwrap();
        let put = |models: &Path| {
            std::fs::create_dir_all(models.join(&file.folder)).unwrap();
            std::fs::File::create(models.join(&file.folder).join(&file.filename)).unwrap().set_len(file.size_bytes).unwrap();
        };
        put(&inference.models_folder().unwrap().default);
        assert_eq!(inference.download_room(fine_detail).unwrap().unwrap().disk, empty.disk, "a file in the default folder is not counted");
        put(&big);
        assert!(inference.download_room(fine_detail).unwrap().unwrap().disk < empty.disk, "a file already in the chosen folder is not fetched again");
    }

    #[test]
    fn places_compare_by_folder_not_by_spelling() {
        let dir = tempfile::tempdir().unwrap();
        let models = dir.path().join("models");
        std::fs::create_dir_all(models.join("upscale_models")).unwrap();
        assert!(same_place(&models, &dir.path().join("models").join("upscale_models").join("..")));
        assert!(inside(&models.join("upscale_models").join("w.safetensors"), &models));
        assert!(!inside(&dir.path().join("models-old").join("w.safetensors"), &models), "a folder whose name starts the same is another");
    }
}
