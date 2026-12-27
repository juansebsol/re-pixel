//! Files the person downloaded in a browser, taken as a model's own: recognised by size and SHA-256, never by name.

use crate::InferenceError;
use crate::download::file_name;
use craft_ai_features::ModelFile;
use sha2::{Digest, Sha256};
use std::fs::{DirEntry, File, TryLockError};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// Copies whichever of `chosen` is `file` to `to`, reporting the bytes copied. `false` when none is. The copy has a
/// name of its own until it proves to be the file, so what is at `to` is only ever replaced by the right one.
pub(crate) fn bring(
    chosen: &[PathBuf],
    file: &ModelFile,
    to: &Path,
    available: Option<u64>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(u64),
) -> Result<bool, InferenceError> {
    for path in chosen.iter().filter(|p| size(p) == Some(file.size_bytes)) {
        if available.is_some_and(|bytes| bytes < file.size_bytes) {
            return Err(InferenceError::Install(format!("Not enough disk space to copy {}. Free up space or choose another models folder.", file.filename)));
        }
        let (_stage, mut partial) = temporary(to.parent().unwrap_or_else(|| Path::new(".")))
            .map_err(|e| InferenceError::Install(format!("{} could not be copied: {}", file.filename, e.kind())))?;
        if copy(path, partial.as_file_mut(), cancel, progress)? != file.sha256 {
            continue;
        }
        partial.persist(to).map_err(|e| InferenceError::Install(format!("{} could not be put in place: {}", file.filename, e.error.kind())))?;
        return Ok(true);
    }
    Ok(false)
}

const RANDOM_BYTES: usize = 12;
const STAGING: &str = ".repixel-import-";
const PART: &str = "weights.part";

fn temporary(folder: &Path) -> std::io::Result<(tempfile::TempDir, tempfile::NamedTempFile)> {
    let stage = tempfile::Builder::new().prefix(STAGING).rand_bytes(RANDOM_BYTES).tempdir_in(folder)?;
    let mut partial = tempfile::Builder::new().prefix(PART).rand_bytes(0).tempfile_in(stage.path())?;
    if partial.as_file().try_lock().is_err() {
        // Without locks, use a name that retries will never reclaim.
        partial = tempfile::NamedTempFile::new_in(stage.path())?;
    }
    Ok((stage, partial))
}

/// Never reclaim loose files in the user's models folder, even if their names match an older import.
pub(crate) fn clear_interrupted(folder: &Path, chosen: &[PathBuf]) -> Result<(), InferenceError> {
    let failed = |e: io::Error| InferenceError::Install(format!("could not clean up interrupted imports in the models folder: {}", e.kind()));
    let entries = match std::fs::read_dir(folder) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(failed(e)),
    };
    let mut first_error = None;
    for entry in entries {
        // Another installer may have already finished or reclaimed this copy.
        if let Err(e) = entry.and_then(|entry| clear_copy(entry, chosen))
            && e.kind() != io::ErrorKind::NotFound
        {
            first_error.get_or_insert(e);
        }
    }
    first_error.map_or(Ok(()), |e| Err(failed(e)))
}

fn clear_copy(entry: DirEntry, chosen: &[PathBuf]) -> io::Result<()> {
    let name = entry.file_name();
    let Some(id) = name.to_str().and_then(|n| n.strip_prefix(STAGING)) else { return Ok(()) };
    if id.len() != RANDOM_BYTES || !id.bytes().all(|b| b.is_ascii_alphanumeric()) || !entry.file_type()?.is_dir() {
        return Ok(());
    }
    let path = entry.path().join(PART);
    let metadata = path.symlink_metadata()?;
    if !metadata.is_file() || metadata.len() == 0 || chosen.iter().any(|source| crate::folder::same_place(source, &path)) {
        return Ok(());
    }
    // A new writer takes the lock before writing the first byte.
    let partial = File::options().read(true).write(true).open(&path)?;
    match partial.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => return Ok(()),
        Err(TryLockError::Error(e)) => return Err(e),
    }
    std::fs::remove_file(path)?;
    drop(partial);
    std::fs::remove_dir(entry.path())
}

/// Whether one of `chosen` has the size of one of `files`.
pub(crate) fn has_one_of(chosen: &[PathBuf], files: &[&ModelFile]) -> bool {
    chosen.iter().filter_map(|p| size(p)).any(|bytes| files.iter().any(|f| f.size_bytes == bytes))
}

fn size(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok().filter(std::fs::Metadata::is_file).map(|m| m.len())
}

/// Copies `from` to `target` and returns the SHA-256 of what was copied, lowercase hex.
fn copy(from: &Path, target: &mut File, cancel: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<String, InferenceError> {
    let failed = |what: &str, e: std::io::Error| InferenceError::Install(format!("{} could not be {what}: {}", file_name(from), e.kind()));
    let mut source = File::open(from).map_err(|e| failed("read", e))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut done = 0u64;
    loop {
        if cancel.load(Ordering::Acquire) {
            return Err(InferenceError::Install("stopped".to_owned()));
        }
        let n = source.read(&mut buffer).map_err(|e| failed("read", e))?;
        let bytes = buffer.get(..n).unwrap_or_default();
        if bytes.is_empty() {
            break;
        }
        target.write_all(bytes).map_err(|e| failed("copied", e))?;
        hasher.update(bytes);
        done += n as u64;
        progress(done);
    }
    target.sync_all().map_err(|e| failed("copied", e))?;
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft_ai_features::{Licence, Source};

    fn published(content: &[u8]) -> ModelFile {
        ModelFile {
            folder: "models".to_owned(),
            filename: "model.pth".to_owned(),
            size_bytes: content.len() as u64,
            sha256: Sha256::digest(content).iter().map(|b| format!("{b:02x}")).collect(),
            source: Source::Url { url: "https://example.com/model.pth".to_owned() },
            licence: Licence { name: "MIT".to_owned(), url: None, accept_required: false, note: None },
        }
    }

    #[test]
    fn a_chosen_source_survives_even_if_its_name_matches_the_old_temporary_path() {
        let dir = tempfile::tempdir().unwrap();
        let file = published(b"right");
        let to = dir.path().join(&file.filename);
        let source = to.with_extension("pth.chosen");
        std::fs::write(&source, b"right").unwrap();
        let install = || bring(std::slice::from_ref(&source), &file, &to, None, &AtomicBool::new(false), &mut |_| {});
        std::fs::create_dir(&to).unwrap();
        assert!(install().is_err());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
        std::fs::remove_dir(&to).unwrap();
        assert!(install().unwrap());
        assert_eq!(std::fs::read(source).unwrap(), b"right");
        assert_eq!(std::fs::read(to).unwrap(), b"right");
    }

    #[test]
    fn retry_reclaims_only_abandoned_copies() {
        let dir = tempfile::tempdir().unwrap();
        let backup = dir.path().join(".repixel-import-realesr-general-x4v3.pth-MyBackup2026");
        std::fs::write(&backup, b"personal backup").unwrap();
        let (stage, mut active) = temporary(dir.path()).unwrap();
        let stage = stage.keep();
        active.write_all(b"rig").unwrap();
        let (writer, path) = active.keep().unwrap();
        clear_interrupted(dir.path(), &[]).unwrap();
        assert!(path.exists());
        drop(writer);
        clear_interrupted(dir.path(), std::slice::from_ref(&path)).unwrap();
        assert!(path.exists());
        clear_interrupted(dir.path(), &[]).unwrap();
        assert!(!path.exists());
        assert!(!stage.exists());
        assert_eq!(std::fs::read(backup).unwrap(), b"personal backup");
    }

    #[cfg(unix)]
    #[test]
    fn recovery_does_not_follow_a_link_to_another_folder() {
        let models = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let backup = other.path().join("weights.part");
        std::fs::write(&backup, b"personal backup").unwrap();
        std::os::unix::fs::symlink(other.path(), models.path().join(".repixel-import-0123456789ab")).unwrap();
        clear_interrupted(models.path(), &[]).unwrap();
        assert_eq!(std::fs::read(backup).unwrap(), b"personal backup");
    }

    #[test]
    fn a_replacement_needs_room_for_a_complete_temporary_copy() {
        let dir = tempfile::tempdir().unwrap();
        let file = published(b"right");
        let to = dir.path().join(&file.filename);
        let chosen = [dir.path().join("download")];
        std::fs::write(&to, b"wrong").unwrap();
        std::fs::write(&chosen[0], b"right").unwrap();
        let copy = |bytes| bring(&chosen, &file, &to, Some(bytes), &AtomicBool::new(false), &mut |_| {});
        assert!(copy(file.size_bytes - 1).is_err());
        assert_eq!(std::fs::read(&to).unwrap(), b"wrong");
        assert!(!to.with_extension("pth.chosen").exists());
        assert!(copy(file.size_bytes).unwrap());
        assert_eq!(std::fs::read(&to).unwrap(), b"right");
    }

    #[test]
    fn a_file_is_known_by_its_content_whatever_its_name_and_a_wrong_one_replaces_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let (to, never) = (dir.path().join("model.pth"), AtomicBool::new(false));
        let file = published(b"the weights");
        let put = |name: &str, content: &[u8]| {
            let path = dir.path().join(name);
            std::fs::write(&path, content).unwrap();
            path
        };
        std::fs::write(&to, b"older").unwrap();
        // The same size, other content.
        let wrong = put("model (1).pth", b"the_weights");
        assert!(!bring(std::slice::from_ref(&wrong), &file, &to, None, &never, &mut |_| {}).unwrap());
        assert_eq!(std::fs::read(&to).unwrap(), b"older", "what was there stays");

        let right = put("Unconfirmed 1234.download", b"the weights");
        assert!(bring(&[wrong, right.clone()], &file, &to, None, &never, &mut |_| {}).unwrap());
        assert_eq!(std::fs::read(&to).unwrap(), b"the weights");
        assert!(right.is_file(), "the person's own file stays");

        let stopped = bring(&[right], &file, &to, None, &AtomicBool::new(true), &mut |_| {});
        assert!(stopped.is_err(), "a stopped copy is not a file found");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 3, "no half copy is left behind");
    }
}
