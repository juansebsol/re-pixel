//! Files the person downloaded in a browser, taken as a model's own: recognised by size and SHA-256, never by name.

use crate::InferenceError;
use crate::download::file_name;
use craft_ai_features::ModelFile;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// Copies whichever of `chosen` is `file` to `to`, reporting the bytes copied. `false` when none is. The copy has a
/// name of its own until it proves to be the file, so what is at `to` is only ever replaced by the right one.
pub(crate) fn bring(chosen: &[PathBuf], file: &ModelFile, to: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<bool, InferenceError> {
    let partial = to.with_file_name(format!("{}.chosen", file.filename));
    for path in chosen.iter().filter(|p| size(p) == Some(file.size_bytes)) {
        let copied = copy(path, &partial, cancel, progress);
        if !matches!(&copied, Ok(sha) if *sha == file.sha256) {
            let _ = std::fs::remove_file(&partial);
            copied?;
            continue;
        }
        std::fs::rename(&partial, to).map_err(|e| InferenceError::Install(format!("{} could not be put in place: {}", file.filename, e.kind())))?;
        return Ok(true);
    }
    Ok(false)
}

/// Whether one of `chosen` has the size of one of `files`.
pub(crate) fn has_one_of(chosen: &[PathBuf], files: &[&ModelFile]) -> bool {
    chosen.iter().filter_map(|p| size(p)).any(|bytes| files.iter().any(|f| f.size_bytes == bytes))
}

fn size(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok().filter(std::fs::Metadata::is_file).map(|m| m.len())
}

/// Copies `from` to `to` and returns the SHA-256 of what was copied, lowercase hex.
fn copy(from: &Path, to: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<String, InferenceError> {
    let failed = |what: &str, e: std::io::Error| InferenceError::Install(format!("{} could not be {what}: {}", file_name(from), e.kind()));
    let mut source = File::open(from).map_err(|e| failed("read", e))?;
    let mut target = File::create(to).map_err(|e| failed("copied", e))?;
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
        assert!(!bring(std::slice::from_ref(&wrong), &file, &to, &never, &mut |_| {}).unwrap());
        assert_eq!(std::fs::read(&to).unwrap(), b"older", "what was there stays");

        let right = put("Unconfirmed 1234.download", b"the weights");
        assert!(bring(&[wrong, right.clone()], &file, &to, &never, &mut |_| {}).unwrap());
        assert_eq!(std::fs::read(&to).unwrap(), b"the weights");
        assert!(right.is_file(), "the person's own file stays");

        let stopped = bring(&[right], &file, &to, &AtomicBool::new(true), &mut |_| {});
        assert!(stopped.is_err(), "a stopped copy is not a file found");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 3, "no half copy is left behind");
    }
}
