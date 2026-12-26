//! The original's file dates on its export, through the standard library's file times.

use std::fs::{File, FileTimes, OpenOptions};
use std::io;
use std::path::Path;

#[cfg(target_os = "macos")]
use std::os::macos::fs::FileTimesExt;
#[cfg(windows)]
use std::os::windows::fs::FileTimesExt;

/// Gives `export` the modified date of `source`, and its created date on Windows and macOS (Linux lets no
/// program set one). Returns what could not be kept, in words: the export is written by now and stays either way.
pub(crate) fn keep_file_dates(source: &Path, export: &Path) -> Vec<String> {
    let Ok(original) = std::fs::metadata(source) else {
        return vec!["the original file could not be read, so its dates were not kept".to_owned()];
    };
    let file = open_for_dates(export);
    let set = |times: FileTimes| file.as_ref().is_ok_and(|f| f.set_times(times).is_ok());
    let mut lost = Vec::new();
    // Each date on its own, so a disk that takes only one keeps that one. The modified date goes first: setting it
    // moves a later created date back to it on macOS.
    if !original.modified().is_ok_and(|date| set(FileTimes::new().set_modified(date))) {
        lost.push("the original file's modified date could not be kept".to_owned());
    }
    #[cfg(any(windows, target_os = "macos"))]
    if !original.created().is_ok_and(|date| set(FileTimes::new().set_created(date))) {
        lost.push("the original file's created date could not be kept".to_owned());
    }
    lost
}

/// Opens a written file to change its dates only.
fn open_for_dates(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true);
    // The right to change a file's dates and nothing more (FILE_WRITE_ATTRIBUTES): a virus scanner or indexer that
    // holds a new file open for a moment refuses others the right to write its contents, but not this one.
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::access_mode(&mut options, 0x0100);
    options.open(path)
}
