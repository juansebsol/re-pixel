//! Exports: encoded through the shared codecs, written with `craft-atomic`'s exclusive create, under a name
//! derived from the source that can never be the source itself.

use crate::color;
use crate::dates;
use crate::error::ExportError;
use crate::import::DisplayImage;
use crate::photo_info;
use craft::image_codecs::{self as codecs, ChannelLayout, EncodeOptions, Format, Image};
use repixel_core::{ExportFormat, ExportSpec, PhotoInfo};
use std::path::{Path, PathBuf};

/// How many numbered names (`photo-repixel-2.png` …) an export tries before giving up.
const MAX_NUMBERED: u32 = 999;

/// A written export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportedFile {
    /// Where it was written.
    pub path: PathBuf,
    /// Its size in bytes.
    pub bytes: u64,
    /// What could not be kept (alpha in a JPEG, the original's file dates, damaged EXIF, …), in words.
    pub warnings: Vec<String>,
}

/// The `n`th candidate name for an export of `source` into `dir`: `<stem><suffix>.<ext>`, then
/// `<stem><suffix>-2.<ext>` and on. An empty suffix becomes `-repixel`, so the first candidate never repeats
/// the source's own name.
pub fn export_name(source: &Path, dir: &Path, suffix: &str, format: ExportFormat, n: u32) -> PathBuf {
    let stem = source.file_stem().map_or_else(|| "image".to_owned(), |s| s.to_string_lossy().into_owned());
    let suffix = if suffix.is_empty() { "-repixel" } else { suffix };
    // A suffix is a name part, never a path: drop separators.
    let suffix: String = suffix.chars().filter(|c| !matches!(c, '/' | '\\' | ':')).collect();
    let numbered = if n <= 1 { String::new() } else { format!("-{n}") };
    dir.join(format!("{stem}{suffix}{numbered}.{}", format.extension()))
}

/// Encodes `image` per `spec` and writes it into `dir` under the first free name for `source`. Never replaces
/// an existing file (exclusive create) and never writes to `source`. On failure nothing is left behind. File dates
/// and EXIF that `spec` asks for and cannot be kept are a warning, not a failure.
pub fn write_export(image: &DisplayImage, spec: &ExportSpec, source: &Path, dir: &Path) -> Result<ExportedFile, ExportError> {
    if !dir.is_dir() {
        return Err(ExportError::NotAFolder);
    }
    let (w, h) = (image.dimensions.width(), image.dimensions.height());
    // An opaque picture is written without an alpha channel: smaller, and what every viewer expects.
    let pixels = if image.has_alpha {
        Image::from_u8(w, h, ChannelLayout::Rgba, image.rgba.clone())
    } else {
        Image::from_u8(w, h, ChannelLayout::Rgb, image.rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect())
    }
    .map_err(|e| ExportError::Encode(e.to_string()))?;
    let mut pixels = pixels.with_icc(Some(color::srgb_icc()));
    let mut not_kept = None;
    if spec.photo_info != PhotoInfo::None {
        (pixels.meta.exif, not_kept) = photo_info::photo_info(source, image.dimensions, spec.photo_info == PhotoInfo::WithLocation);
    }
    let (format, options) = match spec.format {
        ExportFormat::Png => (Format::Png, EncodeOptions::default()),
        ExportFormat::Jpeg { quality } => (Format::Jpeg, EncodeOptions { jpeg_quality: quality.get(), ..EncodeOptions::default() }),
    };
    // What the format cannot keep, in the codec's words. Lossy compression is what choosing JPEG means, not news.
    let mut warnings: Vec<String> = codecs::fidelity_warnings(&pixels, format)
        .iter()
        .filter(|w| !matches!(w, codecs::FidelityWarning::LossyCompression))
        .map(ToString::to_string)
        .chain(not_kept)
        .collect();
    let bytes = codecs::encode(&pixels, format, &options).map_err(|e| ExportError::Encode(e.to_string()))?;
    let source_canon = source.canonicalize().ok();
    for n in 1..=MAX_NUMBERED {
        let path = export_name(source, dir, &spec.suffix, spec.format, n);
        if source_canon.is_some() && path.canonicalize().ok() == source_canon {
            continue;
        }
        match craft::atomic::write_new(&path, &bytes) {
            Ok(()) => {
                // On the finished file: on a disk without hard links the write ends in a copy, which has its own dates.
                if spec.keep_file_date {
                    warnings.extend(dates::keep_file_dates(source, &path));
                }
                return Ok(ExportedFile { path, bytes: bytes.len() as u64, warnings });
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(ExportError::Write(e.kind().to_string())),
        }
    }
    Err(ExportError::NoFreeName)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_follow_the_source_stem_and_number_upward() {
        let src = Path::new("/photos/beach.jpg");
        let out = Path::new("/out");
        assert_eq!(export_name(src, out, "-repixel", ExportFormat::Png, 1), PathBuf::from("/out/beach-repixel.png"));
        assert_eq!(export_name(src, out, "-repixel", ExportFormat::Png, 3), PathBuf::from("/out/beach-repixel-3.png"));
    }

    #[test]
    fn an_empty_suffix_never_reuses_the_source_name() {
        let src = Path::new("/photos/beach.png");
        assert_ne!(export_name(src, Path::new("/photos"), "", ExportFormat::Png, 1), src);
    }

    #[test]
    fn a_suffix_cannot_climb_out_of_the_folder() {
        let p = export_name(Path::new("a.png"), Path::new("/out"), "/../../etc/x", ExportFormat::Png, 1);
        assert_eq!(p.parent(), Some(Path::new("/out")));
    }
}
