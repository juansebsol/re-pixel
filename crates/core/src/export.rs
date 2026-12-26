//! What an export writes. Where it writes, and the file name, are resolved by the image I/O layer.

use crate::error::CoreError;
use serde::{Deserialize, Serialize};

/// JPEG quality, 1 to 100.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "u8", into = "u8")]
pub struct JpegQuality(u8);

impl JpegQuality {
    /// The default quality for exports.
    pub const DEFAULT: JpegQuality = JpegQuality(92);

    /// 1 to 100.
    pub fn new(q: u8) -> Result<Self, CoreError> {
        if (1..=100).contains(&q) { Ok(JpegQuality(q)) } else { Err(CoreError::InvalidJpegQuality(q)) }
    }

    /// The quality.
    pub fn get(self) -> u8 {
        self.0
    }
}

impl TryFrom<u8> for JpegQuality {
    type Error = CoreError;
    fn try_from(q: u8) -> Result<Self, CoreError> {
        JpegQuality::new(q)
    }
}

impl From<JpegQuality> for u8 {
    fn from(q: JpegQuality) -> u8 {
        q.0
    }
}

/// The output format. Only formats the export path has been verified to write are listed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "format")]
pub enum ExportFormat {
    /// Lossless PNG.
    Png,
    /// JPEG at a quality.
    Jpeg { quality: JpegQuality },
}

impl ExportFormat {
    /// The file extension, without the dot.
    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::Png => "png",
            ExportFormat::Jpeg { .. } => "jpg",
        }
    }
}

/// How much of the original photo's own information (EXIF) an export carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhotoInfo {
    /// None of it.
    #[default]
    None,
    /// When it was taken, the camera, lens and exposure, the description, author and copyright.
    WithoutLocation,
    /// The same, and where it was taken (GPS).
    WithLocation,
}

/// An export request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportSpec {
    /// The format.
    pub format: ExportFormat,
    /// Appended to the source's file stem (`photo` → `photo-repixel.png`). Never empty, so an export can never
    /// take the source's own name.
    pub suffix: String,
    /// Whether the file gets the original's modified date, and its created date on Windows and macOS, instead of the
    /// date it was written.
    #[serde(default)]
    pub keep_file_date: bool,
    /// What is kept of the photo's own information.
    #[serde(default)]
    pub photo_info: PhotoInfo,
}

impl Default for ExportSpec {
    fn default() -> Self {
        ExportSpec { format: ExportFormat::Png, suffix: "-repixel".to_owned(), keep_file_date: false, photo_info: PhotoInfo::None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpeg_quality_range() {
        assert!(JpegQuality::new(0).is_err());
        assert!(JpegQuality::new(101).is_err());
        assert_eq!(JpegQuality::new(100).unwrap().get(), 100);
        assert!(serde_json::from_str::<JpegQuality>("0").is_err());
    }

    #[test]
    fn extensions() {
        assert_eq!(ExportFormat::Png.extension(), "png");
        assert_eq!(ExportFormat::Jpeg { quality: JpegQuality::DEFAULT }.extension(), "jpg");
    }
}
