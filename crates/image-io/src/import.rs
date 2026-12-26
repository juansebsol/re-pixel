//! Probing and decoding sources.

use crate::color::{self, ColorHandling};
use crate::error::ImportError;
use crate::limits::ImportLimits;
use craft::image_codecs::{self as codecs, DecodeOptions, Format, RasterColorType};
use repixel_core::{Dimensions, Orientation, Region, Straighten};
use std::io::Read;
use std::path::Path;

/// How much of a file a header probe reads first. Headers of PNG, JPEG and WebP sit well inside it; a TIFF
/// whose directory is further in is read whole.
const PROBE_PREFIX: u64 = 1 << 20;

/// The source formats RePixel opens. Each is decoded and tested here; the codecs read more formats, which are
/// refused by name until validated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SourceFormat {
    Png,
    Jpeg,
    WebP,
    Tiff,
}

impl SourceFormat {
    fn from_codec(format: Format) -> Result<Self, ImportError> {
        match format {
            Format::Png => Ok(SourceFormat::Png),
            Format::Jpeg => Ok(SourceFormat::Jpeg),
            Format::WebP => Ok(SourceFormat::WebP),
            Format::Tiff => Ok(SourceFormat::Tiff),
            other => Err(ImportError::UnsupportedFormat(format!("{other:?}"))),
        }
    }

    fn codec(self) -> Format {
        match self {
            SourceFormat::Png => Format::Png,
            SourceFormat::Jpeg => Format::Jpeg,
            SourceFormat::WebP => Format::WebP,
            SourceFormat::Tiff => Format::Tiff,
        }
    }

    /// The lower-case name reports use (`"png"`, `"jpeg"`).
    pub fn name(self) -> &'static str {
        match self {
            SourceFormat::Png => "png",
            SourceFormat::Jpeg => "jpeg",
            SourceFormat::WebP => "webp",
            SourceFormat::Tiff => "tiff",
        }
    }
}

/// What a header probe learns about a source, without decoding its pixels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceInfo {
    /// The upright size (EXIF orientations 5–8 swap the stored width and height).
    pub dimensions: Dimensions,
    /// The format, from the file's signature (not its extension).
    pub format: SourceFormat,
    /// The file's size in bytes.
    pub file_bytes: u64,
    /// Bits per sample, when the header says.
    pub bits_per_sample: Option<u8>,
    /// The colour model (`"RGB"`, `"Gray"`, `"CMYK"`, …), when the header says.
    pub color_model: Option<&'static str>,
    /// Whether the image has an alpha channel, when the header says.
    pub has_alpha: Option<bool>,
}

/// A decoded source as the viewport shows it: upright, 8-bit sRGB RGBA with straight alpha, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct DisplayImage {
    /// Width and height.
    pub dimensions: Dimensions,
    /// `width × height × 4` bytes.
    pub rgba: Vec<u8>,
    /// Whether any pixel is not fully opaque.
    pub has_alpha: bool,
    /// What happened to the source's colours.
    pub color: ColorHandling,
    /// What the decoder noticed and the display does not show (further pages or frames, truncated data).
    pub warnings: Vec<String>,
}

impl DisplayImage {
    /// An image of `dimensions` over `rgba`, which must hold exactly `width × height × 4` bytes.
    pub fn from_rgba(dimensions: Dimensions, rgba: Vec<u8>) -> Option<Self> {
        let expected = usize::try_from(dimensions.pixels()).ok()?.checked_mul(4)?;
        if rgba.len() != expected {
            return None;
        }
        let has_alpha = any_translucent(&rgba);
        Some(DisplayImage { dimensions, rgba, has_alpha, color: ColorHandling::AssumedSrgb, warnings: Vec::new() })
    }

    /// The part of this image `region` covers, with its colour handling and warnings; `None` when the region reaches
    /// past the image.
    pub fn cropped(&self, region: Region) -> Option<Self> {
        region.check_within(self.dimensions).ok()?;
        let stride = usize::try_from(self.dimensions.width()).ok()?.checked_mul(4)?;
        let (x, y) = (usize::try_from(region.x()).ok()?, usize::try_from(region.y()).ok()?);
        let (w, h) = (usize::try_from(region.size().width()).ok()?, usize::try_from(region.size().height()).ok()?);
        let mut rgba = Vec::with_capacity(w.checked_mul(h)?.checked_mul(4)?);
        for row in y..y + h {
            let start = row.checked_mul(stride)?.checked_add(x * 4)?;
            rgba.extend_from_slice(self.rgba.get(start..start + w * 4)?);
        }
        let has_alpha = any_translucent(&rgba);
        Some(DisplayImage { dimensions: region.size(), rgba, has_alpha, color: self.color.clone(), warnings: self.warnings.clone() })
    }

    /// The image mirrored and turned as `orientation` says. `None` when its pixels do not fill its size.
    pub fn oriented(&self, orientation: Orientation) -> Option<Self> {
        if orientation.is_identity() {
            return Some(self.clone());
        }
        let (w, h) = (usize::try_from(self.dimensions.width()).ok()?, usize::try_from(self.dimensions.height()).ok()?);
        if self.rgba.len() != w.checked_mul(h)?.checked_mul(4)? {
            return None;
        }
        let size = orientation.size(self.dimensions);
        let out_width = usize::try_from(size.width()).ok()?;
        let mut rgba = vec![0; self.rgba.len()];
        for y in 0..h {
            for x in 0..w {
                // Where pixel (x, y) lands: mirrored first, then each quarter turn clockwise.
                let (mut px, mut py, mut pw, mut ph) = (x, y, w, h);
                if orientation.mirrored() {
                    px = pw - 1 - px;
                }
                for _ in 0..orientation.turns() {
                    (px, py) = (ph - 1 - py, px);
                    (pw, ph) = (ph, pw);
                }
                let (from, to) = ((y * w + x) * 4, (py * out_width + px) * 4);
                rgba.get_mut(to..to + 4)?.copy_from_slice(self.rgba.get(from..from + 4)?);
            }
        }
        Some(DisplayImage { dimensions: size, rgba, has_alpha: self.has_alpha, color: self.color.clone(), warnings: self.warnings.clone() })
    }

    /// The image turned by `straighten` about its centre and enlarged just enough to fill its own size again
    /// ([`Straighten::cover`]), read between pixels (bilinear). The same size; `None` when its pixels do not fill it.
    pub fn straightened(&self, straighten: Straighten) -> Option<Self> {
        if straighten.is_level() {
            return Some(self.clone());
        }
        let (w, h) = (usize::try_from(self.dimensions.width()).ok()?, usize::try_from(self.dimensions.height()).ok()?);
        if self.rgba.len() != w.checked_mul(h)?.checked_mul(4)? {
            return None;
        }
        let scale = straighten.cover(self.dimensions);
        let (sin, cos) = straighten.degrees().to_radians().sin_cos();
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        let (max_x, max_y) = ((w - 1) as f64, (h - 1) as f64);
        let at = |x: usize, y: usize| (y * w + x) * 4;
        let mut rgba = vec![0; self.rgba.len()];
        for y in 0..h {
            for x in 0..w {
                // The output pixel's centre, turned back against the picture and shrunk by the enlargement.
                let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
                let sx = (cx + (cos * dx + sin * dy) / scale - 0.5).clamp(0.0, max_x);
                let sy = (cy + (-sin * dx + cos * dy) / scale - 0.5).clamp(0.0, max_y);
                let (x0, y0) = (sx.floor() as usize, sy.floor() as usize);
                let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
                let (fx, fy) = (sx - x0 as f64, sy - y0 as f64);
                let out = at(x, y);
                for c in 0..4 {
                    let p = |i: usize| f64::from(self.rgba.get(i + c).copied().unwrap_or(0));
                    let top = p(at(x0, y0)) * (1.0 - fx) + p(at(x1, y0)) * fx;
                    let bottom = p(at(x0, y1)) * (1.0 - fx) + p(at(x1, y1)) * fx;
                    *rgba.get_mut(out + c)? = (top * (1.0 - fy) + bottom * fy).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Some(DisplayImage { dimensions: self.dimensions, rgba, has_alpha: self.has_alpha, color: self.color.clone(), warnings: self.warnings.clone() })
    }
}

/// Identifies the file at `path` by its signature and reads its size and header facts, reading as little of
/// it as it can. Never decodes pixels.
pub fn probe(path: &Path, limits: &ImportLimits) -> Result<SourceInfo, ImportError> {
    let file_bytes = file_len(path, limits)?;
    let prefix = read_at_most(path, PROBE_PREFIX.min(file_bytes))?;
    let whole;
    let bytes = if probe_header(&prefix).is_ok() || file_bytes <= PROBE_PREFIX {
        &prefix
    } else {
        whole = read_at_most(path, file_bytes)?;
        &whole
    };
    let (format, (width, height)) = probe_header(bytes)?;
    if !limits.admits(width, height) {
        return Err(ImportError::TooLarge { width, height, max_pixels: limits.max_pixels, max_edge: limits.max_edge });
    }
    let dimensions = Dimensions::new(width, height).map_err(|e| ImportError::Decode(e.to_string()))?;
    let inspection = codecs::inspect_raster(bytes).ok().flatten();
    let (bits_per_sample, color_model, has_alpha) = match inspection {
        Some(i) => (Some(i.bits_per_sample), Some(color_name(i.color_type)), alpha_of(i.color_type)),
        None => (None, None, None),
    };
    Ok(SourceInfo { dimensions, format, file_bytes, bits_per_sample, color_model, has_alpha })
}

/// Decodes the file at `path` for display: limits checked from the header first, orientation applied, the
/// embedded profile converted to sRGB, 8 bits per channel.
pub fn load_display(path: &Path, limits: &ImportLimits) -> Result<DisplayImage, ImportError> {
    let bytes = read_whole(path, limits)?;
    let (format, (width, height)) = probe_header(&bytes)?;
    if !limits.admits(width, height) {
        return Err(ImportError::TooLarge { width, height, max_pixels: limits.max_pixels, max_edge: limits.max_edge });
    }
    let options = DecodeOptions { limits: limits.codec(), ..DecodeOptions::default() };
    let image = codecs::decode_as_with(format.codec(), &bytes, &options).map_err(ImportError::from_codec)?;
    let (w, h) = image.dimensions();
    let dimensions = Dimensions::new(w, h).map_err(|e| ImportError::Decode(e.to_string()))?;
    let warnings = image.warnings.iter().map(|w| format!("{w:?}")).collect();
    let mut rgba = image.to_rgba8();
    let color = color::to_srgb(image.icc.as_deref(), &mut rgba);
    let has_alpha = any_translucent(&rgba);
    Ok(DisplayImage { dimensions, rgba, has_alpha, color, warnings })
}

/// Whether any pixel of an RGBA buffer is not fully opaque.
pub(crate) fn any_translucent(rgba: &[u8]) -> bool {
    let (pixels, _) = rgba.as_chunks::<4>();
    pixels.iter().any(|p| p[3] < 255)
}

/// The format and upright size from a header, for the formats RePixel opens.
fn probe_header(bytes: &[u8]) -> Result<(SourceFormat, (u32, u32)), ImportError> {
    let format = codecs::detect(bytes).ok_or(ImportError::UnknownFormat)?;
    let format = SourceFormat::from_codec(format)?;
    let size = codecs::probe_size(bytes).map_err(ImportError::from_codec)?;
    Ok((format, size))
}

fn file_len(path: &Path, limits: &ImportLimits) -> Result<u64, ImportError> {
    let meta = std::fs::metadata(path).map_err(|e| ImportError::Read(e.kind().to_string()))?;
    if !meta.is_file() {
        return Err(ImportError::Read("not a file".to_owned()));
    }
    if meta.len() > limits.max_file_bytes {
        return Err(ImportError::FileTooLarge { bytes: meta.len(), max: limits.max_file_bytes });
    }
    Ok(meta.len())
}

/// Reads the file at `path`, when it is within the limits.
pub(crate) fn read_whole(path: &Path, limits: &ImportLimits) -> Result<Vec<u8>, ImportError> {
    read_at_most(path, file_len(path, limits)?)
}

/// Reads at most `max` bytes, so a file that grows while it is read cannot exceed the limit.
fn read_at_most(path: &Path, max: u64) -> Result<Vec<u8>, ImportError> {
    let file = std::fs::File::open(path).map_err(|e| ImportError::Read(e.kind().to_string()))?;
    let mut bytes = Vec::with_capacity(usize::try_from(max).unwrap_or(0));
    file.take(max).read_to_end(&mut bytes).map_err(|e| ImportError::Read(e.kind().to_string()))?;
    Ok(bytes)
}

fn color_name(t: RasterColorType) -> &'static str {
    match t {
        RasterColorType::Bitmap => "Bitmap",
        RasterColorType::Gray | RasterColorType::GrayAlpha => "Gray",
        RasterColorType::Indexed => "Indexed",
        RasterColorType::Rgb | RasterColorType::Rgba => "RGB",
        RasterColorType::Cmyk | RasterColorType::CmykAlpha => "CMYK",
        RasterColorType::Lab => "Lab",
        RasterColorType::Other => "Other",
    }
}

fn alpha_of(t: RasterColorType) -> Option<bool> {
    match t {
        RasterColorType::GrayAlpha | RasterColorType::Rgba | RasterColorType::CmykAlpha => Some(true),
        RasterColorType::Indexed | RasterColorType::Other => None,
        _ => Some(false),
    }
}
