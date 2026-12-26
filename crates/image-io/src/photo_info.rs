//! The original's EXIF on its export: a new block with the tags listed here, read and written through `craft-tiff`.
//! Only listed tags are copied, so a tag RePixel does not know (which may name a person or a place) stays behind.

use crate::ImportLimits;
use crate::import::read_whole;
use craft::tiff::{ByteOrder, FieldType, IfdBuilder, Tiff, TiffError, TiffWriter, Value, decode_value, directory_entries, entry_span, tags};
use repixel_core::Dimensions;
use std::path::Path;

/// What is copied from the first directory: the description, the camera, the dates and who made the picture.
const PICTURE_TAGS: [u16; 6] = [tags::IMAGE_DESCRIPTION, tags::MAKE, tags::MODEL, tags::DATE_TIME, tags::ARTIST, tags::COPYRIGHT];

/// What is copied from the Exif directory: when, with which lens and at what exposure the picture was taken. Not
/// copied: the maker note, serial numbers, the owner's name, and what describes the original's pixels.
const EXIF_TAGS: [u16; 34] = [
    tags::EXIF_VERSION,
    tags::DATE_TIME_ORIGINAL,
    tags::DATE_TIME_DIGITIZED,
    tags::OFFSET_TIME,
    tags::OFFSET_TIME_ORIGINAL,
    tags::OFFSET_TIME_DIGITIZED,
    tags::SUBSEC_TIME,
    tags::SUBSEC_TIME_ORIGINAL,
    tags::SUBSEC_TIME_DIGITIZED,
    tags::EXPOSURE_TIME,
    tags::F_NUMBER,
    tags::EXPOSURE_PROGRAM,
    tags::ISO_SPEED,
    tags::SENSITIVITY_TYPE,
    34865, // StandardOutputSensitivity
    tags::RECOMMENDED_EXPOSURE_INDEX,
    tags::ISO_SPEED_RATINGS_EXT,
    tags::SHUTTER_SPEED_VALUE,
    tags::APERTURE_VALUE,
    37379, // BrightnessValue
    tags::EXPOSURE_BIAS,
    tags::MAX_APERTURE,
    37382, // SubjectDistance
    tags::METERING_MODE,
    tags::LIGHT_SOURCE,
    tags::FLASH,
    tags::FOCAL_LENGTH,
    tags::EXPOSURE_MODE,
    tags::WHITE_BALANCE,
    tags::FOCAL_LENGTH_35MM,
    tags::SCENE_CAPTURE_TYPE,
    tags::LENS_SPECIFICATION,
    tags::LENS_MAKE,
    tags::LENS_MODEL,
];

/// The GPS directory's tags end at GPSHPositioningError.
const LAST_GPS_TAG: u16 = 31;
const COLOR_SPACE: u16 = 40961;
const COLOR_SPACE_SRGB: u16 = 1;

/// The most entries read from one directory, and the most bytes of one value; real ones are far smaller.
const MAX_ENTRIES: usize = 1024;
const MAX_VALUE_BYTES: u64 = 1 << 16;

/// The EXIF block for an export of `source` that is `size` large, with the GPS position when `location`, and what
/// could not be kept, in words. An original without EXIF gives neither.
pub(crate) fn photo_info(source: &Path, size: Dimensions, location: bool) -> (Option<Vec<u8>>, Option<String>) {
    let Ok(file) = read_whole(source, &ImportLimits::default()) else {
        return (None, Some("the original file could not be read, so the photo's information was not kept".to_owned()));
    };
    // A TIFF file is itself such a block; the other formats hold one.
    let embedded;
    let block = if Tiff::sniff(&file).is_some() {
        &file
    } else {
        match craft::metadata::embedded(&file).exif {
            Some(exif) => {
                embedded = exif;
                &embedded
            }
            None => return (None, None),
        }
    };
    let (kept, damaged) = rebuild(block, size, location);
    let lost = match (damaged, &kept) {
        (false, _) => None,
        (true, Some(_)) => Some("part of the photo's information is damaged, so that part was not kept".to_owned()),
        (true, None) => Some("the photo's information is damaged, so it was not kept".to_owned()),
    };
    (kept, lost)
}

/// A new block with what is kept of `block`, for upright sRGB pixels of `size` (`None` when there is nothing to
/// keep), and whether something to keep could not be read.
fn rebuild(block: &[u8], size: Dimensions, location: bool) -> (Option<Vec<u8>>, bool) {
    let block = block.strip_prefix(b"Exif\0\0").unwrap_or(block);
    let Some((order, big)) = Tiff::sniff(block) else { return (None, true) };
    let first = if big { order.read_u64(block, 8) } else { order.read_u32(block, 4).map(u64::from) };
    let Some(first) = first else { return (None, true) };
    let mut reader = Reader { block, order, big, damaged: false };
    let mut picture = reader.directory(first, |tag| PICTURE_TAGS.contains(&tag) || tag == tags::EXIF_IFD || (location && tag == tags::GPS_IFD));
    let mut exif = reader.child(&mut picture, tags::EXIF_IFD, |tag| EXIF_TAGS.contains(&tag));
    let gps = reader.child(&mut picture, tags::GPS_IFD, |tag| tag <= LAST_GPS_TAG);
    if picture.entries.is_empty() && exif.entries.is_empty() && gps.entries.is_empty() {
        return (None, reader.damaged);
    }
    exif.entries.entry(tags::EXIF_VERSION).or_insert_with(|| Value::Undefined(b"0232".to_vec()));
    exif.set(COLOR_SPACE, Value::Short(vec![COLOR_SPACE_SRGB]));
    exif.set(tags::PIXEL_X_DIMENSION, Value::Long(vec![size.width()]));
    exif.set(tags::PIXEL_Y_DIMENSION, Value::Long(vec![size.height()]));
    picture.set(tags::ORIENTATION, Value::Short(vec![1]));
    picture.set_child(tags::EXIF_IFD, exif);
    if !gps.entries.is_empty() {
        picture.set_child(tags::GPS_IFD, gps);
    }
    match TiffWriter::new(order, false).write(&[picture]) {
        Ok(bytes) => (Some(bytes), reader.damaged),
        Err(_) => (None, true),
    }
}

/// Reads single directories of a block and never follows a pointer by itself, so no block can make it loop.
struct Reader<'a> {
    block: &'a [u8],
    order: ByteOrder,
    big: bool,
    /// Something that was wanted could not be read.
    damaged: bool,
}

impl Reader<'_> {
    /// The values of the directory at `offset` whose tag is `wanted`; of a repeated tag, the first.
    fn directory(&mut self, offset: u64, wanted: impl Fn(u16) -> bool) -> IfdBuilder {
        let mut out = IfdBuilder::new();
        let entries = match directory_entries(self.block, offset, self.order, self.big, MAX_ENTRIES) {
            Ok(entries) => entries,
            Err(e) => {
                // `Invalid` is a directory without entries, as some phones write for a photo without a position.
                self.damaged |= !matches!(e, TiffError::Invalid(_));
                return out;
            }
        };
        self.damaged |= u64::try_from(entries.read()).ok() != Some(entries.declared());
        for at in entries.positions() {
            let Some(tag) = self.order.read_u16(self.block, at).filter(|tag| wanted(*tag)) else { continue };
            match self.value(at) {
                Some(value) => {
                    out.entries.entry(tag).or_insert(value);
                }
                None => self.damaged = true,
            }
        }
        out
    }

    /// The directory that the pointer `tag` of `parent` leads to; the pointer itself is taken out.
    fn child(&mut self, parent: &mut IfdBuilder, tag: u16, wanted: impl Fn(u16) -> bool) -> IfdBuilder {
        match parent.entries.remove(&tag).map(|pointer| pointer.get_u64(0)) {
            Some(Some(offset)) => self.directory(offset, wanted),
            Some(None) => {
                self.damaged = true;
                IfdBuilder::new()
            }
            None => IfdBuilder::new(),
        }
    }

    /// The value of the entry at `at`.
    fn value(&self, at: usize) -> Option<Value> {
        let span = entry_span(self.block, at, self.order, self.big, 0).filter(|span| span.len <= MAX_VALUE_BYTES)?;
        let start = usize::try_from(span.start).ok()?;
        let bytes = self.block.get(start..start.checked_add(usize::try_from(span.len).ok()?)?)?;
        Some(match span.field_type {
            // Old cameras and editors wrote "©" and accents as Latin-1; `decode_value` would replace each with "�".
            FieldType::Ascii if std::str::from_utf8(bytes).is_err() => {
                let text: String = bytes.iter().map(|b| char::from(*b)).collect();
                Value::Ascii(text.trim_end_matches('\0').to_owned())
            }
            kind => decode_value(self.order, kind, bytes),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft::metadata::read_exif;

    /// A block as a camera writes it: a turned 60×40 picture in another colour space, a position, a maker note, a
    /// serial number, and a second directory for the thumbnail. The copyright line starts with "©" in Latin-1.
    fn camera_block(order: ByteOrder) -> Vec<u8> {
        let text = |t: &str| Value::Ascii(t.to_owned());
        let exif = IfdBuilder::new()
            .with(tags::DATE_TIME_ORIGINAL, text("2019:07:08 09:10:11"))
            .with(tags::LENS_MODEL, text("Test Lens 35mm"))
            .with(tags::EXPOSURE_TIME, Value::Rational(vec![(1, 250)]))
            .with(tags::MAKER_NOTE, Value::Undefined(b"MAKER NOTE".to_vec()))
            .with(tags::BODY_SERIAL_NUMBER, text("SERIAL 1234"))
            .with(COLOR_SPACE, Value::Short(vec![0xffff]))
            .with(tags::PIXEL_X_DIMENSION, Value::Long(vec![60]))
            .with(tags::PIXEL_Y_DIMENSION, Value::Long(vec![40]));
        let gps = IfdBuilder::new()
            .with(tags::GPS_LATITUDE_REF, text("N"))
            .with(tags::GPS_LATITUDE, Value::Rational(vec![(40, 1), (30, 1), (0, 1)]))
            .with(tags::GPS_LONGITUDE_REF, text("W"))
            .with(tags::GPS_LONGITUDE, Value::Rational(vec![(3, 1), (42, 1), (0, 1)]));
        let mut picture =
            IfdBuilder::new().with(tags::MAKE, text("TestCam")).with(tags::ORIENTATION, Value::Short(vec![6])).with(tags::COPYRIGHT, text("# 2019 Ana"));
        picture.set_child(tags::EXIF_IFD, exif).set_child(tags::GPS_IFD, gps);
        let thumbnail = IfdBuilder::new().with(tags::IMAGE_DESCRIPTION, text("THUMBNAIL"));
        let mut block = TiffWriter::new(order, false).write(&[picture, thumbnail]).unwrap();
        let mark = block.iter().position(|b| *b == b'#').unwrap();
        block[mark] = 0xa9;
        block
    }

    fn holds(block: &[u8], text: &str) -> bool {
        block.windows(text.len()).any(|w| w == text.as_bytes())
    }

    #[test]
    fn a_new_block_describes_the_export_and_leaves_private_details_behind() {
        let size = Dimensions::new(1200, 800).unwrap();
        for order in [ByteOrder::Little, ByteOrder::Big] {
            let (block, damaged) = rebuild(&camera_block(order), size, false);
            let block = block.unwrap();
            assert!(!damaged);
            let info = read_exif(&block);
            assert_eq!(info.make.as_deref(), Some("TestCam"));
            assert_eq!(info.lens_model.as_deref(), Some("Test Lens 35mm"));
            assert_eq!(info.capture_time.map(|t| t.to_exif()).as_deref(), Some("2019:07:08 09:10:11"));
            assert_eq!(info.copyright.as_deref(), Some("© 2019 Ana"));
            assert_eq!(craft::image_codecs::exif_orientation(&block), 1, "the pixels are upright already");
            assert_eq!((info.width, info.height), (Some(1200), Some(800)));
            assert_eq!(craft::image_codecs::exif_color_space(&block), Some(COLOR_SPACE_SRGB));
            assert!(info.gps.is_none());
            for private in ["MAKER NOTE", "SERIAL 1234", "THUMBNAIL"] {
                assert!(!holds(&block, private), "{private}");
            }
            let (with_place, _) = rebuild(&camera_block(order), size, true);
            assert!(read_exif(&with_place.unwrap()).gps.is_some());
        }
    }

    /// Hostile-input sweep: the block cut at every length, and each of its bytes changed.
    #[test]
    fn a_damaged_block_never_panics_and_never_lets_the_place_through() {
        let size = Dimensions::new(8, 4).unwrap();
        for order in [ByteOrder::Little, ByteOrder::Big] {
            let whole = camera_block(order);
            let cut = (0..whole.len()).map(|len| whole[..len].to_vec());
            let changed = (0..whole.len()).flat_map(|at| {
                [0, 1, 0x7f, 0xff].map(|byte| {
                    let mut block = whole.clone();
                    block[at] = byte;
                    block
                })
            });
            for block in cut.chain(changed) {
                let _ = rebuild(&block, size, true);
                if let (Some(kept), _) = rebuild(&block, size, false) {
                    assert!(read_exif(&kept).gps.is_none());
                }
            }
        }
        // Every directory pointer leads back to the first directory.
        let mut picture = IfdBuilder::new().with(tags::MAKE, Value::Ascii("TestCam".to_owned()));
        picture.set(tags::EXIF_IFD, Value::Long(vec![8])).set(tags::GPS_IFD, Value::Long(vec![8]));
        let _ = rebuild(&TiffWriter::default().write(&[picture]).unwrap(), size, true);
    }
}
