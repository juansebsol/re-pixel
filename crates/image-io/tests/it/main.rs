//! Import and export against real files. Every fixture is generated here, through the shared encoder or as
//! hand-built headers, so no binary fixture is committed.

use craft::cms::Builtin;
use craft::image_codecs::{ChannelLayout, EncodeOptions, Format, Image, encode};
use craft::metadata::{Metadata, embedded, read_exif};
use craft::tiff::{IfdBuilder, TiffWriter, Value, tags};
use proptest::prelude::*;
use repixel_core::{Dimensions, ExportFormat, ExportSpec, JpegQuality, PhotoInfo, Region};
use repixel_image_io::{ColorHandling, DisplayImage, ExportError, ImportError, ImportLimits, SourceFormat, load_display, probe, write_export};
use std::fs::{File, FileTimes};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn rgba_image(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Image {
    let mut data = Vec::new();
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&f(x, y));
        }
    }
    Image::from_u8(w, h, ChannelLayout::Rgba, data).unwrap()
}

fn rgb_image(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Image {
    let mut data = Vec::new();
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&f(x, y));
        }
    }
    Image::from_u8(w, h, ChannelLayout::Rgb, data).unwrap()
}

fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

fn limits() -> ImportLimits {
    ImportLimits::default()
}

#[test]
fn png_with_alpha_round_trips_exactly() {
    let dir = tempfile::tempdir().unwrap();
    let img = rgba_image(5, 3, |x, y| [x as u8 * 40, y as u8 * 80, 7, if x == 0 { 0 } else { 255 }]);
    let path = write(dir.path(), "a.png", &encode(&img, Format::Png, &EncodeOptions::default()).unwrap());

    let info = probe(&path, &limits()).unwrap();
    assert_eq!(info.format, SourceFormat::Png);
    assert_eq!(info.dimensions, Dimensions::new(5, 3).unwrap());
    assert_eq!(info.has_alpha, Some(true));

    let shown = load_display(&path, &limits()).unwrap();
    assert_eq!(shown.rgba, img.data());
    assert!(shown.has_alpha);
    assert_eq!(shown.color, ColorHandling::AssumedSrgb);
}

#[test]
fn webp_and_tiff_open_at_their_size() {
    let dir = tempfile::tempdir().unwrap();
    let img = rgb_image(9, 4, |x, _| [x as u8 * 20, 0, 0]);
    for (format, name, expect) in [(Format::WebP, "a.webp", SourceFormat::WebP), (Format::Tiff, "a.tif", SourceFormat::Tiff)] {
        let path = write(dir.path(), name, &encode(&img, format, &EncodeOptions::default()).unwrap());
        assert_eq!(probe(&path, &limits()).unwrap().format, expect);
        assert_eq!(load_display(&path, &limits()).unwrap().dimensions, Dimensions::new(9, 4).unwrap());
    }
}

/// An Exif APP1 segment holding only Orientation, little-endian.
fn exif_orientation_app1(orientation: u16) -> Vec<u8> {
    let mut tiff = vec![b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0];
    tiff.extend_from_slice(&0x0112u16.to_le_bytes()); // tag
    tiff.extend_from_slice(&3u16.to_le_bytes()); // SHORT
    tiff.extend_from_slice(&1u32.to_le_bytes()); // count
    tiff.extend_from_slice(&orientation.to_le_bytes());
    tiff.extend_from_slice(&[0, 0]);
    tiff.extend_from_slice(&0u32.to_le_bytes()); // no next IFD
    let mut payload = b"Exif\0\0".to_vec();
    payload.extend_from_slice(&tiff);
    let mut seg = vec![0xFF, 0xE1];
    seg.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    seg.extend_from_slice(&payload);
    seg
}

#[test]
fn exif_orientation_is_applied_to_size_and_pixels() {
    // Stored 16×8: left half red, right half blue. Orientation 6 means "rotate 90° clockwise to view", so the
    // upright image is 8×16 with red on top.
    let img = rgb_image(16, 8, |x, _| if x < 8 { [255, 0, 0] } else { [0, 0, 255] });
    let jpeg = encode(&img, Format::Jpeg, &EncodeOptions::default()).unwrap();
    let mut oriented = jpeg[..2].to_vec();
    oriented.extend(exif_orientation_app1(6));
    oriented.extend_from_slice(&jpeg[2..]);
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "rotated.jpg", &oriented);

    assert_eq!(probe(&path, &limits()).unwrap().dimensions, Dimensions::new(8, 16).unwrap());
    let shown = load_display(&path, &limits()).unwrap();
    assert_eq!(shown.dimensions, Dimensions::new(8, 16).unwrap());
    let px = |x: usize, y: usize| &shown.rgba[(y * 8 + x) * 4..(y * 8 + x) * 4 + 3];
    assert!(px(4, 2)[0] > 200 && px(4, 2)[2] < 60, "top is red: {:?}", px(4, 2));
    assert!(px(4, 13)[2] > 200 && px(4, 13)[0] < 60, "bottom is blue: {:?}", px(4, 13));
}

#[test]
fn an_embedded_wide_gamut_profile_is_converted_for_display() {
    let img = rgb_image(2, 2, |_, _| [200, 100, 50]).with_icc(Some(Builtin::DisplayP3.profile().to_bytes().as_ref().clone()));
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "p3.png", &encode(&img, Format::Png, &EncodeOptions::default()).unwrap());
    let shown = load_display(&path, &limits()).unwrap();
    assert_eq!(shown.color, ColorHandling::Converted);
    assert_ne!(&shown.rgba[..3], &[200, 100, 50]);
}

/// A PNG made of the signature and an IHDR chunk only, claiming `w × h`.
fn png_header(w: u32, h: u32) -> Vec<u8> {
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        !crc
    }
    let mut chunk = b"IHDR".to_vec();
    chunk.extend_from_slice(&w.to_be_bytes());
    chunk.extend_from_slice(&h.to_be_bytes());
    chunk.extend_from_slice(&[8, 6, 0, 0, 0]);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(&chunk);
    png.extend_from_slice(&crc32(&chunk).to_be_bytes());
    png
}

#[test]
fn oversized_images_are_refused_from_the_header() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "huge.png", &png_header(60_000, 60_000));
    // 60 000² = 3.6 Gpx: refused from the 33-byte header, before any pixel buffer exists.
    assert!(probe(&path, &limits()).is_err_and(|e| e.is_too_large()));
    assert!(load_display(&path, &limits()).is_err_and(|e| e.is_too_large()));
    // A real image within the codec's limits but beyond RePixel's own: RePixel's check refuses it.
    let img = rgb_image(20, 20, |_, _| [1, 2, 3]);
    let path = write(dir.path(), "big.png", &encode(&img, Format::Png, &EncodeOptions::default()).unwrap());
    let tight = ImportLimits { max_pixels: 100, ..ImportLimits::default() };
    assert!(matches!(probe(&path, &tight), Err(ImportError::TooLarge { width: 20, .. })));
    assert!(matches!(load_display(&path, &tight), Err(ImportError::TooLarge { .. })));
}

#[test]
fn files_over_the_byte_limit_are_not_read() {
    let dir = tempfile::tempdir().unwrap();
    let img = rgb_image(4, 4, |_, _| [1, 2, 3]);
    let path = write(dir.path(), "a.png", &encode(&img, Format::Png, &EncodeOptions::default()).unwrap());
    let tight = ImportLimits { max_file_bytes: 10, ..ImportLimits::default() };
    assert!(matches!(probe(&path, &tight), Err(ImportError::FileTooLarge { .. })));
}

#[test]
fn unvalidated_formats_are_refused_by_name_and_junk_is_unknown() {
    let dir = tempfile::tempdir().unwrap();
    let img = rgb_image(4, 4, |_, _| [1, 2, 3]);
    let bmp = write(dir.path(), "a.bmp", &encode(&img, Format::Bmp, &EncodeOptions::default()).unwrap());
    assert!(matches!(probe(&bmp, &limits()), Err(ImportError::UnsupportedFormat(_))));
    let junk = write(dir.path(), "a.png", b"definitely not an image");
    assert!(matches!(probe(&junk, &limits()), Err(ImportError::UnknownFormat)));
    assert!(matches!(probe(dir.path(), &limits()), Err(ImportError::Read(_))), "a folder is not a file");
}

#[test]
fn truncated_files_fail_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let img = rgb_image(64, 64, |x, y| [x as u8, y as u8, 0]);
    let png = encode(&img, Format::Png, &EncodeOptions::default()).unwrap();
    let path = write(dir.path(), "cut.png", &png[..png.len() / 2]);
    assert!(load_display(&path, &limits()).is_err());
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

    /// Hostile-input sweep: any bytes after a valid header are an error or an image, never a panic.
    #[test]
    fn hostile_bytes_never_panic(tail in prop::collection::vec(any::<u8>(), 0..512), w in 1u32..64, h in 1u32..64) {
        let dir = tempfile::tempdir().unwrap();
        let mut bytes = png_header(w, h);
        bytes.extend_from_slice(&tail);
        let path = write(dir.path(), "x.png", &bytes);
        let _ = probe(&path, &limits());
        let _ = load_display(&path, &limits());
    }
}

fn display(w: u32, h: u32, alpha: u8) -> DisplayImage {
    DisplayImage::from_rgba(Dimensions::new(w, h).unwrap(), [120, 60, 30, alpha].repeat((w * h) as usize)).unwrap()
}

#[test]
fn exports_never_replace_anything_and_number_upward() {
    let dir = tempfile::tempdir().unwrap();
    let source = write(dir.path(), "beach.png", b"original bytes");
    let spec = ExportSpec::default();
    let first = write_export(&display(4, 2, 255), &spec, &source, dir.path()).unwrap();
    let second = write_export(&display(4, 2, 255), &spec, &source, dir.path()).unwrap();
    assert_eq!(first.path.file_name().unwrap(), "beach-repixel.png");
    assert_eq!(second.path.file_name().unwrap(), "beach-repixel-2.png");
    assert_eq!(std::fs::read(&source).unwrap(), b"original bytes");
    let back = load_display(&first.path, &limits()).unwrap();
    assert_eq!(back.dimensions, Dimensions::new(4, 2).unwrap());
}

#[test]
fn an_export_cannot_land_on_its_source() {
    let dir = tempfile::tempdir().unwrap();
    // The source is already named like the first candidate an empty suffix gives.
    let source = write(dir.path(), "beach-repixel.png", b"original bytes");
    let spec = ExportSpec { suffix: String::new(), ..ExportSpec::default() };
    let out = write_export(&display(2, 2, 255), &spec, &source, dir.path()).unwrap();
    assert_ne!(out.path, source);
    assert_eq!(std::fs::read(&source).unwrap(), b"original bytes");
}

#[test]
fn jpeg_exports_report_dropped_alpha() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("a.png");
    let spec = ExportSpec { format: ExportFormat::Jpeg { quality: JpegQuality::DEFAULT }, suffix: "-x".into(), ..ExportSpec::default() };
    let out = write_export(&display(8, 8, 128), &spec, &source, dir.path()).unwrap();
    assert!(!out.warnings.is_empty(), "alpha cannot be kept in a JPEG");
    assert_eq!(probe(&out.path, &limits()).unwrap().format, SourceFormat::Jpeg);
}

#[test]
fn exports_into_a_missing_folder_fail_before_encoding() {
    let dir = tempfile::tempdir().unwrap();
    let r = write_export(&display(1, 1, 255), &ExportSpec::default(), &dir.path().join("a.png"), &dir.path().join("nope"));
    assert!(matches!(r, Err(ExportError::NotAFolder)));
}

/// `path`'s modified date, and its created date where a program can set one.
fn file_dates(path: &Path) -> (SystemTime, Option<SystemTime>) {
    let of = std::fs::metadata(path).unwrap();
    (of.modified().unwrap(), cfg!(any(windows, target_os = "macos")).then(|| of.created().unwrap()))
}

#[test]
fn an_export_has_its_originals_file_dates_only_when_asked() {
    #[cfg(target_os = "macos")]
    use std::os::macos::fs::FileTimesExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileTimesExt;
    let dir = tempfile::tempdir().unwrap();
    let source = write(dir.path(), "beach.png", b"original bytes");
    // A picture copied to this disk some time after it was last changed: its created date is the later one.
    let taken = UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let original = File::options().write(true).open(&source).unwrap();
    original.set_times(FileTimes::new().set_modified(taken)).unwrap();
    #[cfg(any(windows, target_os = "macos"))]
    original.set_times(FileTimes::new().set_created(taken + Duration::from_secs(90_000))).unwrap();
    drop(original);
    let dates = file_dates(&source);

    let kept = write_export(&display(4, 2, 255), &ExportSpec { keep_file_date: true, ..ExportSpec::default() }, &source, dir.path()).unwrap();
    assert_eq!(file_dates(&kept.path), dates);
    assert!(kept.warnings.is_empty(), "{:?}", kept.warnings);
    let plain = write_export(&display(4, 2, 255), &ExportSpec::default(), &source, dir.path()).unwrap();
    assert_ne!(file_dates(&plain.path).0, dates.0);
    assert_eq!(file_dates(&source), dates, "the original keeps its own");
}

#[test]
fn an_export_whose_original_is_gone_is_written_and_says_its_dates_were_not_kept() {
    let dir = tempfile::tempdir().unwrap();
    let gone = dir.path().join("beach.png");
    let out = write_export(&display(4, 2, 255), &ExportSpec { keep_file_date: true, ..ExportSpec::default() }, &gone, dir.path()).unwrap();
    assert!(out.path.is_file());
    assert!(!out.warnings.is_empty());
}

/// The information in the picture file at `path`, when it has any.
fn photo_info(path: &Path) -> Option<Metadata> {
    embedded(&std::fs::read(path).unwrap()).exif.map(|exif| read_exif(&exif))
}

#[test]
fn an_export_has_its_photos_information_only_when_asked_and_the_place_only_when_asked_too() {
    let text = |t: &str| Value::Ascii(t.to_owned());
    let mut picture = IfdBuilder::new().with(tags::MAKE, text("TestCam"));
    picture.set_child(tags::EXIF_IFD, IfdBuilder::new().with(tags::DATE_TIME_ORIGINAL, text("2019:07:08 09:10:11")));
    let gps = IfdBuilder::new()
        .with(tags::GPS_LATITUDE_REF, text("N"))
        .with(tags::GPS_LATITUDE, Value::Rational(vec![(40, 1), (30, 1), (0, 1)]))
        .with(tags::GPS_LONGITUDE_REF, text("W"))
        .with(tags::GPS_LONGITUDE, Value::Rational(vec![(3, 1), (42, 1), (0, 1)]));
    picture.set_child(tags::GPS_IFD, gps);
    let mut photo = rgb_image(4, 2, |x, y| [x as u8 * 40, y as u8 * 80, 7]);
    photo.meta.exif = Some(TiffWriter::default().write(&[picture]).unwrap());

    let dir = tempfile::tempdir().unwrap();
    for (name, format) in [("a.jpg", Format::Jpeg), ("b.png", Format::Png), ("c.webp", Format::WebP), ("d.tif", Format::Tiff)] {
        let source = write(dir.path(), name, &encode(&photo, format, &EncodeOptions::default()).unwrap());
        assert!(photo_info(&source).is_some_and(|i| i.gps.is_some()), "{name} holds the place");
        for format in [ExportFormat::Png, ExportFormat::Jpeg { quality: JpegQuality::DEFAULT }] {
            let export = |photo_info: PhotoInfo| {
                let out = write_export(&display(16, 8, 255), &ExportSpec { format, photo_info, ..ExportSpec::default() }, &source, dir.path()).unwrap();
                assert!(out.warnings.is_empty(), "{name}: {:?}", out.warnings);
                assert_eq!(load_display(&out.path, &limits()).unwrap().dimensions, Dimensions::new(16, 8).unwrap());
                out.path
            };
            assert!(photo_info(&export(PhotoInfo::None)).is_none(), "{name}");
            let kept = photo_info(&export(PhotoInfo::WithoutLocation)).unwrap();
            assert_eq!(kept.make.as_deref(), Some("TestCam"), "{name}");
            assert_eq!(kept.capture_time.map(|t| t.to_exif()).as_deref(), Some("2019:07:08 09:10:11"), "{name}");
            assert!(kept.gps.is_none(), "{name}");
            assert!(photo_info(&export(PhotoInfo::WithLocation)).unwrap().gps.is_some(), "{name}");
        }
    }
}

#[test]
fn an_export_is_written_and_says_so_when_the_photos_information_is_damaged_or_the_original_is_gone() {
    let dir = tempfile::tempdir().unwrap();
    let spec = ExportSpec { photo_info: PhotoInfo::WithLocation, ..ExportSpec::default() };
    let mut photo = rgb_image(4, 2, |_, _| [9, 9, 9]);
    photo.meta.exif = Some(b"II\x2a\0\xff\xff\0\0 no directory there".to_vec());
    let damaged = write(dir.path(), "a.png", &encode(&photo, Format::Png, &EncodeOptions::default()).unwrap());
    for source in [damaged, dir.path().join("gone.jpg")] {
        let out = write_export(&display(4, 2, 255), &spec, &source, dir.path()).unwrap();
        assert!(!out.warnings.is_empty(), "{}", source.display());
        assert!(photo_info(&out.path).is_none());
    }
    // A picture that never had any loses nothing, so there is nothing to say.
    photo.meta.exif = None;
    let plain = write(dir.path(), "b.png", &encode(&photo, Format::Png, &EncodeOptions::default()).unwrap());
    assert!(write_export(&display(4, 2, 255), &spec, &plain, dir.path()).unwrap().warnings.is_empty());
}

#[test]
fn a_crop_keeps_the_pixels_under_it_and_refuses_one_past_the_edge() {
    // Each pixel holds its own coordinates, so a crop read from the wrong rows or columns shows.
    let mut rgba = Vec::new();
    for y in 0..6u8 {
        for x in 0..8u8 {
            rgba.extend_from_slice(&[x, y, 0, 255]);
        }
    }
    let image = DisplayImage::from_rgba(Dimensions::new(8, 6).unwrap(), rgba).unwrap();
    let part = image.cropped(Region::new(3, 2, 4, 3).unwrap()).unwrap();
    assert_eq!(part.dimensions, Dimensions::new(4, 3).unwrap());
    assert_eq!(&part.rgba[..4], &[3, 2, 0, 255]);
    assert_eq!(&part.rgba[part.rgba.len() - 4..], &[6, 4, 0, 255]);
    assert!(image.cropped(Region::new(5, 0, 4, 1).unwrap()).is_none());
}

#[test]
fn a_turned_picture_keeps_its_pixels_where_its_crop_says() {
    // Each pixel holds its own coordinates, so a pixel put in the wrong place shows.
    let mut rgba = Vec::new();
    for y in 0..6u8 {
        for x in 0..8u8 {
            rgba.extend_from_slice(&[x, y, 0, 255]);
        }
    }
    let picture = Dimensions::new(8, 6).unwrap();
    let image = DisplayImage::from_rgba(picture, rgba).unwrap();
    let region = Region::new(1, 2, 5, 3).unwrap();
    for turns in 0..4 {
        for mirrored in [false, true] {
            let o = repixel_core::Orientation::new(turns, mirrored).unwrap();
            let turned = image.oriented(o).unwrap();
            assert_eq!(turned.dimensions, o.size(picture));
            // Cropping then turning gives the pixels that turning then cropping the moved crop gives.
            let a = image.cropped(region).unwrap().oriented(o).unwrap();
            let b = turned.cropped(o.region(region, picture).unwrap()).unwrap();
            assert_eq!(a, b, "{o:?}");
        }
    }
    // Straightened, it keeps its size, and the centre stays where it was.
    let level = image.straightened(repixel_core::Straighten::new(10.0).unwrap()).unwrap();
    assert_eq!(level.dimensions, picture);
    let centre = |i: &DisplayImage| i.rgba[(3 * 8 + 4) * 4..(3 * 8 + 4) * 4 + 2].to_vec();
    let (before, after) = (centre(&image), centre(&level));
    assert!(before.iter().zip(&after).all(|(a, b)| a.abs_diff(*b) <= 1), "the centre stays: {before:?} {after:?}");
    assert_ne!(level.rgba, image.rgba, "a turn moves the rest");
    // A quarter turn right puts the top-left pixel at the top right.
    let right = image.oriented(repixel_core::Orientation::RIGHT).unwrap();
    assert_eq!(&right.rgba[(6 - 1) * 4..6 * 4], &[0, 0, 0, 255]);
}
