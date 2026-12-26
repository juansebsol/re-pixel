# 2026-12-22 — Exports can keep the photo's information

Community request 7 ([GitHub issue #19](https://github.com/juansebsol/re-pixel/issues/19)), second part. An export
carried only the colour profile, so photo programs that sort by the date taken could not place an enhanced photo.

## Changed

- **Export window and Preferences:** a check box, "Keep the photo's information", off by default and remembered. While
  it is on, a second one, "Include where the photo was taken", also off by default.
- **CLI and automation:** `repixel-cli upscale --keep-photo-info`, with `--keep-location` for the place, and
  `photo_info` (`none`, `without_location`, `with_location`) in every `spec`. A `spec` without it works as before.
- **Kept:** when it was taken, the camera, lens and exposure, the description, author and copyright; from JPEG, PNG,
  WebP and TIFF originals, into PNG and JPEG.
- **Corrected:** the rotation (the pixels are upright already), the size and the colour space.
- **Left out:** the place, unless asked for; the thumbnail; the camera maker's own data; serial numbers and the
  owner's name. XMP and IPTC (captions and keywords from photo editors) are not read.
- **Damaged information** never fails an export: what can be read is kept, and the export says that a part is missing.
  A photo without any is exported without a note.

## How

- `crates/image-io/src/photo_info.rs` writes a new EXIF block from a list of tags instead of editing the original's.
  An unknown tag, which may name a person or a place, therefore stays behind.
- It reads at most three directories and never follows a pointer on its own, so a hostile file cannot make it loop.
- Text that is not UTF-8 is read as Latin-1, so an old "©" is kept.
- No new package: the facade features `metadata` and `tiff` of craft-libs, which the codecs already used.

## Tests

- Each source format to each export format: nothing by default, the date and camera when asked, the place only when
  asked too.
- The new block has the export's size, no rotation, sRGB, and no maker note, serial number or thumbnail.
- Hostile-input sweep: a block cut at every length and with every byte changed never panics, and never lets the place
  through when it was not asked for.
- In the window: the place is offered only with the photo's information, and starts off.
