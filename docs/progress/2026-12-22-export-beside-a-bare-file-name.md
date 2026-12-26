# 2026-12-22 — `repixel-cli upscale photo.jpg` works from the picture's own folder

Run from the folder that holds the picture, `repixel-cli upscale photo.jpg` enhanced it and then failed with "the
destination is not a folder". `./photo.jpg` or a full path avoided it.

## The cause

A result goes beside its original unless a folder is given. For a bare file name, Rust's `Path::parent` answers with
the empty path, and the export refused it because it is not a folder.

## The change

- **`crates/engine/src/engine.rs`, `export`**: an empty parent now means the current folder. `export.run`,
  `export.run_selection` and the `save` of the `enhance.run` commands all go through this function.
- **`repixel-cli upscale --suffix -big`** works. The argument parser took a value that starts with a dash for an option,
  so only `--suffix=-big` was accepted.

## Tests

`a_picture_opened_by_its_bare_name_exports_beside_itself` in `crates/engine/src/engine.rs` opens a picture by its bare
name with a stand-in upscaler and exports it. The current folder belongs to the whole process, so the test runs itself
again inside the picture's folder. Without the fix it fails with the message above.

## Checks

On an Apple M5 Pro with Rust 1.100.1:
- `cargo xtask ci` passed all 6 steps: 307 tests, none failed or ignored. In the run before it, right after a full build
  and with the computer busy, the diffusion runner's shared engine suite reached its 50-second limit.
- The built command with the General model on a 133 × 200 photo: `photo.jpg`, `./photo.jpg` and the full path each wrote
  `photo-repixel.png` beside the photo, and `--suffix -big` wrote `photo-big.png`.

## Not run

- Windows and Linux, and the app window by hand.
