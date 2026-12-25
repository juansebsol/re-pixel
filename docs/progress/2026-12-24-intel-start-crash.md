# 2026-12-24 — RePixel opens on PCs with older Intel graphics drivers

[Issue 31](https://github.com/juansebsol/re-pixel/issues/31) (0.4.0, Windows 11, Intel UHD Graphics, driver
31.0.101.2140): RePixel closed before its window appeared, and said nothing.

## The cause

- On Windows, RePixel opens the graphics card through Vulkan while the window is being made, to read its name and memory
  for the large models' check (`crates/inference/src/card.rs`, since 0.2.1).
- wgpu 30.0.2 makes an empty descriptor pool whenever a card is opened through Vulkan. Vulkan allows that only since
  1.3.215, and older Intel drivers crash on it
  ([wgpu issue 9845](https://github.com/gfx-rs/wgpu/issues/9845)).
- On the reporter's PC, Windows recorded an access violation in `igvk64.dll`, Intel's Vulkan driver. RePixel opened
  there once `CUBECL_WGPU_DEFAULT_DEVICE=off` kept it from opening the card.

## The change

- **wgpu** comes from its own repository, at the one commit after release 30.0.2, which has the fix. No other
  package changed version. It is a departure from shared rule 10 until a 30.x release has the fix
  ([dependency-compatibility.md](../dependency-compatibility.md)).
- **A log file**, `logs/repixel.log` in the settings folder, through craft-platform's logger. The steps of the start are
  logged before they are taken, so after a crash inside a driver the last line names the step. Warnings, errors and
  panics are in it too. Before, a start from the menu showed them to nobody ([development.md](../development.md)).
- The bug report form says where the log file is.

## Not verified

- The fix has not run on a PC with an older Intel driver. Windows installers built from this change are for the reporter
  to try.
- No test guards it: only such a driver crashes.
- Whether the models that need a graphics card run on Intel graphics is still unknown.
