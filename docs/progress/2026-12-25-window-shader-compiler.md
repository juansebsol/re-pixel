# 2026-12-25 — RePixel opens where another program left a shader compiler

[Issue 31](https://github.com/juansebsol/re-pixel/issues/31), a second PC (Windows 11, GeForce RTX 3080): RePixel closed
before its window appeared. The cause is not the Intel one
([2026-12-24-intel-start-crash.md](2026-12-24-intel-start-crash.md)). The log file added there showed it.

## The cause

- On Windows the window draws through Direct3D 12, whose shaders need a compiler. wgpu's own choice loads any
  `dxcompiler.dll` on the search path. RePixel installs none, so the copy it found belongs to another program.
- That copy had no `dxil.dll` with it, so it warned that its output is not signed. wgpu takes the warning for an error
  ([wgpu issue 9737](https://github.com/gfx-rs/wgpu/issues/9737)), and eframe stopped with "Parent device is lost".
- On that PC RePixel opened once `WGPU_DX12_COMPILER=fxc` chose the compiler that is part of Windows.

## The change

- `crates/ui-egui/src/start.rs` leaves the window's graphics setup on Windows to craft-gpu's `configure`, as the other
  Craft apps do. It chooses the compiler that is part of Windows, and `WGPU_DX12_COMPILER` still overrides it.
- It keeps the window on Direct3D 12. OpenGL is now started only where no card can draw the window through Direct3D 12.
  RePixel always started both, and starting OpenGL can crash inside an AMD driver (craft-gpu's notes).
- macOS and Linux are unchanged.

## Not verified

- The change itself has not run on Windows yet. CI builds it there but opens no window. The reporter's PC ran the same
  compiler choice through the setting.
- The compiler choice is tested in craft-gpu. RePixel only calls it, so it has no test of its own here.
