# Dependency compatibility

Phase 0 milestone: pick one revision of each shared Craft dependency, prove they compile and run together, and
record what was found. Checked on 2026-11-24 on macOS (Apple Silicon), Rust 1.100.0.

## Result

**The selected stack compiles, links and runs together.** In one workspace and one `Cargo.lock`:

| What | Evidence |
|---|---|
| The `craft` framework facade (`ui-app`) builds and opens the RePixel window | `cargo build -p repixel`; the binary ran 8 s with no runtime error. |
| `craft-ai-client` builds next to the framework and answers for RePixel's upscale role | `cargo test -p repixel-inference`: an empty shared store reports `image.upscale` unavailable with the client's reason. |
| `craft-ai-egui` (reviewed upstream against egui `6d518fc`) compiles and draws under the framework's egui `f5025284` | `cargo test -p repixel-ui-egui --test it`: `ai_status` draws the client's real answer in a headless egui context. |
| Every egui package comes from the fork commit the framework is built with | `cargo xtask egui-fork` (calls `craft::egui_fork::check_lockfile`). |
| One copy each of `egui`, `eframe`, `winit`, `wgpu`, `craft-ui`, `craft-i18n` and `craft-ai-core` | `Cargo.lock` has exactly one package of each name. |

`cargo tree -d` still lists duplicated low-level crates pulled by different upstream crates (`objc2` 0.5 and 0.6,
`read-fonts` 0.41/0.43/0.44, `skrifa` 0.44/0.47, `getrandom` 0.2/0.3/0.4, `bitflags` 1/2, `syn` 2/3 and a few
more). None is a shared Craft or UI type; they cost build time and binary size, not correctness. Reducing them
belongs upstream.

## Selected revisions

| Dependency | Source | Revision | Why this one |
|---|---|---|---|
| `craft` (facade) and `craft-xtask` | storytold/craft-libs, branch `next` | `5c5e0d52c387c0a4ae2908a07e476d7584f60362` (2026-11-23) | The revision PhotoCraft pins for the same facade: reviewed by PhotoCraft's CI and in daily use. `next` head (`db144093`, 1 071 commits later) moves several hundred commits a day and has not been through an app's gate. Bump together with PhotoCraft. |
| egui family (14 packages) | storytold/egui | `f5025284445ea19c35f746d96fc0b75468b3f560` | `craft::egui_fork::REV` at the craft-libs pin; the framework is built and tested with it. |
| winit | storytold/winit | `a517b3846ee8457d84ee4975110bfda6797c44dc` (0.30.13) | The same in PhotoCraft, craft-libs and craft-ai-integrations. |
| wgpu (11 packages) | gfx-rs/wgpu, branch `v30` | `b658cd09d1bbf66c65bd7cdcbd74647982ed9930` (30.0.2 and one commit, 2026-12-09) | Release 30.0.2 crashes older Intel drivers on Windows when a card is opened through Vulkan; see the departures below. |
| `craft-ai-client`, `craft-ai-core`, `craft-ai-native`, `craft-ai-egui` | storytold/craft-ai-integrations, `main` | `a822ad5b4db2c0dcd7a43bb62d6d75251fd3f8b5` (2026-11-20) | `main` head at the time of the audit. The repository has no release and says to pin a commit. |
| Rust | rust-toolchain.toml | `1.100.0` (`rust-version = 1.95`) | PhotoCraft's toolchain; craft-libs and craft-ai-egui require 1.95. |

The full `[patch.crates-io]` recipe is in the root `Cargo.toml`. It lists all 14 packages of
`craft::egui_fork::PACKAGES` even though five (`egui_demo_lib`, `egui_extras`, `egui_inspection`, `egui_kittest`,
`egui_system_font_provider`) are not in RePixel's graph yet; cargo prints "patch was not used" for them. They stay
so that adding one of them later cannot silently pull a crates.io copy.

## Departures from the shared rules

- **craft-libs `rev` not on `main`.** Shared agent rule 10 asks for a craft-libs revision merged on `main`. The
  `craft` facade, the UI library (`craft-ui-*`) and the shell exist only on the `next` branch; `main` has no
  `crates/craft`. PhotoCraft makes the same departure. RePixel moves to a `main` revision as soon as the framework
  lands there.
- **An app crate as a dependency.** Shared agent rule 9 says an app should not depend on another app's crates. RePixel
  depends on LightCraft's `lightcraft-faces` (storytold/lightcraft at `ea033fbe1c6dacdc7e1e99ee5a3e9fa0ce35d78c`,
  MIT OR Apache-2.0) for the YuNet face finder and its checked interpreter, because no face detector is in craft-libs
  and copying it would add a third copy (PhotoCraft has its own). Only `repixel-faces` uses it, through `Detector`;
  when the detector moves into craft-libs (a move PR there that keeps its tests), `repixel-faces` switches to that
  crate and this entry goes. The pin moves only in its own change.
- **A Git dependency from outside storytold.** Shared agent rule 10 says Git dependencies come only from storytold.
  RePixel takes wgpu from gfx-rs/wgpu (MIT OR Apache-2.0), at the one commit after release 30.0.2 on its `v30` branch
  ([pull request 10985](https://github.com/gfx-rs/wgpu/pull/10985)). wgpu 30.0.0 to 30.0.2 make an empty descriptor
  pool whenever a card is opened through Vulkan, which Vulkan allows only since 1.3.215. Older Intel drivers on Windows
  crash on it, and RePixel closed before its window appeared
  ([issue 31](https://github.com/juansebsol/re-pixel/issues/31)). When a 30.x release has the fix, the `[patch]` line in
  `Cargo.toml`, the source in `deny.toml` and this entry go.

## Findings

### Two egui revisions upstream

craft-libs `main` and craft-ai-integrations patch egui to `6d518fc799681571963842f95b55a6b68431b15a`; craft-libs
`next` (the framework) and PhotoCraft patch it to `f5025284445ea19c35f746d96fc0b75468b3f560`. An app's
`[patch]` is global, so an app has one of them. RePixel follows the framework. `craft-ai-egui` compiles against
`f5025284` today; its widgets are reviewed upstream only against `6d518fc`, so RePixel's smoke test
(`crates/ui-egui/tests/it/ai_widgets.rs`) is the guard: if the two diverge it fails here first.

The `f5025284` fork asserts in debug builds that a frame's `TexturesDelta` is applied before it is dropped. A
headless test that runs egui without a renderer must `clear()` it (the smoke test does).

### Three copies of `craft-ai-core`

| Copy | Where | Used by |
|---|---|---|
| craft-ai-integrations `crates/foundation/ai-core` | the AI layer's own, "provisional" | `craft-ai-client`, `craft-ai-egui`, engines |
| craft-libs `main` `crates/ai-core` | the accepted contract | nothing in RePixel |
| craft-libs `next` `crates/ai-core` | differs from `main` too | the facade's `ai-core` feature |

craft-ai-integrations' `docs/CORE-SYNC.md` lists three additions that block switching it to the craft-libs copy:
consent terms (`ConsentTerm` and the ledger methods), the shared model folder field (`StoreFile::model_folders`)
and `jpeg::MAX_XMP_FRAGMENTS`. None of them is in either craft-libs copy at the revisions above. The local copy
also has `cost`, `retry` and `segment` modules the `next` copy lacks.

Decision ([0003](decisions/0003-ai-through-craft-ai-integrations.md)): RePixel uses only the craft-ai-integrations
copy, through `craft-ai-client`, and never enables the facade's `ai-core` feature. Cargo would build both copies
side by side without complaint, but their types are distinct, so a value from one cannot reach the other. No
adapter is written: RePixel has nothing to pass between them. The fix is upstream (finishing CORE-SYNC); RePixel
opens no PR for it.

### Nothing upstream upscales yet

- craft-ai-integrations reserves the capability id `image.upscale` (`ai-core/src/capability.rs`) and maps
  ComfyUI's `upscale_models` folders, but no engine has an upscaling runner and the catalogue has no upscale
  tool. Every merged built-in runner returns a greyscale mask; the open PR storytold/craft-ai-integrations#211
  (LaMa) adds the first RGB image result, returned inline, so results over the 32 MiB inline limit still have no
  path (update of 2026-11-24, after the audit).
- The engines read only the models their runners hard-code (SAM 2.1, SAM 3, BEN2/ViTMatte, InSPyReNet); none
  loads an arbitrary ONNX graph.
- `docs/STATUS.md` marks nothing production-ready; real Hugging Face downloads are "not verified".
- LightCraft has an open PR, [storytold/lightcraft#3493](https://github.com/storytold/lightcraft/pull/3493),
  running `realesr-general-x4v3` on LightCraft's own pure-Rust ONNX reader with CPU and wgpu runners and tiled
  upscaling, measured bit-identical to onnxruntime on CPU. It lives in LightCraft's crates
  (`lightcraft-denoise`, `lightcraft-gpu::nn`), which another app must not depend on (shared rule 9).

What this means for RePixel's roadmap is in [model-integration.md](model-integration.md).

### The zoom field keeps Tab

At the pinned craft-libs revision the framework's zoom field (`ZoomField`, in `NavigatorZoomRow`) is documented to
keep the focus on Tab: Tab and Shift+Tab rewrite the typed number and stay, and Escape restores the zoom and stays.
In RePixel's view bar it was the one place Tab could not leave, so keyboard focus never reached the settings column.
The status bar's zoom field (`StatusReadout`) lets Tab move on in RePixel's window.

RePixel's view bar therefore shows Zoom Out, the zoom slider and Zoom In without the typed field
(`zoom_row` in `crates/ui-egui/src/panels.rs`); typed zooms go to the status bar. The test
`tab_passes_the_view_bar_and_reaches_the_settings_column_and_shift_tab_comes_back` guards it. If craft-libs makes
Tab leave the zoom field, the view bar can go back to `NavigatorZoomRow`. RePixel has opened no issue upstream.

## How to re-check

```bash
cargo xtask ci
cargo tree -d --workspace -e normal --depth 0
```

When bumping a pin: move all craft-libs crates together, set the egui `[patch]` to the new `craft::egui_fork::REV`,
run `cargo update -p craft`, then `cargo xtask ci`. A bump is its own change.
