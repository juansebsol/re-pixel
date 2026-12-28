# Dependency inventory

Every direct dependency, what it is for and its status. Revisions are in [dependency-compatibility.md](dependency-compatibility.md).
Status: **in use** (built and exercised by a test), **planned** (needed by a roadmap phase, verified to exist at
the pin, not yet added), **future** (later phases or optional), **unavailable** (needed but does not exist upstream).

## Shared Craft dependencies

| Package | Repository (path) | Licence | Features | Responsibility in RePixel | Direct? | Status |
|---|---|---|---|---|---|---|
| `craft` | craft-libs (`crates/craft`, branch `next`) | MIT OR Apache-2.0 | `ui-app` | Framework facade: shell, components, runtime, theme, i18n, host | direct (ui-egui), xtask | **in use** |
| `craft-ui` and `craft-ui-*` | craft-libs (`next`) | MIT OR Apache-2.0 | via facade | Window shell, widgets, panels | transitive | **in use** |
| `craft-i18n` | craft-libs | MIT OR Apache-2.0 | via facade | Interface text (English as key) | transitive (`craft::i18n`) | **in use** (English only until `repixel.tsv` exists in craft-i18n) |
| `craft-theme`, `craft-behavior`, `craft-host` | craft-libs | MIT OR Apache-2.0 | always on in facade | Tokens, behaviour cores, host services | transitive | **in use** |
| `craft-xtask` | craft-libs (`crates/xtask`) | MIT OR Apache-2.0 | — | Gate step runner | direct (xtask) | **in use** |
| `craft-ai-client` | craft-ai-integrations (`crates/app/ai-client`) | MIT OR Apache-2.0 | default (no engine features: RePixel registers its own runner through `register_engines`) | Shared AI client: role resolution, the shared tool desk (model install), jobs, consent | direct (inference) | **in use** |
| `craft-ai-engine` | craft-ai-integrations (`crates/local/ai-engine`) | MIT OR Apache-2.0 | — | The runner contract (`ModelRunner`, `LoadedModel`, `RunContext`) and its conformance suite | direct (upscale-candle) | **in use** |
| `craft-ai-features` | craft-ai-integrations (`crates/foundation/ai-features`) | MIT OR Apache-2.0 | — | The tool description (`Feature`, `LocalRecipe`, `NativeRoute`, `ModelFile`) the desk installs from | direct (inference, upscale-candle) | **in use** |
| `craft-ai-core` | craft-ai-integrations (`crates/foundation/ai-core`) | MIT OR Apache-2.0 | — | Roles, capabilities, ids | direct (inference) | **in use** |
| `craft-ai-http`, `craft-ai-media` | craft-ai-integrations (`crates/foundation/`) | MIT OR Apache-2.0 | — | The shared downloader's certificate check, proxy rule and address guard, for the one request that finds out why a download failed | direct (inference) | **in use** |
| `craft-ai-native` | craft-ai-integrations | MIT OR Apache-2.0 | — | Shared store and secret store paths | direct (inference) | **in use** |
| `craft-ai-egui` | craft-ai-integrations (`crates/app/ai-egui`) | MIT OR Apache-2.0 | — | Shared model picker, status, consent, job progress widgets | dev (smoke test) | **in use in tests**; in the UI once a runner exists |
| `craft-ai-engine-rten` / `-burn` / `-candle` | craft-ai-integrations | MIT OR Apache-2.0 | client features `rten`, `burn`, `candle` | The shared engines' own runners (masks today) | — | **future**: RePixel's upscaler is its own crate on the contract until it moves upstream ([model-integration.md](model-integration.md)) |
| `craft-develop` (`raster::resample`) | craft-libs | MIT OR Apache-2.0 | facade `develop` | Lanczos and Mitchell resampling from the model's 4× to the size asked for, and of alpha | facade (enhancement) | **in use** |
| `craft-image-codecs` | craft-libs | MIT OR Apache-2.0 | facade `image-codecs` | Signature detection, header probes, decode with EXIF orientation, encode | facade (image-io) | **in use** |
| `craft-cms` | craft-libs | MIT OR Apache-2.0 | facade `cms` | Embedded ICC profiles to sRGB for display; sRGB profile in exports | facade (image-io) | **in use** |
| `craft-atomic` | craft-libs | MIT OR Apache-2.0 | facade `atomic` | Exclusive-create export writes | facade (image-io) | **in use** |
| `craft-dialogs` | craft-libs | MIT OR Apache-2.0 | facade `dialogs` | Native Open dialogs through the host's file service | facade (ui-egui) | **in use** |
| `craft-platform` (`open::open_external`) | craft-libs | MIT OR Apache-2.0 | facade `platform` | Opens a model file's address in the browser when its download failed | facade (ui-egui) | **in use** |
| `craft-ui-canvas` (`Canvas`, `RasterDisplay`, `HandTool`, `ViewCommands`) | craft-libs | MIT OR Apache-2.0 | via facade `ui` | Viewport: zoom, pan, fit, 100%, large-image textures | transitive | **in use** |
| `craft-host` (`JobQueue`, `ThreadJobs`, `Host`) | craft-libs | MIT OR Apache-2.0 | always on | Background decoding, host services | transitive | **in use** |
| `craft-metadata` | craft-libs | MIT OR Apache-2.0 | facade `metadata` | Finds a source's EXIF block, for exports that keep it | facade (image-io) | **in use** |
| `craft-tiff` | craft-libs | MIT OR Apache-2.0 | facade `tiff` | Reads and writes the directories of an EXIF block | facade (image-io) | **in use** |
| `craft-settings`, `craft-keymap`, `craft-menu` | craft-libs | MIT OR Apache-2.0 | facade `settings`, `keymap`, `menu` | Preferences, shortcuts, menu bar (Phase 1–2) | — | **planned** |
| `craft-mcp-server`, `craft-control`, `craft-ai-agents` | craft-libs / craft-ai-integrations | MIT OR Apache-2.0 | — | `repixel-cli mcp`, launcher agents (Phase 6) | — | **future** |
| `craft-gpu` (`configure`) | craft-libs | MIT OR Apache-2.0 | facade `gpu-startup` | How the window reaches the graphics card on Windows: Direct3D 12, OpenGL where that cannot draw it, and the shader compiler that is part of Windows | facade (ui-egui) | **in use** |
| `craft-gpu` (the rest), `craft-texture` | craft-libs | MIT OR Apache-2.0 | — | Viewport textures, large-image pyramids (Phase 2/4) | — | **future** (evaluate against `craft-imaging`) |
| `craft-update`, `craft-suite-account` | craft-libs | MIT OR Apache-2.0 | — | Updates; never required for local processing | — | **future** |
| `craft-testkit`, `craft-media-testkit` | craft-libs | MIT OR Apache-2.0 | — | Test fixtures | — | **future** (with `repixel-testkit`) |
| Shared tiled image inference | — | — | — | Overlapping tiles and reconstruction for image-to-image models | — | **unavailable upstream**; RePixel's `repixel-tiling` is written for extraction |
| Upscaling runner (Real-ESRGAN / SRVGG) | — | — | — | `image.upscale` | — | **unavailable upstream**; RePixel's `repixel-upscale-candle` is written to the contract for extraction |

Fonts come from storytold/craft-fonts through `CRAFT_FONTS_DIR` at build time (not a Cargo dependency); RePixel
uses the framework's default faces and has no font pin yet. Writing systems those lack (Chinese, Arabic, Hindi and
others, in file and folder names) draw with the fonts installed on the computer.

## Third-party crates (direct)

| Crate | Licence | Used by | Why |
|---|---|---|---|
| `serde` (+derive) | MIT OR Apache-2.0 | core, engine | Typed JSON for commands and outcomes |
| `serde_json` | MIT OR Apache-2.0 | engine, CLI, xtask, upscale-burn | Command JSON, `cargo metadata`, RealPLKSR tensor headers |
| `png` 0.18 | MIT OR Apache-2.0 | xtask | Reads the icon's picture and writes the app icon for `cargo xtask icon` (already in the graph through the image codecs) |
| `log` 0.4 | MIT OR Apache-2.0 | inference, ui-egui, app | The steps of the start and what fails, for the log file craft-platform's logger writes (already in the graph through it) |
| `thiserror` | MIT OR Apache-2.0 | core, engine, inference | Error types |
| `clap` (derive) | MIT OR Apache-2.0 | CLI | Arguments |
| `proptest` (dev) | MIT OR Apache-2.0 | core | Property tests for overflow and validation |
| `tempfile` | MIT OR Apache-2.0 | inference, image-io, engine, CLI, UI tests | Temporary model copies, isolated stores and generated fixtures |
| `eframe` 0.37 (default features off; the egui fork through `[patch]`) | MIT OR Apache-2.0 | ui-egui | Opens the window with RePixel's icon, as the Craft apps do (already in the graph through the framework) |
| `raw-window-handle` 0.6 | MIT OR Apache-2.0 OR Zlib | ui-egui | Names the "no parent window" type craft-dialogs' `pump` takes (already in the graph through craft-dialogs) |
| `sys-locale` 0.3 | MIT OR Apache-2.0 | ui-egui | The languages the user reads, which pick the shapes of the characters Chinese, Japanese and Korean share (already in the graph through craft-i18n) |
| `candle-core`, `candle-nn` `=0.11.1` (default features off; `metal` and `accelerate` on macOS) | MIT OR Apache-2.0 | upscale-candle, upscale-diffusion | The network (convolutions, pixel shuffle, upsampling) on Metal and the CPU; safetensors; the safe pickle reader for `.pth` conversion; the diffusion model's transformer on Metal, its blocks quantized to 8 bits (Q8_0) as they are read. The same Candle the shared Candle engine pins |
| `burn` `=0.22.1` (default features off; `std`, `wgpu`, `autotune`, `fusion`, `cubecl` on ARM64 Linux for device setup, and `metal` on macOS; not `persistence`, which brings an embedded database with a cloud-sync client) | MIT OR Apache-2.0 | gpu, upscale-burn, upscale-diffusion | The network on the graphics card (and the diffusion model's VAE): wgpu (Metal, Vulkan, DirectX 12), native Metal shaders on macOS, kernels chosen by measurement. The version the shared Burn engine pins. Brings the GPU stack (cubecl, wgpu) and two unmodified MPL-2.0 crates, `colored` and `buildid` (see `deny.toml` and `NOTICE`) |
| `cubecl-environment` `=0.11.4` (default features off; `std`; not `persistence`) | MIT OR Apache-2.0 | gpu, upscale-burn, upscale-diffusion | Shares a stream for GPU checks and gives each loaded model a stream of its own (`StreamId::allocate`, `executes`), so the tiles the shared engine runs on threads of their own share the model's memory pool instead of keeping one each. Already in the graph through Burn, at the version burn 0.22.1 uses |
| `fs4` `=1.1.0` (default features off; `sync`) | MIT OR Apache-2.0 | inference | Free disk space before the fine-detail model's install (about 12 GB while converting). Already in the graph through the shared client's downloader, at this version |
| `ureq` 3 (default features off; `rustls`, `platform-verifier`), `url` 2 | MIT OR Apache-2.0 | inference | One request after a failed download, to say why it failed: the shared downloader reports every connection failure alike. Already in the graph through that downloader, at the same versions; to be removed when it reports the cause |
| `winreg` `=0.55.0` (Windows only; default features off) | MIT | inference | How much memory of its own a PC's graphics card has, as its display driver records it in the registry (`HardwareInformation.qwMemorySize`), for the fine-detail model's check; no `unsafe` in RePixel. Already in the graph on Windows through craft-libs' `craft-update`, at this version |
| `safetensors` 0.6 | Apache-2.0 | upscale-burn | Reads the weights files (General, the web-photo RealPLKSR and GFPGAN) into Burn tensors after checking every name, shape and type |
| `lightcraft-faces` (storytold/lightcraft, pinned commit) | MIT OR Apache-2.0 | faces | LightCraft's YuNet face finder on its own checked pure-Rust interpreter; brings `ndarray` and `matrixmultiply` (MIT OR Apache-2.0). A departure from shared rule 9 until it moves into craft-libs ([dependency-compatibility.md](dependency-compatibility.md#departures-from-the-shared-rules)) |
| `sha2` 0.10 | MIT OR Apache-2.0 | inference | Checks each downloaded or installed face-model file against its published SHA-256 |
| `accelerate-src` 0.3.2 (macOS, through Candle's `accelerate`) | MIT OR Apache-2.0 | upscale-candle | Links Apple's Accelerate framework, which Candle's CPU matrix multiply then uses |
| `rten`, `rten-tensor` `=0.28.0` (dev) | MIT OR Apache-2.0 | upscale-candle and upscale-burn tests | An independent ONNX runtime (the shared rten engine's) to cross-check each network against an ONNX export (SRVGG: the same weights; RealPLKSR: darktable's export) |

The licence policy for the whole graph is `deny.toml` (the Craft allowlist). `cargo deny check licenses` has not
been run in this environment (cargo-deny is not installed here); run it before a release. A manual check on
2026-11-24 (every resolved package's `license` field from `cargo metadata` against the allowlist, 907 packages)
found two outside it, both already in the graph before the AI runner and both pulled in by the shared
`craft-ai-client`: `option-ext` 0.2.0 (MPL-2.0, through `dirs`) and `libbz2-rs-sys` 0.2.7 (`bzip2-1.0.6`, through
`craft-ai-comfy-env`'s archive support). They are for the shared layer's maintainers to clear or replace. With the
Burn runner (2026-11-24) the graph also holds `colored` and `buildid` (MPL-2.0, unmodified, now allowed in
`deny.toml` under the standard's MPL-2.0 conditions and listed in `NOTICE`). `option-ext` is MPL-2.0 too and is
covered by the same entry.
