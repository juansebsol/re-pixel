# Architecture

RePixel is one desktop product (`repixel`, plus the `repixel-cli` companion) built from a Cargo workspace of
small crates with one-way dependencies. The shared Craft libraries supply the window, components, theme,
translation, codecs and the AI layer; RePixel's crates hold only what is specific to image enhancement.

## Layers

A crate depends only on crates of a lower layer. `cargo xtask layers` enforces it from `cargo metadata`; a
workspace crate missing from the table in `xtask/src/layers.rs` fails the check.

| Layer | Crate | Holds | Status |
|---|---|---|---|
| L0 | `repixel-gpu` | Selects one Burn device for standard and diffusion models, including opt-in Apple Vulkan on ARM64 Linux | built |
| L0 | `repixel-core` | Ids, validated `Dimensions`, `ScaleRequest`/`ScalePlan` (native AI scale vs. conventional resampling), comparison modes, export settings, job states | built |
| L1 | `repixel-image-io` | Import/export over craft-image-codecs, craft-cms and craft-atomic: bounded reads, header probes, upright decode, sRGB display buffers, thumbnails, never-overwrite exports | built |
| L1 | `repixel-tiling` | Overlapped tile plans, extraction and exact reassembly at a model's scale; blended tiles (a linear fade, or, for a model that takes one tile size, quarter-overlapping windows with a Hann blend kept at full weight on the picture's border and edge padding for small pictures); model-independent, for upstream extraction | built |
| L1 | `repixel-upscale-burn` | The same network on Burn (graphics card through wgpu, Metal shaders on macOS) as a second `craft-ai-engine` runner, the web-photo, text and compression-repair models (RealPLKSR), the photo model (DAT, a transformer), Real-ESRGAN's RRDBNet and the face restorer (GFPGAN); for upstream extraction | built |
| L1 | `repixel-faces` | Faces for a face restorer: found with LightCraft's YuNet detector, cut out square by FFHQ's crop rule, put back with a soft edge and a strength; model-independent, for upstream extraction | built |
| L1 | `repixel-upscale-diffusion` | Kandinsky ImageSR 2.0, a one-step diffusion upscaler, as a `craft-ai-engine` runner (engine `candle-burn`): the transformer with 8-bit weights, on Candle's Metal kernels on a Mac, elsewhere on Burn taking turns with the VAE on the card; the VAE on Burn; one 1024-px tile per request at 1×, 2× or 4×. Also FLUX.2 [klein] 4B, which removes dust and scratches or colorizes, as each request says, on Burn from its published 4-bit file; one 768-px tile per request. For upstream extraction | built; in the app as Fine detail since 0.1.5 ([design](design/kandinsky-imagesr.md)) and as Remove dust and scratches ([design](design/dust-and-scratches.md)) and Colorize ([design](design/colorize.md)) |
| L1 | `repixel-upscale-candle` | Real-ESRGAN's SRVGGNetCompact on Candle (Metal / CPU) as a `craft-ai-engine` runner, and the `.pth` → safetensors converter; for upstream extraction | built |
| L2 | `repixel-inference` | The `AiClient` (with the Candle, Burn and diffusion runners registered), RePixel's roles and tools (`upscale-image`, `upscale-web-photo`, `restore-faces`, `remove-dust`), model install through the shared tool desk, the face model's download from its publishers once its terms are accepted, one tile or face as one client job | built |
| L3 | `repixel-enhancement` | The upscale pipeline: tiles through a `TileRunner`, reassembly, resampling to the size asked for (craft-develop), alpha, progress and cancellation; a model's native scale chosen among several, and the work a run will take worked out before it starts (`workload`); face restoration after it through a `FaceRestorer`; dust and scratches removed before it, changing only the damaged pixels (`remove_dust`), and black and white pictures colorized, keeping their light (`colorize`) | built |
| L3 | `repixel-jobs` | Batch queue, presets, previews | Phase 4 |
| L4 | `repixel-engine` | Authoritative state, the command registry, events, services | built |
| L5 | `repixel-ui-egui` | The desktop interface on the Craft framework: shell, viewport (framework canvas), queue, dialogs, drops, background decoding | built |
| L5 | `repixel-automation` | MCP over craft-mcp-server | Phase 6 |
| — | `repixel`, `repixel-cli`, `xtask` | Executables and the gate | built |

Crates are added with the code that needs them, never as empty placeholders.

```mermaid
graph TD
  app[apps/repixel] --> ui[repixel-ui-egui L5]
  cli[apps/repixel-cli] --> engine
  ui --> engine[repixel-engine L4]
  ui --> craft[craft facade]
  engine --> inference[repixel-inference L2]
  engine --> core[repixel-core L0]
  inference --> client[craft-ai-client]
```

## State ownership and commands

The `Engine` owns the session: the image queue, the selection, the requested output size and the comparison
mode. Every operation is a `Command` (`file.open`, `file.open_folder`, `image.select`, `image.inspect`,
`enhance.set_scale`, `models.status`, …). Its
JSON form is `{"command": "<id>", "args": {…}}`, and `COMMANDS` describes each one: id, summary, query or change,
argument shape, whether it needs a selection.

- The desktop UI dispatches commands from its controls (`RePixelApp::dispatch`) and redraws from the state.
- The CLI parses commands from arguments or JSON and runs them on its own engine.
- MCP (Phase 6) will expose the same registry.

A command that fails leaves the state unchanged and emits no event. A command whose service is missing
(`file.open` in an engine built without the codec probe) reports `Unavailable` with a reason, which the UI shows
as a disabled control and the CLI as exit code 1. `file.open` is all-or-nothing for the files it is given;
`file.open_folder` opens what it can and reports the rest as `skipped`.

Pixels are not engine state. The engine keeps each image's header facts; the desktop interface decodes for
display on background jobs and keeps the selected image's pixels and every image's thumbnail. Only implemented commands are registered; a test checks that the registry
and the `Command` enum match one to one.

Reports never carry file paths, only file names, so automation output and logs do not leak where the user keeps
their images.

## Image-processing flow (built for one model)

1. **Import** (L1): sniff the signature, decode through craft-image-codecs, read orientation, ICC and metadata,
   check `Dimensions` limits (`MAX_EDGE` 65 535, `MAX_PIXELS` 1 Gpx), keep the original untouched.
2. **Plan** (L0/L3): `ScalePlan` splits the request into the model's native factor and a conventional resample
   (`None`/`Down`/`Up`/`Mixed`), so a 6× request on a 4× model is shown as "4× AI + 1.5× resampling".
3. **Tile** (L1/L3): cores of at most 512 px, each with the model's receptive radius (34 px) of real context, so
   the kept parts are exactly a whole-picture run's and need no blending; cancellation between tiles and during one.
   Fine detail runs on fixed, overlapping windows instead; each one's output is brought back to its input's colours,
   then blended ([design/kandinsky-imagesr.md](design/kandinsky-imagesr.md#tint)).
4. **Infer** (shared AI layer): one client job per tile through `craft-ai-client` (an inline PNG each way),
   progress per tile. The engine runs the whole pipeline on its background worker, one job at a time.
5. **Reconstruct and post-process** (L3): place the kept parts at the model's scale, resample to the target
   (Lanczos, craft-develop) when it differs, enlarge alpha from the source (Mitchell) and put it back.
   The `Dimensions` limits hold for the source and the result, not for what the model makes in between: a pass whose
   output is over them is never held whole, each strip of finished tiles is resampled and dropped (`strips.rs`). Such a
   run is refused before its first tile when it needs more memory than the computer has.
5b. **Faces** (L1/L3, when on): find faces in the source, cut each out as a 512 × 512 square, restore it as one client
   job, enlarge it with the upscaler when the result shows it much larger, and put it back with a soft edge
   ([model-support.md](model-support.md#faces)).
6. **Export** (L1): encode (RGB when opaque), embed the sRGB profile, write atomically next to — never over — the
   source, on the worker. When asked, the photo's EXIF goes in as a new block with the tags listed in
   `photo_info.rs`, and the file gets the original's dates. Memory budgets for very large results are still to come
   (Phase 4).

## AI execution flow

`repixel-inference` holds an `AiClient` (`AiClient::standard(AppId "repixel")`, or an isolated store in tests and
with `repixel-cli --ai-store`). It declares one role, `upscale-image`, with capability `image.upscale` and one
`Source` input. `models.status` asks the client whether the role resolves to a runnable model and relays its
reason when it does not. RePixel registers its Candle runner with the client (`ProviderFactory::register_engines`),
installs weights through the shared `ToolDesk` (the binding is in the shared store, as the launcher would make it),
plans and starts one job per tile through the client, and reads progress and cancellation from it. RePixel adds no
downloader, model registry or provider abstraction of its own.

## Viewing flow (built)

1. `file.open` / `file.open_folder` (Open dialogs, drops, the CLI) probe headers through `CodecProbe`: format from
   the signature, upright size, depth, colour model; limits refused before any pixel is allocated.
2. The interface's loader decodes the selected image at full size (visible priority) and every other image once
   for its 256-px thumbnail (background priority), on the host's job queue. Superseded full decodes are cancelled.
3. The decoded image is 8-bit sRGB RGBA: orientation applied by the codec, embedded RGB or grey profiles
   converted by craft-cms (CMYK profiles reported as not applied).
4. The viewport hands it to the framework canvas through a `RasterSource`; the canvas fits it on first show.

## Desktop startup

`apps/repixel` builds the engine's services and calls `repixel_ui_egui::run`, which opens the root window through
the framework's `shell::app::run` (`ShellApp`), installs the framework host (dialog service, job threads) and
builds an `AppShell` on the framework's Graphite theme (dark by default): a status bar (`Bar` with the framework's
zoom and document readout, the queue position, AI availability) and, under a drop target, a body of fixed regions
(`crates/ui-egui/src/panels.rs`). The main column holds the canvas and, under a divider that sets the image list's
height, a view bar (`Bar`: the arrow that hides or shows the image list, Open Images and Open
Folder with the image count; the comparison as icon segments, Fit on Screen, Zoom Out, a zoom slider and Zoom In;
not the framework's `NavigatorZoomRow`, whose typed zoom field keeps Tab, see
[dependency-compatibility.md](dependency-compatibility.md#the-zoom-field-keeps-tab);
and at its end the button that hides or shows the settings column) and the image list at its foot (a framework `Table`: a check box, thumbnail and name, original size, scale, output
size, model, faces, status and a remove button per row). Enhance sits in the viewport's bottom-right corner. The
settings column at the end edge (hidden while no image is open, as the image list is) holds the framework `Navigator` over the selected image and a `Panel` whose body
scrolls (the image's size and output size, then `Section`s for the model, size, adjustments, faces and the image's
facts) with Export pinned in its footer; Export opens a framework `Dialog` with the export choices (format and
quality, name suffix, folder, and what to keep of the original: file dates, photo information, place). The Window menu
shows or hides the settings column and the image list; the image list's height is kept in the settings
(`interface.queueHeight`) and more images scroll in it.

Menus (`crates/ui-egui/src/menus.rs`) are one craft-menu model laid out per platform: the system menu bar on macOS,
the framework's in-window bar elsewhere. Every item, button and key runs a registered command
(`crates/ui-egui/src/commands.rs`) through `RePixelApp::run_command`. Settings (`crates/ui-egui/src/settings.rs`) are
a craft-settings store edited by the framework's Preferences window (`SettingsDocument`); they hold the appearance,
the starting scale and which regions show, and window placement is kept beside them. Nothing
expensive runs at startup: no model loads and no network request is made. `models.status` reads the shared store
file once.

## Background work (target)

Inference and decoding never run on the UI thread. The framework's host `Jobs`/`JobQueue` (priorities, one job
per key, replacement and cancellation) carries UI-initiated work; the AI layer's jobs carry inference.
Interactive previews outrank batch exports and stale previews are dropped by key.

## Automation flow (target)

`repixel-cli mcp --automation-read-root <dir> --automation-write-root <dir>` will serve the command registry over
craft-mcp-server, refusing to start without both roots and refusing paths outside them after canonicalisation.
The launcher, not RePixel, registers the app with the shared `craft-ai-mcp` gateway. Not implemented yet, so the
CLI does not offer `mcp`.
