# Model integration

How the first real model reaches RePixel, given what exists upstream on 2026-11-24
([dependency-compatibility.md](dependency-compatibility.md)).

## What exists

- **craft-ai-integrations**: the client, roles, consent, jobs, the shared store, three engines (rten, Burn,
  Candle) and their runner contract (`ModelRunner`/`LoadedModel` in `craft-ai-engine`). The capability id
  `image.upscale` is reserved. No runner upscales; every built-in runner returns a greyscale mask.
- **LightCraft** ([storytold/lightcraft#3493](https://github.com/storytold/lightcraft/pull/3493), open, conflicting
  with `main` on 2026-11-10): a pure-Rust ONNX reader and CPU/wgpu runners that run `realesr-general-x4v3`
  (SRVGGNetCompact), tiled upscaling with a model scale and a result scale, a model manifest with SHA-256 and a
  self-test. Stacked on [storytold/lightcraft#3279](https://github.com/storytold/lightcraft/pull/3279) (AI denoise
  for finished pictures). Measured: CPU bit-identical to onnxruntime on a 16×16 tile; GPU within 3e-6 of CPU;
  256-px tile 0.28 s GPU / 2.9 s CPU on an Apple M2; 1200×900 → 2400×1800 in 11.5 s at 322 MB peak.
- Related open requests: [storytold/lightcraft#2438](https://github.com/storytold/lightcraft/issues/2438),
  [storytold/photocraft#2942](https://github.com/storytold/photocraft/issues/2942) (PhotoCraft's
  [#10780](https://github.com/storytold/photocraft/issues/10780) was closed as its duplicate),
  [storytold/photocraft#6066](https://github.com/storytold/photocraft/issues/6066),
  [storytold/photocraft#8755](https://github.com/storytold/photocraft/issues/8755).

## What RePixel built (2026-11-24)

Waiting for an upstream runner would leave the app without its core function, so the runner is written in this
repository **to the shared contract**, in crates meant to move upstream unchanged:

- `repixel-upscale-burn` (L1): the same network on Burn 0.22.1 — the version the shared Burn engine pins — on the
  graphics card through wgpu, with native Metal shaders on macOS, autotuned kernels, fused element-wise passes and
  the autotune results kept on disk. Engine `burn`; it reads the same safetensors file and passes the shared runner
  conformance suite. Every call into Burn is guarded, so a GPU failure is an error, not a crash.
- `repixel-upscale-candle` (L1): SRVGGNetCompact on Candle (the Metal GPU and the processor together on macOS, the processor elsewhere) as a
  `craft_ai_engine::ModelRunner` (engine `candle`, model `realesr-general-x4v3`, capability `image.upscale`, one
  `Source` image in as an inline PNG, one PNG out). It passes the shared runner conformance suite. It also holds the
  `.pth` → safetensors converter ([model-licensing.md](model-licensing.md)).
- `repixel-upscale-diffusion` (L1, 2026-12-06): Kandinsky ImageSR 2.0 as a runner on the same contract (engine
  `candle-burn`, model `kandinsky-imagesr-2.0`, capability `image.upscale`): one square tile in (256, 512 or 1024 px
  for 4×, 2× or 1×) with an optional `creativity` from 0 to 8, the 1024-px tile out. The transformer runs on Candle
  with 8-bit weights, the VAE on Burn; both are guarded. It passes the shared runner conformance suite and matches
  the publisher's own pipeline within 46–50 dB. Registered with the client as the tool `upscale-fine-detail` and
  run through the engine, the command line and the panel (as "Fine detail", with its "New detail" strength; step 6
  of [design/kandinsky-imagesr.md](design/kandinsky-imagesr.md)).
- `repixel-tiling` (L1): overlapped tile plans and exact reassembly, model-independent; since 2026-12-06 also
  quarter-overlapping windows blended by a boundary-aware Hann window, as Kandinsky ImageSR's pipeline tiles, for any
  model that takes one tile size (`TileRunner::windows` in `repixel-enhancement`). Unlike that pipeline,
  `repixel-enhancement` takes the model's tint off each tile first (`TileRunner::tints_tiles`).
- `repixel-inference` (L2) registers both runners with the shared client's engine registry
  (`ProviderFactory::register_engines`), describes the tool as a catalogue `Feature` with two `NativeRoute`s (Burn on
  the graphics card first, Candle on the processor), and installs a weights file for both through the shared
  `ToolDesk::enable_native_with`. Where a card answers on macOS the graphics-card route is RePixel's choice: on a new
  tool it is the one bound, and an install over an earlier processor-route choice moves RePixel's own binding
  (`AiClient::bind`) to it; a model chosen elsewhere is never replaced — the same calls the launcher's setup
  makes — so the binding lives in the shared store and other Craft apps and the launcher see it. Each tile is a job
  of the shared client (`plan`, `start`, `poll`, `cancel`); the client keeps one loaded model per connection.
- `repixel-enhancement` (L3) runs the tiles, reassembles them, resamples to the size asked for with craft-develop's
  resampler and carries alpha across; the engine runs it on a background worker (`enhance.run`, `job.cancel`,
  `export.run`).

Tiles keep each request far under the client's 32 MiB inline limit (a 580-px input tile comes back as at most a
2320-px PNG), so the oversized-result question of the upstream drafts no longer blocks RePixel, though a shared
answer is still worth having.

**Departure from shared rule 9.** The rule asks for reusable code (the runner, tiling) to live upstream rather than
in an app. It lives here until the maintainers choose where it goes; the crates depend on nothing RePixel-specific,
so moving them is a move, not a rewrite. The proposal drafts in [upstream/](upstream/README.md) describe it.

## The upstream path RePixel proposes

The shared rules say an app must not depend on another app's crates and that reusable code belongs upstream. So
RePixel does not copy LightCraft's runtime and does not write a third ONNX interpreter. The proposed order:

1. **Upstream the runner, not into RePixel.** An `image.upscale` runner in craft-ai-integrations for
   `realesr-general-x4v3`, on whichever path the maintainers prefer:
   - (a) a `craft-ai-engine-rten` runner: rten already reads ONNX files unmodified; operator coverage for this
     graph (`Conv`, `PRelu`, `DepthToSpace`, `Resize`, `Add`, `Clip`) has to be verified; or
   - (b) LightCraft's ONNX reader and runners extracted into a shared crate, then wrapped as an engine.
   Both need an RGB image output path in the engine (`Output` with an image payload larger than the 32 MiB inline
   limit, so `Payload::handle`).
2. **A catalogue entry** (`ai-features/src/catalogue/`): a `Feature` with capability `image.upscale`, a
   `NativeRoute` and a `ModelFile` with source, SHA-256, size and licence, once the licence decision in
   [model-licensing.md](model-licensing.md) is made. LightCraft's pinned Hugging Face export of
   `realesr-general-x4v3` (revision `488e5dda`) is the obvious candidate.
3. **Tiling** as a shared helper (rten's crate-private `matte/plane.rs` and LightCraft's `upscale_rgb` already do
   overlapped tiling), so each image-to-image runner does not re-implement it.
4. **RePixel** then drops its own runner crate, turns on the engine feature of `craft-ai-client`, and keeps the
   job, preview and batch workflow on top (`repixel-enhancement`).

None of this has been posted upstream yet. Drafts of the issues (the model proposal, oversized results, shared
tiling) and of a comment on storytold/lightcraft#3493 are in [upstream/](upstream/README.md); posting them is the
repository owner's decision.

## Installing the model (development)

```bash
repixel-cli models install path/to/realesr-general-x4v3.pth   # or a converted .safetensors
repixel-cli models status
repixel-cli upscale photo.jpg                                 # writes photo-repixel.png beside it
```

In the app: Image → Install Model… (or the button in the Enhancement panel when no model is available). The file is
converted into the models folder and registered with the shared AI client. The models folder is the one chosen for
downloads in the shared store (Preferences → Models, `repixel-cli models folder DIR`, or another Craft app), or else
`models` beside the shared AI folder; models installed before a change stay where they are and keep working
([decision 0008](decisions/0008-choosing-the-models-folder.md)). `CRAFT_AI_DIR` moves the shared AI folder (store
and models) for an isolated session, and `repixel-cli --ai-store FILE` uses an isolated store with models beside it.

### When a download fails

The shared downloader reports every connection failure as "could not reach the model source". After one, RePixel asks
for the first byte of the same address with the same settings (`crates/inference/src/reach.rs`) and reports the cause it
finds: the site's name was not found, it leads to a private address (a VPN's or proxy's stand-in addresses, some ad
blockers), the connection was blocked, cut or not answered, the certificate was not accepted, or the proxy refused.
Nothing is asked while downloads work.

The window that then opens says what happened and what to do, and lists the files still missing with a button that opens
each in the browser. The files chosen there, or given to `repixel-cli models install-files MODEL FILE...`, are recognised
by size and SHA-256, copied into the models folder and installed with the checks of a download. This works for every
model. A download that fails for another reason (a full disk, no graphics card) is reported in the panel only.

## Without a model

RePixel's interface and CLI report AI upscaling as unavailable, with the shared client's own reason. No control
pretends to enhance, and no conventional resize is presented as AI output.
