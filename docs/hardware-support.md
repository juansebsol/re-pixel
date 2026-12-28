# Hardware support

**Verified today:** the desktop window builds and runs on macOS on Apple Silicon (Rust 1.100.0), and the
`realesr-general-x4v3` model runs there on the **graphics card through Burn** (wgpu with native Metal shaders): the
route RePixel prefers on macOS. The processor route (Candle, with Apple's Accelerate, sharing tiles with Candle's own
Metal kernels) remains for computers where no card answers. Both match an independent ONNX runtime within 1/255.
Windows registers the graphics card when one answers. General and Art default to the CPU there. Windows installers (x64, ARM64) are built and test-installed on GitHub's runners
([packaging/](../packaging/README.md)), which have no graphics card. On one Windows PC with a card (an NVIDIA RTX 3070,
8 GB), every model has run in the CLI. Photo (both versions), Web photo, Text, Compression repair, Faces and Fine
detail ran through Burn on Vulkan. General and Art ran on the processor through Candle, the route RePixel binds there.
In the window, Photo, General with Faces and Fine detail have run
([2026-12-09](progress/2026-12-09-windows-card-memory-and-window.md),
[2026-12-09](progress/2026-12-09-windows-every-model.md), [2026-12-09](progress/2026-12-09-fine-detail-on-pcs.md)).
Removing dust and scratches has run on the same PC (reported 2026-12-22); its speed and memory there were not measured.
Colorize uses the same model with the same work as one of its tiles. There it took 180–219 s for a 1067 × 1600 picture,
loading included, with at most 3.7 GB of the card's memory for RePixel and 5.0 GB in use on the whole card (2026-12-25).
A large scan has many tiles, so removing its dust can take hours on such a card; that is worked out, not measured.
Fine detail is offered on Windows PCs with a graphics card with at least 4 GB of its own memory and at least 16 GB of
memory, or 8 GB for its [light version](#fine-details-light-version-2026-12-26) ([below](#fine-detail-on-a-pc-2026-12-09-rtx-3070-8-gb), [4 GB](#fine-detail-on-a-4-gb-card-2026-12-11)). On
Linux (a preview since 0.3.0) the window has run from source on one desktop, KDE on Wayland
([issue 7](https://github.com/juansebsol/re-pixel/issues/7)), and the packages are installed and their CLI run on
GitHub's Ubuntu and Fedora machines, x86_64 and aarch64, which have no graphics card
([progress](progress/2026-12-11-linux-packages.md)). Machines without a hardware GPU cannot download the large models. In
an earlier community test with the Linux restriction removed, it ran on an AMD Radeon RX 7900 XT: a 410 × 531 image enlarged 4× to
1640 × 2124 in 429.4 s, without errors (reported 2026-12-15). No other model has been measured there.

## Linux hardware checks

RePixel matches Burn's selected GPU to a Vulkan or OpenGL adapter and checks that it can compute. Software renderers and unidentified adapters cannot download Fine detail or the shared dust and color model. Full Fine detail, dust removal and colorization need 15 GiB of reported RAM. Light needs 7 GiB with dedicated graphics. On shared GPUs both versions keep the 15 GiB check because the GPU uses system memory too. A nominal 16 GB computer may reserve some RAM for hardware.

RePixel sizes GPU tiles to fit the selected Linux adapter. These are the largest square inputs allowed by the published models on the tested M1, including context.

| Model | OpenGL (128 MiB) | Apple Vulkan (512 MiB) |
| --- | ---: | ---: |
| General and Art on Burn | 724 × 724 | 1024 × 1024 |
| Compression repair, Web Photo and Text | 512 × 512 | 768 × 768 |
| Photo | 181 × 181 | 256 × 256 |
| Photo Fast | 181 × 181 | 362 × 362 |

General and Art keep their CPU limits. The desktop normally sends at most 580 × 580 for these two models. Photo reads the output width and attention head counts from the weights. It checks the space for each tile after padding both sides to multiples of 32. A Photo model with 128 output channels fits a 128 × 128 tile on the M1’s OpenGL driver. When the adapter limit is unknown, RePixel keeps the usual model limits.

On Linux, General and Art on Burn read the feature width from the weights. A 128-channel General model fits a 512 × 512 tile on the M1’s OpenGL driver. Web Photo reads the widths of the layers it uses. A 160-channel mixer fits a 457 × 457 tile on the same driver.

General, Art and Web Photo require 4× weights. RePixel checks the scale and available tile size before replacing the installed file. Web Photo needs a tile edge of at least 81 pixels to leave room for overlap. It also checks for missing tensors, incorrect shapes and unsupported data types.

General and Art use Candle for compatible half-precision or mixed-precision imports. The Burn GPU route requires 32-bit floats for every convolution, bias and activation slope in the primary file. Each 3×3 convolution adds one pixel of context around a tile. Candle plans each tile with a 1.25 GiB working budget per device. That includes overlapping tensors and temporary buffers for 3×3 convolutions. Wider networks use smaller tiles. Before loading, Candle adds an allowance for the model files and converted weights based on file sizes. The app also needs memory for the image, runtime and export.

General blends denoise weights in 32-bit precision. Strengths below 100% require a compatible companion file. Adding, replacing or removing the companion file during a run stops the image. The next run loads the current weights. If the companion is missing, incompatible, malformed or contains non-finite values, open Adjustments and choose **Reset denoise to 100%**. General then uses its original weights. Reinstall the denoise weights to use lower strengths.

You can download or install a named model while another model processes images. Jobs that need the same model must wait for its installation to finish, and vice versa. For a single file whose model RePixel has to identify, finish queued and running enhancements first. If another program changes the selected weights while RePixel is processing an image, the enhancement stops. Run the image again after the replacement finishes.

Reinstalling an upscaler releases its loaded copy so the next request uses the new weights. RePixel also refreshes the cached tile limit when the path, file size or modification time changes. Linux checks file identity and change time as well.

The driver also limits the size of a single GPU buffer. Even in low memory mode the decoder stores a full layer of 256 channels. Fine detail needs a buffer of 512 MiB with FP16 or 1 GiB with FP32. Dust removal and colorization need 288 MiB with FP16 or 576 MiB with FP32. The transformer widens 512 tokens at a time on Linux, so each FP32 batch takes 36 MiB. An Apple M1 tested on Linux exposed a 128 MiB OpenGL limit, so these models cannot run on that configuration.

General and Art prefer the GPU on integrated Linux systems. Dedicated cards use block transfers for large models and require 4 GB of graphics memory. If the driver does not expose its size, confirm the capacity before downloading. Linux time estimates appear after a local run.

For dedicated Linux cards RePixel reads VRAM from the selected PCI device through sysfs or NVIDIA's `nvidia-smi`. Before the first Fine detail tile it checks the available VRAM again, including allocations held by this process. The check uses the same 3.5 GiB reported minimum as installation on a nominal 4 GB card. On AMD, RePixel treats available VRAM as unknown if it cannot read a process record, identify an AMD client’s card or read that client’s VRAM usage. An explicit zero still counts as zero. On NVIDIA, RePixel uses the single-card XML report to include Vulkan graphics processes. Linux's `timeout` stops each NVIDIA query after two seconds. If either tool is missing or the report is incomplete, the measurement is unknown. An unknown free-memory reading does not block a run.

Fine detail defaults to low memory mode on Linux. It uploads one block at a time and processes large layers in strips. On shared GPUs it reads each packed block from the open weights file as needed. Each tile reads the file again. On Linux, stride-one VAE convolutions use matrix products. The transformer uses half precision for 8-bit products and attention where the GPU supports FP16 and lacks BF16. On integrated GPUs, set `REPIXEL_FINE_DETAIL_MEMORY=auto` to keep weights on the GPU and retry once in low memory mode after a recognized allocation failure. Use `unified` to disable the retry or `low` to start with strips. A device reset or an operating system kill ends the run.

### Experimental Vulkan on Apple silicon

On ARM64 Linux, start this build with `REPIXEL_APPLE_VULKAN=1 repixel` to let all Burn models use an integrated Apple M-series Vulkan adapter even if it reports no conformance version. Only enable this for testing. If setup fails, RePixel falls back to normal GPU selection and buffer checks. Unset the variable to restore the default. The 128 MiB OpenGL limit on the tested M1 still prevents Fine detail from running through OpenGL.

General and Art use this device when bound to Burn. Reinstall either model to move an older processor binding to the GPU. Photo, Photo Fast, Web Photo, Text, compression repair, face restoration, both Fine detail versions, dust removal and colorization share the device. The window renderer, face detector and CPU routes are independent.

The experimental path submits up to two GPU tasks at once. On FP16 adapters it limits each storage binding to at most 512 MiB, which also bounds CubeCL’s bandwidth probe. The VAE processes large layers in strips even when the transformer stays on the GPU. It caps the usual FP32 convolution scratch matrix at 36 MiB and releases unused buffers before each change in spatial resolution. At synchronized layer and block boundaries, it checks Linux memory pressure. When the ten-second `full` average reaches 1%, it releases idle GPU buffers and pauses for 16 ms. A missing pressure file leaves the computation running.

When Apple Vulkan initializes CubeCL first, RePixel uses one or two samples per kernel candidate with the default adaptive tuning budget. This affects the process, including later models. Existing runtimes and custom sample budgets keep their settings. RePixel does not save tuning results to disk.

An [earlier build on a 16 GB M1](https://github.com/nabekhan/re-pixel/blob/75e9256/docs/progress/2026-12-26-m1-throughput.md) completed a 4× Fine detail tile in 162 seconds at 48.06 dB against the publisher’s crop. Three further tiles in the reference test took 96–101 seconds each in the final run. The [earlier experiments](https://github.com/nabekhan/re-pixel/blob/75e9256/docs/progress/2026-12-26-m1-memory.md) used different build settings. Those measurements predate the Light and GPU reset changes.

### Checking a Linux build

Run the synthetic GPU tests from the checkout before reporting hardware support. The flag makes a missing hardware adapter fail the test. With `REPIXEL_APPLE_VULKAN=1` it also fails if Apple Vulkan setup falls back to another device. Record the adapter and any skipped checks. Full model comparisons still require cached weights.

```sh
REPIXEL_GPU_REQUIRED=1 cargo test -p repixel-upscale-burn -p repixel-upscale-diffusion -p repixel-inference --test it -- --nocapture --test-threads=1
```

To time all four reference images on Apple Vulkan, run the following with verified Fine detail weights in the model cache. The first tile includes kernel tuning. The other three reuse the same model.

```sh
REPIXEL_APPLE_VULKAN=1 REPIXEL_GPU_REQUIRED=1 REPIXEL_MODELS_REQUIRED=1 \
  cargo test --release -p repixel-upscale-diffusion --test it the_real_model_matches_the_publishers_pipeline -- --exact --nocapture
```

To compare memory modes on an integrated Linux GPU, put the verified Fine detail files in `models/cache/kandinsky-imagesr-2.0/`. Run the same 4× tile in separate processes. The test reports load time, tile time and image quality against the publisher’s reference crop.

```sh
for mode in low auto unified; do
  echo "$mode"
  REPIXEL_GPU_REQUIRED=1 REPIXEL_MODELS_REQUIRED=1 REPIXEL_FINE_DETAIL_MEMORY="$mode" \
    cargo test -p repixel-upscale-diffusion --test it the_installed_runner_matches_the_publisher_on_a_real_tile -- --exact --nocapture
done
```

RePixel keeps two questions apart: what draws the window (the framework's wgpu renderer) and what runs a model
(a Craft AI engine). A GPU that wgpu can draw on is not proof that an engine can run a given network on it. On
Windows the two use different interfaces to the same card: the window draws through Direct3D 12 and the models on the
card compute through Vulkan, because wgpu's Vulkan window closed whenever a model kept the card busy for more than a
second.

Desired targets:

| Platform | Inference goal | Upstream engine facts (2026-11-24) |
|---|---|---|
| macOS Apple Silicon | Metal | **verified**: Burn on wgpu with Metal shaders (preferred); Candle Metal with the CPU (fallback) |
| Windows / Linux NVIDIA | CUDA or wgpu | Windows, one RTX 3070 (2026-12-09): Photo, Web photo, Text, Compression repair, Faces and Fine detail ran through Burn on Vulkan (Fine detail measured below, the others not benchmarked); General and Art run on the processor there. Linux: no model run on a graphics card yet. No CUDA build in any Craft engine |
| Windows / Linux AMD, Intel | wgpu | RePixel's Burn route builds for wgpu (Vulkan/DX12) but has not run there |
| Any | CPU baseline | Candle CPU (RePixel's runner, alone when there is no GPU; verified on macOS only); rten (SIMD), Burn ndarray |
| FreeBSD | CPU | not built |

Which route runs is the shared client's choice for the upscale tool; `repixel-cli models status`, the Enhancement
panel and the status bar name its devices ("Metal GPU", or the Candle route's "Metal GPU + CPU" or "CPU"). On the
Candle route, `REPIXEL_DEVICES=cpu`, `gpu` or `both` overrides the devices, for measuring and diagnosing. The status bar names the model,
not the devices; a diagnostics view showing the devices actually used, the precision and any fallback is still to
come. CPU inference is never presented as GPU acceleration.

## Measured speed (2026-11-24, Apple M4, `realesr-general-x4v3`, float32)

Per tile pixel (context included), one 580-px tile repeated, release build:

| Route | Per pixel | 580-px tile |
|---|---|---|
| **Burn, wgpu with Metal shaders, autotune and fusion** (preferred) | **2.0 µs** | **0.69 s** |
| Burn, wgpu with WGSL, no autotune or fusion | 17 µs | 5.75 s |
| Candle Metal | 20–21 µs | 6.8–7.2 s |
| Candle CPU with Accelerate | 10.6 µs | 3.6 s |
| Candle Metal and CPU sharing each tile | 9.9 µs | 3.3 s |

Whole pictures (`repixel-cli`, dev build, quiet machine):

| Picture | Candle Metal (first runner) | Candle Metal + CPU | Burn on the graphics card |
|---|---|---|---|
| 960×640 → 3840×2560, enhance only | 15.9 s with export | 9.7 s with export | 2.5 s warm; about 7 s for the first picture of a run |
| 1920×1280 → 7680×5120, enhance only | — | — | 9.8–10.2 s warm; 12.7–15.3 s first of a run |
| 1920×1280 → 7680×5120, with PNG export, first of a run | 63.9 s | 40.5–45.6 s | 14.6 s |

End to end that is about 4 µs per source pixel on the graphics card against 16–18 µs before, and the tile's context
borders (34 px each side) are a third of the work at the current 512-px tile cores; larger cores would suit the
graphics card but not the processor route's memory, so the size is the same for both for now.

What the numbers say:
- Burn's speed comes from its build features: `metal` (native Metal shaders, which reach the GPU's matrix units),
  `autotune` (each convolution's kernel chosen by measuring) and `fusion` (element-wise passes joined). Without them
  it was no faster than Candle.
- The first picture of a run pays for autotune: a few seconds, once per tile size. Each picture is cut into tiles of
  one size, so that is once per picture size. Keeping the measurements on disk (Burn's `persistence`) would remove it
  between runs but brings an embedded database with a cloud-sync client, so it is left off.
- Dev builds compile dependencies without debug assertions; with them, the GPU route ran about three times slower.
- Candle's Metal convolution reaches about 0.1 TFLOPS on this network's 64-channel layers; with Accelerate, the
  processor is about twice as fast as Candle's GPU path. Half precision did not help Candle. A tile's PNG round trip
  costs about 40 ms, so raw tiles are not worth it.

## The web-photo model (2026-11-25, Apple M4, `4xNomosWebPhoto_RealPLKSR`, float32)

The graphics card through Burn only; there is no processor route. `repixel-cli upscale --model web-photo`, dev
build:

| Picture | Time |
|---|---|
| 624×624 → 2496×2496, as is, first picture of a run | 23–25 s |
| the same, each further picture of that size | about 6.5 s (about 17 µs per source pixel) |
| 624×624 → 2496×2496, Auto real detail (shrunk ¼, two passes) | 23 s, first of a run |
| 1248×1248 → 4992×4992, as is (four blended tiles), with PNG export | 56 s, first of a run |

The network does about six times the arithmetic of the General model per pixel (28 blocks of 64 features with a
17×17 kernel, against 32 small layers), and runs about eight times slower. The first picture of each size spends
most of its time choosing kernels (autotune, about 17 s here), as the General model does, but longer.

## Fine detail on a PC (2026-12-09, RTX 3070 8 GB)

Where a card's memory cannot be read, Fine detail is refused unless the person confirms the card has enough (8 GB
then, 4 GB since 2026-12-11) and accepts the risk; a card read as smaller is refused outright
([progress](progress/2026-12-09-fine-detail-unread-card.md)). No such card has been tried.

Windows 10, NVIDIA RTX 3070 with 8 GB of its own memory (driver 566.03), 64 GB of memory; release build. The
transformer, in RePixel's 8-bit file, runs on Burn over Vulkan with its activations in 32-bit floats (WGSL has no
bf16), and takes turns with the VAE on the card: it waits in the PC's memory while the VAE works
([design/windows-linux.md](design/windows-linux.md#graphics-cards-off-the-mac)).

| | Window, 2× on the sample (1067 × 1600) | CLI, 4× on a 512-px crop of it |
|---|---|---|
| Tiles | 16, all finished | 9, all finished |
| First tile (the model loaded and its kernels chosen) | 124 s | 124 s |
| Each further tile | 44–47 s | 46–48 s |
| The process's card memory, first tile | 7.14 GB dedicated, 0.54 GB shared at peak | 7.02 GB dedicated, 0.37 GB shared |
| The same, every further tile | at most 5.45 GB dedicated; 0.17–0.20 GB shared | at most 5.28 GB; 0.06 GB shared |
| The whole card (`nvidia-smi`), peak | 7.8 of 8 GB | 7.8 of 8 GB |
| The PC's memory in use (working set) | at most 5.1 GB | at most 4.8 GB |

The window's 16 tiles were the sample shrunk to its real detail (Auto) and run in two passes. Since 2026-12-16 Fine
detail takes it as it is, in 12 tiles at 2×.

- **8 GB is close to the limit on the first tile.** With the Windows desktop and other programs holding about 0.8 GB
  of the card, the first tile took the card above 7.5 GB twice, for about 1.5 s in all, leaving 0.4 GB free at the
  least. Games, video editors and other programs that use the card should be closed first. After the first tile the
  card has 2–2.5 GB to spare.
- **Stop**, pressed during four tiles in a row, ended each before it finished: the card went idle 10–15 s after each
  tile began, against 45 s for a whole tile, and the window stayed open.
- **Installing** (`repixel-cli models download fine-detail`, about 26 MB/s): 8.1 GB fetched in about 5 minutes,
  converted to the 4.2 GB 8-bit file in 91 s, then loaded once and the original deleted; 6.9 minutes in all. The
  folder held 12.3 GB at most, within the 12.9 GB the download asks to be free.
- **Windows counts the card's memory in the process's private bytes**, so Task Manager shows the program using about
  10–12 GB while it runs; what it uses of the PC's memory is the working set above.
- Tested on this one card only. AMD and Intel cards with 8 GB should run it through the same Vulkan route; none has
  been tried.

## Fine detail on a 4 GB card (2026-12-11)

Since 2026-12-11 Fine detail is offered on Windows PCs whose card has 4 GB of its own
([progress](progress/2026-12-11-fine-detail-4gb-card.md)). Where the model takes turns with the VAE (on a PC), the
transformer goes to the card a block at a time and the VAE makes its large layers in strips. Measured through Burn on an
Apple M4 with the model taking turns as on a PC, a 1024-px tile held at most 2.5 GB of Burn's memory, against 5.0 GB
before; a warm tile took about as long.

On the RTX 3070 of the section above, the CLI ran at 4× on a 512-px crop of the sample, in 9 tiles (10 requests then:
Auto shrank the crop to its real detail and ran a small first pass; since 2026-12-16 Fine detail takes it as it is,
[progress](progress/2026-12-16-fine-detail-takes-a-measured-picture-as-it-is.md)). GB here are
2³⁰ bytes. For a 4 GB card, another program held all but 3.3 GB of the card
([progress](progress/2026-12-11-fine-detail-4gb-card-on-the-rtx-3070.md)):

| | Before (`main`) | Now | Now, a 4 GB card simulated |
|---|---|---|---|
| First tile | 122 s | 82 s | 82 s |
| Each further tile | 45–46 s | 45 s | 46–47 s |
| The process's card memory, first tile, peak | 6.95 GB dedicated, 0.23 GB shared | 4.61 GB dedicated, 0.05 GB shared | 3.46 GB dedicated, 1.24 GB shared |
| The same, every further tile | at most 5.16 GB dedicated | at most 2.61 GB dedicated | at most 2.61 GB dedicated, 0.06 GB shared |
| The whole card (`nvidia-smi`), peak | 7.64 of 8 GB | 5.42 of 8 GB | 7.64 of 8 GB |

- **The first tile of each session needs more than a 4 GB card has, for a few moments.**
  - Burn times its kernels in the first tile. For moments of under a second, about 4 s in all, the process held up
    to 4.61 GB.
  - With the card held, Windows moved what did not fit to the PC's memory (shared) instead of failing. The run
    finished, and the first tile was no slower.
  - Burn's timings are not kept between sessions (its `persistence` feature is off), so every session's first tile
    does this again.
- **After the first tile, the process stays under 2.7 GB of the card.**
- **The strips cost no time here.** Tiles took as long as before.
- **Tried on this one card only.** No real card with 4 GB has been tried. The simulated card still ran at the
  RTX 3070's speed, and cards with 4 GB are older and slower.

## Fine detail's light version (2026-12-26)

Fine detail has a light version since 2026-12-26 ([progress](progress/2026-12-26-fine-detail-light.md)): Kandinsky ImageSR 2.0
Flash, with 2.03 billion parameters instead of 3.96. RePixel offers it on Windows PCs with at least 8 GB of memory; the graphics
card needs 4 GB of its own, as for the full version.

- **On a PC, the memory it saves is the PC's own.** While the VAE works, the transformer waits in the PC's memory: 2.2 GB instead
  of 4.2 GB. The graphics card holds one block at a time in either version.
- **Measured on an Apple M5 Pro** (peak memory of the whole process, GB of 10⁹ bytes): 6.9 GB, against 8.9 GB for the full version.
  A tile's transformer step took 9.5–10.7 s, against 11.2–13.6 s.
- **A Mac still needs 16 GB of memory for it:** the graphics card shares the memory, and 6.9 GB is too much for a Mac with 8 GB.
- **Not measured:** any Windows PC, and so any PC with 8 GB of memory. The 8 GB is worked out from the full version, whose process
  held at most 5.1 GB of the PC's memory on the RTX 3070 above, less the 2 GB saved.

## Faces (2026-11-25, Apple M4, `GFPGANv1.4`, float32)

The graphics card through Burn only; there is no processor route. Release build:

| Step | Time |
|---|---|
| Installing the face model (checking 349 MB against its SHA-256, converting, loading once) | about 5 s |
| Loading it at the first face of a session | about 3 s |
| The first face of a session | about 30–40 s, almost all of it preparing the card's kernels (about 10 s less with Burn's autotune level `minimal`, which is not used: it would change the upscalers' kernels too) |
| Each further face | about 0.7 s |
| 624×624 portrait, 4×, Auto real detail, one face restored (enlarged again by the General model before it is put back) | 41 s for the first picture of a session, 3.4 s for each after it |

The kernels are prepared once per session in the window, but once per run of `repixel-cli`, so restore many pictures
in one call. Keeping Burn's autotune results between sessions needs its `persistence` feature, which is off (it brings
an embedded database with a cloud-sync client).
