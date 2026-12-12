# Hardware support

**Verified today:** the desktop window builds and runs on macOS on Apple Silicon (Rust 1.100.0), and the
`realesr-general-x4v3` model runs there on the **graphics card through Burn** (wgpu with native Metal shaders): the
route RePixel prefers on macOS. The processor route (Candle, with Apple's Accelerate, sharing tiles with Candle's own
Metal kernels) remains for computers where no card answers. Both match an independent ONNX runtime within 1/255.
Nothing else is verified: on Windows and Linux the graphics-card route is registered where a card answers but not
preferred. Windows installers (x64, ARM64) are built and test-installed on GitHub's runners
([packaging/](../packaging/README.md)), which have no graphics card. On one Windows PC with a card (an NVIDIA RTX 3070,
8 GB), every model has run in the CLI. Photo (both versions), Web photo, Text, Compression repair, Faces and Fine
detail ran through Burn on Vulkan. General and Art ran on the processor through Candle, the route RePixel binds there.
In the window, Photo, General with Faces and Fine detail have run
([2026-12-09](progress/2026-12-09-windows-card-memory-and-window.md),
[2026-12-09](progress/2026-12-09-windows-every-model.md), [2026-12-09](progress/2026-12-09-fine-detail-on-pcs.md)).
Fine detail is offered on Windows PCs with a graphics card with at least 8 GB of its own memory and at least 16 GB of
memory ([below](#fine-detail-on-a-pc-2026-12-09-rtx-3070-8-gb)). On Linux (a preview since 0.3.0) the window has run
from source on one desktop, KDE on Wayland ([issue 7](https://github.com/juansebsol/re-pixel/issues/7)), and the
packages are installed and their CLI run on GitHub's Ubuntu and Fedora machines, x86_64 and aarch64, which have no
graphics card ([progress](progress/2026-12-11-linux-packages.md)). No model has been measured there, and Fine detail is
refused before anything is downloaded.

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

Where a card's memory cannot be read, Fine detail is refused unless the person confirms the card has 8 GB and
accepts the risk; a card read as smaller is refused outright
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

## Photo on Linux (2026-12-12, RTX 3090 24 GB)

The Photo model (`4xBHI_dat2_real`, DAT, f32) on CachyOS, KDE on Wayland; NVIDIA RTX 3090 (driver 620.85.02); release
build. One warm 256-px tile (the largest Photo takes), 1024 px out:

| | Before | After |
|---|---|---|
| A tile | 1.49 s | 0.81 s |
| Of which the convolutions that are not grouped | 0.74 s | 0.11 s |
| The first tile of a run (autotune) | 9–16 s | 8–11 s |
| Three 512-px pictures at 4× in one session, each | 27–29 s, 13–14 s, 18–19 s | 28 s, 10 s, 8 s (a run without slow tiles) |

- **Burn's convolution kernels** (WGSL) took half of each tile: about 93 ms for each 3×3, 180-channel convolution of
  a 256-px tile. On Linux, the convolutions that are not grouped and have at least 16 output channels now run as
  matrix products, as Fine detail's VAE does: about 11 ms each. The depthwise convolutions and the last one (to RGB)
  keep Burn's convolution.
- **The shifted windows' masks** are made once per picture instead of once per block (18 times a tile).
- **The picture is the same:** 92.6 dB from the old code's tile, at most 1/255 apart; 81 dB on whole 512-px pictures,
  at most 3/255; and the ONNX check (`dat_matches_an_independent_onnx_runtime`, with the `4xRealWebPhoto_v4_dat2`
  export) still finds at most 1/255.
- **What is left:** the window and channel attention and the feed-forward parts, about 0.7 s a tile, mostly
  rearranging memory. Tried and not kept: Burn's attention operation for the windows (0.87 s against 0.81 s), and
  512-px tiles (3.95 s each, only about 10% faster per finished pixel, and 7.6 GB of the card).
- **Slow tiles, before and after:** now and then a tile takes 2–9 s instead of 0.8 s, usually a few tiles into a
  session, sometimes for several tiles in a row. During them the card is at full clock and power and only RePixel
  computes on it; its memory does not grow, autotune finds nothing new, and waiting for the card after each group
  does not help. It happens with the code before this change too (2.0 and 4.8 s on tiles 3 and 4 of one run). Not
  understood yet.
- **Windows and the Mac** keep Burn's convolution (`cfg(target_os = "linux")`).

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
