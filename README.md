<div align="center">
  <img src="docs/images/repixel-logo.svg" alt="RePixel logo" width="120" height="132">
  <h1>RePixel</h1>
  <p><strong>AI image upscaling and restoration that runs on your own computer.</strong><br>
  Open source and written in Rust. No account, no subscription, no cloud.</p>
  <p>
    <a href="https://github.com/juansebsol/re-pixel/releases/latest"><img src="https://img.shields.io/github/v/release/juansebsol/re-pixel" alt="Latest release"></a>
    <a href="https://github.com/juansebsol/re-pixel/actions/workflows/ci.yml"><img src="https://github.com/juansebsol/re-pixel/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
    <a href="#license"><img src="https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-blue" alt="License: MIT or Apache-2.0"></a>
  </p>
  <p>
    <a href="https://github.com/juansebsol/re-pixel/releases/latest"><strong>Download</strong></a> ·
    <a href="#models">Models</a> ·
    <a href="#system-requirements">Requirements</a> ·
    <a href="#build-from-source">Build</a> ·
    <a href="#documentation">Docs</a>
  </p>
</div>

![RePixel's window showing a blurry, heavily compressed portrait next to its 4× enlargement with the Fine detail model, with sharp hair, skin and lace](docs/images/repixel-window.png)

## Example

A blurred, heavily compressed portrait enlarged 4× with Fine detail, shown close up:

| Ordinary resampling | RePixel (Fine detail) |
|---|---|
| ![The portrait's hair and face enlarged by ordinary resampling: blurred and blocky](docs/images/portrait-resampled.png) | ![The same part enlarged 4× by RePixel's Fine detail model: sharp strands of hair, eyelashes and skin texture](docs/images/portrait-fine-detail.png) |

Fine detail is generative: it draws new hair, skin and lace, so the result looks like the picture but has detail the
original never had.

<sub>Photo: "Bonanni portrait" by Jorge Jaramillo (model Mariangela Bonanni Randazzo), CC BY-SA 4.0
([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Bonanni_portrait.jpg)), cut, shrunk, blurred and
compressed for this example (`samples/sample-compressed.jpg`). These screenshots are under the same licence.</sub>

## Features

- **Eleven AI models:** eight enlarge photos, web images, art and text, and three restore ([below](#models)).
- **Restoration:** face restoration, compression repair, denoise and sharpen.
- **Dust and scratches:** removed from scanned film and prints, changing only the damaged pixels.
- **Colorize:** natural colors for black and white photos, keeping their own light and detail. The colors are a guess, not
  the original ones.
- **Any output size:** a scale factor, or an exact width or height.
- **Batch processing:** queue many images, enhance them all, and export as PNG or JPEG. Exports can keep the
  original files' dates and the photos' own information (EXIF). Originals are never overwritten.
- **Presets:** save all the settings under a name and use them again on any image, in the app and on the command line.
- **Languages:** English and Simplified Chinese. [Help translate](docs/translations.md).
- **Compare:** Original, Enhanced, Split and Side by Side views, with zoom and pan.
- **Crop, rotate, flip and straighten** before enlarging.
- **Large images:** processed in seamless tiles in the background, with progress and Stop.
- **Command line:** `repixel-cli` runs the same engine from a terminal or a script.
- **Private:** everything runs locally. Opens PNG, JPEG, WebP, TIFF and HEIC (iPhone photos).

## Models

RePixel uses eleven models and ships none of them. Each one downloads from its publisher inside the app, under its own
licence ([model licensing](docs/model-licensing.md), [model support](docs/model-support.md)).

**Enlarge**

| In RePixel | Model | Best for | Download | Licence |
|---|---|---|---|---|
| General | [Real-ESRGAN General v3](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang and others | Slightly soft photos; small and fast | 10 MB | BSD-3-Clause (code) |
| Photo | [4xBHI DAT2 real](https://huggingface.co/Phips/4xBHI_dat2_real) by Philip Hofmann | Fur, foliage and landscapes; noisy or compressed photos | 140 MB | CC-BY-4.0 |
| Photo, faster version | [Real-ESRGAN x4plus](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang and others | The same photos in about half the time, softer | 67 MB | BSD-3-Clause (code) |
| Web photo | [4xNomosWebPhoto RealPLKSR](https://huggingface.co/Phips/4xNomosWebPhoto_RealPLKSR) by Philip Hofmann | Downscaled, recompressed images from the web | 30 MB | CC-BY-4.0 |
| Art | [Real-ESRGAN Anime v3](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang and others | Drawings, anime and cartoons | 3 MB | BSD-3-Clause (code) |
| Text | [2x Text2HD RealPLKSR](https://github.com/starinspace/StarinspaceUpscale) by asterixcool | Screenshots and scans | 30 MB | CC-BY-SA-4.0 |
| Fine detail | [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) by Kandinsky Lab | Generative: draws new detail; slow | 8.1 GB | MIT; its VAE Apache-2.0 |
| Fine detail, light version | [Kandinsky ImageSR 2.0 Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash) by Kandinsky Lab | The same with half the weights, for PCs with 8 GB of RAM; a little weaker on small faces and small text | 4.2 GB | MIT; its VAE Apache-2.0 |

**Restore**

| In RePixel | Model | What it does | Download | Licence |
|---|---|---|---|---|
| Restore faces | [GFPGAN v1.4](https://github.com/TencentARC/GFPGAN) by TencentARC, with [YuNet](https://github.com/opencv/opencv_zoo) by Shiqi Yu to find the faces | Rebuilds blurred faces; features can change a little | 349 MB | None stated for GFPGAN's weights; YuNet MIT |
| Compression repair | [1xDeJPG RealPLKSR](https://github.com/Phhofm/models/releases/tag/1xDeJPG_realplksr_otf) by Philip Hofmann | Removes JPEG blocks and ringing before enlarging | 29 MB | CC-BY-4.0 |
| Remove dust and scratches, Colorize | [FLUX.2 \[klein\] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) by Black Forest Labs, in 4 bits | Generative: cleans scanned film and prints (slow), and colorizes black and white photos | 2.6 GB for both | Apache-2.0 |

- **Photo** runs its detailed model unless Photo model is set to Faster in Preferences.
- **Fine detail** has two versions. Its download window recommends the one for your computer's RAM and greys out the full
  one where there is too little.
- **Denoise** uses a second file that comes with General. **Sharpen** uses no model.
- **Licences:** Real-ESRGAN's and GFPGAN's publishers state no separate terms for their weights. GFPGAN was trained on a
  collection licensed for non-commercial use only, so RePixel shows its terms and asks you to accept them first.

Models go into `ArtCraft/models` in your user settings folder, on the system drive. To keep them on another disk,
choose a folder in Preferences → Models (or `repixel-cli models folder DIR`). The other Craft apps use the same
folder. Models already installed stay where they are and keep working.

On a computer with more than one graphics card, choose the one the models run on in Preferences → Models (or
`repixel-cli models card NAME`). RePixel chooses it otherwise.

If a download fails, a window says why and how to install the model from files downloaded in a browser.

## Download

Get the latest version from [Releases](https://github.com/juansebsol/re-pixel/releases/latest).

| System | Files | |
|---|---|---|
| macOS, Apple silicon | `.dmg` | Open it and drag RePixel to Applications. |
| Windows x64, ARM64 | `.msi`, `-portable.zip` | Installs for the current user, no administrator needed. The `.zip` runs without installing. |
| Linux x86_64, aarch64 | `.deb`, `.rpm`, `.AppImage`, `.tar.gz` | Needs glibc 2.35 or newer: Ubuntu 22.04, Debian 12, Fedora 36 or later. The `.AppImage` runs without installing. |

The Windows ARM64 and Linux aarch64 versions have only been tested on GitHub's machines, which have no graphics card.

Before you open the `.AppImage`, allow it to run: `chmod +x RePixel-*.AppImage`, or Properties → Executable in your file manager. If it
says that it cannot be mounted, FUSE is missing: install it (`fuse3`), or start the file with `--appimage-extract-and-run`. The
`appimage-runtime-source` download (`appimage-starter-source` in 0.8.0) is source code for developers; you do not need it.

The apps are not signed with a developer certificate yet, so the first launch asks you to confirm. On macOS, go to
System Settings → Privacy & Security → Open Anyway. On Windows, choose More info → Run anyway.

## System requirements

| | Upscaling models | Fine detail, Remove dust and scratches, Colorize |
|---|---|---|
| **macOS** | Apple silicon | Apple silicon and 16 GB of RAM |
| **Windows** | A graphics card for most models; General and Art run without one | A graphics card with 4 GB of VRAM, and 16 GB of RAM (8 GB for Fine detail's light version) |
| **Linux** | As on Windows | As on Windows. All three run on NVIDIA cards; on AMD cards only Fine detail has been tested |

Fine detail also needs disk space: an 8.1 GB download, about 13 GB free while it installs, and 4.2 GB kept after. Its light
version downloads 4.2 GB, needs about 7 GB free while it installs, and keeps 2.2 GB. The light version has not been tested on a
Windows PC yet.
Removing dust and scratches and Colorize share one 2.6 GB download. RePixel checks all of this before downloading either and tells you
what is missing.

**Tested on**

| Machine | Model | Speed |
|---|---|---|
| Apple M4 | General | 1920 × 1280 → 7680 × 5120 in about 10 s |
| Apple M4 | Fine detail | About 40 s per 1024-px tile |
| Apple M5 Pro | Remove dust and scratches | About 6 s per 768-px tile, about 8 minutes for a 24-megapixel scan |
| Apple M5 Pro | Colorize | About 6 s a picture of any size, about 10 s for the first |
| Windows 10, NVIDIA RTX 3070 (8 GB of VRAM) | Fine detail | About 12 s per 1024-px tile, 44 s for the first, with under 3 GB of the VRAM for RePixel; not yet tested on a 4 GB card |
| Windows 10, NVIDIA RTX 3070 (8 GB of VRAM) | Remove dust and scratches | About 18 s per 768-px tile, 53 s for the first, with under 3 GB of the VRAM for RePixel |
| Windows 10, NVIDIA RTX 3070 (8 GB of VRAM) | Colorize | About 19 s a picture of any size, about a minute for the first |
| Linux, KDE on Wayland | The app | Runs |
| Ubuntu 24.04, NVIDIA Tesla T4 (15 GB of VRAM) | Fine detail | About 29 s per 1024-px tile (light version 18 s), 63 s for the first, also with 4 GB of the VRAM free |
| Ubuntu 24.04, NVIDIA Tesla T4 (15 GB of VRAM) | Remove dust and scratches | About 43 s per 768-px tile, 88 s for the first, also with 4 GB of the VRAM free |
| Ubuntu 24.04, NVIDIA Tesla T4 (15 GB of VRAM) | Colorize | 1067 × 1600 in 1 min 51 s, loading the model included |
| Linux, AMD Radeon RX 7900 XT (community test) | Fine detail | 410 × 531 → 1640 × 2124 (4×) in 429 s |
| Linux, NVIDIA RTX 3090 (community test) | Fine detail | 56–58 s per 1024-px tile, 97 s for the first, with the code of 2026-12-12 |

Full measurements and notes: [docs/hardware-support.md](docs/hardware-support.md). How the speed changes from release to
release: [docs/speed.md](docs/speed.md).

## Command line

`repixel-cli` comes with the Windows and Linux packages; on a Mac, build it from source. In the AppImage, write
`./RePixel-<version>-linux-<arch>.AppImage --cli` in place of `repixel-cli`.

```bash
repixel-cli models download general                     # install a model
repixel-cli upscale photo.jpg                           # 4×, saved as photo-repixel.png beside it
repixel-cli upscale --model art --width 4000 drawing.png
repixel-cli upscale --model fine-detail --creativity 2 portrait.jpg
repixel-cli upscale --preset "Halftone Remove" scan.jpg   # with the settings of a saved preset
```

More in [docs/automation.md](docs/automation.md).

## Build from source

```bash
cargo run -p repixel                  # desktop app
cargo run -p repixel-cli -- commands  # command-line companion
cargo xtask ci                        # all checks
```

Requirements and packaging for each system: [docs/development.md](docs/development.md) and
[packaging/](packaging/README.md).

## Documentation

- [Architecture](docs/architecture.md) · [Craft integration](docs/craft-integration.md) · [Automation](docs/automation.md)
- [Model support](docs/model-support.md) · [Model licensing](docs/model-licensing.md) · [Hardware](docs/hardware-support.md)
- [Dependency inventory](docs/dependency-inventory.md) · [Compatibility](docs/dependency-compatibility.md)
- [Roadmap](ROADMAP.md) · [Community requests](docs/community-requests.md) · [Decisions](docs/decisions/README.md) · [Progress](docs/progress/README.md)

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Model weights are not part of
this repository and come with their own licences.

RePixel is built on the shared libraries of the Craft apps: the `craft` framework from
[storytold/craft-libs](https://github.com/storytold/craft-libs) and the AI layer from
[storytold/craft-ai-integrations](https://github.com/storytold/craft-ai-integrations). It is an independent project
and **not** an official Storytold or ArtCraft product.
