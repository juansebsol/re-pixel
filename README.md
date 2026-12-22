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

- **Six upscaling models** for photos, web images, art, text and generative detail ([below](#models)).
- **Restoration:** face restoration, compression repair, denoise and sharpen.
- **Any output size:** a scale factor, or an exact width or height.
- **Batch processing:** queue many images, enhance them all, and export as PNG or JPEG. Originals are never
  overwritten.
- **Compare:** Original, Enhanced, Split and Side by Side views, with zoom and pan.
- **Crop, rotate, flip and straighten** before enlarging.
- **Large images:** processed in seamless tiles in the background, with progress and Stop.
- **Command line:** `repixel-cli` runs the same engine from a terminal or a script.
- **Private:** everything runs locally. Opens PNG, JPEG, WebP and TIFF.

## Models

| Model | Best for | Scale |
|---|---|---|
| General | Slightly soft photos; small and fast | 4× |
| Photo | Fur, foliage and landscapes; noisy or compressed photos | 4× |
| Web photo | Downscaled, recompressed images from the web | 4× |
| Art | Drawings, anime and cartoons | 4× |
| Text | Screenshots and scans | 2× |
| Fine detail | Generative: draws new detail. Slow, and an 8.1 GB download | 1×, 2×, 4× |

RePixel ships no model. Each one downloads from its publisher inside the app, under its own licence
([model licensing](docs/model-licensing.md), [model support](docs/model-support.md)).

Models go into `ArtCraft/models` in your user settings folder, on the system drive. To keep them on another disk,
choose a folder in Preferences → Models (or `repixel-cli models folder DIR`). The other Craft apps use the same
folder. Models already installed stay where they are and keep working.

## Download

Get the latest version from [Releases](https://github.com/juansebsol/re-pixel/releases/latest).

| System | Files | |
|---|---|---|
| macOS, Apple silicon | `.dmg` | Open it and drag RePixel to Applications. |
| macOS, Intel (preview) | `-x86_64.dmg` | The same; for Macs with an Intel processor, macOS 11 or later. |
| Windows x64, ARM64 (preview) | `.msi`, `-portable.zip` | Installs for the current user, no administrator needed. The `.zip` runs without installing. |
| Linux x86_64, aarch64 (preview) | `.deb`, `.rpm`, `.tar.gz` | Needs glibc 2.35 or newer: Ubuntu 22.04, Debian 12, Fedora 36 or later. |

The apps are not signed with a developer certificate yet, so the first launch asks you to confirm. On macOS, go to
System Settings → Privacy & Security → Open Anyway. On Windows, choose More info → Run anyway.

## System requirements

| | Upscaling models | Fine detail |
|---|---|---|
| **macOS** | Apple silicon | Apple silicon and 16 GB of RAM |
| **macOS on Intel** (preview) | macOS 11 or later; Metal graphics (Intel or AMD) for most models. Not yet measured | Not offered: untested ([below](#macs-with-an-intel-processor)) |
| **Windows** | A graphics card for most models; General and Art run without one | A graphics card with 4 GB of VRAM, and 16 GB of RAM |
| **Linux** (preview) | Available; not yet measured | Not yet available. Verified in a community test on an AMD Radeon RX 7900 XT |

Fine detail also needs disk space: an 8.1 GB download, about 13 GB free while it installs, and 4.2 GB kept after.
RePixel checks all of this before downloading Fine detail and tells you what is missing.

**Tested on**

| Machine | Model | Speed |
|---|---|---|
| Apple M4 | General | 1920 × 1280 → 7680 × 5120 in about 10 s |
| Apple M4 | Fine detail | About 40 s per 1024-px tile |
| Windows 10, NVIDIA RTX 3070 (8 GB of VRAM) | Fine detail | About 45 s per 1024-px tile, 80 s for the first. Same speed with available VRAM limited to that of a 4 GB card; not yet tested on a 4 GB card |
| Linux, KDE on Wayland | The app | Runs; models not measured yet |
| Linux, AMD Radeon RX 7900 XT (community test) | Fine detail | 410 × 531 → 1640 × 2124 (4×) in 429 s |

Full measurements and notes: [docs/hardware-support.md](docs/hardware-support.md).

### Macs with an Intel processor

An Intel Mac (a MacBook Pro from 2016–2020, say) gets its own build. Apple silicon's fast routes are not in it, so it
runs every model a way that works on its hardware:

- **General and Art** run on the processor, with Apple's Accelerate.
- **Photo, Web photo, Text, Compression repair and Faces** run on the graphics card (Intel Iris or UHD, or AMD
  Radeon) through Metal, with portable shaders. Slower than on Apple silicon, and not measured yet.
- **Fine detail** is not offered: it has not been tested on an Intel Mac and would be very slow there. To try it
  anyway, at your own risk and with at least 16 GB of memory, start RePixel with
  `REPIXEL_FINE_DETAIL_ON_INTEL_MAC=1`.

To build it yourself on an Intel Mac: `REPIXEL_MAC_ARCH=x86_64 packaging/macos/package.sh`
([packaging](packaging/README.md#macos)).

## Command line

`repixel-cli` comes with the Windows and Linux packages and inside the Intel Mac app
(`RePixel.app/Contents/MacOS/repixel-cli`); on an Apple-silicon Mac, build it from source.

```bash
repixel-cli models download general                     # install a model
repixel-cli upscale photo.jpg                           # 4×, saved as photo-repixel.png beside it
repixel-cli upscale --model art --width 4000 drawing.png
repixel-cli upscale --model fine-detail --creativity 2 portrait.jpg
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
