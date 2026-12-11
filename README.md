<div align="center">
  <img src="docs/images/repixel-logo.svg" alt="RePixel logo" width="150" height="165">
  <h1>RePixel</h1>
</div>

RePixel is an open-source desktop application for AI image upscaling, enhancement and restoration, written in
Rust. It runs locally: no account, no subscription, no cloud requirement, and no Python or JavaScript at run time.

![RePixel's window showing a blurry, heavily compressed portrait next to its 4× enlargement with the Fine detail model, with sharp hair, skin and lace](docs/images/repixel-window.png)

A blurred 1067 × 1600 px portrait saved at the lowest JPEG quality, enlarged 4× with the Fine detail model (New
detail 4 of 8); part of the face close up:

| Ordinary resampling | RePixel (Fine detail) |
|---|---|
| ![The portrait's hair and face enlarged by ordinary resampling: blurred and blocky](docs/images/portrait-resampled.png) | ![The same part enlarged 4× by RePixel's Fine detail model: sharp strands of hair, eyelashes and skin texture](docs/images/portrait-fine-detail.png) |

Fine detail is generative: it draws the hair, skin and lace anew, so the result looks like the picture but has detail
the picture never had.

<sub>Photo: "Bonanni portrait" by Jorge Jaramillo (model Mariangela Bonanni Randazzo), CC BY-SA 4.0
([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Bonanni_portrait.jpg)), cut, shrunk, blurred and
compressed for this example (`samples/sample-compressed.jpg`). These screenshots are under the same licence.</sub>

RePixel is built on the shared libraries of the Craft apps (the `craft` framework from
[storytold/craft-libs](https://github.com/storytold/craft-libs) and the AI layer from
[storytold/craft-ai-integrations](https://github.com/storytold/craft-ai-integrations)). It is an independent
project and **not** an official Storytold or ArtCraft product.

## Status

Early development. What works today:

- Opening PNG, JPEG, WebP and TIFF images (Open dialogs, folders, drag and drop), upright and colour-managed for
  display, with a queue of thumbnails and the image's details.
- Viewing them with zoom, pan, Fit on Screen and 100%, including images larger than one GPU texture.
- The application engine and its command registry, shared by the desktop app and `repixel-cli`
  (`repixel-cli inspect`, `run`, `models status`).
- Output-size planning that keeps the model's native scale apart from conventional resampling.
- Reporting whether AI upscaling can run, from the shared Craft AI client.
- **AI upscaling** with Real-ESRGAN's compact general model (`realesr-general-x4v3`, 4×) through the shared Craft AI
  client, on the graphics card through Burn (Metal shaders) on macOS and on the processor elsewhere, in seamless tiles, in the background with progress and Stop; any
  output size (a factor, or a width or height in pixels; the model's 4× resampled to the size asked for); Original,
  Enhanced, Split and Side by Side views; Enhance All over the queue with a status per image; export as PNG or JPEG
  beside each original or into a chosen folder, never over a file, by hand or as each result is made
  (`repixel-cli upscale` and `run` do the same without a window).
- **Fine detail**, a generative model (Kandinsky ImageSR 2.0; 1×, 2× or 4×) that draws detail the picture never had,
  with its strength, New detail, from Faithful to Inventive. It is slow and large: an 8.1 GB download (about 13 GB
  free while it installs, 4.2 GB kept). Keep New detail low for text, faces and documents. What it needs:
  - **On a Mac:** Apple silicon and at least 16 GB of memory. About 40 seconds per 1024-pixel square of the result on
    an Apple M4.
  - **On a Windows PC:** a graphics card with at least 4 GB of its own memory, and at least 16 GB of memory in the PC.
    Measured on an NVIDIA RTX 3070 (8 GB): about 45 seconds per 1024-pixel square of the result, and about
    80 seconds for the first after RePixel starts. With the card held down to what a 4 GB card has free, it ran as
    fast. Smaller, older cards take longer per square; no real 4 GB card has been tried yet. Close games and other
    heavy apps first. If RePixel cannot read how much memory the card has, it says
    so and how much is needed. You can then confirm the card has that much and install Fine detail at your own risk (a box in the
    download window, or `--accept-unread-card`). A card that is read and has less is refused.
  - **On Linux:** not offered yet; it has not been tested there.

  The download window and `repixel-cli models download fine-detail` say whether this computer meets these before
  anything downloads, and what is missing if it does not.

RePixel ships no model. The General and Web photo models download from their publishers in one click (the panel's
Download button, or `repixel-cli models download general|web-photo`), and the face model after its terms are
accepted; Image → Install Model… and `repixel-cli models install` take a file you already have. It is slow
on the graphics card: about 4 µs per source pixel end to end on an Apple M4, so a 1920×1280 photo becomes 7680×5120
in about 10 seconds, plus a few seconds for the first picture of a run. See [docs/model-integration.md](docs/model-integration.md),
[docs/model-licensing.md](docs/model-licensing.md) and [ROADMAP.md](ROADMAP.md).

## Download

On a Mac with Apple silicon, download the `.dmg` from [Releases](https://github.com/juansebsol/re-pixel/releases),
open it and drag RePixel to Applications. The first time you open it, macOS asks you to allow it in System Settings →
Privacy & Security → Open Anyway.

On Windows (a preview since 0.2.0), download the `.msi` for your PC from the same page: `x64` for most PCs, `arm64`
for Windows on ARM. It installs for you alone, without an administrator prompt; the `-portable.zip` runs without
installing. The installer is not signed yet, so the first time Windows says it protected your PC: choose More info →
Run anyway. Every model runs there, Fine detail on a graphics card with at least 4 GB of its own memory (above). The
preview has run on one PC with an NVIDIA RTX 3070; the ARM build has not run on ARM hardware yet.

## Build

```bash
cargo run -p repixel                  # desktop app
cargo run -p repixel-cli -- commands  # command-line companion
cargo xtask ci                        # checks
packaging/macos/package.sh            # Mac app and disk image, in dist/release/
pwsh packaging/windows/package.ps1    # on Windows: installer and portable zip, in dist/release/
```

Requirements and details: [docs/development.md](docs/development.md).

## Documentation

- [Architecture](docs/architecture.md) · [Craft integration](docs/craft-integration.md)
- [Dependency inventory](docs/dependency-inventory.md) · [Compatibility](docs/dependency-compatibility.md)
- [Model licensing](docs/model-licensing.md) · [Model support](docs/model-support.md) · [Hardware](docs/hardware-support.md)
- [Automation](docs/automation.md) · [Decisions](docs/decisions/README.md) · [Progress](docs/progress/README.md)

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Model weights are not
part of this repository and come with their own licences ([docs/model-licensing.md](docs/model-licensing.md)).
