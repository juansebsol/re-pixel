# Community requests

Ideas and requests from people who use RePixel, collected from Reddit, GitHub issues and elsewhere, so that none is
lost and each can be picked up later. A request keeps its number for good. When work starts, its branch or pull
request is linked here; when it ships, the version is noted.

To suggest something, [open an issue](https://github.com/juansebsol/re-pixel/issues/new).

**Status:** New → Planned → In progress → Shipped (in a version), or Not planned (with the reason).

## Overview

| # | Request | Area | Asked | Status |
|---|---|---|---|---|
| [1](#1-choose-which-graphics-card-runs-the-models) | Choose which graphics card runs the models | Graphics cards | 2026-12-11, Reddit | New |
| [2](#2-heavier-models-for-cards-with-a-lot-of-memory) | Heavier models for cards with a lot of memory | Models | 2026-12-11, Reddit | New |
| [3](#3-a-background-mode-that-leaves-room-for-other-programs) | A background mode that leaves room for other programs | Graphics cards | 2026-12-11, Reddit | New |
| [4](#4-a-flatpak-for-linux) | A Flatpak for Linux | Linux | 2026-12-11 | Planned |

## 1. Choose which graphics card runs the models

- **Asked:** 2026-12-11 on Reddit, by someone with two cards: an RTX 3080 that drives their screen and an RTX 3090
  (24 GB) they want to use only for processing.
- **What they want:** a setting to choose the card that runs the models.
- **Today:** RePixel uses whichever card the graphics library picks by default (`Device::default()` in the Burn
  runners), and there is no way to choose. The window is drawn separately (through Direct3D 12 on Windows), so
  choosing the processing card would not move the window.
- **What it would take:**
  - listing the cards and running the models on the chosen one, through Burn's wgpu device selection;
  - a registered engine command, a choice in Preferences and a CLI option, remembered between runs, with Automatic
    (today's behaviour) as the default;
  - Fine detail's requirement check reading the memory of the chosen card;
  - a test on a PC with two cards. Nobody on the project has one, so the person who asked could try a test build.
- **Code:** `crates/upscale-burn/src/runner.rs`, `crates/upscale-diffusion/src/runner.rs`,
  `crates/inference/src/card.rs` and `crates/inference/src/room.rs`.
- **Status:** New.

## 2. Heavier models for cards with a lot of memory

- **Asked:** 2026-12-11 on Reddit, in the same comment as request 1: whether bigger models could be installed for even
  better results on a 24 GB card.
- **What they want:** more model choices that use a large card's memory.
- **Today:** Fine detail (Kandinsky ImageSR 2.0, about 4 billion parameters) is the heaviest model and needs 8 GB.
  Image → Install Model… accepts a `.safetensors` file with the same architecture as a built-in model (DAT,
  RealPLKSR or compact Real-ESRGAN), which then takes that model's place. This has not been tested with files other
  than the built-in models'.
- **What it would take:**
  - support for larger architectures, such as HAT or SwinIR (phase 5 of the [roadmap](../ROADMAP.md)), each one
    checked as [model support](model-support.md) asks: licence, comparison with the reference, measured speed;
  - or room for your own models beside the built-in ones, instead of in their place.
- **Status:** New.

## 3. A background mode that leaves room for other programs

- **Asked:** 2026-12-11 on Reddit: while RePixel enhances, the rest of the PC becomes laggy.
- **What they want:** to keep using the computer while a job runs, even if the job takes longer.
- **Today:** RePixel runs the graphics card flat out until the job is done. The desktop and other programs draw with the
  same card, so they stutter. The workarounds are to start big jobs when stepping away, or press Stop.
- **What it would take:**
  - an option, off by default, since it makes jobs slower;
  - short pauses between tiles, smaller tiles, and a lower priority for the work;
  - measuring how much slower jobs get against how much smoother the desktop stays, on Windows and on a Mac.
- **Code:** `crates/engine/src/jobs.rs` (runs a job's tiles), `crates/tiling` (tile sizes), and the runners in
  `crates/upscale-burn` and `crates/upscale-diffusion`.
- **Status:** New.

## 4. A Flatpak for Linux

- **Asked:** 2026-12-11, by more than one person; where it was asked was not recorded.
- **What they want:** RePixel as a Flatpak, installable from Flathub on any Linux.
- **Today:** 0.3.0 has a `.deb`, an `.rpm` and a `.tar.gz`. A Flatpak is planned instead of an AppImage
  ([Windows and Linux plan](design/windows-linux.md)).
- **What it would take:**
  - granting the shared AI folder (`~/.config/ArtCraft`) and the graphics card through the sandbox;
  - making the window's Linux app id (now `repixel`) match the package's (`io.github.juansebsol.repixel`);
  - a Flatpak manifest, built and tested in CI like the other packages, then Flathub's review.
- **Code:** `packaging/linux/`, and the window's app id (`APP_ID` in `crates/ui-egui/src/app.rs`).
- **Status:** Planned.

## Adding a request

Give it the next number, add a row to the overview, and copy this:

```markdown
## N. Short title

- **Asked:** the date, where (with a link if it is public), and the person's setup if it matters.
- **What they want:** a sentence or two.
- **Today:** how RePixel behaves now.
- **What it would take:** the work, and what needs testing.
- **Code:** the files involved, if known.
- **Status:** New.
```

Keep names and personal details out unless the person asks to be credited.
