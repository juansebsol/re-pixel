# Windows and Linux (plan)

Status: proposed, 2026-12-07; decision 6 taken the same day, decisions 1, 2, 3 and 5 on 2026-12-08. The owner wants
this before video ([video.md](video.md)): people ask for more than the Mac disk image.

**Where it stands (2026-12-08).** Steps 1–4 are built for Windows on the branch `windows-port`, waiting for their
first run on GitHub's Windows runners:
- **Step 1:** from the Mac, the crates below the AI client pass clippy for Windows. The rest needs Microsoft's C
  headers for one dependency (`ring`), so it is checked in CI.
- **Step 2:** [ci.yml](../../.github/workflows/ci.yml).
- **Step 3:** memory on every system, Fine detail refused off the Mac before the download, no console window, and
  the icon and version inside `repixel.exe`. Device names that say which card are not done.
- **Step 4:** [packaging/windows/](../../packaging/README.md) and
  [packages.yml](../../.github/workflows/packages.yml), which test-installs each MSI. The checks in a
  virtual machine and on a real PC are not done.

Measuring cards is not done. Windows has been released since 0.2.0.

**Linux packages (2026-12-11).** Step 4 for Linux: [packaging/linux/](../../packaging/README.md) makes a `.tar.gz`, a
`.deb` and an `.rpm` for x86_64 and aarch64 on Ubuntu 22.04, and [packages.yml](../../.github/workflows/packages.yml)
installs the `.deb` with apt and the `.rpm` on Fedora, runs them and removes them, and puts them in the release draft
with the Windows files. The window has run on one desktop, KDE on Wayland (issue #7); the models have not been
measured on Linux.

**Fine detail on Windows (2026-12-09).** Offered on a Windows PC whose graphics card has at least 8 GB of its own
memory and which has at least 16 GB of memory; refused on other PCs with a sentence saying what is missing, and on
Linux, where it has not been tested. Tested on one card, an NVIDIA RTX 3070 (8 GB)
([progress note](../progress/2026-12-09-fine-detail-on-pcs.md)).

The goal: Windows and Linux builds that work the same way as the Mac one.
- **Windows:** an installer (`.msi`) and a portable `.zip`, for ordinary PCs (x64) and ARM laptops.
- **Linux:** `.deb`, `.rpm` and `.tar.gz` packages.
- **Models:** General, Web photo and Faces run on the graphics card where one answers, otherwise on the processor.
  Fine detail runs on Burn there ([fine-detail-on-burn.md](fine-detail-on-burn.md)). It is offered on Windows PCs
  and Linux PCs that meet its requirements, said before anyone downloads it (Linux since 2026-12-12, run on one
  RTX 3090: [progress](../progress/2026-12-12-fine-detail-on-linux.md)).

## What already works

RePixel was built on the Craft framework, and the Craft apps already ship on Windows and Linux. LightCraft and
VectorCraft use the same window, drawing, menus and file dialogs. Most of the app is therefore not Mac-specific:

- **Menus.** On Windows and Linux the menus are drawn in the window. The code exists
  ([menus.rs](../../crates/ui-egui/src/menus.rs)); it has never been seen on those systems.
- **Window icon.** Outside a Mac app bundle, the window takes its icon from the PNG
  ([start.rs](../../crates/ui-egui/src/start.rs)).
- **Open and Save windows.** These come from craft-dialogs: Windows' own dialogs, and on Linux the desktop's file
  portal.
- **Models folder.** By default, `models` beside the shared AI layer's folder in the per-user local settings folder;
  Preferences → Models chooses another, for every Craft app
  ([decision 0008](../decisions/0008-choosing-the-models-folder.md)):
  - Windows: `%LOCALAPPDATA%\ArtCraft\models` (the AI folder is `%LOCALAPPDATA%\ArtCraft\ai`)
  - Linux: `~/.config/ArtCraft/models` (the AI folder is `~/.config/ArtCraft/ai`)
- **Graphics cards.** The Burn route (General, Web photo, Faces) builds for wgpu, which uses Vulkan or DirectX 12. It
  is registered on those systems but not preferred, because it has never been measured there
  ([hardware-support.md](../hardware-support.md)).
- **Processor route.** The Candle route runs anywhere. It is slower without Apple's Accelerate.

## What is Mac-only today

| Where | What | Off a Mac today |
|---|---|---|
| [room.rs](../../crates/inference/src/room.rs) | reads the computer's memory with `sysctl` | unknown, so nothing is refused |
| [inference lib.rs](../../crates/inference/src/lib.rs) `install_fine_detail_from` | Fine detail needs Metal | Windows: a card with 8 GB of its own and 16 GB of memory ([room.rs](../../crates/inference/src/room.rs), [card.rs](../../crates/inference/src/card.rs)); Linux (2026-12-12): the same, the card's memory read from sysfs or `nvidia-smi` |
| `prefers_gpu`, `devices_for` | the graphics card is preferred, and called "Metal GPU" | the processor is preferred; the card is called "graphics card", Fine detail's too |
| the runners' `gpu_vendors` | Apple only | none listed |
| [packaging/macos/package.sh](../../packaging/macos/package.sh) | the only installer | no Windows or Linux package |
| [apps/repixel](../../apps/repixel/src/main.rs) | no Windows settings | a console window opens behind the app; the `.exe` has no icon or version |

There are no CI workflows yet (roadmap phase 1), so nothing has been compiled for Windows or Linux.

## Windows

**Building.** Use the MSVC toolchain (`x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc`).
- Link the C runtime statically (`+crt-static`), so no Visual C++ package is needed.
- The desktop app gets `windows_subsystem = "windows"` in release builds, so no console window opens. The CLI stays a
  console program.
- A build script embeds the icon and the version details in `repixel.exe`. It uses `winresource` (MIT), which needs
  the Windows SDK's resource compiler. The `.ico` comes from the 1024-px icon: `cargo xtask icon` learns to write
  it.

**The installer** is an MSI made with WiX 5.0.2, the version the shared Craft release installs. From v6, WiX has a
maintenance fee for organisations that earn revenue with it. It installs:
- `repixel.exe` and `repixel-cli.exe`;
- a Start menu shortcut and an uninstall entry;
- `NOTICE` and the licences.

RePixel has its own upgrade code, so a new version replaces the old one. Uninstalling leaves the models folder; the
uninstall entry's help text says where it is. Alongside the MSI there is a portable `.zip` with both programs and
the notices.

**Signing.** An unsigned installer works, but Windows SmartScreen first shows "Windows protected your PC". The
person clicks **More info → Run anyway**, much like the Mac's Open Anyway. There are two ways to sign:
- **Microsoft's Artifact Signing** (formerly Trusted Signing): about $9.99 a month, open to individuals in the
  USA and Canada only.
- **A code-signing certificate**: about $150–300 a year.

Neither removes the warning at once; SmartScreen builds trust as a file is downloaded. The packaging script signs
when the shared signing secrets are set and skips signing otherwise, as the Craft apps' scripts do.

## Linux

**Packages.** Build on Ubuntu 22.04 (glibc 2.35), so the program runs on that and anything newer.
- `.tar.gz`: a plain folder.
- `.deb` and `.rpm`: made with nfpm (MIT). They carry:
  - a `.desktop` entry;
  - icons at the usual sizes;
  - AppStream metadata;
  - dependencies: `libc6`, `libxkbcommon0`, and `libvulkan1 | libegl1`; Wayland and X11 libraries recommended.
- **Later:** a Flatpak, through Flathub's review, which people have asked for (2026-12-11), instead of an AppImage.
  It needs the shared AI folder (`~/.config/ArtCraft`) and the graphics card granted through the sandbox, and the
  window's Linux app id (now `repixel`) to match the package's (`io.github.juansebsol.repixel`).

**What the computer needs:**
- A Vulkan driver (Mesa or the card maker's) for the graphics-card route; without one, the processor route.
- A file portal (`xdg-desktop-portal`, present on GNOME, KDE and most desktops) for Open and Save.
- Wayland or X11.

**To check:** dropping files on the window under Wayland. File drops have worked on X11 and Windows in the window
library, while Wayland support has lagged. If drops don't work there, the Open buttons and File menu still do, and
the documents say so.

## Graphics cards off the Mac

| Model | Mac | Windows and Linux, first release |
|---|---|---|
| General | Burn on Metal (measured) | Burn on Vulkan or DirectX 12 once measured; processor otherwise |
| Web photo, Faces | Burn on Metal (measured) | Burn on Vulkan or DirectX 12 once measured; no processor route, so they need a card |
| Fine detail | Candle on Metal, 16 GB | Windows: Burn on Vulkan, the same 8-bit file, the transformer taking turns with the VAE on the card; a card with at least 8 GB of its own and 16 GB of memory, said in the download window and by `repixel-cli models download` before anything downloads; measured on an RTX 3070 only. Linux: offered on the same terms since 2026-12-12, run on one RTX 3090 (8.1 GB of the card at the first tile) |

On the Mac, Burn's speed comes from its `metal` feature, native shaders instead of WGSL: 17 → 2 µs per pixel.
The pinned Burn has a `vulkan` feature that does the same for Vulkan. Step 6 measures both on NVIDIA, AMD and Intel
cards. The card becomes RePixel's choice only where it was measured, and the processor route is always named as
the processor (shared rule 15).

**Fine detail on PCs** runs its transformer on Burn: decided on 2026-12-07, after comparing a Burn version with
Candle on a Mac ([fine-detail-on-burn.md](fine-detail-on-burn.md)).
- **On the Mac:** the same picture, about 10–25% slower per tile. So Macs keep Candle.
- **On PCs:** Burn needs nothing from NVIDIA and works on AMD and Intel cards too. The other route, Candle's CUDA,
  works on NVIDIA cards only and needs NVIDIA's runtime libraries.
- **Memory:** the 8-bit file stays as it is. The transformer waits in the processor's memory (about 4.4 GB) and goes
  to the card for its step only, taking turns with the VAE, so a card with 8 GB of its own is enough: an RTX 3070
  held at most 5.2 GB after the first tile ([stage 2](../progress/2026-12-09-fine-detail-8gb-card-stage-2.md)).
  Smaller cards are told so before the download.
- **What is checked on a PC.** The card is the one Burn's work runs on. Its own memory is the figure its display
  driver records in the registry (`HardwareInformation.qwMemorySize`, 64-bit; the 32-bit figure and WMI's
  `AdapterRAM` stop at 4 GB), in the driver entry whose hardware id names the card's PCI vendor and device ids, so it
  does not depend on the card's maker. Read through `winreg` (MIT), without `unsafe`.
  - 8 GB cards record 8 GB; anything from 7.5 GB counts, in case a driver leaves out what it keeps for itself.
  - Windows shows a 16 GB PC a little less (some memory is kept for the hardware), so 15 GB or more counts as 16.
  - A card whose memory cannot be read is refused at first, with a sentence saying so and that it needs 8 GB:
    nothing else shows it is enough. The person may then say the card has 8 GB and accept the risk: a box in the
    download window, `--accept-unread-card` in the CLI, `accept_unread_card` on `models.download`. It is remembered
    for that card by name, in a file beside the model's files, so another card is asked about again. It is offered
    only where it is all that is missing; a card whose memory is read and is too small is refused with no such
    choice ([progress](../progress/2026-12-09-fine-detail-unread-card.md)). The PC's own memory, unread, refuses
    nothing, as on a Mac.
  - Only NVIDIA's registry entry has been read on a real PC. AMD and Intel drivers write the same value, but no such
    card has been tried.

## CI and releases

- **CI.** Workflows are their own pull request (shared rule 17) and call storytold/craft-common-actions. The gate
  (`cargo xtask ci`) runs on Linux, Windows and macOS. GitHub's runners have no graphics card, so tests that need one
  must skip. Step 2 checks that they do.
- **Packaging scripts.** They follow the shared release workflow's contract, so they also work under it:
  - `packaging/env.sh`;
  - `packaging/windows/package.ps1 -Arch x64|arm64`;
  - `packaging/linux/package.sh`;
  - everything written to `dist/release/`.

  The same scripts run by hand on a PC or a Linux machine.
- **Releases.** The shared release workflow requires signing secrets on its `release` branch. Its dry run builds
  every installer unsigned and leaves them as workflow artifacts. Until signing is decided, the owner attaches
  those artifacts to the GitHub release, beside the DMG from `package.sh`. Tags and releases stay the owner's to
  make.

## Steps

1. **Compile for both.** `cargo clippy` for `x86_64-pc-windows-msvc` and `x86_64-unknown-linux-gnu`, from the Mac
   where the dependencies allow (it needs the two Rust targets downloaded) and for real in step 2. Fix what fails.
2. **CI** (workflows only, its own PR): the gate on Linux, Windows and macOS; tests that need a card skip without one.
3. **The Mac-only code.** Each item comes with tests where they earn their place.
   - Memory on Windows and Linux.
   - Fine detail marked Mac only before the download, in the panel and the CLI.
   - Device names that say which card and which interface ("graphics card (Vulkan)").
   - No console window.
   - The `.exe` icon and version, and `cargo xtask icon` writing the `.ico`.
4. **Windows installer.** `packaging/windows/package.ps1`, `repixel.wxs`, `test-install.ps1`; the MSI and the zip.
   - Checked by hand in a Windows 11 virtual machine on the Mac (ARM: the window, menus, dialogs, install, upgrade,
     uninstall).
   - Then on a real x64 PC: download General, enhance, export.
5. **Linux packages.** `packaging/linux/package.sh` and nfpm's file; the tar, deb and rpm. Checked on:
   - Ubuntu with GNOME (Wayland): dialogs, drops, the card route;
   - Fedora;
   - one X11 desktop.
6. **Graphics cards.** General, Web photo and Faces measured on NVIDIA, AMD and Intel cards, with and without Burn's
   `vulkan` feature. The processor route measured without Accelerate. The card made RePixel's choice where it
   measured well; the numbers go into [hardware-support.md](../hardware-support.md). Fine detail's Burn version on
   the same cards: offered on Windows since 2026-12-09 on cards with 8 GB of their own, measured on an RTX 3070
   only. This needs testers with those cards: the CI runners have none.
7. **First release.** A dry run of the shared release workflow makes the installers. The owner attaches them with
   the DMG.
   - README: a Download section for each system, with SmartScreen's Run anyway step.
   - Documents: building on Windows and Linux in [development.md](../development.md).
8. **Later, each on its own:**
   - signing;
   - AppImage and Flatpak;
   - winget and Flathub listings.

## Risks

- **Speed off the Mac is unknown.** Burn on Vulkan may be much slower than on Metal, and the processor route is
  slower without Accelerate. Step 6 finds out before anything is promised.
- **No graphics card in CI.** The card routes are tested only by hand, on testers' machines.
- **Drivers.** Old or missing drivers (Intel and AMD on Windows; Vulkan missing on some Linux installs) fall back to
  the processor. That must show as the processor, never as the card.
- **Unsigned files.** Some antivirus programs flag new unsigned programs, beyond SmartScreen's warning.
- **Models folder on Linux.** The shared layer puts about 8 GB of models under `~/.config`; a data folder would
  suit them better. That is raised upstream, not changed here.
- **Slow Windows builds.** VectorCraft's took 81 minutes. Runners are free for a public repository.

## Decisions for the repository owner

1. **Order.** Decided on 2026-12-08: steps 1–3 with the Windows installer first, Linux checked along the way; Linux
   packages after.
2. **Windows signing.** Decided on 2026-12-08: unsigned first (SmartScreen's Run anyway); signing once people use
   it. The options are Artifact Signing (about $9.99 a month, USA and Canada) or a certificate (about $150–300 a
   year).
3. **Installer.** Decided on 2026-12-08:
   - **For whom:** this user only, with no administrator prompt.
   - **Dialogs:** a plain MSI, showing only Windows' own progress bar and shipping nothing but RePixel's files. WiX's
     dialog extension would add its own code (MS-RL, not on the Craft list) to the installer.
4. **Linux formats.** Recommended: `.deb`, `.rpm` and `.tar.gz` first; AppImage and Flatpak later.
5. **Windows on ARM.** Decided on 2026-12-08: built too (GitHub's ARM runners are free for public repositories),
   marked as not measured.
6. **Fine detail on PCs.** Decided on 2026-12-07:
   - the transformer runs on Burn on Windows and Linux, from the same 8-bit file;
   - Macs keep Candle;
   - no smaller weights for 8 GB cards for now.
