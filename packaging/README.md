# Packaging

How RePixel becomes something people download. There's one folder per system, and each script builds the release
programs and writes its packages to `dist/release/` (or `$DIST`), the folder the Craft suite's shared release
workflow collects. The app's code is the same on every system; only what is here differs.

| System | Folder | Run on | Makes |
|---|---|---|---|
| macOS (Apple silicon) | [macos/](macos/) | a Mac | `RePixel.app` and `RePixel-<version>-<arch>.dmg` |
| Windows (x64, ARM64) | [windows/](windows/) | Windows, or GitHub's Windows runners ([packages.yml](../.github/workflows/packages.yml)) | `RePixel-<version>-windows-<arch>.msi` and `…-portable.zip` |
| Linux (x86_64, aarch64) | [linux/](linux/) | Linux, or GitHub's Ubuntu 22.04 runners ([packages.yml](../.github/workflows/packages.yml)) | `RePixel-<version>-linux-<arch>.tar.gz`, `.deb`, `.rpm` and `.AppImage`, and `.AppImage.zsync` for its updates |

## macOS

`packaging/macos/package.sh` builds for this Mac's processor. It signs ad hoc, or with `REPIXEL_SIGN_IDENTITY` when
there is a Developer ID certificate. Notarising is not done.

## Windows

- `packaging/windows/package.ps1 -Arch x64|arm64` builds `repixel.exe` and `repixel-cli.exe` with the C runtime
  inside them. It then makes the MSI from `repixel.wxs` (WiX 5.0.2, the version the Craft apps use) and zips a
  portable copy.
- The MSI installs for the current user, with no administrator prompt, into `%LOCALAPPDATA%\Programs\RePixel`. It adds
  a Start menu shortcut and an entry in Settings › Apps. Uninstalling leaves the downloaded models, which live in the
  shared Craft AI folder.
- `packaging/windows/test-install.ps1 -Msi <file>` installs an MSI silently, runs the installed `repixel-cli`, and
  uninstalls it. CI runs it on every installer it builds.
- **Signing:** builds are unsigned until a code-signing certificate or Microsoft's signing service is set up. People
  then confirm the installer once: More info › Run anyway. When the shared Craft signing action provides
  `CRAFT_SIGN_SCRIPT`, the script signs with it.
- The icon inside `repixel.exe` comes from [apps/repixel/build.rs](../apps/repixel/build.rs), and the icon file from
  `cargo xtask ico`.

The installers are built and test-installed on GitHub's Windows machines, and have run on a PC with a graphics card, an
NVIDIA RTX 3070, where every model ran, Fine detail included
([docs/hardware-support.md](../docs/hardware-support.md)). The ARM64 build has only been tested on GitHub's ARM machines,
which have no graphics card.

## Linux

- `packaging/linux/package.sh` builds `repixel` and `repixel-cli` for this machine's processor and makes four
  packages with the same files: a `.tar.gz` to unpack anywhere (`bin/repixel`), a `.deb` and an `.rpm` made with
  nfpm from [nfpm.yaml](linux/nfpm.yaml), and an `.AppImage`, one file that runs without
  installing. Each holds the programs, a menu entry, the icons (`cargo xtask hicolor`
  makes them from the app icon), a description for software centres, and the licences.
- **Which Linux:** built on Ubuntu 22.04, so it runs with glibc 2.35 and newer. The script stops if the programs need
  a newer glibc than the packages ask for, or link a library the packages do not depend on: the window system and
  the graphics driver are loaded while RePixel runs.
- **The AppImage** adds only a start script, [AppRun](linux/appimage/AppRun), and its starter's licence texts to those files. It
  takes no libraries along: as with the other packages, the C library, the window system and the graphics driver come from the
  system.
  - **The command line:** `./RePixel-<version>-linux-<arch>.AppImage --cli <arguments>` runs `repixel-cli`. So does a link to the
    file named `repixel-cli`, so scripts work as with the other packages. Anything else opens the window with those files.
  - **FUSE:** the system must have it (`fusermount3` or `fusermount`), as most desktops do; `libfuse2` is not needed. Without it,
    `--appimage-extract-and-run` as the first argument unpacks the file to a temporary folder, runs it and cleans up.
  - **Nothing is installed**, so there is no menu entry until a tool such as AppImageLauncher or Gear Lever adds it.
  - **Updates:** RePixel does not look for updates itself; a tool such as AppImageUpdate or AppManager does. The AppImage says where:
    the latest release on GitHub, and there the `RePixel-*-linux-<arch>.AppImage.zsync` for its own processor. With that file the
    tool downloads only the parts that changed, which is most of the file when RePixel's code changed: 60 of 64 MB in a test.
    appimagetool makes it, and the script stops if it did not. The AppImage's own menu
    entry also has the `X-AppImage-*` lines (name, version, processor, homepage, update address) that some managers read; the other
    packages do not have them.
  - **The starter:** the program at the front of the file is the AppImage project's type2-runtime. It contains libfuse (LGPL-2.1),
    so its licence texts are inside the AppImage and its source is a download beside it
    ([decision 0010](../docs/decisions/0010-appimage-starter.md)). The build on x86_64 writes that download,
    `RePixel-<version>-appimage-runtime-source.tar`, for both processors.
- `packaging/linux/test-install.sh` installs the `.deb` with apt and the `.rpm` on Fedora (in a container), runs the
  installed `repixel-cli`, checks the menu entry, icon and description are in place, and removes them. It also
  unpacks the `.tar.gz` and runs it, and runs the AppImage's `repixel-cli` with FUSE, without FUSE, and on Fedora. It checks that the
  AppImage's update information names this processor's files and that the `.zsync` was made from this AppImage, but runs no update. It
  does not open the window. CI runs it on every package it builds.
- The app's id on Linux is `io.github.juansebsol.repixel`, the Mac app's bundle id. The window tells the desktop it is
  `repixel` (its settings' name), which the menu entry names as `StartupWMClass`.
- Tested: the window on KDE on Wayland; Photo, Fine detail, Remove dust and scratches and Colorize on an NVIDIA card with
  Ubuntu 24.04 ([hardware-support.md](../docs/hardware-support.md#fine-detail-on-linux)). A Flatpak comes later ([plan](../docs/design/windows-linux.md)).

## Releasing

1. Set the new version in `[workspace.package]` in `Cargo.toml` (a build updates `Cargo.lock`), add a progress note,
   and push to `main`.
2. Tag that commit and push the tag:

   ```bash
   git tag v<version> && git push origin v<version>
   ```

   GitHub then builds the Windows and Linux packages and installs and runs each
   ([packages.yml](../.github/workflows/packages.yml)). It puts them in a draft release, "RePixel v<version>", with
   GitHub's generated notes and `SHA256SUMS.txt` for those files. This takes about 40 minutes. If the tag does not
   match the version in `Cargo.toml`, the run fails before the draft.
3. Meanwhile, build the disk image on the Mac: `packaging/macos/package.sh` writes
   `dist/release/RePixel-<version>-arm64.dmg`.
4. When the draft is there, add the disk image and your notes, and publish:

   ```bash
   gh release upload v<version> dist/release/RePixel-<version>-arm64.dmg && gh release edit v<version> --notes-file <notes> --draft=false
   ```

Keep `RePixel-<version>-appimage-runtime-source.tar` on the release for as long as the AppImage is there: the starter's licence asks
for it. On 0.8.0 the file is called `RePixel-0.8.0-appimage-starter-source.tar`; do not rename it, because the notice inside that
AppImage gives this name.

Every release needs both AppImages and their `.zsync` files, under the same names as before. The AppImages people already have look
for those names on the latest release, and find no update if they are missing or renamed.

`SHA256SUMS.txt` covers the files GitHub built; the disk image is not in it. The run never changes a release that is
already published. A draft that is still unpublished is updated when the run is repeated, and the disk image added to it
is kept.
