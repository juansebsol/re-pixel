# Packaging

How RePixel becomes something people download. There's one folder per system, and each script builds the release
programs and writes its packages to `dist/release/` (or `$DIST`), the folder the Craft suite's shared release
workflow collects. The app's code is the same on every system; only what is here differs.

| System | Folder | Run on | Makes |
|---|---|---|---|
| macOS (Apple silicon, Intel) | [macos/](macos/) | a Mac, or GitHub's Intel Mac for Intel ([packages.yml](../.github/workflows/packages.yml)) | `RePixel.app` and `RePixel-<version>-<arch>.dmg` |
| Windows (x64, ARM64) | [windows/](windows/) | Windows, or GitHub's Windows runners ([packages.yml](../.github/workflows/packages.yml)) | `RePixel-<version>-windows-<arch>.msi` and `…-portable.zip` |
| Linux (x86_64, aarch64) | [linux/](linux/) | Linux, or GitHub's Ubuntu 22.04 runners ([packages.yml](../.github/workflows/packages.yml)) | `RePixel-<version>-linux-<arch>.tar.gz`, `.deb` and `.rpm` |

## macOS

`packaging/macos/package.sh` builds for this Mac's processor. It signs ad hoc, or with `REPIXEL_SIGN_IDENTITY` when
there is a Developer ID certificate. Notarising is not done.

- **Another processor:** `REPIXEL_MAC_ARCH=x86_64` builds for Intel Macs, `arm64` for Apple silicon, from either
  kind of Mac (the script adds the Rust target with rustup); `universal` builds both and joins them with `lipo` into
  one app, `RePixel-<version>-universal.dmg`. The two are different builds, not one build twice: an Intel Mac has no
  Apple-silicon Metal routes (Candle runs on the processor with Accelerate, Burn uses WGSL shaders), and Fine detail is
  refused there unless `REPIXEL_FINE_DETAIL_ON_INTEL_MAC=1` ([hardware-support.md](../docs/hardware-support.md#intel-macs)).
- **The CLI:** `REPIXEL_CLI=1` puts `repixel-cli` in the app, at `RePixel.app/Contents/MacOS/repixel-cli`.
- **Which macOS:** the programs are linked for macOS 11 (`MACOSX_DEPLOYMENT_TARGET`, also the app's
  `LSMinimumSystemVersion`), the oldest the app declares.
- **On GitHub:** [packages.yml](../.github/workflows/packages.yml) builds the Intel disk image on `macos-15-intel`,
  GitHub's last Intel Mac image (kept until autumn 2027), checks the programs are x86_64 and that the CLI starts, and
  puts the disk image in the draft release with the others. GitHub's Mac has no graphics card RePixel uses, so no model
  runs there; the Intel build has not run a model on a real Intel Mac yet.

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

The installers are previews: built and test-installed on GitHub's Windows machines, and run on one PC with a
graphics card, an NVIDIA RTX 3070, where every model ran, Fine detail included
([docs/hardware-support.md](../docs/hardware-support.md)). The ARM64 build has not run on ARM hardware yet.

## Linux

- `packaging/linux/package.sh` builds `repixel` and `repixel-cli` for this machine's processor and makes three
  packages with the same files: a `.tar.gz` to unpack anywhere (`bin/repixel`), and a `.deb` and an `.rpm` made with
  nfpm from [nfpm.yaml](linux/nfpm.yaml). Each holds the programs, a menu entry, the icons (`cargo xtask hicolor`
  makes them from the app icon), a description for software centres, and the licences.
- **Which Linux:** built on Ubuntu 22.04, so it runs with glibc 2.35 and newer. The script stops if the programs need
  a newer glibc than the packages ask for, or link a library the packages do not depend on: the window system and
  the graphics driver are loaded while RePixel runs.
- `packaging/linux/test-install.sh` installs the `.deb` with apt and the `.rpm` on Fedora (in a container), runs the
  installed `repixel-cli`, checks the menu entry, icon and description are in place, and removes them; it also
  unpacks the `.tar.gz` and runs it. CI runs it on every package it builds.
- The app's id on Linux is `io.github.juansebsol.repixel`, the Mac app's bundle id. The window tells the desktop it is
  `repixel` (its settings' name), which the menu entry names as `StartupWMClass`.
- A preview: the window has run on one desktop, KDE on Wayland, and the models have not been measured on Linux. A
  Flatpak comes later ([plan](../docs/design/windows-linux.md)).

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
3. Meanwhile, build the Apple-silicon disk image on the Mac: `packaging/macos/package.sh` writes
   `dist/release/RePixel-<version>-arm64.dmg`. The Intel one (`…-x86_64.dmg`) is built by the run.
4. When the draft is there, add the disk image and your notes, and publish:

   ```bash
   gh release upload v<version> dist/release/RePixel-<version>-arm64.dmg && gh release edit v<version> --notes-file <notes> --draft=false
   ```

`SHA256SUMS.txt` covers the files GitHub built, the Intel disk image among them; the Apple-silicon disk image is not in it. The run never changes a release that is
already published. A draft that is still unpublished is updated when the run is repeated, and the disk image added to it
is kept.
