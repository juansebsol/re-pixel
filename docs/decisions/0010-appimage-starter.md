# 0010 The AppImage starts with the AppImage project's own program, which contains LGPL code

Date: 2026-12-30. Status: proposed (accepted when the repository owner merges it).

## Context

An AppImage was asked for in [GitHub #29](https://github.com/juansebsol/re-pixel/issues/29). Every AppImage begins with a
small program that opens the rest of the file and starts the app. The AppImage project publishes one,
[type2-runtime](https://github.com/AppImage/type2-runtime). It is under the MIT licence, but it is one static program with other
libraries inside it, and two of them have licences that are not on the Craft list (standards/licences.md in
storytold/craft-contrib):
- its FUSE library, libfuse, is under LGPL-2.1;
- small parts of GCC's support library, libgcc, are under GPL-3.0-or-later with the GCC Runtime Library Exception.

Shared rule 26 says to leave such a dependency out until an RFC allows it. Craft's own answer is still open: it was asked in
[craft-contrib issue 135](https://github.com/storytold/craft-contrib/issues/135), and
[pull request 155](https://github.com/storytold/craft-contrib/pull/155) proposes a rule. The Craft apps already ship AppImages: on
2026-12-30 the latest releases of 14 of them had one for both processors.

No ready starter without this question was found. A Rust one, type2-rustime, calls itself a prototype and is built for x86_64 only.
Another, uruntime, has more tools inside it, whose licences were not checked.

## Decision

1. **RePixel's AppImage uses type2-runtime.** This is an exception to shared rule 26, for this one program and this one use: an
   unmodified release, pinned by version and SHA-256, that starts RePixel's AppImage.
2. **Nothing joins the list of allowed licences.** No crate, asset, font or copied code may use LGPL or GPL because of this, and
   `deny.toml` does not change.
3. **No RePixel code is linked with it.** It is a separate program in the same file, so RePixel stays MIT OR Apache-2.0.
4. **What the licences ask for is done in every release:**
   - the AppImage carries a notice and the text of every licence, in `usr/share/doc/repixel/appimage-starter/`;
   - the source of the starter and of everything in it is a download beside the AppImage, for as long as the AppImage is;
   - the notice says how to build the starter with another libfuse and use it.
5. **A newer starter is a decision of its own.** What is inside it and its licences are read again first.
6. **Craft's rule replaces this one** once it is merged there.

These are the conditions pull request 155 proposes. They come from reading the licences and are not legal advice.

## Consequences

- Each release has one more file, about 11 MB: `RePixel-<version>-appimage-runtime-source.tar`. It must not be deleted while the
  AppImage is offered. In 0.8.0 it is called `RePixel-0.8.0-appimage-starter-source.tar`, and it keeps that name, because the notice
  inside that AppImage gives it.
- The package build depends on a few more downloads. If one disappears or changes, the build stops.
- If Craft decides against it, the AppImage is dropped or gets another starter. The other Linux packages do not contain it.
