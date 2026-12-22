# 2026-12-20 — A build for Intel Macs

RePixel now builds and packages for Macs with an Intel processor (`x86_64-apple-darwin`), as a preview. Until now a
Mac build assumed Apple silicon wherever it said "macOS".

- **Runners:** the Metal features of Candle and Burn are turned on for Apple silicon only
  (`cfg(all(target_os = "macos", target_arch = "aarch64"))` in `upscale-candle`, `upscale-burn` and
  `upscale-diffusion`). On an Intel Mac the Candle route runs on the processor with Accelerate, and Burn uses WGSL
  shaders that wgpu translates to Metal, on the Mac's Intel or AMD graphics. Each runner names Apple's graphics as its
  accelerator on Apple silicon only.
- **Route choice:** the graphics-card route is preferred for General and Art on Apple silicon only; on an Intel Mac it
  is registered but not preferred until measured, as on Windows.
- **Fine detail:** a new `System::IntelMac` in `repixel-inference`'s room checks. Fine detail is refused there unless
  `REPIXEL_FINE_DETAIL_ON_INTEL_MAC=1`, and the refusal says so; it still needs 16 GB of memory. When it runs, the
  transformer is on Burn, taking turns with the VAE as on a PC.
- **Interface:** Fine detail's description and its speed lines say an Intel Mac is untested and much slower than the
  Apple M4 the figures come from.
- **Packaging:** `packaging/macos/package.sh` takes `REPIXEL_MAC_ARCH=x86_64|arm64|universal` (a universal app joins
  the two builds with `lipo`) and `REPIXEL_CLI=1` (puts `repixel-cli` in the app), and links for macOS 11.
  [packages.yml](../../.github/workflows/packages.yml) builds the Intel disk image on `macos-15-intel`, checks it is
  x86_64 and that its CLI starts, and adds it to the draft release.
- **Docs:** README (download, requirements, a section on Intel Macs), hardware-support.md (Intel Macs),
  packaging/README.md, development.md.

Checked on Linux only, with Rust 1.97: `cargo fmt --check`, `cargo clippy --workspace --all-targets -D warnings`,
`repixel-inference`'s room unit tests, and a dry run of `package.sh` (x86_64, universal, and a wrong value) with
stand-in macOS tools. Not run: the other crates' tests, and anything on a Mac. The Intel build has not been compiled
for `x86_64-apple-darwin` or run on an Intel Mac; the workflow's first run will be the first Intel build.
