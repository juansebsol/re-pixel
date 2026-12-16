# 2026-12-12 — Fine detail offered on Linux PCs, and run on one

Fine detail is now offered on Linux on the same terms as on Windows: a graphics card with at least 8 GB of its own
memory and a PC with at least 16 GB of memory, checked before anything downloads. Until now Linux was refused with
"On Linux it comes once it has been tested there." The Mac and Windows behave exactly as before.

## What changed

- **Linux counts as a PC.** `room::System::Windows` is now `System::Pc`, which covers both Windows and Linux. Every
  check a Windows PC had now applies on Linux too: the card's own memory, the PC's memory, free disk, and the
  at-your-own-risk acceptance for a card whose memory cannot be read. `System::Other` (FreeBSD, say) is still refused.
- **Reading the card's memory on Linux** (`card.rs`, compiled only on Linux). The card is the one Burn's work runs on.
  `repixel_upscale_diffusion::GraphicsCard` now also carries its PCI address (`0000:01:00.0`), which cubecl reports
  for a Vulkan adapter. With that address:
  - `/sys/bus/pci/devices/<address>/mem_info_vram_total`, where the driver publishes it there (AMD's `amdgpu`);
  - otherwise, for an NVIDIA card (vendor `0x10de`), whose driver publishes nothing there, `nvidia-smi
    --query-gpu=memory.total --format=csv,noheader,nounits -i <address>` (the tool comes with NVIDIA's driver; run
    without a shell, with the address checked first to be exactly `xxxx:xx:xx.x` in hex);
  - otherwise (Intel, say) the memory is unread. As on Windows, the person may then accept the card at their own risk.
- **Why not Vulkan's own figure.** cubecl reads the device-local heap size only on its SPIR-V route (Burn's `vulkan`
  feature). RePixel builds Burn with `wgpu` (WGSL), and switching that would change how every kernel is compiled on
  Windows too, so it is left alone.
- **Windows is unchanged.** It still reads the registry, with the same code. On macOS nothing is read, as before.
- **Wording.** Help and command summaries that said "a Windows PC" now say "a Windows or Linux PC". The UI test that
  expects the PC's requirement lines now expects them on Linux as well.

## On one Linux PC

CachyOS, KDE on Wayland, NVIDIA RTX 3090 (24 GB, driver 620.85.02), 128 GB of memory. `repixel-cli run
'{"command":"models.terms","args":{"model":"fine_detail"}}'` showed `card: NVIDIA GeForce RTX 3090`,
`card_memory_here: 25769803776` (24 GB, from `nvidia-smi`), `memory_here` about 132 GB and no refusal.
`models status` changed from the Linux refusal to "no model is chosen" (not installed).

Fine detail was then downloaded and installed from the app's window, and run:

- **In the app**, on a picture of the person's own: the run took about 6 minutes, as the app estimated beforehand
  (from the RTX 3070's 45 s a tile and 80 s to prepare). The result looked right. The card's memory was sampled every
  2 s from partway through the run: RePixel held at most 6.6 GB, and 2.6 GB between runs (GB of 1024³ bytes, as
  `nvidia-smi` counts them).
- **In the CLI**, a 512-px crop of `samples/sample-compressed.jpg` at 2× (`repixel-cli upscale --model fine-detail
  --scale 2`): it finished and looked right, with sharp hair, eyes and skin and no seams. It held up to 9.3 GB of the
  card (debug build, after an out-of-memory failure and retry), more than the 7.1 GB measured at the first tile on
  the RTX 3070. A clean release-build benchmark is in
  [hardware-support.md](../hardware-support.md#fine-detail-on-linux-2026-12-12-rtx-3090-24-gb): 8.1 GB at the first
  tile.
- **Out of memory when the card is shared.** The first attempt in the app, and the CLI's first attempt, failed with
  `wgpu error: Out of Memory`. Another program (a local language model server) held 14.5 GB of the card then, which
  left about 7.7 GB. RePixel's check reads the card's total memory, not what is free, so it does not catch this. It
  is the same on Windows.
- **Not known yet:** whether an 8 GB card is enough on Linux. Windows' driver can borrow system memory when a card is
  full, and NVIDIA's Linux driver normally cannot, so the 8 GB requirement, measured on Windows, may be too low there.
  This is unverified.

## Checks

- `cargo fmt --check`, `cargo clippy --workspace --all-targets -D warnings`, `cargo xtask layers`, `cargo xtask
  egui-fork`: pass.
- `cargo test` for repixel-inference, -upscale-diffusion, -engine, -ui-egui, -cli and -core: all pass except
  `app::the_crop_panel_sets_the_frame_by_numbers_drag_and_ratio_and_cancel_puts_it_back`. That test fails the same
  way on unchanged `main` on this machine, so it is not caused by this change.
- New unit test `linux_card_memory_figures_are_read_and_anything_else_is_not`, which covers reading the sysfs and
  `nvidia-smi` figures and checking the PCI address.
- Not run here: the Windows and macOS builds (the changes for them are the `System::Pc` rename and wording only; the
  Linux reader is `cfg(target_os = "linux")`). CI covers them.
