# 2026-12-12 — Fine detail checks the graphics card's free memory before a run, on Linux

A Fine detail run on a Linux PC now checks how much of the graphics card is free just before its first tile. If less
than 8.1 GB is free, counting what RePixel already holds of the card, the run stops at once with a sentence saying
how much is needed and how much is free. Before, it ran into `wgpu error: Out of Memory` on the first tile.
Windows, the Mac and the other models are unchanged.

## Why

On one RTX 3090 a Fine detail run failed with `wgpu error: Out of Memory` while a local language model server held
14.5 GB of the card, leaving 7.7 GB. RePixel checked only the card's total memory (24 GB), which was enough. The
first tile of a run held 8.1 GB of the card on that machine
([hardware-support.md](../hardware-support.md#fine-detail-on-linux-2026-12-12-rtx-3090-24-gb)).

## What changed

- **A check before the run.** `repixel_enhancement::TileRunner` has a new method, `before_run`. `upscale` asks it once,
  after planning the tiles and before the first one starts. It does nothing by default. `WithOptions` and `AtScale`
  pass it through, and `ModelTiles` asks `Inference::before_run`. Unlike `ready`, it is not called when the model list
  or status is shown, so the card is not queried all the time.
- **What is asked** (`Inference::before_run`): only for Fine detail, and only on a PC. `room::fine_detail_run_fits`
  needs `FINE_DETAIL_RUN_CARD_MEMORY`, 8316 MiB: the measured first-tile peak, the repository owner's choice on
  2026-12-12. Where the figure cannot be read, nothing is refused, as with the other requirements.
- **Reading it** (`card::available_now`, Linux only; `None` elsewhere). Free memory plus what this process holds, for
  the card at the PCI address Burn reports:
  - AMD (`amdgpu`): sysfs `mem_info_vram_total` minus `mem_info_vram_used`. This process's share is the
    `drm-memory-vram` of its DRM clients on that card (`drm-pdev`) in `/proc/self/fdinfo`, each client counted once.
  - NVIDIA: `nvidia-smi --query-gpu=memory.free`, plus this process's lines in
    `nvidia-smi --query-compute-apps=pid,used_memory`.
  - Other cards (Intel, say): unread, so nothing is refused.
- **Windows and the Mac are unchanged.** Reading free memory on Windows would need DXGI, which means `unsafe` code
  the repository forbids. Windows' driver also lends the PC's memory to a full card instead of failing.
- **The message:** "Fine detail needs about 8.1 GB of NVIDIA GeForce RTX 3090's memory free to start, and 6.5 GB is
  free. Close other programs that use the graphics card, such as games, video editors or other AI tools, and try
  again." Gigabytes are binary and rounded down, so the need is never shown smaller, nor what is free larger, than
  it is.

## Tried on the RTX 3090 (Linux)

- **Card free (22 GB):** `repixel-cli upscale --model fine-detail --scale 2 --crop 277,544,512,512` ran as before.
- **15 GB held by another program** (PyTorch): the same command stopped in 0.3 s with the message above. No tile
  started and nothing was written.
- **12 GB held, two runs in one session** (`repixel-cli run`: open a 512-px crop, Fine detail, 2×, `enhance.run`
  twice): both ran. Before the second, 6.8 GB was free and RePixel held about 2.6 GB; counted together, 9.4 GB, so
  it went ahead. Without counting RePixel's own share it would have been refused.
- **The app's window**, with 15 GB of the card held: enhancing with Fine detail was refused at once with the sentence
  above.
- **Not tried:** an AMD card (the fdinfo reading is covered by a unit test only).

## Checks

- `cargo fmt --check`, `cargo clippy --workspace --all-targets -D warnings`, `cargo xtask layers`: pass.
- `cargo test --no-fail-fast` for repixel-enhancement, -inference, -engine, -ui-egui, -cli, -upscale-diffusion and
  -core: all pass except `app::the_crop_panel_sets_the_frame_by_numbers_drag_and_ratio_and_cancel_puts_it_back`. That
  test fails the same way on unchanged `main` on this machine.
- New tests:
  - `a_run_without_room_now_stops_before_its_first_tile_and_says_why` (enhancement): no tile starts and no progress
    is reported.
  - `a_run_needs_the_cards_memory_free_now_and_says_how_much_is` (room): the threshold, the unread case and the
    message.
  - `what_this_process_holds_of_a_card_is_counted_once_and_only_on_that_card` (card): `nvidia-smi` lines, fdinfo
    clients and a free figure of zero.
- Not built here: Windows and macOS. Their only change is the new method, which does nothing by default; the reading
  code is compiled on Linux only.
