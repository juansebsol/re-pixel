# 2026-12-11 — Fine detail on a 4 GB card: the Windows run on the RTX 3070

The Windows half of [2026-12-11-fine-detail-4gb-card.md](2026-12-11-fine-detail-4gb-card.md), which was measured on a
Mac only. Branch `fine-detail-4gb` at `9fc7be3`, on the PC of the earlier Windows notes: Windows 10 Pro, Ryzen 9 5900X,
64 GB, NVIDIA RTX 3070 with 8 GB of its own (driver 566.03); release build. No code was changed for this note.

**In short:**
- **After the first tile, the process held at most 2674 MiB of the card**, half of `main`'s 5282 MiB, and a tile took
  45 s, as before.
- **The first tile of each session is the exception.** Burn times its kernels then (autotune). For under a second at
  a time, the process went as high as 4722 MiB, against 7114 MiB on `main`.
- **On a simulated 4 GB card, the job finished with no error**, about 3% slower per tile. Another program held all
  but 3.3 GB of the card. In those moments of the first tile, Windows moved up to 1268 MiB of the process's card
  memory to the PC's memory (shared).
- **The pass condition fails on the first tile.** It asked for less than about 3.3 GB at every moment, and that holds
  for every tile except the first.

## Checks

- Release build of `repixel` and `repixel-cli`: 4 min 36 s.
- `cargo test --release -p repixel-upscale-diffusion -- --nocapture --test-threads=1`, with `REPIXEL_MODELS_DIR` set
  to `models\cache` and `REPIXEL_MODELS_REQUIRED=1`:
  - Everything passed in 263 s, including the four new `vae::tests`.
  - `burn_and_candle_draw_the_same_tile` returns early on a PC, as it is written to: Candle reaches a graphics card
    only on a Mac.
  - The real-model test ran Burn taking turns, as a PC does, so block by block with the VAE in strips. Against the
    publisher's pipeline, with a bar of 40 dB:

  | Tile | 0.2.1 (2026-12-09) | this branch |
  |---|---|---|
  | ×4, strength 4 | 43.76 dB | 43.72 dB |
  | ×2, strength 4 | 43.40 dB | 43.57 dB |
  | ×1, strength 4 | 41.90 dB | 42.01 dB |
  | ×4, strength 8 | 40.73 dB | 40.85 dB |

- `cargo xtask ci` passed every step: fmt, clippy `-D warnings`, test (261 passed, none failed or ignored),
  xtask-test, egui-fork and layers. Its window test opens the Fine detail download window. On Windows, it finds "It
  runs on a graphics card with at least 4 GB of its own memory".

## How it was measured

- **The job:** `repixel-cli upscale --model fine-detail --scale 4` on the same 512-px crop of the face from
  `samples/sample-compressed.jpg` that 0.2.1 was measured on.
- **The scratch store:** the 8-bit file, its `.json` and the VAE from `models\cache\kandinsky-imagesr-2.0`, put in
  `models\upscale_models\`. Then `models download fine-detail` installed them in 14 s and fetched nothing.
- **What was sampled, every 250 ms:**
  - the process's own card memory, from Windows' "GPU Process Memory" counters. "Dedicated" is on the card; "shared"
    is what Windows has moved to the PC's memory;
  - the process's private memory and working set;
  - the whole card, through `nvidia-smi -lms 250`.
- **What else used the card:** before each run, Windows and other programs held 700–830 MiB of it.
- **Where the tile times come from:** `--ai-store` keeps no request log, so a first run with it gave only the card's
  figures. A second run, with `CRAFT_AI_DIR` pointing at the same store as 0.2.1 was measured, gave the tile times.
  The two runs' card figures agree within 16 MiB, and their pictures are byte-identical.
- **`main` for comparison:** `main` today (`e8631d7`), built in a scratch worktree, with its own store holding the
  same three files.

## The card free

All memory figures are the process's own, in MiB.

| | `main` | this branch |
|---|---|---|
| First tile | 122.4 s | 82.2 s |
| Every other tile | 44.7–46.1 s | 44.7–45.3 s |
| Whole run | 533 s | 488 s |
| Dedicated, first tile, peak | 7114 | 4722 |
| Shared, first tile, peak | 240 | 52 |
| Dedicated, every other tile, peak | 5232–5282 | 2658–2674 |
| Shared, every other tile | 60 | 64 |
| Time above 3379 MiB dedicated (3.3 × 1024) | 172 s | 3.8 s, all in the first tile |
| The whole card (`nvidia-smi`), peak | 7822 of 8192 | 5551 of 8192 |
| Working set, peak | 4719 | 4604 |
| Private memory, peak | 11754 | 9176 |

- **The first tile's peaks:** the branch's first tile went above 3379 MiB in five short moments, each under a second
  and about 4 s in all. They came at 10, 17, 28, 71 and 76 s, at 3572–4722 MiB. Two more, at 50 and 54 s, reached
  3185 MiB. Between them, and in every later tile, it stayed at 2674 MiB or below.
- **They are most likely autotune.** They come only in the first tile, which is when Burn times each kernel, and the
  later tiles run the same layers and stay at 2674 MiB or below. Burn does not keep its timings between sessions here
  (its `persistence` feature is off), so every session's first tile does this again.
- **The first tile took 40 s less than on `main`.** Why was not looked into.
- **Strips cost nothing visible here.** Tiles took as long as `main`'s, even though the VAE now makes its large layers
  in strips. On the M4 a warm decode took 1.3–6 s longer.

## A 4 GB card, simulated

A scratch program outside the repository (wgpu 30.0.2 over Vulkan, deleted afterwards) held 3.4 GiB of the card in
14 buffers. It cleared a little of each buffer every second, so that Windows would not move them out. It held
3.4 GiB rather than the suggested 4.5 GB because Windows and other programs already held about 830 MiB. With
4.5 GB held, only about 2.7 GB would have been left. With 3.4 GiB held, `nvidia-smi` showed 4611 MiB used and
3408 MiB free (3.57 GB). The same job then ran on the branch:

| | The card held |
|---|---|
| Result | finished (exit 0), all 10 requests done, nothing on stderr but progress |
| First tile | 81.5 s |
| Every other tile | 45.9–46.6 s (about 3% slower than on the free card) |
| Whole run | 500 s |
| Dedicated, first tile, peak | 3541 |
| Shared, first tile, peak | 1268 |
| Dedicated / shared, every other tile, peak | 2674 / 64 |
| The holder's own card memory during the job | 3591–3783 dedicated, at most 205 shared |
| The whole card (`nvidia-smi`), peak | 7819 of 8192 |
| Working set, peak | 5920 |

- **No out-of-memory error.** Where the first tile needed more than the card had, Windows moved some of the
  process's memory to the PC's memory instead of failing.
- **The spill came in five moments of under a second each, 4.3 s in all, all in the first tile:**
  - at 10 s: up to 652 MiB;
  - at 16 s: up to 756 MiB;
  - at 27 s: up to 756 MiB;
  - at 71 s: up to 244 MiB;
  - at 77 s: up to 1268 MiB.

  These are the moments when the free card's run peaked. After the first tile, shared stayed at 64 MiB.
- **The holder lost a little too:** Windows moved up to about 190 MiB of it to the PC's memory, so the job had
  slightly more than 3.4 GB to work in at those moments.
- **The first tile was not slower** for the spill. The later tiles were about 1 s slower each, perhaps because the
  card was busy with the holder's clears every second.

## The pictures

- **Two runs on the free card:** byte-identical.
- **The card held, against the free card:** 34.71 dB.
  - The mean colours are the same.
  - 512-px blocks are 31–39 dB apart, with single values up to 91 levels apart.
  - Side by side, the hair strands, freckles and necklace are drawn alike.
- **This branch against `main`:** 34.72 dB, as far apart as the held run is from the free one.
- **Why they differ:** perhaps the held run's autotune timed kernels differently and chose others, and the strips add
  some values up in another order. The model then draws its detail from slightly different numbers. On the Mac,
  `main` differed from itself by 54–55 dB between sessions. The publisher's own two precision settings are
  41–46 dB apart.
- **Against the original crop,** shrunk back to 512 px:
  - this branch 23.86 dB and `main` 23.87 dB; the input itself scores 25.59;
  - both have the same colour shift: mean red −4.9 and blue +2.2 to +2.3;
  - no seams: no row or column steps more than twice its neighbours.

## Step 5: the window

**Not done yet.** A window built from this branch was opened, with a scratch store. Four hours later Fine detail had
not been downloaded or run in it, so the download window, a 2× run on the sample and Stop have not been checked by
hand. `cargo xtask ci`'s window test (above) checks the download window's "at least 4 GB" sentence on Windows.

## Noticed, not changed

- **Ten requests for nine tiles.** The CLI's estimate says 9 tiles, and the 2026-12-09 run of the same job sent 9.
  Every run today, on `main` as well, sent 10 to the model: first a small picture (23.9 KB as PNG, against
  108–133 KB for the tiles), then the 9 tiles. The first request carries the model's loading and autotune, so it is
  the "first tile" in the tables above. Today's results also hold more drawn detail than 2026-12-09's:
  - 6.9 MB as PNG against 4.4 MB;
  - 23.9 dB from the original against 26.0;
  - freckles and finer strands of hair, where 2026-12-09's skin was smooth.

  This is not this branch's doing: `main` does the same. Which change brought it was not looked into.

## The first tile on a 4 GB card: what could bring it down

Suggestions only; none is done here.
- **Keep Burn's kernel timings between sessions,** in RePixel's own folder. That needs Burn's `persistence` feature,
  left out on purpose because it brings an embedded database with a cloud-sync client. Even then, the first session
  on each PC would time the kernels once.
- **A lower autotune level,** so that fewer kernels are timed. It is set once for the whole process, so it would
  change the other models' kernels too. On the Mac, the `minimal` level made the first face about 10 s faster.
- **Leave it as it is.** On the simulated 4 GB card, the run finished at the same speed. Windows moved up to
  1.2 GB of the process's card memory to the PC's memory for about 4 s in all, during the first tile only. A real
  card might behave differently: for example, under Linux, or with a driver that fails where Windows moves memory.

## Not done

- **Step 5,** the window by hand (above).
- **No real 4 GB card has been tried,** and no card other than the RTX 3070. The simulation held part of an 8 GB
  card, which still runs at the RTX 3070's speed.
