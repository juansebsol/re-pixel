# 2026-12-11 — Fine detail on a graphics card with 4 GB of its own

Branch `fine-detail-4gb`. Until now Fine detail (Kandinsky ImageSR 2.0) needed a graphics card with at least 8 GB of
its own on a Windows PC: taking turns with the VAE, the whole 8-bit transformer (4.2 GB) went to the card for its
step, and the VAE held a full-size layer three or four times over. Now a 1024-px tile holds about half as much of the
card, so Fine detail is offered on cards with 4 GB. The weights are the same 8-bit file and nothing is quantized
further. The Mac's path is unchanged.

Measured on the Mac only, through Burn with the model taking turns as it does on a PC. **Not yet run on a Windows PC,
and no card with 4 GB has been tried.**

## What changed

1. **The transformer goes to the card a block at a time** (`transformer_burn.rs`, `runner.rs`). Taking turns, its
   weights wait in the processor's memory as before (about 4.4 GB). During the step, each of its 50 blocks (about
   85 MB in 8 bits) reaches the card just before it runs and leaves once it has, where all 4.2 GB went at once before.
   The same bytes reach the card once per tile either way. Each block computes as it did:
   `taking_turns_with_the_vae_draws_the_same_tiles` still finds taking turns byte-identical to staying on the card.
   This is not "quantizing harder": the method is often called layer offloading or block swapping. It costs little
   here because the model takes a single step per tile; a model that takes 20–50 steps would send its weights 20–50
   times.
2. **The VAE makes its large layers in strips where the model takes turns** (`vae.rs`, `Layers::InStrips`).
   - The group norm and SiLU before a convolution, the decoder's doubling and the encoder's padding are made a strip
     at a time, from the rows each strip of the convolution reads.
   - Each strip is written into the output in place, rather than all strips being joined at the end (a second
     full-size copy).
   - The group norm's statistics are still those of the whole layer, read a few groups at a time (at most 128 MB in
     f32): the decoder's last layers are 256 channels of a 1024-px tile, 1 GB in f32 at once.
   - A layer small enough for one strip is made whole either way.
   - A Mac makes its layers whole (`Layers::Whole`), exactly as before. With strips, a warm tile's decode took 1.3–6 s
     longer on the M4, so they are used only where the memory is needed.
3. **Offered on Windows with a card with 4 GB of its own** (`room.rs`). `FINE_DETAIL_MIN_CARD_MEMORY` is 4 GB, and
   a card counts from 3.5 GB recorded, as an 8 GB card counted from 7.5 GB; the next smaller cards have 3 GB. The
   download window and the CLI read the figure from there. The CLI's help, the engine's command docs, the tool's note
   and the window's test say 4 GB.
4. **The model's memory figure with turns** (`memory_for`): the VAE, plus the larger of the VAE's working memory in
   strips (`STRIP_WORKING_BYTES_PER_PIXEL`, about 2.25 GB for a 1024-px tile) and one block with the step's working
   memory. About 2.9 GB for the real files, against 5.3 GB before.

## Measured on the Mac

Apple M4, 16 GB, macOS; debug build with optimised dependencies (as the tests run); the real 8-bit file; the
transformer on Burn, taking turns (`Turns::On`), as on a PC. Burn's memory is what its pools reserve on the card
(`Device::memory_pool_usage`), read after each layer; the pools keep their pages, so the readings include each layer's
peak. It leaves out the graphics runtime itself, which Windows counts in a process's card memory (about 0.8 GB on the
RTX 3070). Three tiles a run: ×4, ×2 and ×1 at strength 4. GB here are 2³⁰ bytes. An idle RePixel window was open
throughout, and the Mac had 7.5 GB in swap.

| Burn's memory at the peak | `main` | this branch |
|---|---|---|
| Encoding a tile | 2.3–3.0 GB | 2.0–2.5 GB |
| The transformer's step | 4.5–5.0 GB | 1.0 GB |
| Decoding a tile | 3.0 GB | 2.0–2.5 GB |
| The whole run | 5.0 GB | 2.5 GB |

| Time, warm tiles | `main` | this branch |
|---|---|---|
| Encode | 4.6 s | 4.7–8.0 s |
| Step | 50–53 s | 36–46 s |
| Decode | 7.1–7.2 s | 8.5–13 s |

On the Mac's Burn path the step is the slow part (sending each block from the processor's memory costs about as much
as sending all 4.2 GB at once did), and a tile takes about as long as before. On the RTX 3070 the step took about 9 s
of a 45 s tile and the decode about 19 s, so the strips' extra decode time matters more there; to be measured.

**The first tile of a session** times every kernel once (autotune): Burn's kernel measurements are not kept between
sessions here, so every session's first tile does it again. On the M4 the first tile held no more than the later ones
(2.0 GB encoding, 1.0 GB in the step, 2.5 GB decoding). On the RTX 3070 the first tile of 0.2.1 briefly reached
7.1 GB at the end of its step, when the whole transformer was on the card; how high it goes now must be measured there.

## The picture

The new tiles differ from `main`'s by 54–55 dB: about 0.2 levels of 255 on average, at most 10–23 on single values,
and about a fifth of the values by a level or more. `main` differs from itself by as much between two runs on Burn
(54.3–55.1 dB): each session's autotune can pick other kernels, which add up in another order. Taking turns or not, in
strips or whole, this branch's tiles are as far from `main`'s as `main`'s are from each other. The publisher's own two
precision settings are 41–46 dB apart.

## Tests

- New, in `vae.rs`, each on the card: a residual block, a doubling and a down-sampling made in strips give what one
  whole-layer computation gives, within f32 rounding; the statistics read a few groups at a time are the whole
  tensor's. The sizes cross every kind of strip edge (a partial last strip; strips starting on even and odd rows of
  the doubling; the last strip reading the added row of zeros). With the doubling's rows off by one, its test fails.
- `taking_turns_with_the_vae_draws_the_same_tiles` unchanged: block by block, taking turns still draws the same tiles
  byte for byte (the synthetic model's layers fit one strip, so its VAE is made whole either way).
- `room.rs`: a 4 GB card is offered, a 3 GB card refused outright, and 2 GB with too little memory names both.
- The window's test on Windows expects "at least 4 GB".

## Checks on the Mac

- `cargo xtask ci` passes: fmt, clippy `-D warnings`, test (261 tests, none failed or ignored), xtask-test,
  egui-fork and layers. With the model files in `REPIXEL_MODELS_DIR`, the real-model test ran too: Candle and Burn as a
  Mac runs them, staying on the card with the VAE made whole.
- The real-model test once more with Burn taking turns, so block by block and with the VAE in strips (a temporary edit
  of the test, not kept): 49.78, 48.62, 48.31 and 46.11 dB from the publisher's pipeline, against a 42 dB bar; Burn
  on the Mac measured 46–50 dB before.

## Not done

- **No Windows run.** The card's figures on a PC (the process's dedicated and shared memory, the first tile
  especially), the time per tile on the RTX 3070, and a run with the card held to about 4 GB.
- No card with 4 GB has been tried, and none older than the RTX 3070. Older cards are slower; the time shown before a
  run is the RTX 3070's until a run is measured.
- The PC still needs 16 GB of memory: the transformer waits there.
