# 2026-12-12 — Fine detail about 7× faster on Linux, and closer to the publisher's results

On Linux a Fine detail tile takes about 7.5 s instead of 56 s on an RTX 3090, and comes out closer to the
publisher's own results. A 512-px picture at 4× (10 tiles) takes 106 s instead of 611 s. Windows, the Mac and the other
models are unchanged.

## What was slow

Each part of a warm tile was timed apart (VAE encode, the transformer's step, VAE decode). The VAE took 49 of the 56 s.
In isolation, one 3×3, 128-channel convolution at 1024 × 1024 took 0.35 s in f32 and 0.29 s in f16: about 1 trillion
operations a second, where Burn's matrix products reach 5 to 9 on the same card. Autotune picks Burn's direct
convolution for every shape; its implicit-GEMM convolutions decline them all. Larger strips (65536 output pixels
instead of 4096) did not help.

## What changed (`repixel-upscale-diffusion`, Linux only)

- **The VAE's stride-1 convolutions as matrix products** (`Conv::forward_as_products`). In strips of output rows, the
  k² shifted views of the padded input are stacked into `[k·k·in, rows·width]` and multiplied by the weights as one
  `[out, k·k·in]` matrix, made once at load (`as_matrix`). 1×1 convolutions are a single product. A strip's stacked
  inputs hold at most 64 Mi elements; twice as many is no faster. The stride-2 convolutions (three, in the encoder)
  keep Burn's convolution.
  - The same layer: 0.06 s in f32 and 0.03 s in f16. Encode and decode together: 3.1 s instead of 48.6 s.
- **The transformer's 8-bit products and attention in f16** where the activations are f32 (the card has no bf16) and
  the card computes in f16 (`HALF_PRODUCTS`, `half`); before, both ran in f32. Four attention heads per call instead
  of one (`ATTENTION_SCORE_BYTES` 256 MB on Linux). One head at a time varied from 6.9 to 8.1 s a step; four, eight
  or all 20 gave a steady 4.4 s. The release run below peaked at 8294 MiB with four, no higher than before.
- **Estimates:** on Linux the time shown before a run is now this card's, 8 s a tile and 30 s more for the first,
  "typical on an RTX 3090". It was the RTX 3070's 45 s and 80 s.
- **Off Linux** the code paths are the ones before: `GEMM_CONVOLUTIONS` and `HALF_PRODUCTS` are
  `cfg!(target_os = "linux")`. Casts are added only where the f16 setting applies.

## The picture

Closer to the publisher's pipeline on every reference crop (`the_real_model_matches_the_publishers_pipeline`):

| Crop | Before | After |
|---|---|---|
| 4×, strength 4 | 43.81 dB | 48.03 dB |
| 2×, strength 4 | 43.49 dB | 46.03 dB |
| 1×, strength 4 | 41.96 dB | 45.72 dB |
| 4×, strength 8 | 40.82 dB | 45.64 dB |

The gain comes from the convolutions: the matrix products alone already gave 48.09 dB at 4× with the transformer in
f32. The f16 products and attention moved it by less than 0.1 dB. The sample's 512-px crop at 4× looked as before:
no seams.

## Tried and not kept

- **Burn's SPIR-V route** (the `vulkan` feature on Linux, three new crates, all with allowed licences). f16 products
  reach the tensor cores (cooperative matrices), and a tile took 5.2 s. But the feature applies to every Burn model,
  and the Photo model ran 30–50% slower on it, warm, in one session: 15–28 s a 512-px picture at 4× against 13–19 s.
  The pictures were the same (83.6 dB apart). Running Fine detail alone on SPIR-V would need a device of its own.
- **Keeping the transformer on the card** between tiles (no taking turns): 5.4 s a tile against 5.2 s on SPIR-V,
  and 9.2 GB of the card instead of 8.3 GB.
- **All 20 attention heads at once:** as fast as four, with up to 0.9 GB more of the card.

## Memory

The first tile held 8294 MiB of the card at its peak, as before (8316 MiB), so the free-memory check before a run
(8.1 GB) still holds. The whole card peaked at 10.0 of 24 GB with the desktop's 1.9 GB.

## Checks

- `cargo fmt --check`, `cargo clippy --workspace --all-targets -D warnings`: pass.
- `cargo test --release -p repixel-upscale-diffusion` with the real model (`REPIXEL_MODELS_DIR`): 11 passed,
  including the real-model test above (72 s, 297 s before). Candle's comparison skips off the Mac, as before.
- `cargo test --release -p repixel-upscale-burn` with the General checkpoint: 12 passed, on this build and on the
  SPIR-V experiment. Its code and Burn's features are as before.
- `cargo test --no-fail-fast` for repixel-engine, -ui-egui, -cli, -core, -inference and -enhancement: all pass except
  `app::the_crop_panel_sets_the_frame_by_numbers_drag_and_ratio_and_cancel_puts_it_back`, which fails the same way on
  `main` on this machine.
- New test `convolutions_as_matrix_products_give_burns_convolution`: 3×3 in one strip, in several and in one row per
  strip, and 1×1, against Burn's `conv2d` within 1e-5 of the largest value. It failed with the weights' order
  changed (10.2 off) and with the strips shifted by a row (12.0 off).
- Release CLI, `upscale --model fine-detail --scale 4 --crop 277,544,512,512 samples/sample-compressed.jpg`: 10 tiles,
  36.5 s for the first and 7.6–7.7 s each after; 106 s in all against 611 s.
- **The app's window** with this build (debug, `cargo run -p repixel`): Fine detail on a picture of the tester's own
  gave a good result.
- **Not run:** Windows and macOS builds (their code paths are unchanged, but they were not built here); any other
  card.
