# 2026-12-12 — The Photo model about 1.8× faster on Linux

On Linux a Photo tile (`4xBHI_dat2_real`, DAT) takes 0.81 s instead of 1.49 s on an RTX 3090, with the same picture.
Windows, the Mac and the other models are unchanged.

## What was slow

Each part of a warm 256-px tile was timed apart, with the card synced between parts:

| Part | Time |
|---|---|
| Spatial (window) attention, 18 blocks | 0.35 s |
| Channel attention, 18 blocks | 0.24 s |
| Feed-forward, 36 blocks | 0.18 s |
| The groups' 3×3 convolutions, 6 | 0.56 s |
| After the body, the upsampling and the last convolution | 0.22 s |

The groups' convolutions took about 93 ms each. That is Burn's convolution kernel (WGSL) again, the cause found for
Fine detail's VAE: about a tenth of its matrix products' speed on this card.

## What changed (`repixel-upscale-burn`, `dat.rs`, Linux only)

- **Convolutions as matrix products** (`Conv::forward_as_products`, `as_matrix`). The convolutions that are not
  grouped and have at least 16 output channels run as one matrix product per strip of output rows: the k² shifted
  views of the padded input, stacked, times the weights as one matrix. A strip's stacked inputs hold at most 64 Mi
  elements.
  - The groups', the after-body, before-upsample and upsampling convolutions: 0.74 s → 0.11 s a tile.
  - The depthwise convolutions and the last one, to RGB at the whole output size, keep Burn's convolution; the last
    one was slower as a product (36 ms against 4 ms).
- **The shifted windows' masks** (`Masks`) are made once per picture for each padded size and window, instead of
  being rebuilt from the region labels in every shifted block.
- `GEMM_CONVOLUTIONS` is `cfg!(target_os = "linux")`: off Linux the code runs as before.

## Tried and not kept

- **Burn's attention operation** for the windows, with the position bias and the mask as one bias: 0.87 s a tile
  against 0.81 s.
- **512-px tiles:** 3.95 s each, about 10% faster per finished pixel, and 7.6 GB of the card at their peak.
- **f16 attention:** not tried on the real model. The ONNX check allows at most 1/255.

## Slow tiles (before and after, not understood)

Now and then a tile takes 2–9 s instead of 0.8 s, usually a few tiles into a session, sometimes for several in a
row. It happens with the code before this change too: 2.0 s and 4.8 s on tiles 3 and 4 of one run. Ruled out:
- **autotune:** no new results after the first tile, and the minimal level keeps the slow tiles;
- **the card's memory:** steady at 2.0 GB;
- **clocks and power:** full clocks, P2, 318 W, the usual power cap;
- **another program:** only RePixel computes on the card (`nvidia-smi pmon`);
- **the work queuing up:** waiting for the card after each group does not help. With cubecl's kernel profiler on,
  which waits after every kernel, no tile was slow.

## Checks

- `cargo fmt --check` and `cargo clippy --workspace --all-targets -D warnings`: pass.
- `cargo test --release -p repixel-upscale-burn`, with General's checkpoint and the `4xRealWebPhoto_v4_dat2`
  safetensors and ONNX export in `REPIXEL_MODELS_DIR` (downloaded from the publisher's release; size and SHA-256 as
  in model-licensing.md): 12 passed, 3 unit tests passed. `dat_matches_an_independent_onnx_runtime`: at most 1/255,
  mean 0.0000.
- New test `dat::tests::convolutions_as_matrix_products_give_burns_convolution`: 3×3 in one strip, in several and in
  one row per strip, and 1×1, against Burn's `conv2d` within 1e-5 of the largest value. It failed with the weights'
  order changed (10.2 off).
- A benchmark of one 256-px tile, run repeatedly with the installed model (not committed): 1.49 s → 0.81 s, the
  tile 92.6 dB from the old code's, at most 1/255 apart.
- Release CLI, three 512-px pictures at 4× with Photo in one session: 28, 10 and 8 s (before: 27–29, 13–14 and
  18–19 s). A second run had slow tiles (31, 17 and 16 s). The pictures are 81 dB from the old code's, at most 3/255.
- **The app's window** with this change (debug build, together with #10 and #11): Photo worked as expected on the
  tester's own pictures.
- **Not run:** Windows and macOS builds; any other card.
