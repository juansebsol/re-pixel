# A generative high-detail model (plan)

Status: proposed, 2026-12-06; steps 1 (measurements), 2 (the runner crate), 3 (tiles), 4 (install), 5 (engine and
command line) and 6 (interface) done the same day; step 7 (documents) remains. The repository owner took all five
decisions at the end.

RePixel's models are small networks that sharpen what a picture holds. Kandinsky ImageSR 2.0 is a different kind: a
diffusion model that draws plausible detail the picture never had. It gives the most detailed results RePixel has
seen, at the price of size and time. This plan adds it as an optional, slow model that a person downloads on purpose,
never the default.

## The model

[Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) by kandinskylab, pinned at
revision `44f95143faaac940723baba66e82ad01e8f0cba7`:

- **One step, no noise.** A tile is enlarged by bicubic to 1024 × 1024 and encoded by a VAE into a 16 × 128 × 128
  latent (scaled by 0.3611, no shift). A transformer predicts a velocity once, at a fixed timestep `t`, and the
  latent becomes `latent − t × velocity`, which the VAE decodes. The same input always gives the same output.
- **The transformer**: Kandinsky 5's visual blocks, about 3.96 billion parameters in BF16. The 128 × 128 latent is cut
  into 2 × 2 patches (4096 tokens of width 2560). It has 50 blocks, each with:
  - self-attention: 20 heads of 128, an RMS norm on queries and keys, and 3-D rotary positions (16, 24 and 24
    frequency pairs);
  - a GELU feed-forward from 2560 to 10240 and back.
  The text conditioning (zero text) and the timestep modulation are baked into tables for 26 timesteps, so no text
  encoder is needed.
- **The VAE** is FLUX.1-schnell's AutoencoderKL (16 latent channels, 8× smaller), 84 million parameters.
- **Scales**: ×1 (restoring a picture at its own size), ×2 and ×4.
- **Strength**: a creativity level from 0 to 8 picks `t` within a calibrated range for each scale. The defaults are
  0.05 at ×1, 0.15 at ×2 and 0.244 at ×4. Lower levels keep fine text and existing detail.
- **Tiles**: 1024-px output tiles with 25% overlap, blended by Hann windows that do not fade at the picture's
  border. The publisher's pipeline pads inputs smaller than a tile by repeating their edge, then crops them; RePixel
  mirrors 4 pixels past the edge before repeating (#33). The publisher's pipeline blends the tiles as the model draws
  them; RePixel first brings each one back to its input's colours ([Tint](#tint)).
- **Files**:
  - `transformer/diffusion_pytorch_model.safetensors`: 7 929 931 224 bytes, SHA-256 `ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af`.
  - `vae/diffusion_pytorch_model.safetensors`: 167 666 902 bytes, SHA-256 `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`.
  - The publisher also offers an 8-bit GGUF file (4.24 GB, ×1 only) and 8-bit and 4-bit ConvRot files (the latter
    need their own kernels).
- **Licences**: the transformer and its pipeline are MIT, and the VAE is Apache-2.0 (from FLUX.1-schnell); both are
  on the Craft allowlist. The training data is not described. RePixel would use none of the publisher's code: its
  own network, as for the other models, written from the published architecture (the pipeline is MIT, Diffusers'
  blocks are Apache-2.0).

## What a spike measured

On 2026-12-06 a throwaway spike, outside the repository, ran one tile in Rust: Candle 0.11.1 on Metal, the
transformer in BF16, a VAE of its own on the Diffusers weight names, and the weights read tensor by tensor (no
memory map, no `unsafe`). The machine was a MacBook Air with an Apple M4 and 16 GB.

| One 1024-px tile, ×4 from 256 px | Time |
|---|---|
| VAE encode (BF16) | 15.6 s |
| Transformer, first run / warm | 24.8 s / 20.9 s |
| VAE decode (BF16) | 30.9 s |
| Loading the transformer (7.4 GB) | 5.6 s, once |
| Peak memory (transformer unloaded before decoding) | 9.7 GB |

- **The output is right.** Feathers, spots and twigs come out sharp where the bicubic input is a blur.
- **The VAE alone is correct.** An f32 round trip (encode, then decode) differs from its input by 2.4 levels on
  average and 9 at most.
- **The transformer is near this chip's limit.** It reaches about 2 TFLOPS, roughly half of what the M4's graphics
  card can do.
- **The VAE is the bottleneck.** About 10 TFLOP of convolutions per tile take 46 s: Candle's Metal convolutions are
  slow, as RePixel measured before.
- **Two traps cost memory:**
  - Candle unfolds a convolution's whole input (im2col): 4.8 GB for one 3 × 3 convolution at 1024 px and 128 channels.
  - Its Metal pool rounds buffers up to a power of two and frees nothing until the queue is drained.

  The first attempts reached 16–23 GB and swapped. Running each convolution in strips of output rows and draining
  the queue after each stage fixed it; RePixel's runner must do the same, or use an engine that does not unfold.

That first spike took about 67 s per tile once warm. Step 1 below brings it to about 40 s.

## Step 1: engines, 8-bit weights and heat

Measured on 2026-12-06 on the same machine. The spike was extended with:

- a second VAE, written for Burn 0.22.1 (the version RePixel pins: native Metal shaders, autotune and fusion on);
- the transformer's linear layers quantized to 8 bits (Q8_0: blocks of 32 values with one scale each) as the
  BF16 file is read.

### The VAE on Burn

| One 1024-px tile, once warm | Encode | Decode |
|---|---|---|
| Candle, BF16, convolutions in strips (first spike) | 15.6 s | 30.9 s |
| Burn, f32 | 4.7 s | 10.2 s |
| Burn, f16 | 3.5 s | 7.1 s |

- **It is right.** Burn's f32 VAE gives the same picture as Candle's f32 VAE, within one level at one pixel.
- **It is lean.** It peaks at 6.2 GB in f32 and 4.6 GB in f16 on its own. Burn's convolutions do not unfold their
  input, so they need no strips.
- **Its first tile is slow.** Autotune times every convolution shape the first time it runs, and RePixel keeps the
  results only in memory. The persistent cache brings an embedded database with a sync client, which RePixel left
  out. So the first tile after each start of the app costs:
  - about 2 extra minutes at the lowest autotune level, with the decoder in f16 (3 with the whole VAE in f32);
  - about 7 at the default level (measured with the VAE in f32).

  The log shows why. For every shape, autotune also times Burn's direct convolution, which takes up to 27 s for one
  run of a 1-TFLOP convolution and never wins. Burn's implicit-GEMM convolution on the matrix units wins 9 shapes of
  13. Taking fewer samples per candidate barely helps.

### The transformer in 8 bits

| Transformer, one tile, warm | Time | Peak memory (transformer alone) |
|---|---|---|
| BF16 | 20.3 s | 9.4 GB |
| 8-bit, Candle's quantized matrix product | 22.3 s | 6.5 GB |
| 8-bit, unpacked to BF16 before each product | 24.5 s | 5.7 GB |

- **Quantizing costs nothing at load.** Reading the BF16 file and quantizing it took 3.5 s, against 4.3 s for
  reading it as BF16.
- **The 8-bit result barely moves.** Its velocity differs from BF16's by 1.6% on average. The decoded picture differs
  by 1.1 levels on average (42.4 dB). Magnified four times, the difference is fine speckle in the feather texture;
  no edge or shape moves.

### Precision across the pipeline

Each setting below is compared with the f32 VAE and the BF16 transformer:

| Setting | Difference |
|---|---|
| 8-bit transformer, f32 VAE | 42.4 dB (1.1 levels on average) |
| 8-bit transformer, f32 encoder, f16 decoder | 42.3 dB (1.1 levels) |
| 8-bit transformer, f16 VAE | 35.5 dB (2.6 levels) |
| BF16 transformer, Candle's BF16 VAE (first spike) | 33.3 dB (3.4 levels) |

- **The encoder needs f32.** Its latent is what the transformer reads, and f16 there changes which fine texture the
  model draws.
- **The decoder can run in f16.** It costs nothing visible: a round trip in f16 is 54 dB from f32.
- **None of these is the publisher's output.** Step 2 compares against it.

### Heat

Twelve tiles ran back to back on the fanless Air, starting cool. The setup was the VAE on Burn in f16 and the 8-bit
transformer, both kept loaded.

- **The first tile took 168 s**, most of it autotune.
- **Tiles 2 to 12 took 37–44 s each, about 40 s on average,** with no upward trend: tile 12 took 38 s.
- **The chip warmed but never throttled hard.** It reached "fair" after about 90 s and never "serious". Warm, the
  transformer slowed by 15–25% (from 22.9 s to 25–29 s), and the decode varied between 7.7 and 10 s (7.1 s cool).
- **Memory peaked at 9.0 GB, with no swapping.** Each engine keeps its own pool.

### Chosen

- **The VAE:** Burn, with the encoder in f32 and the decoder in f16.
- **The transformer:** Candle, with Q8_0 weights through Candle's quantized product.
  - The unpacking variant is the fallback if memory must drop by 0.8 GB; it costs 2 s per tile.
- **Speed:** about 40 s per tile, sustained, at any scale. The first tile after each start of the app takes about a
  minute more (2 minutes before step 2's strips).
- **Memory:** 9.0 GB at peak, not the 7 GB hoped for. That is still under the 16 GB floor.

What that means for whole pictures:

| Picture | Tiles | First picture after starting the app | Later |
|---|---|---|---|
| ×4 from 256 px | 1 | about 2 min | about 40 s |
| ×4 from 512 px | 9 | about 7 min | about 6 min |
| ×4 from 1024 px | 25 | about 18 min | about 17 min |
| ×1 on a 2048 × 1536 photo | 6 | about 5 min | about 4 min |

## Step 2: the runner crate

Built on 2026-12-06 as `repixel-upscale-diffusion` (L1). It is not offered in the app yet (steps 3–6).

- **The contract.** Engine `candle-burn`, model `kandinsky-imagesr-2.0`, capability `image.upscale`.
  - A request is one square tile, 256, 512 or 1024 px for 4×, 2× or 1×, and an optional `creativity` from 0 to 8
    (default 4).
  - The answer is the 1024-px tile. The publisher's baked model takes only 1024-px output tiles, so the tile's size
    says the scale.
- **The files.** The store names the transformer's file. The VAE (`kandinsky-imagesr-2.0-vae.safetensors`) and the
  transformer's configuration (`kandinsky-imagesr-2.0-transformer.json`) sit beside it, as the General model's
  weak-denoise file does. For now the BF16 file is quantized to 8 bits as it is read; a stored 8-bit file is step 4's
  (decision 5).
- **The first tile.** Convolutions run in strips of 4096 output pixels, so autotune times small shapes.
  - At the default autotune level, the first VAE round trip after start-up took 51 s instead of about 7 minutes.
  - A warm tile is no slower, and the output is identical.
  - Calling Burn's implicit-GEMM convolution directly is not needed.
- **Checked against the publisher's pipeline.** Its own code (commit `908daa1`, MIT) ran once in a throwaway Python
  environment, on the tests' own scene.
  - In one process on the graphics card it passed 14 GB, so its per-tile path ran in three: the pipeline's own
    encode, the transformer called as the pipeline calls it, and the pipeline's own decode.
  - Against its BF16 transformer with an f32 VAE, RePixel's tiles differ by:

    | Tile | Difference |
    |---|---|
    | ×4, strength 4 | 52.7 dB (0.29 levels on average) |
    | ×2, strength 4 | 47.2 dB (0.66) |
    | ×1, strength 4 | 49.0 dB (0.55) |
    | ×4, strength 0 | 53.3 dB (0.27) |
    | ×4, strength 8 | 50.6 dB (0.36) |

  - The publisher's own two precisions differ by more. Its default (all BF16) is 40.7–46.1 dB from its f32-VAE
    result, and RePixel's tiles are 40.6–45.8 dB from that default.
  - Strengths 0 and 8 are 25.4 dB apart, so the strength table matters, and it matches.
  - The largest single differences (up to 61 levels at strength 8) are isolated pixels in drawn texture.
- **Tests:**
  - the shared conformance suite and the request rules, on a small synthetic model of the same architecture;
  - damaged and hostile weight files;
  - the bicubic enlargement against PyTorch's, within 1e-5;
  - when the model's files are in `models/cache/`, four 256-px crops against the publisher's: at least 42 dB, 46–50
    measured. Where the transformer computes in f32 because the card has no bf16 (Burn off the Mac), a separate bar of
    40 dB; an RTX 3070 measured 40.7–43.8
    ([2026-12-09-fine-detail-8gb-card-stage-3-round-1.md](../progress/2026-12-09-fine-detail-8gb-card-stage-3-round-1.md)).
- **Speed and memory, for context.** The publisher's transformer took about 25 s a tile on PyTorch's MPS; Candle's
  8-bit one takes about 22 s. RePixel's runner peaked at 8.5 GB over four tiles.

## Step 3: tiles

Built on 2026-12-06, for any model that takes one tile size:

- **`repixel-tiling`:**
  - `Windows` and `plan_windows` place windows as the publisher's pipeline does: a quarter overlap, the first at 0,
    and one more flush with the end when the steps fall short.
  - `pad_edges` repeats the last column and row of a picture smaller than a window. Since 2026-12-20 it mirrors 4
    pixels past them first, so the picture's own last pixel is not part of the repeated run, which the model drew as a
    flat streak (#33).
  - `Blend::add_hann` weights each window by a Hann window kept at full weight on the half of each side that lies on
    the picture's border.
- **`repixel-enhancement`:** a `TileRunner` that answers `windows()` is tiled this way.
  - Each pass is padded to at least one window, blended and cropped back.
  - Upscaling, repair and the face path share the one plan.
  - A picture that fits one window gives the same result tiled and whole.
- **Checked against the publisher's own tiling.** Its `__call__` ran with the model step replaced by tiles drawn with
  integer arithmetic, different in every window, so positions, weights, padding and cropping all show in the result.
  - The cases: twelve windows at 4×, a picture smaller than one window, and one padded in height with two windows
    across at 2×.
  - RePixel's blend matches within one level, the publisher truncating where RePixel rounds.
  - With the border halves not held at full weight, or a wrong stride, it is off by 245 levels or more.
- **Not run:** the real model over a picture of several windows. The per-tile result is checked (step 2) and so is
  the tiling, and the two meet in step 5, when the model is wired into the pipeline.

## Step 4: install

Built on 2026-12-06, with the owner's decisions 1 ("Fine detail"), 3 (16 GB) and 5 (convert, then delete):

- **The 8-bit file.** `quantize_transformer` (in `repixel-upscale-diffusion`) writes RePixel's own file.
  - It is an ordinary safetensors file: each block's linear weights are stored as Q8_0 blocks (`U8`, 34 bytes per
    32 values) and every other tensor is copied exactly.
  - Converting is deterministic, so the result is pinned like a download: 4 243 530 488 bytes, SHA-256
    `563df6ae…0e708`. Two conversions gave the same file.
  - From the 7.9 GB original it took 6–8 s on the processor and 310 MB of memory.
  - The runner reads this file through the same checked reader as the publisher's. It gives exactly the picture that
    quantizing as the file is read gives, and loading 4.2 GB instead of quantizing 7.9 GB shortened the real-model
    test from 251 s to 185 s.
- **The tool.** `upscale-fine-detail` ("Upscale with fine detail") has its three pinned files on Hugging Face: the
  transformer, its configuration and the VAE, each checked by size and SHA-256 (the configuration's pin was checked
  against the file served there).
  - The runner's engine (`candle-burn`) is registered with the shared client.
  - The tool is marked Planned until the app offers it (step 5).
- **The download** goes through the shared downloader, which resumes an interrupted file from its `.part`.
  - Before anything is fetched, RePixel refuses a computer under 16 GB of memory (read with `sysctl hw.memsize`), or
    one without disk for what it will write plus 0.5 GB.
  - Once the 8-bit file is in place, the 7.9 GB original is not fetched again.
- **The install:**
  - checks every file;
  - converts to a temporary name and checks the result against its pin before moving it into place;
  - loads the model once on the graphics card;
  - deletes RePixel's own downloaded copy of the original (a copy elsewhere that the person pointed at stays);
  - registers the 8-bit file for the tool.
  
  From files already on disk it took 49 s and 3.9 GB of memory, end to end.

## Step 5: engine, command line and automation

Built on 2026-12-06:

- **The model.** `UpscaleModel::FineDetail` ("Fine detail") is chosen with `enhance.set_model` and
  `repixel-cli upscale --model fine-detail`, and downloaded with `models.download`
  (`repixel-cli models download fine-detail`). It stays out of the panel's list until its interface is built
  (step 6).
- **The scales.** A runner can now have several native scales. The pipeline picks the smallest that reaches the size
  asked for, after any real-detail shrink, and the largest in chained passes beyond 4×. A 1.5× request runs at 2×
  and is resampled down; 1× restores at the picture's own size.
- **The strength.** `enhance.set_creativity` (0 to 8, default 4) and `--creativity N` go to every tile as the
  runner's `creativity` option. Results record the native `scale` and the `creativity`.
- **The estimate.** `enhance.estimate` reports the model, scale, passes and tiles, worked out by the pipeline's own
  planning (the tests check it counts the tiles a run makes).
  - The time per tile is measured in the session, or else the M4's typical 40 s.
  - Preparing the model adds about 60 s the first time it runs after the app starts.
  - `repixel-cli upscale` prints it before each fine-detail picture.
- **Faces.** With face restoration on, restored faces are resampled into a fine-detail result rather than enlarged by
  the model, which would take minutes a face and could redraw it.
- **Checked end to end** through the command line, on the real model, from a scratch store:
  - `models install` of the publisher's file converted and registered it.
  - Two 384 × 256 pictures at 4× (two windows each) printed "about 2 min (40 s a tile, typical …, and about 60 s to
    prepare the model first)", then "about 70 s (35 s a tile, measured on this computer)".
  - Both wrote 1536 × 1024 results with no seam where the windows meet, at 8.5 GB at peak.

## Step 6: interface

Built on 2026-12-06, with the owner's decisions 2 ("New detail", from "Faithful" to "Inventive") and 4 (a confirm
window before the download):

- **The list.** Fine detail is the last model in the panel's list, with "Slow · draws new detail" under its name. It
  is never chosen for a person.
- **The download.** Its button gives the size and ends in "…": it opens a window before anything is fetched. The
  window lists the three files and their terms, then:
  - the free disk the install needs while it converts, and what is free;
  - the memory it needs, and what this computer has;
  - a tile's typical time on an Apple M4, and the minute its first run after each start adds.
  On a computer that cannot take the model, the window says why and Download is off. `models.terms` reports the same
  figures as `needs`, read from file sizes only, so asking is quick; the download itself still checks every file.
- **The strength.** "New detail" is a slider from 0 to 8 under the list while Fine detail is chosen, "Faithful" and
  "Inventive" under its ends. It reads its value as "4 of 8" (with the end's word at either end) and its description
  says to keep it lower for text, faces and documents; the same note shows under it.
- **The time.** While Fine detail is chosen, a "Time" line gives the estimate of `enhance.estimate`: tiles, a tile's
  time measured on this computer or typical, and the preparing.
- **Progress.** A running enhancement whose tiles' time is known shows the time left beside "tile n / N", in the panel
  and the status bar, where Cancel already is. The time is worked out by the worker: the mean of the tiles timed so
  far after the first, or the expected time until then, plus the preparing before the first tile. Jobs carry it as
  `seconds_left`. A run with half a minute or more left is announced through the live region at most every 20 s.
- **The result.** A Fine detail result says under its size that its detail was drawn by a generative model and was not
  in the original, with the New detail level it ran at.
- **Checked.**
  - The headless window tests: the list line, the download window with its needs and no terms to accept, Cancel
    fetching nothing, the slider moved by the arrow key once focused, the time shown before the run, and the result's
    notice.
  - The real app, on the scratch store from step 5, shows Fine detail in the list with its line. Choosing it in the
    real window was not checked: a click sent from outside could not reach the app's window.
- **Found, fixed separately.** In the headless window, Tab stopped moving at the zoom field of the view bar under the
  picture, so Tab alone could not reach the settings column, this slider included. Fixed in its own change
  ([progress note](../progress/2026-12-06-view-bar-tab.md)): Tab now reaches the slider. The slider takes the arrows
  once it has focus; a click on it moves its value but does not focus it.

## Tint

Added on 2026-12-22 ([issue 17](https://github.com/juansebsol/re-pixel/issues/17)). The model shifts the colours of a
whole tile, by an amount that depends on what the tile shows. The blend fades one tile's shift into the next, so smooth
backgrounds showed the tiles as large, soft-edged rectangles.

- **It is the model's own.** The publisher's reference tiles in `crates/upscale-diffusion/tests/it/reference/` have it
  too: at 4× they are 4.5–6.7 levels darker than their input at New detail 4, and 7.1–12.8 at New detail 8. RePixel's
  tiles are within 0.3–0.7 levels of the publisher's on average (step 2).
- **The correction** (`crates/enhancement/src/tint.rs`) runs on each tile before the blend, for a model that answers
  `TileRunner::tints_tiles`; Fine detail is the only one.
  - The tile and its output are cut into the same cells, 64 output pixels wide. The change in each cell's mean colour
    is the tint there. It is interpolated linearly between the cells' centres and subtracted.
  - Detail finer than a cell averages out in the means, so it stays as drawn. Changes of colour or brightness wider
    than a cell go back to the input's, whether they were tint or drawn.
- **Not one shift per tile.** The tint also varies inside a tile, between a subject and its background. Correcting each
  tile's mean colour only raised the largest step across a join on a portrait from 2.2 to 3.9 levels.
- **Not smoothed.** Smoothing the cells before interpolating carries a subject's tint into the background beside it, and
  so do cells of 128 pixels. Cells of 32 take off more of what the model drew.
- **Its cost.** On a very heavily compressed JPEG, some of the source's faint colour blotches come back: they are wider
  than a cell, so the correction cannot tell the model's repair of them from a tint.
- **The runner is unchanged,** so its tiles are still compared with the publisher's.

The measurements are in the [progress note](../progress/2026-12-22-fine-detail-tint.md).

## How it fits RePixel

- **A model of its own in the panel's list**, under a name in our own words (never the model's or the publisher's name
  as a label; the "Using:" line credits the model as it does the others). It is marked slow and generative and is
  never chosen automatically.
- **The graphics card only**, on Apple silicon with at least 16 GB. Other platforms come later, once a wgpu card with
  enough memory is measured. The checklist's item 3 (the processor at least) cannot hold, which is disclosed, as for
  the web-photo and photo models.
- **Downloaded only on request** from the publisher's pinned files (decision 0007), with the size, the free disk space
  and a time estimate shown first. Step 1 showed that 8 bits keep the speed and the quality, so the transformer is
  kept in 8 bits: about 4.2 GB instead of 7.9 (decision 5).

## Design

### Runner: `repixel-upscale-diffusion` (L1, new crate)

- **The transformer runs on Candle.** Its work is matrix products, which Candle's Metal kernels do well (2 TFLOPS
  above). Its weights are 8-bit (Q8_0) and go through Candle's quantized product: 22.3 s per tile against 20.3 s in
  BF16, and 42 dB from BF16.
- **The VAE runs on Burn,** about three times faster than Candle. The encoder runs in f32 and the decoder in f16
  (step 1). Its convolutions run in strips so autotune's first measurements are cheap (step 2). Between the two
  engines only the 1 MB latent crosses.
- **Weights are read tensor by tensor** onto the device, as the spike did: no memory map, no `unsafe`.
- **Memory.** Candle's queue is drained between blocks, and Burn's pool is cleaned after each tile. Step 1 measured a
  peak of 9.0 GB with both models kept loaded between tiles. If that must come down, the levers are the unpacking
  variant (0.8 GB less) and unloading the transformer while a picture's last tile decodes.
- **The first tile after each start of the app** costs about a minute of autotune with the strips (2 minutes
  before). The estimate shows that setup time.
- Cancellation is checked between the 50 blocks and the VAE stages, so a cancelled tile stops within about half a
  second.
- It follows the `craft-ai-engine` `ModelRunner` contract (one square tile in, the 1024-px tile out) and passes the
  shared conformance suite. Steps 4 and 5 register it as its own tool and route with the shared client. Like the other runners, it stays in
  RePixel until the maintainers choose where it lives (a departure from shared rule 9, recorded in
  [model-integration.md](../model-integration.md)).

### Tiles

- `repixel-tiling`'s `Blend` gains a Hann window that keeps full weight at the picture's border, next to today's
  linear fade.
- Each tile is brought back to its input's colours before it is blended ([Tint](#tint)).
- Tiles are 1024 output pixels with a stride of 768. Each tile's input is enlarged by bicubic (PyTorch's, A = −0.75)
  before encoding; that is the model's contract, not a choice.
- Pictures smaller than a tile are padded by repeating their edge, after 4 mirrored pixels, and cropped after.
  Real-detail detection, resampling to the size asked for, and alpha work as they do today.

### Engine, command line and automation

- A new `UpscaleModel` with native scales 1, 2 and 4, chosen like the others (`enhance.set_model`).
- `enhance.set_creativity` (0–8, default 4) and `repixel-cli upscale --model <id> --creativity N`. The command is
  registered only once it works.
- Before running, the panel and the command line show an estimate: tiles × seconds per tile, as measured on that
  machine (from a tile after the first) and kept. If the graphics card has not been prepared since the app started,
  the estimate adds the setup time.
- The result's information records the model, the scale and the strength.

### Interface

- The list entry reads "Slow · draws new detail". Its Download button shows the size, and a confirm window shows the
  free disk space needed (about 12 GB while converting) and the time estimate.
- A strength slider (labels in our own words, for example "Faithful" to "Inventive") has a note: lower for text and
  faces.
- Progress shows tile n of N with the time left, and Cancel.
- The result's information says the detail was drawn by a generative model.
- Keyboard and screen-reader access follow standards/accessibility.md: the slider's role, name and value, and
  progress announced in a live region.

## Steps

Each step is one pull request.

1. **Measure the unknowns.** Done on 2026-12-06 (see Step 1 above): the VAE on Burn, the transformer in 8 bits, and
   twelve tiles in a row for heat.
2. **Runner crate**, validated against the publisher's pipeline. Done on 2026-12-06 (see Step 2 above): 47–53 dB
   from it at ×1, ×2 and ×4 (checklist item 5), and the first tile's autotune cut to about a minute.
3. **Tiles**: the Hann blend and the 1024-px plan. Done on 2026-12-06 (see Step 3 above): within one level of the
   publisher's own tiling, and a picture that fits one window gives the same result tiled and whole.
4. **Install.** Done on 2026-12-06 (see Step 4 above): pinned download, conversion to the pinned 8-bit file, the
   original deleted, the tool registered, and refusals below 16 GB or without the disk space.
5. **Engine, command line and automation.** Done on 2026-12-06 (see Step 5 above).
6. **Interface**: list entry, download confirmation, strength slider, progress, notice. Done on 2026-12-06 (see
   Step 6 above).
7. **Documents**: the model-support row and its checklist, hardware-support numbers, the parity checklist, release
   notes.

## Risks

- **Speed.** On a base M4 Air a tile takes about 40 s, sustained over twelve tiles. The first tile after each start of
  the app takes about a minute more.
- **Memory.** 16 GB is the floor; step 1 peaked at 9.0 GB. Swapping makes it many times slower, so RePixel refuses
  below that rather than crawl.
- **Disk.** The 7.9 GB download plus 4.2 GB converted need about 12 GB free during installation.
- **Invented detail.** Faces, text and documents can gain features that were never there. The strength control, the
  "draws new detail" label and the notice in the result say so plainly.
- **Upstream change.** A new publisher revision is a new, separately pinned install. The baked tables tie the
  network to this revision's 26 timesteps.

## Decisions for the repository owner

1. **The model's name in the panel.** Decided on 2026-12-06: **Fine detail**, its tool "Upscale with fine detail".
   Plain words, like the other models' names, recorded in [feature-names.md](../feature-names.md); the trademark
   check before release still applies.
2. **The strength control's name and labels.** Decided on 2026-12-06: **New detail**, from **Faithful** to
   **Inventive**, recorded in [feature-names.md](../feature-names.md). The command line and automation keep
   `creativity`.
3. **Minimum memory.** Decided on 2026-12-06: **16 GB**.
4. **Download confirmation.** Decided on 2026-12-06: **a confirm window**, showing the size, the free disk needed
   and free, the memory needed and present, and the typical time; the other models keep decision 0007's one click.
5. **The BF16 file.** Decided on 2026-12-06: **convert once on install, then delete it**. 4.2 GB is kept on disk
   instead of 7.9 GB; installing needs about 12 GB free for a moment. Memory use is the same either way.
