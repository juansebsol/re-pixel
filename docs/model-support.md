# Model support

RePixel offers ten models: seven that enlarge and three that restore. Each is its own tool of the shared client,
downloaded from its publisher and installed on its own ([model-licensing.md](model-licensing.md)). Until a model is
installed RePixel reports it as unavailable, with the shared client's reason.

The checklist below is what every model is measured against. No model meets all of it yet; the table says where each one
stands.

1. Its code and weight licences are reviewed and allowed ([model-licensing.md](model-licensing.md)).
2. Its weights come from the upstream publisher (or a documented conversion of them), pinned by revision and
   SHA-256, in a non-executable format (no Python pickles at run time).
3. It runs through a Craft AI engine runner, on CPU at least.
4. Its input and output contract is documented: tensor shapes, channel order, value range and normalisation,
   colour encoding (gamma sRGB or linear), native scale, padding needs, precision.
5. Its output is validated against the upstream implementation on fixed inputs (largest difference recorded),
   and tiled output against untiled output where both fit.
6. Its behaviour on each claimed hardware backend is measured, and a CPU fallback is disclosed as such.
7. Cancellation and failure behaviour are known and tested.

| In RePixel | Model | Native scale | Status |
|---|---|---|---|
| General | `realesr-general-x4v3` (SRVGGNetCompact) | 4× | **runs, downloadable** (items 2–7 hold; item 1: decision 0007) |
| Web photo | `4xNomosWebPhoto_RealPLKSR` (RealPLKSR) | 4× | **runs, downloadable**, graphics card only (item 3 does not hold; items 1 and 5 are partial, below) |
| Photo | `4xBHI_dat2_real` (DAT, a transformer: 6 groups of 6 blocks, window and channel attention) | 4× | **runs, downloadable**, graphics card only; tiles of 256 × 256 at most, blended across 32 pixels (its channel attention sees the whole tile). Item 5 holds: within 1/255 of the author's ONNX export of `4xRealWebPhoto_v4_dat2` (the same network) run by rten, on a 72 × 56 picture that exercises the padding and the shifted windows. About three times as slow as `RealESRGAN_x4plus`, which it replaced on 2026-11-27 |
| Photo, faster (Preferences) | `RealESRGAN_x4plus` (RRDBNet, 23 blocks) | 4× | **runs, downloadable**, graphics card only; the photo model's faster version, chosen in Preferences (Photo model: Faster). Tiles of 384 × 384 at most, blended across 32 pixels. Item 5 is partial: checked by eye, not against an independent runtime. About twice as fast as the detailed photo model, softer |
| Natural | `RealESRGAN_x2plus` (RRDBNet) | 2× | not in RePixel; candidate |
| Illustration | `RealESRGAN_x4plus_anime_6B` (RRDBNet, 6 blocks) | 4× | not in RePixel; candidate |
| Art | `realesr-animevideov3` (SRVGGNetCompact, 16 layers) | 4× | **runs, downloadable**, on the graphics card or the processor (the General model's runners, which read the network's size from the file) |
| Text | `2x_Text2HD_v.1-RealPLKSR` (RealPLKSR) | 2× | **runs, downloadable**, graphics card only; made for blurry, low-quality text: on clean screenshots it adds a slight texture the General model does not |
| Compression repair | `1xDeJPG_realplksr_otf` (RealPLKSR) | 1× | **runs, downloadable**, graphics card only; a pass before enlarging, blended with the original by its strength |
| Faces | `GFPGANv1.4` (GFPGAN, a StyleGAN2 prior) | 1× (512 × 512 faces) | **runs, downloaded by the person** after accepting its terms; graphics card only. Items 2, 4, 5 and 7 hold (below); item 1 cannot hold (no licence for the weights); items 3 and 6 are partial |
| Fine detail (generative) | Kandinsky ImageSR 2.0 (one-step diffusion transformer, 3.96 B parameters, FLUX.1-schnell's VAE) | 1×, 2×, 4× | **in the app since 0.1.5** ([design/kandinsky-imagesr.md](design/kandinsky-imagesr.md)): its runner (`repixel-upscale-diffusion`) is built and matches the publisher's pipeline within 46–50 dB, and its tool installs (downloaded, converted to RePixel's 4.2 GB 8-bit file, registered); it runs through the engine's commands, `repixel-cli upscale --model fine-detail` and the panel ("Fine detail", its strength "New detail" from Faithful to Inventive, its download behind a window that shows the disk, memory and time it needs); about 40 s per 1024-px tile, sustained, on an Apple M4 (transformer in 8 bits on Candle, VAE on Burn), 8.5–9 GB at peak, and about 1 minute more for the first tile after the app starts; graphics card only, 16 GB of memory at least. **On Windows since 2026-12-09** ([progress](progress/2026-12-09-fine-detail-on-pcs.md)): the same 8-bit file on Burn over Vulkan, taking turns with the VAE on the card; a graphics card with at least 4 GB of its own memory (8 GB until 2026-12-11) and 16 GB of memory in the PC, checked before the download (a card whose memory cannot be read only once the person accepts the risk); on an RTX 3070, 44–47 s per tile and 124 s for the first, with 7.1 GB of the card at peak on the first tile and 5.5 GB after it before 2026-12-11; tested on that card only. **Cards with 4 GB since 2026-12-11, in 0.4.0** ([progress](progress/2026-12-11-fine-detail-4gb-card.md), [on the RTX 3070](progress/2026-12-11-fine-detail-4gb-card-on-the-rtx-3070.md)): the transformer goes to the card a block at a time and the VAE makes its large layers in strips, about 2.5 GB of Burn's memory at peak (measured through Burn on an M4); on the RTX 3070 a tile holds at most 2.61 GB of the card after the first, at the same 45 s, and the first tile briefly reaches 4.61 GB; with all but 3.3 GB of the card held by another program, a run finishes with no error; not yet tried on a real 4 GB card. Refused on Linux (not tested). It draws detail the picture never had |
| Remove dust and scratches (generative) | FLUX.2 [klein] 4B in 4 bits (two diffusion steps, 3.88 B parameters, with its VAE) | 1× | **in the app since 0.5.0** ([design/dust-and-scratches.md](design/dust-and-scratches.md)): a pass before enlarging, or alone, that keeps only the places it cleaned; its runner matches Diffusers' pipeline at 53–54 dB with the published files; 17–18 s per 768-px tile on an Apple M5 Pro, 3.8 GB of graphics memory at peak, 2.0 GB where it takes turns; graphics card only, 16 GB of memory at least, and on Windows a card with 4 GB of its own (it ran on an RTX 3070 with 8 GB, not timed); refused on Linux (not tested) |
| Colorize (generative) | The same FLUX.2 [klein] 4B, with another instruction | 1× | **in the app since 0.6.0** ([design/colorize.md](design/colorize.md)): the whole picture drawn once in color at 768 × 768, and only its colors taken, with a strength; the picture keeps its light, detail and size; before enlarging, or alone; 18 s a picture of any size on an Apple M5 Pro, about a minute for the first; 6.6 GB of memory at peak for 2 megapixels, 8.6 GB for 150; requirements as above; on Windows, 180–219 s a picture on an NVIDIA RTX 3070, loading included |

The names in the first column are RePixel's own descriptive words; checkpoints differ in architecture and are added one
at a time.

## `realesr-general-x4v3` on the checklist

1. Licence: code BSD-3-Clause; weights not separately licensed; offered as a download from the publisher
   (decision 0007).
2. Weights: the publisher's release v0.2.5.0 `.pth`, SHA-256 recorded; converted to safetensors on install without
   executing the pickle (no pickle is read at run time).
3. Runners: `repixel-upscale-burn` (graphics card) and `repixel-upscale-candle` (processor), both on the
   `craft-ai-engine` `ModelRunner` contract, registered with the shared client and passing the shared runner
   conformance suite (`check_runner_paced`). The Burn runner matches the Candle runner within 1/255.
4. Contract: input RGB8 sRGB-encoded (gamma, not linear) scaled to 0..1, NCHW `[1, 3, H, W]`; 34 3×3 convolutions
   (64 features) with per-channel PReLU, pixel shuffle ×4, plus the nearest-neighbour enlarged input; output
   clamped to 0..1 and rounded to RGB8; native scale 4; no padding needs beyond the convolutions' own zero padding
   (receptive radius 34 px); float32. One request is one tile of at most 1 048 576 pixels; alpha is not seen by the
   model (the pipeline enlarges it from the source).
5. Validation: against an independent ONNX export run by rten, largest difference 1/255; tiled against untiled
   0/255 (see [model-licensing.md](model-licensing.md)).
6. Hardware: on macOS the graphics card through Burn (Metal shaders; measured on an Apple M4), else Candle with the
   Metal GPU and the processor sharing each tile, else the processor (measured on macOS: within 1/255 of
   Metal). See [hardware-support.md](hardware-support.md).
7. Cancellation stops before the next tile and cancels the running tile's job; failures (unreadable file, wrong
   network, a tile the model refuses) are reported, never replaced by a conventional resize. Tested in the
   engine, the pipeline and the window tests.

## `4xNomosWebPhoto_RealPLKSR` on the checklist

1. Licence: weights CC-BY-4.0 (allowed, credit to Philip Hofmann recorded); training data terms not reviewed:
   offered as a download from the author (decision 0007).
2. Weights: the author's safetensors at Hugging Face revision `49d5da19`, SHA-256 recorded; no conversion.
3. Runner: `repixel-upscale-burn` only (`PlksrBurnRunner`, engine `burn`), on the `craft-ai-engine` contract and
   registered with the shared client. **No processor route**: it needs a graphics card, and installing it where none
   answers is refused with that reason.
4. Contract: input RGB8 sRGB-encoded scaled to 0..1, NCHW `[1, 3, H, W]`; a 3×3 convolution to 64 features, 28
   blocks (channel mixer 3×3 to 128, Mish, 3×3 back to 64; a 17×17 convolution on the first 16 channels;
   element-wise attention; a 1×1 refine; a group norm of 4 groups, ε 1e-5, with per-channel scale and shift; the
   block's input added back), a 3×3 convolution to 48, pixel shuffle ×4, plus the nearest-neighbour enlarged input;
   output clamped to 0..1 and rounded to RGB8; float32. One request is at most 768 × 768 pixels.
5. Validation: within 1/255 of an independent ONNX export of another checkpoint of the same network (see
   [model-licensing.md](model-licensing.md)); not yet against an export of these weights. Tiles are blended (the
   group norm sees the whole tile), and blended against whole is not yet measured on real weights.
6. Hardware: the graphics card through Burn (Metal on macOS, measured on an Apple M4); see
   [hardware-support.md](hardware-support.md).
7. Cancellation and failures: as for the first model (the same pipeline and job paths), tested with stand-ins.

## Pictures that were enlarged before

A picture that was enlarged before (a small photo saved bigger) holds less detail than its pixel count says, and a
model given it as it is sees only blur and returns it unchanged. The pipeline measures this first ("Real detail":
`enhance.set_detail`, the panel, `repixel-cli upscale --detail`): with Auto, it shrinks the centre of the picture
(up to 1024 px) by 2, 3 and 4 and enlarges it back, and takes the largest shrink that loses at most 1.5 grey levels
(RMS); the model then runs on the shrunk picture, in chained passes (at most 3) until the size asked for is reached.
"As is" never shrinks; ½, ⅓ and ¼ force a shrink.

Fine detail is the exception: with Auto it takes the picture as it is. It draws detail from a soft picture anyway,
and after a shrink its second pass redraws its own drawing. On a 512-px crop of the shared sample at 4×, Auto found
¼, so the run made one small window at 128 px and then 9 windows on the model's own result, and drew freckles and
strands of hair the original does not have (2026-12-11; [progress](progress/2026-12-16-fine-detail-takes-a-measured-picture-as-it-is.md)).
½, ⅓ and ¼ still shrink it when chosen.

On a 624 × 624 portrait whose face was soft (2026-11-25), Auto found ¼, and the General model then sharpened hair,
brows and eyes where the picture as it is came back unchanged. The web-photo model gave the most detailed hair but
invented wrinkles and smears on a face of about 60 px of real detail. Faces that small need a face-restoration
model: see [Faces](#faces).

## Faces

"Restore faces" (the Enhancement panel, `enhance.set_faces`, `repixel-cli upscale --faces`) runs after the picture is
enlarged:

1. YuNet finds the faces of the source picture and five landmarks on each (eyes, nose tip, mouth corners), on the
   processor, through LightCraft's checked interpreter. Faces whose eyes are under 5 px apart are left alone.
2. Each face is cut out of the source as a 512 × 512 square, turned and scaled the way FFHQ was cut (the crop rule of
   the Progressive GAN paper: centred a tenth of the way from the eyes to the mouth, as wide as the larger of four eye
   distances and 3.6 eye-to-mouth distances).
3. GFPGAN v1.4 restores it on the graphics card (Burn), colours -1..1, with the fixed noise stored with the weights.
4. When the enlarged picture shows the face more than 1.25 times wider than 512 px, the restored face is enlarged by
   the chosen upscaler first (one pass), so it is not softened when it is put back.
5. It is put back over the same square in the enlarged picture, fading out between 75% and 95% of the way to the
   square's edge, mixed with the enlargement by the strength (80% by default).

The checklist for `GFPGANv1.4`:

1. Licences: the code is Apache-2.0 (not used: RePixel's network is its own); the weights carry no licence and come
   from a non-commercial collection, so this item cannot hold. RePixel only downloads them for a person who accepts
   that ([model-licensing.md](model-licensing.md#faces), [decision 0006](decisions/0006-face-model-downloaded-from-its-publisher.md)).
2. Source: TencentARC's GitHub release v1.3.4, pinned by size and SHA-256; converted on the person's computer from
   PyTorch's older checkpoint layout to safetensors without executing its pickle.
3. Runner: Burn on the graphics card only (no processor route yet).
4. Contract: one RGB 512 × 512 face, sRGB values scaled to -1..1, out the same; the face finder is YuNet 2023mar.
5. Validation (2026-11-25): against an ONNX export of the same weights run by rten, on a 512 × 512 picture, the
   largest difference is 0.001 of an 8-bit level, once the export's two departures from the weights (one random
   noise draw, and the eighth style convolution's bias reused for the seventh) are given to RePixel's network too.
6. Speed (Apple M4, Metal): see [hardware-support.md](hardware-support.md#faces). The first face of a session takes
   about 30–40 s while the graphics card's kernels are prepared; each face after that about 0.7 s.
7. Cancellation: faces stop between faces and while one runs, like tiles; a failed face fails the job with its reason.

On the 624 × 624 portrait above, the restored face has sharp eyes, lashes, skin texture and lips where the General
model alone left them smeared. GFPGAN rebuilds a face from what it learned: features can change a little, which the
strength softens.
