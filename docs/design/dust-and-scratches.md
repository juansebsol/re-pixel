# Removing dust and scratches

Dust spots, hairs and scratches, as on scanned film, are removed without touching the rest of the picture
([issue 13](https://github.com/juansebsol/re-pixel/issues/13), [request 6](../community-requests.md#6-remove-dust-and-scratches-from-film-scans)).
A generative model draws the picture again without the damage. Only the places where its drawing shows damage are taken
from it; every other pixel keeps its value.

## The setting

`enhance.set_dust` takes one of three values:

| Value | What a run does |
|---|---|
| `off` (default) | Dust and scratches stay |
| `first` | They are removed at the source's size, then the picture is enhanced as set |
| `only` | They are removed and nothing else runs: no enlarging model, faces, compression repair or sharpening. The size and every undamaged pixel stay |

`only` exists because an enlarging model redraws the whole picture even at 1×. In the panel the setting is the switch
"Remove dust and scratches" and, below it, "Change nothing else", which it shares with [Colorize](colorize.md).

## The model

[FLUX.2 \[klein\] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) by Black Forest Labs (Apache-2.0), an
image editing model: 3.88 billion parameters, 5 double and 20 single transformer blocks 3072 wide, and a VAE with 32
latent channels.

- **Files.** The transformer in 4 bits (Q4_0) from unsloth's GGUF conversion, 2.46 GB, used as published, and the
  publisher's VAE, 168 MB. Nothing is converted on install. The tool is registered with the VAE's file, and the
  runner finds the transformer beside it, because the shared client refuses a `.gguf` file.
- **Tiles.** 768 px, overlapping by a quarter, blended as Fine detail's are.
- **The instruction.** The model reads its instruction through an 8 GB text model. RePixel gives it one instruction
  here, and one more to [colorize](colorize.md), so that text model's output, through the transformer's first layer, ships in the crate as an 8-bit table
  (`remove-dust.q8`, 1.7 MB) and the text model is not needed. [ATTRIBUTION.md](../../ATTRIBUTION.md) says how it was made.
- **Steps.** Two. The model was distilled to four; two, three and four steps marked 0.48, 0.50 and 0.49% and 0.31, 0.30
  and 0.29% of two scans, with no visible difference between them.
- **Same result.** The noise a tile starts from is always the same, so there is no seed.

`crates/upscale-diffusion/src/klein/` holds the network, on Burn on every system. Its 4-bit weights go to the graphics
card as they are in the file and are multiplied there without unpacking. Off the Mac the blocks take turns on the card
with the VAE, which works in strips, as Fine detail's do ([Fine detail on Burn](fine-detail-on-burn.md)).

## Finding the damage

The model changes every pixel a little and can shift the tones of a whole area. `crates/enhancement/src/dust.rs`
separates that from damage:

1. **Tones.** The difference between the picture and the drawing, without anything as small as dust (a 31-px median on
   a copy a quarter the size, then a blur), is added to the drawing.
2. **Damage.** Both are blurred slightly, to take film grain down. Pixels that differ by more than 25 levels, joined
   with the neighbours that differ by more than 15, are damage; pieces with fewer than 4 strong pixels are noise.
3. **Marks the model made up.** A piece is dropped when the drawing stands out from its surroundings more than twice as
   much as the picture did. Made-up marks measured 14 times and more, real damage at most 1.4.
4. **Pasting.** Each piece is widened by 2 px. What the drawing and the picture differ by along its border is spread
   evenly over it (the membrane of "Poisson image editing", Pérez, Gangnet and Blake, 2003), so it meets the picture
   without an edge. Alpha is kept.

## Measurements

On an Apple M5 Pro (20 GPU cores, 64 GB), with the published files. Graphics memory was measured with a 4-bit file
of the same form made here.

**Quality.** Damage drawn on `samples/sample-original.jpg`, so the undamaged picture is known:

| | |
|---|---|
| Damaged pixels found | 89% |
| Changed pixels that were damaged | 78% |
| Undamaged pixels changed | 0.97% |
| Undamaged area, against the original | 44.4 dB |

On crops of public-domain film and glass-plate scans it changed 0.2–0.7% of the pixels.

**Against the reference.** A tile matches Diffusers' pipeline, with the same noise and weights, at 53–54 dB, with everything
on the card and taking turns. A test holds this where the model's files are in `models/cache/flux.2-klein-4b/`.

**Speed.** 17–18 s a tile, 38–42 s for the first. A 24-megapixel scan is 77 tiles, about 22 minutes.

**Graphics memory** for one tile, as Burn reserved it:

| | Encoding | Steps | Decoding |
|---|---|---|---|
| Everything on the card (Mac) | 3.76 GB | 3.32 GB | 3.39 GB |
| Taking turns (elsewhere) | 1.14 GB | 1.95 GB | 1.77 GB |

The two ways give the same picture but for rounding: 1,134 pixels of a 4-tile picture differed, by at most 9 levels.

## Requirements

As Fine detail: Apple silicon with 16 GB of memory, or a Windows PC with 16 GB and a graphics card with 4 GB of its own.
Linux is refused as untested. The figures above were measured on a Mac. On Windows it has run on one PC, with an NVIDIA
RTX 3070 (8 GB); its speed and memory there were not measured.

## Limits

- Damage is missed (11% in the test above), and a small bright detail can be taken for dust.
- A large hole is filled with something plausible, not with what was there.
- Results are 8 bits a channel, as all of RePixel's are.
