# 2026-12-21 — Remove dust and scratches

[Issue 13](https://github.com/juansebsol/re-pixel/issues/13), community request 6: dust and scratches removed from film
scans without losing detail anywhere else. The owner chose the 4-bit FLUX.2 [klein] 4B after comparing it with other
models on public-domain scans. The design and measurements are in
[design/dust-and-scratches.md](../design/dust-and-scratches.md).

## The change

- **`repixel-upscale-diffusion`**: FLUX.2 [klein] on Burn (`klein/`), a checked GGUF reader (`gguf.rs`), and the VAE
  code shared with Fine detail (a latent of any width, optional quantization layers).
- **`repixel-enhancement`**: `remove_dust`, which finds the damage in the model's drawing and pastes back only that.
- **`repixel-core`**: `DustRemoval` (`off`, `first`, `only`) in each image's settings.
- **`repixel-inference`**: the `remove-dust` role and its tool, download (2.6 GB), facts and requirements. The checks
  written for Fine detail (`fine_detail_*` in `room.rs`) now take either large model (`Large`).
- **`repixel-engine`**: `enhance.set_dust`; `dust` in `enhance.estimate` and `models.status`; `dust_pixels` in results;
  `models.download` and `models.terms` of `dust`.
- **`repixel-cli`**: `upscale --dust off|first|only`, `models download dust`.
- **The window**: a "Dust and Scratches" section with the switches "Remove dust and scratches" and "Change nothing
  else", the time once measured, and the model's download behind the window that shows what it needs.

## Tests

- The runner passes the shared engine contract on a small synthetic model in the published file's form; taking turns on
  the card gives the same tile; 13 damaged or hostile GGUF files are errors.
- Selection: only the damage changes, alpha is kept, a clean picture comes back as it was, a mark the model made up is
  not pasted, and a cleaned place leaves no edge (13 levels off with a plain paste).
- The shared client takes the file the model is registered with, and a model missing its transformer is not ready.
- With the published files present, a tile matches Diffusers' pipeline at 45 dB or better (54 dB measured).
- The engine keeps the size and needs no enlarging model with `only`, cleans before enlarging with `first`, and refuses
  both when the model cannot run. The window's switches and download are covered headless.

## Tried by hand

On an Apple M5 Pro, with the command line built from this change and the published files (it downloaded the 2.46 GB
transformer and installed it; the VAE was already in place):
- `upscale --dust only` on a 1280 × 1280 scan of a slide (4 tiles): 91 s, the same size, 0.32% of its pixels changed.
- `upscale --dust first --model general --scale 2` on a 320 × 320 part of it: 40 s, 640 × 640.

Trials found two faults that the tests had not, both fixed here with a test: the shared client refused to register a
`.gguf` file, and cleaned places on a plain light area showed a faint edge.

## Not run

- Windows, and any PC's graphics card.

## Changed test

- The "integer type" case of the damaged safetensors sweep uses `I32`, because `I64` is now read (the VAE's
  file has one).
