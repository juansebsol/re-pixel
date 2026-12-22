# 2026-12-22 — Fine detail keeps the picture's own colours

[Issue 17](https://github.com/juansebsol/re-pixel/issues/17) (0.3.0, on a Mac): Fine detail at 4× left large, soft-edged
rectangles of a different tint in a photo's blurred background. They follow the tiles.

## The cause

- The model shifts the colours of each 1024-px tile, by an amount that depends on what the tile shows. The Hann blend
  fades one tile's shift into the next, so the tiles stay visible where the picture is smooth.
- **It is the model, not RePixel's code.** The reference tiles made with the publisher's own code
  (`crates/upscale-diffusion/tests/it/reference/`) carry it too. Mean difference from the input, in levels out of 255:

  | Publisher's tile | Red | Green | Blue |
  |---|---|---|---|
  | 4×, New detail 4 | −6.7 | −4.7 | −4.5 |
  | 4×, New detail 8 | −12.8 | −10.5 | −7.1 |
  | 2×, New detail 4 | −1.7 | −0.4 | −4.1 |
  | 1×, New detail 4 | +1.1 | +0.5 | −3.6 |

  RePixel's tiles were measured at 0.3–0.7 levels from the publisher's on average, so RePixel's own VAE code and colour
  conversion add no tint. The shift grows with New detail, which sets how far the transformer's one
  step goes.

## The change

- **`crates/enhancement/src/tint.rs`** (new): the mean colour of each 64-px cell of a tile is read before the model
  runs. Afterwards the change in each mean is interpolated between the cells' centres and subtracted from the output.
- **`TileRunner::tints_tiles`** turns it on. Only Fine detail answers yes; every other model runs as before.
- Each tile is corrected on its own, before the blend, so the second pass of Real detail ½ and ⅓ starts from corrected
  colours and pictures smaller than a window are corrected too.
- RePixel now differs from the publisher's pipeline here, which blends the tiles as they come. The runner is unchanged.
- A change of colour or brightness that the model draws wider than a cell is taken back as well.

The issue proposed the same idea with the cells smoothed before interpolating. RePixel leaves the smoothing out: it
was no better at the joins, and it carried the subject's tint into the background beside it.

## The real model

A release build on an Apple M5 Pro (64 GB), New detail 4 unless given. Before and after use the same model tiles; only
a second pass (Real detail ½ and ⅓) was run again. Levels out of 255, median / largest, in smooth parts of the picture:

- **Step:** how much the colour error changes from one side of a tile join to the other.
- **Colour:** the difference from the source, over 128-px blocks.
- **Detail:** Laplacian RMS of the luminance, over the whole picture.

| Picture and setting | Step before | Step after | Colour before | Colour after | Detail before → after |
|---|---|---|---|---|---|
| Drawn subject on a blurred background, 4× (20 tiles) | 2.6 / 7.9 | 0.4 / 0.8 | 3.2 / 6.9 | 0.2 / 0.4 | 6.09 → 6.10 |
| The same, 2× (6 tiles) | 1.5 / 2.3 | 0.4 / 0.5 | 1.9 / 3.3 | 0.2 / 0.3 | 9.40 → 9.40 |
| Part of it, 4×, New detail 0 | 1.7 / 2.5 | 0.4 / 0.5 | 2.2 / 2.8 | 0.3 / 0.4 | 5.60 → 5.61 |
| Part of it, 4×, New detail 8 | 2.1 / 3.2 | 0.3 / 0.5 | 5.8 / 8.8 | 0.2 / 0.4 | 7.99 → 7.99 |
| Part of it, 4×, Real detail ½ | 1.9 / 3.7 | 0.4 / 1.3 | 6.3 / 8.1 | 0.3 / 0.8 | 7.69 → 7.80 |
| Part of it, 4×, Real detail ⅓ | 1.5 / 3.1 | 0.7 / 2.0 | 5.0 / 8.4 | 0.5 / 1.4 | 8.51 → 8.59 |
| Slide of a sky, 4× (16 tiles) | 0.7 / 2.9 | 0.4 / 0.8 | 3.0 / 4.9 | 0.2 / 0.4 | 5.16 → 5.16 |
| Portrait with a bright sky, 4× (16 tiles) | 0.4 / 2.2 | 0.4 / 0.5 | 1.1 / 3.7 | 0.3 / 0.4 | 18.59 → 18.59 |
| Portrait, 1× (4 tiles) | — | — | 1.5 / 1.6 | 0.3 / 0.4 | 28.13 → 28.13 |

The pictures: one drawn for this (a sharp red and blue subject on a blurred background), a public-domain Kodachrome
slide from the Library of Congress (fsac 1a33828), and `samples/sample-original.jpg`. At 1× no smooth part of the
portrait lies on both sides of a join.

**The cell size.** Beside the drawn subject, up to 100 output pixels from it, the background's colour error is given at
its 95th percentile. The compressed picture is a crop of `samples/sample-compressed.jpg` (JPEG quality 5%). Its
mid-size detail is what lies between Gaussian blurs of 6 and 24 px, in RMS levels:

| Cells | Beside the subject, New detail 4 | New detail 8 | Compressed: colour blotches (source 1.15) | Compressed: mid-size detail |
|---|---|---|---|---|
| No correction | 4.9 | 9.4 | 0.77 | 3.33 |
| 32 px | 0.6 | 0.8 | 1.04 | 3.03 |
| **64 px** | **1.7** | **2.6** | **0.94** | **3.22** |
| 64 px, smoothed (the issue's proposal) | 3.0 | 4.6 | 0.79 | 3.32 |
| 128 px | 3.1 | 4.5 | 0.79 | 3.32 |

Cells of 64 keep the background beside a subject clean and nearly all that the model drew. On so heavily compressed a
picture they bring back about half of the faint colour blotches that the model had removed.

**From scratch.** The finished command line, run on the drawn picture at 4× with no tiles kept from the runs above, gave the
same result: step 0.4 / 0.7, colour 0.2 / 0.4, detail 6.09.

**Its cost.** About 3 ms a tile, against 12 s or more for the model, and no measurable memory.

**Small pictures and transparency.** A 120 × 90 picture with a transparent gradient, smaller than a window: at 4× the
largest colour difference over 60-px blocks went from 4.9 to 2.7 levels, and along the right and bottom edges from 4.9 to
2.7. The command line gave 480 × 360 with the source's transparency.

## Dust and scratches

The dust model tints its tiles too, by 16 levels at the median on the slide. The finished picture does not show it, and
nothing was changed there: only the damaged pixels (0.25% of that slide) are taken from the model, and each place is
matched to the picture around it.

## Tests

In `crates/enhancement/tests/it/main.rs`, with a stand-in that draws fine detail and tints its tiles:
- **`a_model_that_tints_each_tile_differently_leaves_no_tint_and_keeps_its_detail`**: each tile is shifted by its own
  amount, up to 20 levels. At 1×, 2× and 4×, at Real detail ½ and ⅓, and on a picture smaller than a window, the result
  is within 2 levels of the same drawing without tints. Without the correction it is 17 levels off; it also fails if the
  wrapper that carries a job's options stops passing `tints_tiles` on.
- **`taking_the_tint_off_a_subject_leaves_the_background_away_from_it_alone`**: only a red subject is tinted, and no
  background pixel more than a cell and a half from it changes. It fails if the cells are smoothed.
- **`a_tile_with_missing_pixels_is_an_error`**: a tile shorter than its size is refused, not read past its end.

The existing tests that compare other stand-ins' results exactly are unchanged, so models that do not tint their tiles
give the same output as before.

## Checks

On the same Mac with Rust 1.100.0:
- `cargo xtask ci` passed all 6 steps (fmt, clippy `-D warnings`, test, xtask-test, egui-fork, layers): 294 tests, none
  failed or ignored. The diffusion crate's comparison with the publisher's tiles returned early: it reads the publisher's
  files from `models/cache`, which this Mac does not have.

## Not run

- The app window by hand, Windows and Linux.
- The photo of the issue. The tints measured here are smaller than the ones it reports (up to 9 levels against 28).
