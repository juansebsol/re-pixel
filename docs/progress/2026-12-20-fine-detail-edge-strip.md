# 2026-12-20 — Fine detail enlarges a small picture up to its right and bottom edges

Issue #33 (0.4.0, M1 MacBook Pro): Fine detail at 4× on a 128 × 128 PNG left a strip of flat, repeated pixels along
the result's right and bottom edges. It was 4 px wide with Real detail as is, and up to 16 px at ½, varying with the
picture. Lower fractions made it wider.

## The cause

- Fine detail takes one tile size: 256 px of input at 4×, 512 px at 2× and 1024 px at 1×. A picture smaller than a
  tile, or a pass shrunk below one, is padded to a whole window and cropped after.
- `pad_edges` (`crates/tiling/src/lib.rs`) padded by repeating the picture's last column to the right and its last row
  downward, as the publisher's pipeline does. In the window the model got, each row's last pixel and all the padding
  past it were one run of equal pixels, and so was each column's.
- The model draws such a run as a flat streak. The picture's last pixel belongs to it, so it came out flat: 4 output
  pixels at 4×, 2 at 2×.
- At ½ or ⅓ the first pass runs on a picture half or a third the size. The second pass then enlarges the first pass's
  flat edge again, so the strip is wider and depends on the pixels near the edge.
- Pictures at least one window wide and tall are not padded and were not affected. The left and top edges are never
  padded.
- Ruled out: where the windows go, the crop after padding, and the sizes of chained passes.

## The change

- `pad_edges` mirrors 4 pixels past the picture's last column and row, without repeating them, and then repeats the
  last of those (`a b c d e f` goes on `e d c b b b …`). The run of equal pixels now starts 4 pixels past the edge,
  in the padding that is cropped away, and the rest of the window is padded as before.
- A picture narrower than the band mirrors what it has; one pixel wide or tall repeats that pixel.
- The crop, window placement and the Hann blend are unchanged.
- Docs: the module and function docs in `repixel-tiling` and `repixel-enhancement`, and
  `docs/design/kandinsky-imagesr.md`.

### Why a band of 4

A first version mirrored the picture across the whole window. It removed the strip, and the tests passed, but the real
model then redrew the whole picture: with the window full of mirrored copies (16 of them for a 64-px first pass), it
drew much more and stronger detail everywhere, with invented strands and lattices at ½. The model's output depends on
the whole window, not only near the edge. Bands of 4, 8 and 16 pixels were then compared on the real model; 8 already
drew the mirrored band as strands at ½, and 16 drew seams. A band of 4 removed the strip and left the rest of the
picture as the old padding drew it.

## The real model

A release build on an Apple M5 Pro (64 GB), with Fine detail installed by `repixel-cli models download fine-detail`.
Two 128 × 128 crops of `samples/sample-original.jpg` (a straw hat and hair), `--model fine-detail --detail full` or
`--detail 2`. The old padding, the bands and the whole-window mirror were built from this branch, the padding changed
for each.

Width of the flat strip in output pixels, right / bottom: a column or row counts as flat when it differs from its
neighbour by under a quarter of the picture's median.

| | Old padding | Band of 4 (this change) | Whole window mirrored |
|---|---|---|---|
| Straw, 4×, as is | 4 / 8 | 0 / 6 * | 0 / 0 |
| Straw, 4×, ½ | 6 / 12 | 0 / 0 | 0 / 0 |
| Hair, 4×, as is | 4 / 3 | 0 / 0 | — |
| Hair, 4×, ½ | 8 / 14 | 0 / 0 | — |
| Straw, 2× | 2 / 4 | 0 / 2 * | — |
| Hair, 2× | 2 / 2 | 0 / 0 | — |
| Straw and hair, 1× | 0 / 2, 0 / 0 | 0 / 0 | — |

\* The bottom of the straw crop is a smooth part of the hat, where rows differ by about 2 levels against a median of
6, so the measure counts some rows there as flat with any padding. Its last rows differ from their neighbours by 0.4–0.6
levels with the old padding, against 1.1–1.3 with the band (4×) and 2.4–3.2 (2×).

The result shrunk back to 128 px, against the crop (PSNR):

| | Old padding | Band of 4 | Whole window mirrored |
|---|---|---|---|
| Straw, 4×, as is | 31.0 dB | 30.7 dB | 26.6 dB |
| Straw, 4×, ½ | 23.0 dB | 22.7 dB | 18.7 dB |
| Hair, 4×, as is | 32.3 dB | 32.5 dB | — |
| Hair, 4×, ½ | 26.8 dB | 27.0 dB | — |

Each run took 30–45 s, the model's preparation included.

## Tests

- **New: `a_picture_smaller_than_a_window_is_drawn_up_to_its_right_and_bottom_edges`**
  (`crates/enhancement/tests/it/main.rs`).
  - The stand-in has Fine detail's scales and windows. It draws detail into every pixel except one equal to a
    neighbour, which it repeats as part of a streak, as the real model does.
  - On an 18 × 13 picture at 4×, with Real detail as is, ½ and ⅓, no 4 × 4 block along the result's right or bottom
    edge may be flat.
- **`padding_mirrors_a_band_past_the_edge_and_repeats_beyond_it`** (`crates/tiling/src/lib.rs`) replaces
  `padding_repeats_the_last_column_and_row`. Past the edge the band mirrors the picture, past the band one pixel
  repeats, and the picture's last pixel is never repeated. It also covers 3 × 1, 1 × 1 and 1 × 3 pictures and a
  picture already large enough.
- **`a_picture_smaller_than_a_window_is_padded_runs_once_and_comes_back_at_its_size`** builds its expected padded
  picture with `pad_edges` instead of repeating the edge itself. It still checks that a small picture runs as one
  window and comes back cropped to its own size.
- **With the old padding put back**, both padding tests fail. In the new test, all three settings leave every block
  flat: 13 of 13 on the right edge and 18 of 18 on the bottom.
- The stand-in tests cannot see what the real model does with a window full of mirrored copies; the tiling test's
  check that the padding repeats past the band is what keeps that out.

## Checks

On the same Mac with Rust 1.100.0:
- `cargo test -p repixel-tiling -p repixel-enhancement`: all pass (tiling 11 unit and 1 integration, enhancement 6
  unit and 14 integration). With the old padding put back, the two padding tests fail as described above.
- `cargo xtask ci` passed all 6 steps: fmt, clippy `-D warnings`, test, xtask-test, egui-fork and layers. That is
  274 tests, none failed or ignored. The diffusion crate's real-model tests returned early: they read the publisher's
  files from `models/cache`, which this Mac does not have.

## Noticed, not changed

- Runs with the same padding were not always identical. At 4× as is, two runs matched exactly once and were up to
  10 levels apart once; at ½ they were 43 and 49 levels apart at most (39.3 and 36.5 dB), as the second pass enlarges
  the first's differences. The crate's docs say the same tile and strength always give the same result.

## Not run

- The app window by hand, and Windows.
