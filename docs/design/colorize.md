# Colorizing black and white pictures

A black and white picture gets natural colors, and keeps its own light, detail and size. The colors are a guess: nobody can
read the original ones from gray. The panel, the result line and the command line say so.

## The settings

`enhance.set_colorize` takes the same three values as [removing dust](dust-and-scratches.md):

| Value | What a run does |
|---|---|
| `off` (default) | The picture keeps the colors it has |
| `first` | It is colorized at its own size, then enhanced as set |
| `only` | It is colorized and nothing is enlarged: no enlarging model, faces, compression repair or sharpening |

With both this and dust removal on, dust goes first, so that no speck is given a color. If either is `only`, nothing is
enlarged and both still run; the panel shows this as one choice, "Change nothing else", in both sections.

`enhance.set_color_strength` sets how strong the colors are, 0 to 100 percent of what the model draws. The default is 75.

## The model

The model that removes dust, FLUX.2 [klein] 4B, with another instruction: "Colorize this black and white photograph with
natural, realistic colors. Change nothing else." Its files, steps, noise and requirements are the same
([the model](dust-and-scratches.md#the-model)), so there is one download for both. The instruction ships as a second table,
`colorize.q8` (1.7 MB). Both are on the card with the model, and each request says which one it wants, so changing between
them loads nothing.

The shared client knows the model as one tool, `remove-dust`. That name stays, so a model already installed colorizes with
nothing new to install.

## Only the colors are taken

`crates/enhancement/src/colorize.rs`:

1. **Gray.** The picture is turned gray, so a brown print or a cast does not lead the model.
2. **One run.** The whole picture is stretched to the model's 768 × 768 square and drawn once. In tiles, one coat would get
   a different color in each.
3. **Colors.** Of the drawing, only a\* and b\* of CIE L\*a\*b\* are kept. A 3 × 3 median takes out single pixels of
   another color, which would be large specks in a big scan. The rest is enlarged to the picture and multiplied by the
   strength. Each pixel keeps its own lightness, and alpha is kept.
4. **What sRGB can show.** Where a color is too strong for its lightness, it is made weaker until sRGB shows it, instead
   of changing the light.

The model's own light is not used because the model changes it: it drew a dark-skinned woman's face far lighter (lightness 61
instead of 38), and two instructions about skin did not stop it. Taking only its colors does.

## Measurements

Ten public-domain photographs from the Library of Congress, three of them color photographs turned gray, so their true
colors are known.

**Strength.** How far the colors are from the true ones (mean distance in a\* and b\*), measured on the app's own results:

| Photograph | Whole picture at 100 | at 75 | Skin at 100 | at 75 |
|---|---|---|---|---|
| Barbers | 12.8 | 11.6 | 17.1 | 8.5 |
| Family | 20.5 | 20.8 | not measured | not measured |
| Musicians | 16.4 | 13.2 | 18.6 | 11.1 |

Skin as the model draws it is about twice as strong as it should be, which is why 75 is the default.

**Light.** At most 0.4 of 100 steps of lightness off, on all ten: rounding to 8 bits.

**The square.** Stretched to a square, wide and tall pictures (up to 5:1) got colors as natural as in their own shape with as
many pixels, and no further from the true ones. A drawing of 1 megapixel came a little closer on the three (18.5, 12.3 and
10.0 at strength 75, against 21.1, 12.9 and 11.8), but takes twice as long.

**Enlarging the colors.** On 6000-pixel scans, plain bilinear enlarging and one that follows the picture's edges looked nearly
the same. The plain one leaves a thin colored rim at a few hard edges, such as a flag's stripes.

**Speed.** On an Apple M5 Pro (20 GPU cores, 64 GB) a picture takes 18 s. The first also loads the model: 43 s
from the command line, 67 s in the window. The size hardly matters: a 14062 × 10712 scan (150 megapixels) took 42 s
from start to saved file, loading included. The peak was 6.6 GB of memory for a 2-megapixel picture and 8.6 GB for that
scan. Followed by Fine detail it was 11.8 GB, as after removing dust, because both models stay loaded.

**Other models.** DDColor (Apache-2.0) is much faster and smaller, but left patches of several colors and some prints brown
or gray. DeOldify (MIT) gave even but weak colors.

## Limits

- The colors are plausible, not true: a uniform, a car or a flag can get the wrong one.
- The model sees 768 pixels a side, so a small thing can take the color beside it: in a scan of a family, one child's hand
  took the color of the clothes.
- Its quality has been measured on a Mac only. On Windows it has run on one card, an NVIDIA RTX 3070 (8 GB): 180–219 s for
  a 1067 × 1600 picture, loading included.
- Results are 8 bits a channel, as all of RePixel's are.
