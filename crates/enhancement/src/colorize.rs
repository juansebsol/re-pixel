//! Colorizing a black and white picture: a model draws the whole picture in colour once, and only its colours are taken.
//!
//! The model redraws every pixel and may change the light, above all on faces, and it draws at one small size. So the
//! picture keeps its own lightness, at its own size, and takes from the drawing what is left of a colour without it: a* and
//! b* of CIE L*a*b*, enlarged to the picture. The eye sees fine detail in lightness and hardly in colour, so a drawing of
//! 768 pixels a side is enough for a large scan. Single pixels whose colour stands out are the model's noise, large specks
//! once enlarged, so a small median takes them out first. Where sRGB cannot show a colour at the picture's lightness (a strong one
//! in deep shade or bright light), it is made as strong as sRGB shows it.
//!
//! The model sees the whole picture, stretched to the square it takes: in tiles, one thing would get a colour in each. The
//! measurements are in docs/design/colorize.md.

use crate::{EnhanceError, Picture, TileRunner, finish, resample};
use craft::color::{linear_to_srgb, srgb_u8_to_linear_table};
use craft::develop::raster::resample::{Filter, resize};
use craft::develop::raster::{Image, par_rows};
use std::sync::atomic::AtomicBool;

/// Linear sRGB to CIE XYZ under D65, and back (IEC 61966-2-1); each row of the first adds up to the white point.
const TO_XYZ: [[f32; 3]; 3] = [[0.412_456_4, 0.357_576_1, 0.180_437_5], [0.212_672_9, 0.715_152_2, 0.072_175], [0.019_333_9, 0.119_192, 0.950_304_1]];
const FROM_XYZ: [[f32; 3]; 3] = [[3.240_454_2, -1.537_138_5, -0.498_531_4], [-0.969_266, 1.876_010_8, 0.041_556], [0.055_643_4, -0.204_025_9, 1.057_225_2]];
const WHITE: [f32; 3] = [0.950_47, 1.0, 1.088_83];
/// Where the cube root of CIE L*a*b* turns into a line near black (6/29).
const NEAR_BLACK: f32 = 6.0 / 29.0;
/// What a colour may pass sRGB's limits by, in linear light, before it is made weaker: rounding.
const OVER: f32 = 1e-4;
/// How often the strength sRGB still shows is halved in on: to within 1/64.
const HALVINGS: usize = 6;

/// `picture` in the colours `runner` draws it in, a model that takes one square tile and draws it again in colour at its
/// size. `strength` (0 to 1) is how strong the colours are: 1 as the model draws them, 0 none. The picture's lightness,
/// size and alpha stay as they are; colours it already has are replaced. Returns RGBA8. `progress(done, total)` counts the
/// one run; `cancel` is read while it goes.
pub fn colorize(
    runner: &dyn TileRunner,
    picture: Picture<'_>,
    strength: f32,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(u32, u32),
) -> Result<Vec<u8>, EnhanceError> {
    runner.ready().map_err(EnhanceError::NotReady)?;
    let (w, h) = (picture.dimensions.width(), picture.dimensions.height());
    if picture.rgba.len() != repixel_tiling::buffer_len(w, h, 4)? {
        return Err(EnhanceError::Invalid(format!("{} bytes of pixels for a {} picture", picture.rgba.len(), picture.dimensions)));
    }
    let side = u32::try_from(runner.max_tile_pixels().isqrt()).unwrap_or(0);
    if side == 0 || runner.scale() != 1 {
        return Err(EnhanceError::Model("a colorizing model must take a square tile and keep its size".to_owned()));
    }
    progress(0, 1);
    let (size, square) = ((w as usize, h as usize), (side as usize, side as usize));
    let grey: Vec<u8> = picture.rgba.as_chunks::<4>().0.iter().map(|p| level(luminance(p))).collect();
    let small = resample(&grey, 1, size, square, Filter::Lanczos3);
    drop(grey);
    let job = runner.start(small.iter().flat_map(|v| [*v; 3]).collect(), side, side).map_err(EnhanceError::Model)?;
    let (drawn, dw, dh) = finish(job, cancel)?;
    if (dw, dh) != (side, side) || drawn.len() != repixel_tiling::buffer_len(side, side, 3)? {
        return Err(EnhanceError::Model(format!("a {side}×{side} tile came back {dw}×{dh}")));
    }
    let out = with_colors(picture.rgba, size, &Colors::of(&drawn, side as usize, size), strength.clamp(0.0, 1.0));
    progress(1, 1);
    Ok(out)
}

/// How much light a pixel gives, 0 to 1 (CIE Y).
fn luminance(p: &[u8]) -> f32 {
    let linear = srgb_u8_to_linear_table();
    p.iter().zip(TO_XYZ[1]).map(|(v, share)| linear[usize::from(*v)] * share).sum()
}

/// Linear light, 0 to 1, as an sRGB level.
fn level(light: f32) -> u8 {
    (linear_to_srgb(light.clamp(0.0, 1.0)) * 255.0).round() as u8
}

/// CIE L*a*b*'s cube root of `t`, and [`cube`] back from it.
fn root(t: f32) -> f32 {
    if t > NEAR_BLACK.powi(3) { t.cbrt() } else { t / (3.0 * NEAR_BLACK * NEAR_BLACK) + 4.0 / 29.0 }
}

fn cube(t: f32) -> f32 {
    if t > NEAR_BLACK { t * t * t } else { 3.0 * NEAR_BLACK * NEAR_BLACK * (t - 4.0 / 29.0) }
}

fn times(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

/// The drawing's colours without its lightness: a* and b* (the third number is not used), no larger than the picture they
/// are for.
struct Colors(Image<[f32; 3]>);

impl Colors {
    /// Of `drawn`, `side × side` RGB8 pixels, for a picture of `size`.
    fn of(drawn: &[u8], side: usize, size: (usize, usize)) -> Colors {
        let linear = srgb_u8_to_linear_table();
        let color = |p: &[u8; 3]| {
            let xyz = times(&TO_XYZ, p.map(|v| linear[usize::from(v)]));
            let [x, y, z] = [0, 1, 2].map(|i| root(xyz[i] / WHITE[i]));
            [500.0 * (x - y), 200.0 * (y - z), 0.0]
        };
        let square: Image<[f32; 3]> = Image { width: side, height: side, data: drawn.as_chunks::<3>().0.iter().map(color).collect() };
        let without_specks = Image::from_fn(side, side, |x, y| {
            let around: [[f32; 3]; 9] = std::array::from_fn(|i| square.get_clamped((x + i % 3) as isize - 1, (y + i / 3) as isize - 1));
            [middle(around.map(|c| c[0])), middle(around.map(|c| c[1])), 0.0]
        });
        Colors(resize(&without_specks, size.0.min(side), size.1.min(side), Filter::Bilinear))
    }
}

/// The middle one of nine numbers.
fn middle(mut of: [f32; 9]) -> f32 {
    *of.select_nth_unstable_by(4, f32::total_cmp).1
}

/// For each of `count` pixels along an edge, the two of `from` around it and how far it is from the first to the second.
fn between(count: usize, from: usize) -> Vec<(usize, usize, f32)> {
    let last = from.saturating_sub(1);
    let place = |i: usize| ((i as f32 + 0.5) * from as f32 / count as f32 - 0.5).clamp(0.0, last as f32);
    (0..count).map(place).map(|at| (at as usize, (at as usize + 1).min(last), at.fract())).collect()
}

/// `source` (RGBA8) in `colors`, each pixel at its own lightness.
fn with_colors(source: &[u8], (w, h): (usize, usize), colors: &Colors, strength: f32) -> Vec<u8> {
    let (across, down) = (between(w, colors.0.width), between(h, colors.0.height));
    let mut out = source.to_vec();
    par_rows(&mut out, w * 4, |y, row| {
        let (above, below, part) = down[y];
        let (above, below) = (colors.0.row(above), colors.0.row(below));
        for (pixel, &(left, right, share)) in row.as_chunks_mut::<4>().0.iter_mut().zip(&across) {
            let mixed = |axis: usize| {
                let along = |row: &[[f32; 3]]| row[left][axis] + (row[right][axis] - row[left][axis]) * share;
                (along(above) + (along(below) - along(above)) * part) * strength
            };
            let [r, g, b, _] = pixel;
            [*r, *g, *b] = shown(luminance(&[*r, *g, *b]), mixed(0), mixed(1));
        }
    });
    out
}

/// The sRGB colour with this luminance and as much of a* and b* as sRGB shows there.
fn shown(luminance: f32, a: f32, b: f32) -> [u8; 3] {
    let y = root(luminance);
    let at = |share: f32| times(&FROM_XYZ, [WHITE[0] * cube(y + share * a / 500.0), luminance, WHITE[2] * cube(y - share * b / 200.0)]);
    let fits = |rgb: &[f32; 3]| rgb.iter().all(|v| (-OVER..=1.0 + OVER).contains(v));
    let whole = at(1.0);
    let rgb = if fits(&whole) {
        whole
    } else {
        let mut share = 0.0;
        for halving in 1..=HALVINGS {
            let more = share + 0.5f32.powi(halving as i32);
            if fits(&at(more)) {
                share = more;
            }
        }
        at(share)
    };
    rgb.map(level)
}
