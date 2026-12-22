//! What happens around FLUX.2 \[klein\]'s network: how noisy each step is, the noise a picture starts from, and the
//! latent as the network's tokens.
//!
//! The schedule is the publisher's for this model (Diffusers' `Flux2KleinPipeline` and its Euler scheduler,
//! Apache-2.0): even steps, shifted towards the noisy end by an amount that grows with the tile's tokens.

/// The steps a tile takes. The model was distilled to 4; taking dust out is so small an edit that 2 do it as well, in
/// half the time (docs/design/dust-and-scratches.md).
pub(crate) const STEPS: usize = 2;

/// The shift's two measured lines, as slope and offset over the number of tokens: at 10 steps and at 200.
const SHIFT_AT_10: (f64, f64) = (8.73809524e-5, 1.89833333);
const SHIFT_AT_200: (f64, f64) = (0.00016927, 0.45666666);

/// How noisy a picture of `tokens` tokens is before each of the [`STEPS`] (1 is all noise), then the 0 it ends at.
pub(crate) fn schedule(tokens: usize) -> [f32; STEPS + 1] {
    let at = |(slope, offset): (f64, f64)| slope * tokens as f64 + offset;
    let per_step = (at(SHIFT_AT_200) - at(SHIFT_AT_10)) / 190.0;
    let shift = (per_step * STEPS as f64 + at(SHIFT_AT_200) - 200.0 * per_step).exp();
    std::array::from_fn(|i| {
        let even = 1.0 - i as f64 / STEPS as f64;
        if even > 0.0 { (shift / (shift + (1.0 / even - 1.0))) as f32 } else { 0.0 }
    })
}

/// `count` normally distributed numbers, the same ones every time: the splitmix64 generator from 0, through the
/// Box–Muller transform. A tile must always give the same result, so there is no seed to choose.
pub(crate) fn noise(count: usize) -> Vec<f32> {
    const UNIT: f64 = 1.0 / (1u64 << 53) as f64;
    let mut state = 0u64;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) >> 11
    };
    let mut numbers = Vec::with_capacity(count + 1);
    while numbers.len() < count {
        // The first is never 0, whose logarithm has no value.
        let (distance, turn) = ((next() + 1) as f64 * UNIT, next() as f64 * UNIT * std::f64::consts::TAU);
        let radius = (-2.0 * distance.ln()).sqrt();
        numbers.extend([(radius * turn.cos()) as f32, (radius * turn.sin()) as f32]);
    }
    numbers.truncate(count);
    numbers
}

/// The latent's scale: each of a token's numbers less its mean, over its deviation, as the VAE's file gives them.
pub(crate) struct Scale {
    pub(crate) mean: Vec<f32>,
    pub(crate) deviation: Vec<f32>,
}

/// The place in a latent `[C, 2 · grid, 2 · grid]` of number `f` of token `token`: a token holds its 2 × 2 patch channel
/// by channel, each row by row.
fn place(token: usize, f: usize, grid: usize) -> usize {
    let side = 2 * grid;
    let (row, column) = (2 * (token / grid) + (f / 2) % 2, 2 * (token % grid) + f % 2);
    f / 4 * side * side + row * side + column
}

/// A latent `[C, 2 · grid, 2 · grid]` as `grid²` scaled tokens, row after row.
pub(crate) fn tokens(latent: &[f32], scale: &Scale, grid: usize) -> Vec<f32> {
    let patch = scale.mean.len();
    (0..grid * grid).flat_map(|t| (0..patch).map(move |f| (t, f))).map(|(t, f)| (latent[place(t, f, grid)] - scale.mean[f]) / scale.deviation[f]).collect()
}

/// The latent `[C, 2 · grid, 2 · grid]` of scaled `tokens`: [`tokens`] undone.
pub(crate) fn latent(tokens: &[f32], scale: &Scale, grid: usize) -> Vec<f32> {
    let patch = scale.mean.len();
    let mut latent = vec![0f32; tokens.len()];
    for (i, value) in tokens.iter().enumerate() {
        let (t, f) = (i / patch, i % patch);
        latent[place(t, f, grid)] = value * scale.deviation[f] + scale.mean[f];
    }
    latent
}
