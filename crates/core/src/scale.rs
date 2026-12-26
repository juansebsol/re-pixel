//! What output size a request asks for, and how much of it the model makes.
//!
//! A super-resolution model enlarges by a fixed native factor (Real-ESRGAN x4plus by 4, x2plus by 2). Any other
//! output size is the model's result resized conventionally afterwards. [`ScalePlan`] keeps the two apart so
//! the interface and the CLI can say "4x AI, then 1.5x resampling" instead of presenting the whole enlargement
//! as AI detail.

use crate::dimensions::{Dimensions, MAX_EDGE};
use crate::error::CoreError;
use serde::{Deserialize, Serialize};

/// The factor a model enlarges by on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub struct NativeScale(u32);

impl NativeScale {
    /// Same size (restoration models).
    pub const X1: NativeScale = NativeScale(1);
    /// Twice the width and height.
    pub const X2: NativeScale = NativeScale(2);
    /// Four times the width and height.
    pub const X4: NativeScale = NativeScale(4);

    /// 1, 2 or 4.
    pub fn new(factor: u32) -> Result<Self, CoreError> {
        match factor {
            1 | 2 | 4 => Ok(NativeScale(factor)),
            other => Err(CoreError::UnsupportedNativeScale(other)),
        }
    }

    /// The factor.
    pub fn get(self) -> u32 {
        self.0
    }
}

impl TryFrom<u32> for NativeScale {
    type Error = CoreError;
    fn try_from(v: u32) -> Result<Self, CoreError> {
        NativeScale::new(v)
    }
}

impl From<NativeScale> for u32 {
    fn from(s: NativeScale) -> u32 {
        s.0
    }
}

/// The output size a user or a script asks for.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum ScaleRequest {
    /// Both edges times a factor (1, 2, 4, 6, 1.5 …).
    Factor { factor: f64 },
    /// This width; the height keeps the source's aspect ratio.
    Width { width: u32 },
    /// This height; the width keeps the source's aspect ratio.
    Height { height: u32 },
    /// Exactly this size; the aspect ratio may change.
    Exact { width: u32, height: u32 },
}

impl ScaleRequest {
    /// The output size this request asks of `source`. Independent of any model.
    pub fn target_for(self, source: Dimensions) -> Result<Dimensions, CoreError> {
        target_for(source, self)
    }

    /// Checks what can be checked without a source: a finite factor above zero and edges of at least one
    /// pixel within [`MAX_EDGE`].
    pub fn validate(self) -> Result<(), CoreError> {
        match self {
            ScaleRequest::Factor { factor } if !factor.is_finite() || factor <= 0.0 => Err(CoreError::InvalidScaleFactor(factor.to_string())),
            ScaleRequest::Factor { .. } => Ok(()),
            ScaleRequest::Width { width } => Dimensions::new(width, 1).map(drop),
            ScaleRequest::Height { height } => Dimensions::new(1, height).map(drop),
            ScaleRequest::Exact { width, height } => Dimensions::new(width, height).map(drop),
        }
    }
}

impl Default for ScaleRequest {
    fn default() -> Self {
        ScaleRequest::Factor { factor: 4.0 }
    }
}

/// How the model's result is resized to the requested size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Resample {
    /// The model's result is already the requested size.
    None,
    /// The result is reduced (detail is kept, nothing is invented).
    Down,
    /// The result is enlarged conventionally beyond what the model made.
    Up,
    /// One edge grows and the other shrinks (an aspect change).
    Mixed,
}

/// A resolved request: the source, what the model makes, and the final size.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScalePlan {
    /// The source size.
    pub source: Dimensions,
    /// The model's native factor.
    pub native: NativeScale,
    /// What the model makes from the source at its native factor, as `(width, height)`. An intermediate size, never
    /// written out, so the [`Dimensions`] limits for a source or a result do not apply to it: a 24,000-pixel-wide
    /// picture asked for at 2x from a 4x model has a 96,000-pixel model output and a 48,000-pixel target, and only
    /// the target must fit. The pipeline shrinks a pass's input rather than materialise an intermediate this large
    /// (see `repixel-enhancement`'s pass planning).
    pub model_output: (u32, u32),
    /// The size written out.
    pub target: Dimensions,
    /// How `model_output` becomes `target`.
    pub resample: Resample,
}

impl ScalePlan {
    /// Resolves `request` for `source` and a model of factor `native`. Errors when the request is malformed or
    /// the target breaks the [`Dimensions`] limits; the intermediate model output is not held to them (see
    /// [`ScalePlan::model_output`]). Never panics.
    pub fn new(source: Dimensions, request: ScaleRequest, native: NativeScale) -> Result<Self, CoreError> {
        let target = target_for(source, request)?;
        // The source obeys the limits and the native factor is at most 4, so neither edge overflows a u32.
        let model_output = (source.width() * native.get(), source.height() * native.get());
        let resample = resample_between(model_output, target);
        Ok(ScalePlan { source, native, model_output, target, resample })
    }

    /// The overall factor on the width (target / source).
    pub fn total_factor_x(&self) -> f64 {
        f64::from(self.target.width()) / f64::from(self.source.width())
    }

    /// The overall factor on the height (target / source).
    pub fn total_factor_y(&self) -> f64 {
        f64::from(self.target.height()) / f64::from(self.source.height())
    }

    /// The conventional factor on the width after the model (target / model output). 1 when none.
    pub fn resample_factor_x(&self) -> f64 {
        f64::from(self.target.width()) / f64::from(self.model_output.0)
    }

    /// The conventional factor on the height after the model (target / model output). 1 when none.
    pub fn resample_factor_y(&self) -> f64 {
        f64::from(self.target.height()) / f64::from(self.model_output.1)
    }
}

fn target_for(source: Dimensions, request: ScaleRequest) -> Result<Dimensions, CoreError> {
    match request {
        ScaleRequest::Factor { factor } => {
            if !factor.is_finite() || factor <= 0.0 {
                return Err(CoreError::InvalidScaleFactor(factor.to_string()));
            }
            let w = scaled_edge(source.width(), factor)?;
            let h = scaled_edge(source.height(), factor)?;
            Dimensions::from_u64(w, h)
        }
        ScaleRequest::Width { width } => {
            let height = proportional(source.height(), width, source.width());
            Dimensions::from_u64(u64::from(width), height)
        }
        ScaleRequest::Height { height } => {
            let width = proportional(source.width(), height, source.height());
            Dimensions::from_u64(width, u64::from(height))
        }
        ScaleRequest::Exact { width, height } => Dimensions::new(width, height),
    }
}

/// `edge * factor`, rounded, at least 1. Errors before a cast could saturate.
fn scaled_edge(edge: u32, factor: f64) -> Result<u64, CoreError> {
    let v = (f64::from(edge) * factor).round();
    if !v.is_finite() || v > f64::from(MAX_EDGE) {
        // Report the overflow through the usual edge check.
        return Ok(u64::from(MAX_EDGE) + 1);
    }
    Ok((v as u64).max(1))
}

/// `value * num / den` rounded half up in integers, at least 1. `den` is never 0 (it is an edge of a valid
/// [`Dimensions`]).
fn proportional(value: u32, num: u32, den: u32) -> u64 {
    let den = u64::from(den.max(1));
    ((u64::from(value) * u64::from(num) + den / 2) / den).max(1)
}

fn resample_between(model_output: (u32, u32), target: Dimensions) -> Resample {
    use std::cmp::Ordering::{Equal, Greater, Less};
    match (target.width().cmp(&model_output.0), target.height().cmp(&model_output.1)) {
        (Equal, Equal) => Resample::None,
        (Less | Equal, Less | Equal) => Resample::Down,
        (Greater | Equal, Greater | Equal) => Resample::Up,
        _ => Resample::Mixed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn d(w: u32, h: u32) -> Dimensions {
        Dimensions::new(w, h).unwrap()
    }

    #[test]
    fn native_scale_matches_request() {
        let plan = ScalePlan::new(d(640, 480), ScaleRequest::Factor { factor: 4.0 }, NativeScale::X4).unwrap();
        assert_eq!(plan.model_output, (2560, 1920));
        assert_eq!(plan.target, d(2560, 1920));
        assert_eq!(plan.resample, Resample::None);
    }

    #[test]
    fn two_x_from_a_four_x_model_is_a_reduction() {
        let plan = ScalePlan::new(d(640, 480), ScaleRequest::Factor { factor: 2.0 }, NativeScale::X4).unwrap();
        assert_eq!(plan.target, d(1280, 960));
        assert_eq!(plan.resample, Resample::Down);
        assert!((plan.resample_factor_x() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn a_target_within_the_limits_is_not_refused_for_its_model_output() {
        // 24,000 x 5,398 at 2x from a 4x model (the General and Art models): the target fits, the intermediate
        // 96,000 x 21,592 does not, and the plan must still resolve.
        let plan = ScalePlan::new(d(24_000, 5_398), ScaleRequest::Factor { factor: 2.0 }, NativeScale::X4).unwrap();
        assert_eq!(plan.target, d(48_000, 10_796));
        assert_eq!(plan.model_output, (96_000, 21_592));
        assert_eq!(plan.resample, Resample::Down);
        assert!((plan.resample_factor_x() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn six_x_beyond_the_model_is_conventional_enlargement() {
        let plan = ScalePlan::new(d(100, 50), ScaleRequest::Factor { factor: 6.0 }, NativeScale::X4).unwrap();
        assert_eq!(plan.target, d(600, 300));
        assert_eq!(plan.resample, Resample::Up);
        assert!((plan.resample_factor_x() - 1.5).abs() < 1e-12);
        assert!((plan.total_factor_y() - 6.0).abs() < 1e-12);
    }

    #[test]
    fn width_keeps_the_aspect_ratio_with_rounding() {
        // 333 x 250 to width 1000: height 250 * 1000 / 333 = 750.75 -> 751.
        let plan = ScalePlan::new(d(333, 250), ScaleRequest::Width { width: 1000 }, NativeScale::X4).unwrap();
        assert_eq!(plan.target, d(1000, 751));
    }

    #[test]
    fn height_keeps_the_aspect_ratio() {
        let plan = ScalePlan::new(d(1920, 1080), ScaleRequest::Height { height: 2160 }, NativeScale::X2).unwrap();
        assert_eq!(plan.target, d(3840, 2160));
        assert_eq!(plan.resample, Resample::None);
    }

    #[test]
    fn exact_can_change_the_aspect() {
        let plan = ScalePlan::new(d(100, 100), ScaleRequest::Exact { width: 500, height: 300 }, NativeScale::X4).unwrap();
        assert_eq!(plan.resample, Resample::Mixed);
    }

    #[test]
    fn malformed_factors_are_errors() {
        for f in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(ScalePlan::new(d(10, 10), ScaleRequest::Factor { factor: f }, NativeScale::X4), Err(CoreError::InvalidScaleFactor(_))));
        }
    }

    #[test]
    fn results_beyond_the_limits_are_errors() {
        // 20000 x 20000 is valid, 4x of it is not.
        let r = ScalePlan::new(d(20_000, 20_000), ScaleRequest::Factor { factor: 4.0 }, NativeScale::X4);
        assert!(matches!(r, Err(CoreError::EdgeTooLong { .. })));
        let r = ScalePlan::new(d(10, 10), ScaleRequest::Factor { factor: 1e300 }, NativeScale::X1);
        assert!(matches!(r, Err(CoreError::EdgeTooLong { .. })));
    }

    #[test]
    fn native_scale_rejects_unsupported_factors() {
        assert_eq!(NativeScale::new(3), Err(CoreError::UnsupportedNativeScale(3)));
        assert!(serde_json_roundtrip_native(4));
    }

    fn serde_json_roundtrip_native(v: u32) -> bool {
        let s: NativeScale = serde_json::from_str(&v.to_string()).unwrap();
        serde_json::to_string(&s).unwrap() == v.to_string()
    }

    #[test]
    fn validate_without_a_source() {
        assert!(ScaleRequest::Factor { factor: 2.0 }.validate().is_ok());
        assert!(ScaleRequest::Factor { factor: f64::NAN }.validate().is_err());
        assert!(ScaleRequest::Width { width: 0 }.validate().is_err());
        assert!(ScaleRequest::Exact { width: 10, height: MAX_EDGE + 1 }.validate().is_err());
    }

    #[test]
    fn request_json_is_tagged() {
        let r: ScaleRequest = serde_json::from_str(r#"{"kind":"width","width":8192}"#).unwrap();
        assert_eq!(r, ScaleRequest::Width { width: 8192 });
    }

    proptest! {
        #[test]
        fn plans_never_panic(w in 1u32..=4096, h in 1u32..=4096, f in -10.0f64..100.0, n in prop::sample::select(vec![1u32, 2, 4])) {
            let _ = ScalePlan::new(d(w, h), ScaleRequest::Factor { factor: f }, NativeScale::new(n).unwrap());
        }

        #[test]
        fn width_requests_hit_the_width(w in 1u32..=4096, h in 1u32..=4096, tw in 1u32..=16384) {
            if let Ok(plan) = ScalePlan::new(d(w, h), ScaleRequest::Width { width: tw }, NativeScale::X4) {
                prop_assert_eq!(plan.target.width(), tw);
            }
        }
    }
}
