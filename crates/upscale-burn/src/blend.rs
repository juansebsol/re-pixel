//! Denoise strength for Real-ESRGAN General v3: its weights and those of its weak-denoise sibling
//! (`realesr-general-wdn-x4v3`, the same network trained to keep more noise) blended parameter by parameter, as Deep
//! Network Interpolation does (Wang et al., "Deep Network Interpolation for Continuous Imagery Effect Transition",
//! CVPR 2019): `strength × strong + (1 − strength) × weak`. Strength 1 is the General model as published.

use safetensors::SafeTensors;
use safetensors::tensor::{Dtype, TensorView};

/// The weak-denoise sibling's file, beside the General model's in the models folder.
pub const WEAK_DENOISE_WEIGHTS: &str = "realesr-general-wdn-x4v3.safetensors";
/// The General model's file there; only it has the sibling.
pub const GENERAL_WEIGHTS: &str = "realesr-general-x4v3.safetensors";

fn finite(tensor: &TensorView<'_>) -> bool {
    let data = tensor.data();
    match tensor.dtype() {
        Dtype::F32 => data.as_chunks::<4>().0.iter().all(|b| f32::from_le_bytes(*b).is_finite()),
        Dtype::F16 => data.as_chunks::<2>().0.iter().all(|b| burn::tensor::f16::from_le_bytes(*b).is_finite()),
        Dtype::BF16 => data.as_chunks::<2>().0.iter().all(|b| burn::tensor::bf16::from_le_bytes(*b).is_finite()),
        _ => false,
    }
}

/// Check the companion once per file change, before offering adjustable denoise.
pub fn denoise_compatible(weights: &std::path::Path, gpu: bool) -> bool {
    let Some(strong) = crate::net::header(weights) else { return false };
    let sibling = weights.with_file_name(WEAK_DENOISE_WEIGHTS);
    if !sibling.metadata().is_ok_and(|m| m.len() <= crate::runner::MAX_WEIGHTS_BYTES) {
        return false;
    }
    let Ok(bytes) = std::fs::read(sibling) else { return false };
    let Ok(weak) = SafeTensors::deserialize(&bytes) else { return false };
    strong.tensors().len() == weak.len()
        && weak.iter().all(|(name, b)| {
            strong.info(name).is_some_and(|a| {
                let supported = a.dtype == Dtype::F32 || (!gpu && matches!(a.dtype, Dtype::F16 | Dtype::BF16));
                supported && a.shape == b.shape() && finite(&b)
            })
        })
}

/// Blend matching safetensors networks at `strength` (0 to 1).
/// The loaded network uses F32. Its companion can also store half-precision floats.
pub fn blend_weights(strong: &[u8], weak: &[u8], strength: f32) -> Option<Vec<u8>> {
    let t = strength.clamp(0.0, 1.0);
    let (a, b) = (SafeTensors::deserialize(strong).ok()?, SafeTensors::deserialize(weak).ok()?);
    let mut blended: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, x) in a.tensors() {
        let y = b.tensor(&name).ok()?;
        if x.dtype() != Dtype::F32 || x.shape() != y.shape() || !finite(&y) {
            return None;
        }
        let strong = x.data().as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes);
        let mix = |(p, q): (f32, f32)| (t * p + (1.0 - t) * q).to_le_bytes();
        let half = y.data().as_chunks::<2>().0.iter().copied();
        let bytes = match y.dtype() {
            Dtype::F32 => strong.zip(y.data().as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes)).flat_map(mix).collect(),
            Dtype::F16 => strong.zip(half.map(|b| burn::tensor::f16::from_le_bytes(b).to_f32())).flat_map(mix).collect(),
            Dtype::BF16 => strong.zip(half.map(|b| burn::tensor::bf16::from_le_bytes(b).to_f32())).flat_map(mix).collect(),
            _ => return None,
        };
        blended.push((name, x.shape().to_vec(), bytes));
    }
    if blended.len() != b.len() {
        return None;
    }
    let views: Vec<(String, TensorView<'_>)> =
        blended.iter().filter_map(|(name, shape, bytes)| TensorView::new(Dtype::F32, shape.clone(), bytes).ok().map(|v| (name.clone(), v))).collect();
    if views.len() != blended.len() {
        return None;
    }
    safetensors::serialize(views, None).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(values: &[f32]) -> Vec<u8> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = TensorView::new(Dtype::F32, vec![values.len()], &bytes).unwrap();
        safetensors::serialize([("body.0.weight", view)], None).unwrap()
    }

    fn values(bytes: &[u8]) -> Vec<f32> {
        let st = SafeTensors::deserialize(bytes).unwrap();
        st.tensor("body.0.weight").unwrap().data().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    #[test]
    fn the_blend_moves_from_the_weak_weights_to_the_strong_ones() {
        let (strong, weak) = (file(&[1.0, 4.0]), file(&[3.0, 0.0]));
        assert_eq!(values(&blend_weights(&strong, &weak, 1.0).unwrap()), vec![1.0, 4.0], "full strength is the strong model");
        assert_eq!(values(&blend_weights(&strong, &weak, 0.0).unwrap()), vec![3.0, 0.0], "none is the weak one");
        let half = values(&blend_weights(&strong, &weak, 0.5).unwrap());
        assert!(half[0] > 1.0 && half[0] < 3.0 && half[1] > 0.0 && half[1] < 4.0, "between the two: {half:?}");
    }

    #[test]
    fn a_non_finite_companion_cannot_be_blended() {
        let strong = file(&[1.0]);
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for (dtype, bytes) in [
                (Dtype::F32, value.to_le_bytes().to_vec()),
                (Dtype::F16, burn::tensor::f16::from_f32(value).to_le_bytes().to_vec()),
                (Dtype::BF16, burn::tensor::bf16::from_f32(value).to_le_bytes().to_vec()),
            ] {
                let tensor = TensorView::new(dtype, vec![1], &bytes).unwrap();
                let weak = safetensors::serialize([("body.0.weight", tensor)], None).unwrap();
                assert!(blend_weights(&strong, &weak, 0.5).is_none());
            }
        }
    }

    #[test]
    fn different_networks_do_not_blend() {
        assert!(blend_weights(&file(&[1.0, 2.0]), &file(&[1.0]), 0.5).is_none(), "another shape");
        assert!(blend_weights(&file(&[1.0]), b"not safetensors", 0.5).is_none());
    }
}
