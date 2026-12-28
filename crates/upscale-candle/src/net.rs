//! SRVGGNetCompact, the network of Real-ESRGAN's compact models: a plain stack of 3×3 convolutions with a
//! per-channel PReLU after each but the last, a pixel shuffle to the model's scale, and the input enlarged by
//! nearest neighbour added on top. Described in the Real-ESRGAN paper (arXiv 2107.10833) and implied by the
//! published weights' tensor names and shapes, which [`Srvgg::from_tensors`] checks.

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Conv2d, Conv2dConfig};
use std::collections::HashMap;
use thiserror::Error;

/// A weights file that is not this network.
#[derive(Debug, Error)]
pub enum ShapeError {
    #[error("the weights have no {0}")]
    Missing(String),
    #[error("{name} has shape {got:?}; this network needs {want:?}")]
    Shape { name: String, got: Vec<usize>, want: Vec<usize> },
    #[error("the last layer's {0} output channels are not 3 colours times a square scale")]
    Scale(usize),
    #[error("{0} contains a non-finite value")]
    NonFinite(String),
    #[error("{0}")]
    Candle(#[from] candle_core::Error),
}

/// The network, on one device.
pub(crate) struct Srvgg {
    /// The convolutions in order.
    convs: Vec<Conv2d>,
    /// The PReLU slopes after each convolution but the last, shaped `[1, C, 1, 1]`.
    slopes: Vec<Tensor>,
    /// The enlargement factor.
    pub(crate) scale: usize,
    pub(crate) features: usize,
}

fn tensor(tensors: &HashMap<String, Tensor>, name: &str) -> Result<Tensor, ShapeError> {
    tensors.get(name).cloned().ok_or_else(|| ShapeError::Missing(name.to_owned()))
}

pub(crate) fn finite_f32(tensor: &Tensor, name: &str) -> Result<Tensor, ShapeError> {
    let tensor = tensor.to_dtype(DType::F32)?;
    if tensor.flatten_all()?.to_vec1::<f32>()?.iter().any(|x| !x.is_finite()) {
        return Err(ShapeError::NonFinite(name.to_owned()));
    }
    Ok(tensor)
}

fn expect(name: &str, t: &Tensor, want: &[usize]) -> Result<(), ShapeError> {
    if t.dims() == want { Ok(()) } else { Err(ShapeError::Shape { name: name.to_owned(), got: t.dims().to_vec(), want: want.to_vec() }) }
}

impl Srvgg {
    /// Builds the network from `body.N.weight` / `body.N.bias` tensors (the published names), checking every shape:
    /// a first convolution from 3 colours to F features, convolutions F→F each followed by a PReLU of F slopes, and a
    /// last convolution to 3·s² channels for scale s.
    pub(crate) fn from_tensors(tensors: &HashMap<String, Tensor>, device: &Device) -> Result<Self, ShapeError> {
        let first = tensor(tensors, "body.0.weight")?;
        let features = first.dims().first().copied().unwrap_or(0);
        if features == 0 {
            return Err(ShapeError::Missing("body.0.weight channels".to_owned()));
        }
        expect("body.0.weight", &first, &[features, 3, 3, 3])?;
        let config = Conv2dConfig { padding: 1, ..Conv2dConfig::default() };
        let mut convs = Vec::new();
        let mut slopes = Vec::new();
        let mut index = 0;
        loop {
            let w_name = format!("body.{index}.weight");
            let b_name = format!("body.{index}.bias");
            let weight = finite_f32(&tensor(tensors, &w_name)?, &w_name)?.to_device(device)?;
            let bias = finite_f32(&tensor(tensors, &b_name)?, &b_name)?.to_device(device)?;
            let out = weight.dims().first().copied().unwrap_or(0);
            let input = if index == 0 { 3 } else { features };
            expect(&w_name, &weight, &[out, input, 3, 3])?;
            expect(&b_name, &bias, &[out])?;
            convs.push(Conv2d::new(weight, Some(bias), config));
            let slope_name = format!("body.{}.weight", index + 1);
            match tensors.get(&slope_name) {
                Some(slope) if slope.dims() == [features] && out == features => {
                    slopes.push(finite_f32(slope, &slope_name)?.to_device(device)?.reshape((1, features, 1, 1))?);
                    index += 2;
                }
                _ => break,
            }
        }
        let last_out = convs.last().map_or(0, |c| c.weight().dims().first().copied().unwrap_or(0));
        let scale = (1..=8).find(|s| 3 * s * s == last_out).ok_or(ShapeError::Scale(last_out))?;
        if convs.len() != slopes.len() + 1 || convs.len() < 2 {
            return Err(ShapeError::Missing(format!("body.{}.weight (a PReLU)", index + 1)));
        }
        Ok(Srvgg { convs, slopes, scale, features })
    }

    /// `x`: `[1, 3, H, W]` RGB in 0..1. Returns `[1, 3, H·s, W·s]`, not clamped.
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let mut h = x.clone();
        for (i, conv) in self.convs.iter().enumerate() {
            h = conv.forward(&h)?;
            if let Some(slope) = self.slopes.get(i) {
                h = prelu(&h, slope)?;
            }
        }
        let out = candle_nn::ops::pixel_shuffle(&h, self.scale)?;
        let (_, _, height, width) = x.dims4()?;
        let base = x.upsample_nearest2d(height * self.scale, width * self.scale)?;
        out + base
    }

    /// How far an output pixel sees into the input, in input pixels: one per 3×3 convolution.
    pub(crate) fn radius(&self) -> usize {
        self.convs.len()
    }

    /// The parameter count, for memory estimates.
    pub(crate) fn parameters(&self) -> usize {
        self.convs.iter().map(|c| c.weight().elem_count() + c.bias().map_or(0, Tensor::elem_count)).sum::<usize>()
            + self.slopes.iter().map(Tensor::elem_count).sum::<usize>()
    }
}

/// `max(0, x) + a · min(0, x)` with one slope per channel.
fn prelu(x: &Tensor, slope: &Tensor) -> Result<Tensor, candle_core::Error> {
    let positive = x.relu()?;
    let negative = x.neg()?.relu()?.neg()?;
    positive + negative.broadcast_mul(slope)?
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Tensors of a small network of this shape: `features` features, `hidden` hidden convolutions, `scale`; every
    /// weight `w`, every bias `b`, every slope `a`.
    pub(crate) fn tensors(features: usize, hidden: usize, scale: usize, w: f32, b: f32, a: f32) -> HashMap<String, Tensor> {
        let d = Device::Cpu;
        let mut map = HashMap::new();
        let mut index = 0;
        let add_conv = |map: &mut HashMap<String, Tensor>, index: usize, out: usize, input: usize| {
            map.insert(format!("body.{index}.weight"), Tensor::full(w, (out, input, 3, 3), &d).unwrap());
            map.insert(format!("body.{index}.bias"), Tensor::full(b, out, &d).unwrap());
        };
        add_conv(&mut map, index, features, 3);
        map.insert(format!("body.{}.weight", index + 1), Tensor::full(a, features, &d).unwrap());
        index += 2;
        for _ in 0..hidden {
            add_conv(&mut map, index, features, features);
            map.insert(format!("body.{}.weight", index + 1), Tensor::full(a, features, &d).unwrap());
            index += 2;
        }
        add_conv(&mut map, index, 3 * scale * scale, features);
        map
    }

    #[test]
    fn a_zero_body_gives_the_nearest_neighbour_enlargement() {
        let net = Srvgg::from_tensors(&tensors(4, 2, 4, 0.0, 0.0, 0.25), &Device::Cpu).unwrap();
        assert_eq!(net.scale, 4);
        let x = Tensor::from_vec(vec![0.1f32, 0.9, 0.5, 0.2, 0.3, 0.7], (1, 3, 1, 2), &Device::Cpu).unwrap();
        let y = net.forward(&x).unwrap();
        assert_eq!(y.dims(), &[1, 3, 4, 8]);
        let expected = x.upsample_nearest2d(4, 8).unwrap();
        let diff = (y - expected).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert_eq!(diff, 0.0);
    }

    #[test]
    fn prelu_scales_only_negative_values() {
        let x = Tensor::from_vec(vec![-2.0f32, 3.0], (1, 1, 1, 2), &Device::Cpu).unwrap();
        let a = Tensor::from_vec(vec![0.5f32], (1, 1, 1, 1), &Device::Cpu).unwrap();
        assert_eq!(prelu(&x, &a).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap(), vec![-1.0, 3.0]);
    }

    #[test]
    fn other_networks_are_refused() {
        let mut map = tensors(4, 1, 4, 0.0, 0.0, 0.0);
        map.remove("body.3.weight");
        assert!(Srvgg::from_tensors(&map, &Device::Cpu).is_err());
        let mut map = tensors(4, 1, 4, 0.0, 0.0, 0.0);
        map.insert("body.0.weight".into(), Tensor::zeros((4, 1, 3, 3), DType::F32, &Device::Cpu).unwrap());
        assert!(matches!(Srvgg::from_tensors(&map, &Device::Cpu), Err(ShapeError::Shape { .. })));
    }
}
