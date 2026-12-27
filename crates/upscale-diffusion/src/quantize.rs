//! RePixel's 8-bit transformer file, written once when the model is installed so that 4.2 GB is kept instead of the
//! publisher's 7.9 GB.
//!
//! It is an ordinary safetensors file. Each block's linear weights are quantized to Q8_0, the form the runner uses
//! anyway: rows of blocks, each block an f16 scale and 32 signed bytes. They are stored as `U8` tensors of shape
//! `[out, in / 32 × 34]`. Every other tensor is copied exactly. The runner reads both this file and the publisher's;
//! from either it holds the same 8-bit weights, and quantizing is deterministic, so the two give the same picture.

use crate::weights::{Dtype, Weights, WeightsError};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Tensor};
use std::io::Write;
use std::path::Path;

/// Bytes in one Q8_0 block of 32 values: an f16 scale and 32 signed bytes.
pub(crate) const Q8_BLOCK_BYTES: usize = 34;

pub(crate) fn packed_row_bytes(input: usize) -> Result<usize, WeightsError> {
    (input / 32).checked_mul(Q8_BLOCK_BYTES).ok_or_else(|| WeightsError::Config("the packed weight row is too wide".to_owned()))
}

/// The format named in the file's metadata.
pub const Q8_FORMAT: &str = "repixel-q8_0";

/// Whether the tensor `name` of `shape` is quantized: a transformer block's linear weight whose input width divides
/// into blocks of 32.
pub(crate) fn quantizable(name: &str, shape: &[usize]) -> bool {
    name.starts_with("visual_transformer_blocks.") && name.ends_with(".weight") && matches!(shape, [_, input] if input.is_multiple_of(32))
}

/// The Q8_0 blocks of a weight stored as `dtype` (BF16 or f32) with `shape`, quantized on the processor: the bytes both
/// engines and the converted file hold, so the same weight is always the same 8 bits.
pub(crate) fn q8_0(dtype: Dtype, bytes: &[u8], shape: &[usize]) -> candle_core::Result<Vec<u8>> {
    let dtype = if dtype == Dtype::F32 { DType::F32 } else { DType::BF16 };
    let tensor = Tensor::from_raw_buffer(bytes, dtype, shape, &Device::Cpu)?;
    Ok(QTensor::quantize(&tensor, GgmlDType::Q8_0)?.data()?.into_owned())
}

/// One tensor of the converted file: its name, type, shape and length in bytes.
struct Out {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    len: u64,
}

/// Writes the publisher's transformer file at `source` as RePixel's 8-bit file at `target`, reading one tensor at a
/// time (the largest holds about 100 MB while it is quantized). Refuses a file that is already 8-bit or has no block
/// weights to quantize. The caller writes to a temporary name and moves it into place.
pub fn quantize_transformer(source: &Path, target: &Path) -> Result<(), WeightsError> {
    let mut weights = Weights::open(source)?;
    let not_this = || WeightsError::Config("this is not the publisher's transformer file".to_owned());
    if weights.holds(Dtype::U8) {
        return Err(WeightsError::Config("this transformer file is already 8-bit".to_owned()));
    }
    let mut plan = Vec::new();
    for name in weights.names_in_file_order() {
        let entry = weights.entry(&name)?;
        let out = match entry.shape.as_slice() {
            [rows, input] if quantizable(&name, &entry.shape) => {
                let packed = vec![*rows, packed_row_bytes(*input)?];
                Out { len: (packed[0] * packed[1]) as u64, name, dtype: Dtype::U8, shape: packed }
            }
            _ => Out { len: entry.shape.iter().product::<usize>() as u64 * entry.dtype.size(), name, dtype: entry.dtype, shape: entry.shape },
        };
        plan.push(out);
    }
    if !plan.iter().any(|o| o.dtype == Dtype::U8) {
        return Err(not_this());
    }

    // The header: every tensor's type, shape and place, padded with spaces to a multiple of 8 bytes.
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), serde_json::json!({ "format": Q8_FORMAT }));
    let mut offset = 0u64;
    for o in &plan {
        header.insert(o.name.clone(), serde_json::json!({ "dtype": o.dtype.name(), "shape": o.shape, "data_offsets": [offset, offset + o.len] }));
        offset += o.len;
    }
    let mut header = serde_json::to_vec(&header).map_err(|_| not_this())?;
    header.resize(header.len().next_multiple_of(8), b' ');

    let target_name = target.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let write = |_| WeightsError::Write(target_name.clone());
    let mut file = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(target).map_err(write)?);
    file.write_all(&(header.len() as u64).to_le_bytes()).map_err(write)?;
    file.write_all(&header).map_err(write)?;
    for o in &plan {
        let source_shape = weights.entry(&o.name)?.shape;
        let (dtype, bytes) = weights.bytes(&o.name, &source_shape)?;
        let data = if o.dtype == Dtype::U8 {
            q8_0(dtype, &bytes, &source_shape).map_err(|e| WeightsError::Config(format!("{} could not be quantized: {e}", o.name)))?
        } else {
            bytes
        };
        if data.len() as u64 != o.len {
            return Err(WeightsError::Config(format!("{} came out {} bytes, not {}", o.name, data.len(), o.len)));
        }
        file.write_all(&data).map_err(write)?;
    }
    file.flush().map_err(write)?;
    file.get_ref().sync_all().map_err(write)?;
    Ok(())
}

#[test]
fn packed_rows_reject_the_first_block_that_overflows() {
    let blocks = usize::MAX / Q8_BLOCK_BYTES;
    assert_eq!(packed_row_bytes(blocks * 32).ok(), Some(blocks * Q8_BLOCK_BYTES));
    assert!(packed_row_bytes((blocks + 1) * 32).is_err());
}
