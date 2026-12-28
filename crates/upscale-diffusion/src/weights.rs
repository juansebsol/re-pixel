//! Safetensors files read one tensor at a time, without mapping the file: the transformer's file is 7.9 GB, more than
//! a 16 GB computer should hold twice. Every header field is checked against the file before anything is read, so a
//! damaged or hostile file is an error, never a panic or a huge allocation.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use thiserror::Error;

/// The largest header the reader accepts (the transformer's is about 90 KB).
const MAX_HEADER_BYTES: u64 = 16 << 20;

/// A weights file that cannot be this model's.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum WeightsError {
    #[error("{0} could not be read")]
    Unreadable(String),
    #[error("{0} is not a safetensors file")]
    NotSafetensors(String),
    #[error("{0} is not a GGUF file")]
    NotGguf(String),
    #[error("the weights have no {0}")]
    Missing(String),
    #[error("{name} has shape {got:?}; this model needs {want:?}")]
    Shape { name: String, got: Vec<usize>, want: Vec<usize> },
    #[error("{0} is stored in a number format this model does not use")]
    Dtype(String),
    #[error("{0}")]
    Config(String),
    #[error("{0} could not be written")]
    Write(String),
}

/// How a tensor's numbers are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dtype {
    Bf16,
    F32,
    /// Bytes: the packed blocks of an 8-bit (Q8_0) weight in RePixel's converted file.
    U8,
    /// Whole numbers, which a training framework leaves in a file (a batch norm's counter) and no network here reads.
    I64,
}

impl Dtype {
    pub(crate) fn size(self) -> u64 {
        match self {
            Dtype::Bf16 => 2,
            Dtype::F32 => 4,
            Dtype::U8 => 1,
            Dtype::I64 => 8,
        }
    }

    /// The name safetensors gives the type.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Dtype::Bf16 => "BF16",
            Dtype::F32 => "F32",
            Dtype::U8 => "U8",
            Dtype::I64 => "I64",
        }
    }
}

/// One tensor's place in the file.
#[derive(Debug, Clone)]
pub(crate) struct Entry {
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<usize>,
    start: u64,
    len: u64,
}

/// An open safetensors file and its checked table of tensors.
pub(crate) struct Weights {
    file: File,
    name: String,
    base: u64,
    entries: HashMap<String, Entry>,
}

impl Weights {
    /// Opens `path` and checks its header: every tensor's type, shape and place must agree and lie inside the file.
    pub(crate) fn open(path: &Path) -> Result<Weights, WeightsError> {
        let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
        let unreadable = || WeightsError::Unreadable(name.clone());
        let not = || WeightsError::NotSafetensors(name.clone());
        let mut file = File::open(path).map_err(|_| unreadable())?;
        let file_len = file.metadata().map_err(|_| unreadable())?.len();
        let mut len = [0u8; 8];
        file.read_exact(&mut len).map_err(|_| not())?;
        let header_len = u64::from_le_bytes(len);
        if header_len == 0 || header_len > MAX_HEADER_BYTES || header_len > file_len.saturating_sub(8) {
            return Err(not());
        }
        let mut header = vec![0u8; usize::try_from(header_len).map_err(|_| not())?];
        file.read_exact(&mut header).map_err(|_| not())?;
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header).map_err(|_| not())?;
        let base = 8 + header_len;
        let mut entries = HashMap::new();
        for (tensor, info) in header {
            if tensor == "__metadata__" {
                continue;
            }
            let dtype = match info.get("dtype").and_then(serde_json::Value::as_str) {
                Some("BF16") => Dtype::Bf16,
                Some("F32") => Dtype::F32,
                Some("U8") => Dtype::U8,
                Some("I64") => Dtype::I64,
                _ => return Err(WeightsError::Dtype(tensor)),
            };
            let shape = info
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .and_then(|dims| dims.iter().map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok())).collect::<Option<Vec<usize>>>())
                .ok_or_else(not)?;
            let offsets = info
                .get("data_offsets")
                .and_then(serde_json::Value::as_array)
                .and_then(|o| Some((o.first()?.as_u64()?, o.get(1)?.as_u64()?)))
                .ok_or_else(not)?;
            let elements = shape.iter().try_fold(1u64, |n, &d| n.checked_mul(d as u64)).ok_or_else(not)?;
            let bytes = elements.checked_mul(dtype.size()).ok_or_else(not)?;
            let (start, end) = offsets;
            let inside = end.checked_add(base).is_some_and(|e| e <= file_len);
            if start > end || end - start != bytes || !inside {
                return Err(not());
            }
            entries.insert(tensor, Entry { dtype, shape, start, len: bytes });
        }
        Ok(Weights { file, name, base, entries })
    }

    /// The tensor `name`'s place, type and shape.
    pub(crate) fn entry(&self, name: &str) -> Result<Entry, WeightsError> {
        self.entries.get(name).cloned().ok_or_else(|| WeightsError::Missing(name.to_owned()))
    }

    /// Whether the file holds `name`.
    pub(crate) fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Whether any tensor is stored as `dtype`.
    pub(crate) fn holds(&self, dtype: Dtype) -> bool {
        self.entries.values().any(|e| e.dtype == dtype)
    }

    /// Every tensor's name, in the order its data lies in the file.
    pub(crate) fn names_in_file_order(&self) -> Vec<String> {
        let mut names: Vec<(&String, u64)> = self.entries.iter().map(|(n, e)| (n, e.start)).collect();
        names.sort_by_key(|(_, start)| *start);
        names.into_iter().map(|(n, _)| n.clone()).collect()
    }

    pub(crate) fn checked_entry(&self, name: &str, want: &[usize]) -> Result<Entry, WeightsError> {
        let entry = self.entry(name)?;
        if entry.shape != want {
            return Err(WeightsError::Shape { name: name.to_owned(), got: entry.shape, want: want.to_vec() });
        }
        Ok(entry)
    }

    /// The tensor `name`, checked to have shape `want`: its type and its bytes, little-endian.
    pub(crate) fn bytes(&mut self, name: &str, want: &[usize]) -> Result<(Dtype, Vec<u8>), WeightsError> {
        let entry = self.checked_entry(name, want)?;
        let unreadable = || WeightsError::Unreadable(self.name.clone());
        let mut bytes = vec![0u8; usize::try_from(entry.len).map_err(|_| unreadable())?];
        self.file.seek(SeekFrom::Start(self.base + entry.start)).map_err(|_| unreadable())?;
        self.file.read_exact(&mut bytes).map_err(|_| unreadable())?;
        Ok((entry.dtype, bytes))
    }

    /// The tensor `name` as 32-bit floats, checked to have shape `want`.
    pub(crate) fn floats(&mut self, name: &str, want: &[usize]) -> Result<Vec<f32>, WeightsError> {
        let (dtype, bytes) = self.bytes(name, want)?;
        Ok(match dtype {
            Dtype::Bf16 => bytes.as_chunks::<2>().0.iter().map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)).collect(),
            Dtype::F32 => bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            Dtype::U8 | Dtype::I64 => return Err(WeightsError::Dtype(name.to_owned())),
        })
    }
}
