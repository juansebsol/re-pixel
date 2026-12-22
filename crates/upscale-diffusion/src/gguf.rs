//! GGUF files (version 3) read one tensor at a time, without mapping the file: the form FLUX.2 \[klein\] is published in
//! at 4 bits. Every field of the header is checked against the file before anything is read, so a damaged or hostile
//! file is an error, never a panic or a huge allocation.
//!
//! Only what this model's file holds is read: `F32`, `BF16` and `Q4_0` tensors. A `Q4_0` row is blocks of 32 values, each
//! an f16 scale and 16 bytes of 4-bit numbers (value `i` in the low half of byte `i`, value `i + 16` in the high half),
//! each number standing for `number − 8` times the scale.

use crate::weights::WeightsError;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// The most tensors and metadata entries a header may list (this model's file has 149 and 3).
const MAX_ENTRIES: u64 = 65_536;
/// The longest name, and the longest text or list a metadata entry may hold, in bytes or items.
const MAX_LENGTH: u64 = 1 << 20;
/// The most bytes the whole header may take (this model's is 11 KB).
const MAX_HEADER_BYTES: u64 = 16 << 20;
/// Where tensors start is a multiple of this, unless the metadata says otherwise.
const ALIGNMENT: u64 = 32;
/// Values in one `Q4_0` block, and the bytes it takes.
pub(crate) const Q4_BLOCK: usize = 32;
pub(crate) const Q4_BLOCK_BYTES: usize = 18;

/// How a tensor's numbers are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stored {
    F32,
    Bf16,
    Q4_0,
}

impl Stored {
    /// The type of ggml's number `id`.
    fn from_id(id: u32) -> Option<Stored> {
        match id {
            0 => Some(Stored::F32),
            2 => Some(Stored::Q4_0),
            30 => Some(Stored::Bf16),
            _ => None,
        }
    }

    /// The bytes `values` numbers take in rows of `row`; `None` when they do not divide into blocks or overflow.
    fn bytes(self, values: u64, row: u64) -> Option<u64> {
        match self {
            Stored::F32 => values.checked_mul(4),
            Stored::Bf16 => values.checked_mul(2),
            Stored::Q4_0 => row.is_multiple_of(Q4_BLOCK as u64).then(|| (values / Q4_BLOCK as u64).checked_mul(Q4_BLOCK_BYTES as u64)).flatten(),
        }
    }
}

/// One tensor's place in the file. `shape` is in rows first (`[out, in]` for a linear layer), the reverse of the
/// file's own order.
#[derive(Debug, Clone)]
pub(crate) struct Tensor {
    pub(crate) stored: Stored,
    pub(crate) shape: Vec<usize>,
    start: u64,
    len: u64,
}

/// An open GGUF file and its checked table of tensors.
pub(crate) struct Gguf {
    file: File,
    name: String,
    tensors: HashMap<String, Tensor>,
}

/// The header, read forwards: every read counts against [`MAX_HEADER_BYTES`] and the file's length.
struct Header<R> {
    from: R,
    at: u64,
    end: u64,
}

impl<R: Read> Header<R> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let mut bytes = [0u8; N];
        self.advance(N as u64)?;
        self.from.read_exact(&mut bytes).ok()?;
        Some(bytes)
    }

    fn advance(&mut self, bytes: u64) -> Option<()> {
        self.at = self.at.checked_add(bytes).filter(|at| *at <= self.end)?;
        Some(())
    }

    fn u32(&mut self) -> Option<u32> {
        self.take().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.take().map(u64::from_le_bytes)
    }

    fn text(&mut self) -> Option<String> {
        let len = self.u64().filter(|n| *n <= MAX_LENGTH)?;
        self.advance(len)?;
        let mut bytes = vec![0u8; usize::try_from(len).ok()?];
        self.from.read_exact(&mut bytes).ok()?;
        String::from_utf8(bytes).ok()
    }

    /// Reads past a metadata value of type `kind`; gives it when it is a whole number of 32 bits. Lists of lists, which
    /// no model file here uses, are refused.
    fn value(&mut self, kind: u32, nested: bool) -> Option<Option<u32>> {
        match kind {
            0 | 1 | 7 => self.take::<1>().map(|_| None),
            2 | 3 => self.take::<2>().map(|_| None),
            4 => self.u32().map(Some),
            5 | 6 => self.u32().map(|_| None),
            8 => self.text().map(|_| None),
            9 if !nested => {
                let item = self.u32()?;
                let count = self.u64().filter(|n| *n <= MAX_LENGTH)?;
                for _ in 0..count {
                    self.value(item, true)?;
                }
                Some(None)
            }
            10..=12 => self.take::<8>().map(|_| None),
            _ => None,
        }
    }
}

impl Gguf {
    /// Opens `path` and checks its header: every tensor's type, shape and place must agree and lie inside the file.
    pub(crate) fn open(path: &Path) -> Result<Gguf, WeightsError> {
        let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
        let unreadable = || WeightsError::Unreadable(name.clone());
        let file = File::open(path).map_err(|_| unreadable())?;
        let len = file.metadata().map_err(|_| unreadable())?.len();
        let header = Header { from: BufReader::new(&file), at: 0, end: len.min(MAX_HEADER_BYTES) };
        let tensors = table(header, len).ok_or_else(|| WeightsError::NotGguf(name.clone()))?;
        Ok(Gguf { file, name, tensors })
    }

    /// The tensor `name`'s type and shape.
    pub(crate) fn tensor(&self, name: &str) -> Result<&Tensor, WeightsError> {
        self.tensors.get(name).ok_or_else(|| WeightsError::Missing(name.to_owned()))
    }

    /// Whether the file holds `name`.
    pub(crate) fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The tensor `name`, checked to have shape `want`: its type and its bytes, little-endian.
    pub(crate) fn bytes(&mut self, name: &str, want: &[usize]) -> Result<(Stored, Vec<u8>), WeightsError> {
        let tensor = self.tensor(name)?.clone();
        if tensor.shape != want {
            return Err(WeightsError::Shape { name: name.to_owned(), got: tensor.shape, want: want.to_vec() });
        }
        let unreadable = || WeightsError::Unreadable(self.name.clone());
        let mut bytes = vec![0u8; usize::try_from(tensor.len).map_err(|_| unreadable())?];
        self.file.seek(SeekFrom::Start(tensor.start)).map_err(|_| unreadable())?;
        self.file.read_exact(&mut bytes).map_err(|_| unreadable())?;
        Ok((tensor.stored, bytes))
    }

    /// The tensor `name` as 32-bit floats, checked to have shape `want`; a 4-bit tensor is refused.
    pub(crate) fn floats(&mut self, name: &str, want: &[usize]) -> Result<Vec<f32>, WeightsError> {
        let (stored, bytes) = self.bytes(name, want)?;
        match stored {
            Stored::F32 => Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()),
            Stored::Bf16 => Ok(bf16(&bytes)),
            Stored::Q4_0 => Err(WeightsError::Dtype(name.to_owned())),
        }
    }
}

/// BF16 numbers, little-endian, as 32-bit floats (exact).
pub(crate) fn bf16(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)).collect()
}

/// The table of tensors in a file of `len` bytes, or `None` when its header is not one this reader takes.
fn table<R: Read>(mut h: Header<R>, len: u64) -> Option<HashMap<String, Tensor>> {
    if h.take::<4>()? != *b"GGUF" || h.u32()? != 3 {
        return None;
    }
    let tensors = h.u64().filter(|n| *n <= MAX_ENTRIES)?;
    let metadata = h.u64().filter(|n| *n <= MAX_ENTRIES)?;
    let mut alignment = ALIGNMENT;
    for _ in 0..metadata {
        let key = h.text()?;
        let kind = h.u32()?;
        let value = h.value(kind, false)?;
        if key == "general.alignment" {
            alignment = u64::from(value?);
        }
    }
    if !alignment.is_power_of_two() {
        return None;
    }
    let mut found = HashMap::new();
    for _ in 0..tensors {
        let name = h.text()?;
        let rank = h.u32().filter(|r| (1..=4).contains(r))?;
        let mut dims = Vec::with_capacity(4);
        for _ in 0..rank {
            dims.push(h.u64()?);
        }
        let stored = Stored::from_id(h.u32()?);
        let offset = h.u64()?;
        // A type this model does not use is left out, so asking for the tensor says it is missing.
        let Some(stored) = stored else { continue };
        let values = dims.iter().try_fold(1u64, |n, d| n.checked_mul(*d))?;
        let bytes = stored.bytes(values, *dims.first()?)?;
        let shape = dims.iter().rev().map(|d| usize::try_from(*d).ok()).collect::<Option<Vec<_>>>()?;
        // The offset is from the end of the header, which is not known until the last entry: made whole below.
        if found.insert(name, Tensor { stored, shape, start: offset, len: bytes }).is_some() {
            return None;
        }
    }
    let base = h.at.checked_next_multiple_of(alignment)?;
    for tensor in found.values_mut() {
        tensor.start = tensor.start.checked_add(base)?;
        tensor.start.checked_add(tensor.len).filter(|end| *end <= len)?;
    }
    Some(found)
}
