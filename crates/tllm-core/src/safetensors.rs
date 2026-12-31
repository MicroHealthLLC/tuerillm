//! Minimal zero-copy safetensors reader.
//!
//! Some models TueriLLM serves ship as safetensors rather than GGUF — the Mistral
//! Multimodal Embed tower, for one (small enough that quantizing to GGUF buys nothing,
//! so it stays BF16). The format is simple and we only need to *read* it:
//!
//! ```text
//! [u64 LE header_len][header_len bytes of JSON][tensor data]
//! ```
//!
//! The JSON maps `name -> { dtype, shape, data_offsets: [begin, end] }`, with offsets
//! relative to the start of the data section. A `__metadata__` string map may also be
//! present. We mmap the file and hand out byte slices into it — no copies, like the GGUF
//! reader.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use serde::Deserialize;

/// safetensors dtypes we understand (the ones that actually appear in the weights we load).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    F8E4M3,
    F8E5M2,
    F8E8M0,
    U16,
    U32,
    U64,
    Bool,
}

impl Dtype {
    fn parse(s: &str) -> Result<Dtype> {
        Ok(match s {
            "F64" => Dtype::F64,
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "I64" => Dtype::I64,
            "I32" => Dtype::I32,
            "I16" => Dtype::I16,
            "I8" => Dtype::I8,
            "U8" => Dtype::U8,
            "F8_E4M3" => Dtype::F8E4M3,
            "F8_E5M2" => Dtype::F8E5M2,
            "F8_E8M0" => Dtype::F8E8M0,
            "U16" => Dtype::U16,
            "U32" => Dtype::U32,
            "U64" => Dtype::U64,
            "BOOL" => Dtype::Bool,
            o => bail!("unsupported safetensors dtype {o}"),
        })
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Dtype::F64 | Dtype::I64 | Dtype::U64 => 8,
            Dtype::F32 | Dtype::I32 | Dtype::U32 => 4,
            Dtype::F16 | Dtype::BF16 | Dtype::I16 | Dtype::U16 => 2,
            Dtype::I8 | Dtype::U8 | Dtype::F8E4M3 | Dtype::F8E5M2 | Dtype::F8E8M0 | Dtype::Bool => 1,
        }
    }
}

#[derive(Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// One tensor: its dtype, shape, and a slice of the mmap holding its bytes.
pub struct TensorView<'a> {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: &'a [u8],
}

impl TensorView<'_> {
    /// Number of elements (product of the shape).
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    begin: usize,
    end: usize,
}

/// A memory-mapped safetensors file.
pub struct SafeTensors {
    _mmap: Mmap,
    data: *const u8,
    data_len: usize,
    entries: BTreeMap<String, Entry>,
    pub metadata: BTreeMap<String, String>,
}

// The raw pointer is into the owned mmap, which lives as long as the struct; access is
// read-only and the mmap is not moved.
unsafe impl Send for SafeTensors {}
unsafe impl Sync for SafeTensors {}

impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> Result<SafeTensors> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: we only read the mapping, and keep it alive in the returned struct.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — read-only mmap or bounds-checked tensor slice view validated at open
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
        Self::from_mmap(mmap)
    }

    fn from_mmap(mmap: Mmap) -> Result<SafeTensors> {
        let bytes: &[u8] = &mmap;
        if bytes.len() < 8 {
            bail!("file too small to be safetensors");
        }
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header_end = 8usize.checked_add(header_len).context("header length overflow")?;
        if header_end > bytes.len() {
            bail!("safetensors header ({header_len} B) exceeds file size");
        }
        let header: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..header_end]).context("parse safetensors header JSON")?;

        let data_len = bytes.len() - header_end;
        let mut entries = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, val) in header {
            if name == "__metadata__" {
                if let Ok(m) = serde_json::from_value::<BTreeMap<String, String>>(val) {
                    metadata = m;
                }
                continue;
            }
            let e: RawEntry = serde_json::from_value(val).with_context(|| format!("tensor entry {name}"))?;
            let dtype = Dtype::parse(&e.dtype)?;
            let [begin, end] = e.data_offsets;
            if begin > end || end > data_len {
                bail!("tensor {name} offsets [{begin},{end}] out of range (data {data_len} B)");
            }
            let expected = e.shape.iter().product::<usize>() * dtype.size();
            if end - begin != expected {
                bail!("tensor {name}: {} bytes for shape {:?}/{:?}, expected {expected}", end - begin, e.shape, dtype);
            }
            entries.insert(name, Entry { dtype, shape: e.shape, begin, end });
        }

        // SAFETY: data region is within the mapping; pointer stays valid while mmap is held.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — read-only mmap or bounds-checked tensor slice view validated at open
        let data = unsafe { bytes.as_ptr().add(header_end) };
        Ok(SafeTensors { _mmap: mmap, data, data_len, entries, metadata })
    }

    /// Tensor names, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// A view of one tensor, or an error naming the missing tensor.
    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let e = self.entries.get(name).with_context(|| format!("tensor {name} not in safetensors"))?;
        debug_assert!(e.end <= self.data_len);
        // SAFETY: [begin,end] was bounds-checked against data_len at open().
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — read-only mmap or bounds-checked tensor slice view validated at open
        let data = unsafe { std::slice::from_raw_parts(self.data.add(e.begin), e.end - e.begin) };
        Ok(TensorView { dtype: e.dtype, shape: e.shape.clone(), data })
    }

    /// Total bytes across all tensor payloads in this shard.
    pub fn total_tensor_bytes(&self) -> u64 {
        self.entries.values().map(|e| (e.end - e.begin) as u64).sum()
    }
}

/// Multi-shard Safetensors bundle: opens either a single `.safetensors` file or a directory
/// containing `model.safetensors` / sharded `*.safetensors` (`model.safetensors.index.json`).
pub struct SafeTensorsBundle {
    shards: Vec<SafeTensors>,
    name_to_shard: BTreeMap<String, usize>,
}

impl SafeTensorsBundle {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let shard_paths: Vec<std::path::PathBuf> = if p.is_file() {
            if let Some(dir) = p.parent() {
                let index = dir.join("model.safetensors.index.json");
                if index.is_file() {
                    collect_safetensor_files(dir)?
                } else {
                    vec![p.to_path_buf()]
                }
            } else {
                vec![p.to_path_buf()]
            }
        } else if p.is_dir() {
            collect_safetensor_files(p)?
        } else {
            bail!("safetensors path {} does not exist", p.display());
        };
        if shard_paths.is_empty() {
            bail!("no .safetensors files found in {}", p.display());
        }
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut name_to_shard = BTreeMap::new();
        for (idx, sp) in shard_paths.into_iter().enumerate() {
            let st = SafeTensors::open(&sp)?;
            for name in st.names() {
                name_to_shard.insert(name.to_string(), idx);
            }
            shards.push(st);
        }
        Ok(Self { shards, name_to_shard })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.name_to_shard.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.name_to_shard.keys().map(String::as_str)
    }

    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let &idx = self.name_to_shard.get(name).with_context(|| format!("tensor {name} not in safetensors bundle"))?;
        self.shards[idx].tensor(name)
    }

    /// Decode any numeric tensor (`F32`, `F16`, `BF16`, `F64`, `I8`, `U8`) to host `Vec<f32>`.
    pub fn tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let tv = self.tensor(name)?;
        let n = tv.numel();
        let mut out = vec![0.0f32; n];
        match tv.dtype {
            Dtype::F32 => {
                for (c, o) in tv.data.as_chunks::<4>().0.iter().zip(&mut out) {
                    *o = f32::from_le_bytes(*c);
                }
            }
            Dtype::F16 => {
                for (c, o) in tv.data.as_chunks::<2>().0.iter().zip(&mut out) {
                    *o = half::f16::from_le_bytes(*c).to_f32();
                }
            }
            Dtype::BF16 => {
                for (c, o) in tv.data.as_chunks::<2>().0.iter().zip(&mut out) {
                    *o = half::bf16::from_le_bytes(*c).to_f32();
                }
            }
            Dtype::F8E4M3 => {
                for (&b, o) in tv.data.iter().zip(&mut out) {
                    *o = f8e4m3_to_f32(b);
                }
            }
            Dtype::F64 => {
                for (c, o) in tv.data.as_chunks::<8>().0.iter().zip(&mut out) {
                    *o = f64::from_le_bytes(*c) as f32;
                }
            }
            Dtype::I8 => {
                for (&b, o) in tv.data.iter().zip(&mut out) {
                    *o = (b as i8) as f32;
                }
            }
            Dtype::U8 => {
                for (&b, o) in tv.data.iter().zip(&mut out) {
                    *o = b as f32;
                }
            }
            other => bail!("tensor {name}: cannot convert dtype {other:?} to f32"),
        }
        Ok((tv.shape, out))
    }

    pub fn total_bytes(&self) -> u64 {
        self.shards.iter().map(SafeTensors::total_tensor_bytes).sum()
    }
}

fn collect_safetensor_files(dir: &Path) -> Result<Vec<std::path::PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let p = entry?.path();
        if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}

/// Convert IEEE/OCP FP8 E4M3fn byte (finite + NaN at 0x7F/0xFF) to f32.
#[inline]
pub fn f8e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant * 0.125) * 2.0f32.powi(-6)
    } else if exp == 15 && mant == 7.0 {
        f32::NAN
    } else {
        sign * (1.0 + mant * 0.125) * 2.0f32.powi(exp - 7)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    fn write_tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(format!("{name}.safetensors"));
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn reads_bf16_and_shapes() {
        // Two tensors: w [2,3] BF16, b [3] F32.
        let w: Vec<f32> = vec![1.0, -2.0, 0.5, 3.0, 4.0, -1.0];
        let wb: Vec<u8> = w.iter().flat_map(|&x| bf16::from_f32(x).to_le_bytes()).collect();
        let bb: Vec<u8> = [10.0f32, 20.0, 30.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let header = format!(
            r#"{{"__metadata__":{{"format":"pt"}},"w":{{"dtype":"BF16","shape":[2,3],"data_offsets":[0,{}]}},"b":{{"dtype":"F32","shape":[3],"data_offsets":[{},{}]}}}}"#,
            wb.len(),
            wb.len(),
            wb.len() + bb.len()
        );
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&wb);
        file.extend_from_slice(&bb);

        let st = SafeTensors::open(write_tmp("good", &file)).unwrap();
        assert_eq!(st.names().collect::<Vec<_>>(), vec!["b", "w"]);
        assert_eq!(st.metadata.get("format").map(String::as_str), Some("pt"));

        let tw = st.tensor("w").unwrap();
        assert_eq!(tw.dtype, Dtype::BF16);
        assert_eq!(tw.shape, vec![2, 3]);
        assert_eq!(tw.numel(), 6);
        let back: Vec<f32> =
            tw.data.as_chunks::<2>().0.iter().map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect();
        assert_eq!(back, w);

        let tb = st.tensor("b").unwrap();
        assert_eq!(tb.dtype, Dtype::F32);
        assert_eq!(tb.data.len(), 12);
        assert!(st.tensor("missing").is_err());
    }

    #[test]
    fn rejects_bad_offsets() {
        let header = r#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,999]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&[0u8; 16]);
        assert!(SafeTensors::open(write_tmp("bad", &file)).is_err());
    }
}
