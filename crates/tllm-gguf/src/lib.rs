//! Zero-copy GGUF reader.
//!
//! The file is memory-mapped and tensors are handed out as borrowed byte slices, so a
//! 60 GB model costs no heap copies on load: the kernels upload straight from the page
//! cache into pinned/device memory. Split GGUFs (`*-00001-of-00002.gguf`) are opened as
//! one logical model.
//!
//! Format reference: the GGUF spec from ggml (MIT). Type ids and block layouts match
//! `ggml.h` so files produced by llama.cpp, Unsloth and ggml-org load unchanged.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

mod types;
pub use types::GgmlType;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("io error on {path}: {source}")]
    Io { path: PathBuf, source: std::io::Error },
    #[error("{0} is not a GGUF file (bad magic)")]
    BadMagic(PathBuf),
    #[error("unsupported GGUF version {0} (need 2 or 3)")]
    Version(u32),
    #[error("truncated or corrupt GGUF at byte {0}")]
    Truncated(usize),
    #[error("unknown metadata value type {0}")]
    ValueType(u32),
    #[error("unknown ggml tensor type {0} for tensor {1}")]
    TensorType(u32, String),
    #[error("tensor {0} not found")]
    NoTensor(String),
    #[error("split GGUF: expected {expected} shards, found {found} next to {path}")]
    MissingShards { expected: u16, found: usize, path: PathBuf },
}

pub type Result<T> = std::result::Result<T, GgufError>;

/// A GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::U16(v) => v as u64,
            Value::U32(v) => v as u64,
            Value::U64(v) => v,
            Value::I8(v) if v >= 0 => v as u64,
            Value::I16(v) if v >= 0 => v as u64,
            Value::I32(v) if v >= 0 => v as u64,
            Value::I64(v) if v >= 0 => v as u64,
            Value::Bool(v) => v as u64,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => self.as_u64().map(|v| v != 0),
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// Worker threads of [`Gguf::populate_ahead`]; dropping it joins them.
pub struct PopulateHandle {
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for PopulateHandle {
    fn drop(&mut self) {
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// One tensor's location inside a (possibly split) GGUF.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: `dims[0]` is the fastest-moving (row length).
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Absolute byte offset inside its shard's mmap.
    pub offset: usize,
    pub shard: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn n_bytes(&self) -> usize {
        self.ty.bytes_for(self.n_elements())
    }
}

struct Shard {
    path: PathBuf,
    /// None when built from header bytes only (planning without the weights).
    mmap: Option<Mmap>,
    /// Built in memory by [`Gguf::add_owned_tensor`]: there is no file behind it, so dropping pages would lose data.
    owned: bool,
    /// Read-only handle for `fcntl(F_RDADVISE)` (macOS), opened on first use.
    #[cfg(target_os = "macos")]
    advise_file: std::sync::OnceLock<Option<std::fs::File>>,
}

/// An opened GGUF model (all shards).
pub struct Gguf {
    shards: Vec<Shard>,
    pub version: u32,
    pub metadata: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
}

impl std::fmt::Debug for Gguf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gguf")
            .field("shards", &self.shards.iter().map(|s| &s.path).collect::<Vec<_>>())
            .field("version", &self.version)
            .field("tensors", &self.tensors.len())
            .finish()
    }
}

impl Gguf {
    /// Open a GGUF. If it is shard 1 of a split, every sibling shard is opened too.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let first = parse_shard(path, 0)?;
        let split_count = first.metadata.get("split.count").and_then(Value::as_u64).unwrap_or(1) as u16;
        let mut parts = vec![first];
        if split_count > 1 {
            let siblings = split_siblings(path, split_count);
            if siblings.len() != split_count as usize {
                return Err(GgufError::MissingShards {
                    expected: split_count,
                    found: siblings.len(),
                    path: path.to_path_buf(),
                });
            }
            for (i, p) in siblings.iter().enumerate().skip(1) {
                parts.push(parse_shard(p, i)?);
            }
        }
        // A separate per-layer (n-gram / Engram) table GGUF holding only `per_layer_token_embd.weight`, given by
        // `TLLM_GGUF_EXTRA` or found next to a split model as `*engram*.gguf` / `*ngram*.gguf`, is appended as an
        // extra shard (llama.cpp does the same with extra `-m` paths) and replaces the model's own copy, if any.
        for extra in ple_only_extras(path) {
            let idx = parts.len();
            if let Ok(p) = parse_shard(&extra, idx) {
                if p.tensors.len() == 1 && p.tensors[0].name == "per_layer_token_embd.weight" {
                    for q in &mut parts {
                        q.tensors.retain(|t| t.name != "per_layer_token_embd.weight");
                    }
                    parts.push(p);
                    break;
                }
            }
        }
        let version = parts[0].version;
        let mut metadata = HashMap::new();
        let mut tensors = Vec::new();
        let mut shards = Vec::new();
        for (i, p) in parts.into_iter().enumerate() {
            if i == 0 {
                metadata = p.metadata;
            }
            tensors.extend(p.tensors);
            shards.push(p.shard);
        }
        let index = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Self { shards, version, metadata, tensors, index })
    }

    /// Build a weightless view from the header bytes of each shard (in order). Metadata
    /// and tensor shapes/types are available; `tensor_bytes` returns an error. Used to
    /// plan placement from a few MB of a remote file instead of downloading 60 GB.
    pub fn from_header_bytes(headers: &[(String, Vec<u8>)]) -> Result<Self> {
        let mut metadata = HashMap::new();
        let mut tensors = Vec::new();
        let mut shards = Vec::new();
        let mut version = 3;
        for (i, (name, buf)) in headers.iter().enumerate() {
            let p = PathBuf::from(name);
            let (v, md, mut ts, start) = parse_header(buf, &p)?;
            for t in &mut ts {
                t.offset += start;
                t.shard = i;
            }
            if i == 0 {
                metadata = md;
                version = v;
            }
            tensors.extend(ts);
            shards.push(Shard {
                path: p,
                mmap: None,
                owned: false,
                #[cfg(target_os = "macos")]
                advise_file: Default::default(),
            });
        }
        let index = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Self { shards, version, metadata, tensors, index })
    }

    /// An empty in-memory GGUF (metadata only; tensors are added with [`Gguf::add_owned_tensor`]). Used to present
    /// a Hugging Face checkpoint to the GGUF-name based loaders.
    pub fn new_in_memory(metadata: HashMap<String, Value>) -> Self {
        Self { shards: Vec::new(), version: 3, metadata, tensors: Vec::new(), index: HashMap::new() }
    }

    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Value::as_u64)
    }
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(Value::as_f64)
    }
    /// `<arch>.<key>` shorthand, e.g. `arch_u64("block_count")`.
    pub fn arch_key(&self, key: &str) -> Option<&Value> {
        let arch = self.architecture()?;
        self.get(&format!("{arch}.{key}"))
    }

    /// Register a tensor whose bytes live in memory instead of the file (an architecture fix-up such as splitting a
    /// fused projection into the per-purpose weights the engine loads by name). It gets its own read-only anonymous
    /// shard, so `tensor_bytes`, `shard_bytes` and every tensor-name lookup treat it like any file tensor.
    pub fn add_owned_tensor(&mut self, name: &str, dims: Vec<u64>, ty: GgmlType, data: &[u8]) -> Result<()> {
        let info = TensorInfo { name: name.to_string(), dims, ty, offset: 0, shard: self.shards.len() };
        if data.len() != info.n_bytes() {
            return Err(GgufError::Truncated(info.n_bytes()));
        }
        let mut m = memmap2::MmapMut::map_anon(data.len().max(1))
            .map_err(|source| GgufError::Io { path: PathBuf::from("<in-memory>"), source })?;
        m[..data.len()].copy_from_slice(data);
        let mmap = m.make_read_only().map_err(|source| GgufError::Io { path: PathBuf::from("<in-memory>"), source })?;
        self.shards.push(Shard {
            path: PathBuf::from("<in-memory>"),
            mmap: Some(mmap),
            owned: true,
            #[cfg(target_os = "macos")]
            advise_file: Default::default(),
        });
        self.index.insert(info.name.clone(), self.tensors.len());
        self.tensors.push(info);
        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i]).ok_or_else(|| GgufError::NoTensor(name.to_string()))
    }
    pub fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Borrow a tensor's raw (possibly quantized) bytes straight from the mmap.
    pub fn tensor_bytes(&self, t: &TensorInfo) -> Result<&[u8]> {
        let end = t.offset + t.n_bytes();
        let mmap = self.shards.get(t.shard).and_then(|s| s.mmap.as_ref()).ok_or(GgufError::Truncated(end))?;
        mmap.get(t.offset..end).ok_or(GgufError::Truncated(end))
    }

    /// Fault the given file ranges `(tensor, start, len)` into the page cache on `threads` worker threads
    /// (`MADV_POPULATE_READ`), in order and never more than `ahead` bytes in front of `consumed` (the cumulative
    /// bytes of `ranges` the caller has finished with; `usize::MAX` releases everything). A mapped file read
    /// one 16 KiB fault at a time is single-threaded and slow on filesystems without good fault-around (ZFS,
    /// network); populated ahead of the sequential upload it costs one parallel pass. Linux only (no-op
    /// elsewhere); the returned handle joins the workers.
    pub fn populate_ahead(
        self: &std::sync::Arc<Self>,
        ranges: &[(usize, usize, usize)],
        threads: usize,
        ahead: usize,
        consumed: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) -> PopulateHandle {
        use std::sync::atomic::{AtomicUsize, Ordering};
        const PIECE: usize = 64 << 20;
        // (shard, offset, len, bytes of `ranges` before this piece)
        let mut pieces: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut cum = 0usize;
        for &(ti, start, len) in ranges {
            let t = &self.tensors[ti];
            let mut done = 0usize;
            while done < len {
                let n = PIECE.min(len - done);
                pieces.push((t.shard, t.offset + start + done, n, cum + done));
                done += n;
            }
            cum += len;
        }
        let pieces = std::sync::Arc::new(pieces);
        let next = std::sync::Arc::new(AtomicUsize::new(0));
        let mut workers = Vec::new();
        #[cfg(target_os = "linux")]
        for _ in 0..threads.max(1) {
            let (g, pieces, next, consumed) = (self.clone(), pieces.clone(), next.clone(), consumed.clone());
            workers.push(std::thread::spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(shard, off, len, before)) = pieces.get(i) else { break };
                while before > consumed.load(Ordering::Relaxed).saturating_add(ahead) {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                let Some(mmap) = g.shards.get(shard).and_then(|s| s.mmap.as_ref()) else { continue };
                if g.shards[shard].owned || off + len > mmap.len() {
                    continue;
                }
                let page = 4096;
                let lo = off / page * page;
                let _ = mmap.advise_range(memmap2::Advice::PopulateRead, lo, (off + len - lo).min(mmap.len() - lo));
            }));
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (threads, ahead, &consumed, &next);
        PopulateHandle { workers }
    }

    /// Copy `dst.len()` bytes at byte `start` of tensor `t` into `dst` with a positioned read of the file, bypassing
    /// the mapping (large sequential reads are far faster than page faults on a cold cache or a copy-on-write
    /// filesystem, and they do not populate a second, mapped copy of the pages). Falls back to the mapping.
    pub fn read_into(&self, t: &TensorInfo, start: usize, dst: &mut [u8]) -> Result<()> {
        let end = t.offset + start + dst.len();
        let shard = self.shards.get(t.shard).ok_or(GgufError::Truncated(end))?;
        #[cfg(unix)]
        if !shard.owned {
            use std::os::unix::fs::FileExt;
            if let Ok(f) = std::fs::File::open(&shard.path) {
                if f.read_exact_at(dst, (t.offset + start) as u64).is_ok() {
                    return Ok(());
                }
            }
        }
        let mmap = shard.mmap.as_ref().ok_or(GgufError::Truncated(end))?;
        dst.copy_from_slice(mmap.get(t.offset + start..end).ok_or(GgufError::Truncated(end))?);
        Ok(())
    }

    /// The whole mmap of shard `i` (tensor `offset`s are relative to its start). The GPU backend wraps ranges
    /// of it in no-copy buffers (llama.cpp `ggml_backend_metal_buffer_from_ptr`).
    pub fn shard_bytes(&self, shard: usize) -> Option<&[u8]> {
        self.shards.get(shard).and_then(|s| s.mmap.as_deref())
    }

    /// Drop the resident pages of `len` bytes at `start` of shard `shard` (`madvise(DONTNEED)`): they were just
    /// copied to the GPU and a later CPU read simply faults them back in. No-op where unsupported.
    pub fn release_range(&self, shard: usize, start: usize, len: usize) {
        #[cfg(unix)]
        if let Some(mmap) = self.shards.get(shard).filter(|s| !s.owned).and_then(|s| s.mmap.as_ref()) {
            let page = 16 * 1024;
            let off = start.div_ceil(page) * page;
            let end = (start + len).min(mmap.len()) / page * page;
            if end > off {
                // SAFETY: a read-only file mapping; dropped pages are re-read from the file on the next access.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — read-only mmap, madvise DONTNEED, or F_RDADVISE on open model file
                let _ = unsafe { mmap.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, off, end - off) };
            }
        }
        #[cfg(not(unix))]
        let _ = (shard, start, len);
    }

    /// Ask the OS to start reading `len` bytes at `start` within tensor `t` from disk now
    /// (`madvise(WILLNEED)`), so a later copy of that range is one large read rather than a
    /// page fault per 16 KiB. No-op where unsupported.
    pub fn prefetch(&self, t: &TensorInfo, start: usize, len: usize) {
        #[cfg(unix)]
        if let Some(mmap) = self.shards.get(t.shard).and_then(|s| s.mmap.as_ref()) {
            let page = 16 * 1024;
            let off = (t.offset + start) / page * page;
            let end = (t.offset + start + len).min(mmap.len());
            if end > off {
                let _ = mmap.advise_range(memmap2::Advice::WillNeed, off, end - off);
                // macOS: an explicit read-ahead on the file (what Strata / llama.cpp rely on to stream experts
                // from the SSD) starts the I/O now; the madvise above only marks the pages.
                #[cfg(target_os = "macos")]
                if let Some(file) = self.shards[t.shard]
                    .advise_file
                    .get_or_init(|| std::fs::File::open(&self.shards[t.shard].path).ok())
                {
                    use std::os::fd::AsRawFd;
                    let mut rem = end - off;
                    let mut at = off;
                    while rem > 0 {
                        let n = rem.min(i32::MAX as usize / 2);
                        let ra = libc::radvisory { ra_offset: at as libc::off_t, ra_count: n as libc::c_int };
                        // SAFETY: plain fcntl on an open descriptor with a valid radvisory.
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — read-only mmap, madvise DONTNEED, or F_RDADVISE on open model file
                        unsafe { libc::fcntl(file.as_raw_fd(), libc::F_RDADVISE, &ra) };
                        at += n;
                        rem -= n;
                    }
                }
            }
        }
        #[cfg(not(unix))]
        let _ = (t, start, len);
    }

    /// Total bytes of tensor data, across shards.
    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.n_bytes() as u64).sum()
    }

    pub fn shard_paths(&self) -> Vec<&Path> {
        self.shards.iter().map(|s| s.path.as_path()).collect()
    }
}

struct ParsedShard {
    shard: Shard,
    version: u32,
    metadata: HashMap<String, Value>,
    tensors: Vec<TensorInfo>,
}

fn parse_shard(path: &Path, shard_idx: usize) -> Result<ParsedShard> {
    let io = |source| GgufError::Io { path: path.to_path_buf(), source };
    let file = File::open(path).map_err(io)?;
    // SAFETY: model files are treated as read-only for the lifetime of the server.
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — read-only mmap, madvise DONTNEED, or F_RDADVISE on open model file
    let mmap = unsafe { Mmap::map(&file) }.map_err(io)?;
    // Random advice, not `Sequential`/`Normal`: routed experts are re-read in random order, so
    // read-ahead wastes SSD bandwidth and sequential advice lets the kernel drop pages right behind the reader.
    #[cfg(unix)]
    {
        let _ = mmap.advise(memmap2::Advice::Random);
    }
    let (version, metadata, mut tensors, data_start) = parse_header(&mmap, path)?;
    for t in &mut tensors {
        t.offset += data_start;
        t.shard = shard_idx;
    }
    Ok(ParsedShard {
        shard: Shard {
            path: path.to_path_buf(),
            mmap: Some(mmap),
            owned: false,
            #[cfg(target_os = "macos")]
            advise_file: Default::default(),
        },
        version,
        metadata,
        tensors,
    })
}

/// Parse a GGUF header from bytes. Returns tensor offsets relative to the data section.
/// (version, metadata, tensors with data-relative offsets, data section start)
pub type Header = (u32, HashMap<String, Value>, Vec<TensorInfo>, usize);

pub fn parse_header(buf: &[u8], path: &Path) -> Result<Header> {
    let mut r = Reader { buf, pos: 0 };
    if r.bytes(4)? != b"GGUF" {
        return Err(GgufError::BadMagic(path.to_path_buf()));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(GgufError::Version(version));
    }
    let n_tensors = r.u64()? as usize;
    let n_kv = r.u64()? as usize;
    let mut metadata = HashMap::with_capacity(n_kv);
    for _ in 0..n_kv {
        let key = r.string()?;
        let ty = r.u32()?;
        let v = r.value(ty)?;
        metadata.insert(key, v);
    }
    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let nd = r.u32()? as usize;
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(r.u64()?);
        }
        let raw = r.u32()?;
        let ty = GgmlType::from_u32(raw).ok_or_else(|| GgufError::TensorType(raw, name.clone()))?;
        let offset = r.u64()? as usize;
        tensors.push(TensorInfo { name, dims, ty, offset, shard: 0 });
    }
    let align = metadata.get("general.alignment").and_then(Value::as_u64).unwrap_or(32) as usize;
    let data_start = r.pos.div_ceil(align) * align;
    Ok((version, metadata, tensors, data_start))
}

/// `foo-00001-of-00003.gguf` -> all three paths, if present.
/// Candidate per-layer-embedding-only GGUFs for the model at `path`: `TLLM_GGUF_EXTRA`, else (split models only) a
/// sibling whose name contains `engram` / `ngram`.
fn ple_only_extras(path: &Path) -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("TLLM_GGUF_EXTRA").filter(|s| !s.is_empty()) {
        return vec![PathBuf::from(p)];
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if !name.contains("-of-") {
        return vec![];
    }
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    let mut v: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
            n.ends_with(".gguf") && !n.contains("-of-") && (n.contains("engram") || n.contains("ngram"))
        })
        .collect();
    v.sort();
    v
}

fn split_siblings(path: &Path, count: u16) -> Vec<PathBuf> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else { return vec![] };
    let tail = format!("-of-{count:05}.gguf");
    let Some(stem_end) = name.find(&tail) else { return vec![] };
    // "<prefix>-NNNNN" precedes the tail.
    let Some(prefix) = name[..stem_end].rsplit_once('-').map(|(p, _)| p) else { return vec![] };
    let dir = path.parent().unwrap_or(Path::new("."));
    (1..=count).map(|i| dir.join(format!("{prefix}-{i:05}{tail}"))).filter(|p| p.exists()).collect()
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(GgufError::Truncated(self.pos))?;
        let s = self.buf.get(self.pos..end).ok_or(GgufError::Truncated(self.pos))?;
        self.pos = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.bytes(N)?.try_into().unwrap())
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.bytes(n)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.arr::<1>()?[0]),
            1 => Value::I8(self.arr::<1>()?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.arr()?)),
            3 => Value::I16(i16::from_le_bytes(self.arr()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.arr()?)),
            6 => Value::F32(f32::from_le_bytes(self.arr()?)),
            7 => Value::Bool(self.arr::<1>()?[0] != 0),
            8 => Value::String(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                // Guard against absurd lengths before allocating.
                if n > self.buf.len() {
                    return Err(GgufError::Truncated(self.pos));
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.arr()?)),
            12 => Value::F64(f64::from_le_bytes(self.arr()?)),
            t => return Err(GgufError::ValueType(t)),
        })
    }
}

/// Minimal GGUF writer, used by tests and by `tuerillm` tooling that emits small files.
pub mod write {
    use super::{GgmlType, Value};

    pub struct Builder {
        kv: Vec<(String, Value)>,
        tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
    }

    impl Default for Builder {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Builder {
        pub fn new() -> Self {
            Self { kv: vec![], tensors: vec![] }
        }
        pub fn kv(mut self, k: &str, v: Value) -> Self {
            self.kv.push((k.into(), v));
            self
        }
        pub fn tensor(mut self, name: &str, dims: &[u64], ty: GgmlType, data: Vec<u8>) -> Self {
            self.tensors.push((name.into(), dims.to_vec(), ty, data));
            self
        }
        pub fn build(self) -> Vec<u8> {
            let mut o = Vec::new();
            o.extend_from_slice(b"GGUF");
            o.extend_from_slice(&3u32.to_le_bytes());
            o.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            o.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
            for (k, v) in &self.kv {
                put_str(&mut o, k);
                put_val(&mut o, v, true);
            }
            let mut off = 0u64;
            for (name, dims, ty, data) in &self.tensors {
                put_str(&mut o, name);
                o.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for d in dims {
                    o.extend_from_slice(&d.to_le_bytes());
                }
                o.extend_from_slice(&ty.wire_id().to_le_bytes());
                o.extend_from_slice(&off.to_le_bytes());
                off += (data.len() as u64).div_ceil(32) * 32;
            }
            while o.len() % 32 != 0 {
                o.push(0);
            }
            for (_, _, _, data) in &self.tensors {
                o.extend_from_slice(data);
                while o.len() % 32 != 0 {
                    o.push(0);
                }
            }
            o
        }
    }

    fn put_str(o: &mut Vec<u8>, s: &str) {
        o.extend_from_slice(&(s.len() as u64).to_le_bytes());
        o.extend_from_slice(s.as_bytes());
    }

    fn type_id(v: &Value) -> u32 {
        match v {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::String(_) => 8,
            Value::Array(_) => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }

    fn put_val(o: &mut Vec<u8>, v: &Value, with_type: bool) {
        if with_type {
            o.extend_from_slice(&type_id(v).to_le_bytes());
        }
        match v {
            Value::U8(x) => o.push(*x),
            Value::I8(x) => o.push(*x as u8),
            Value::U16(x) => o.extend_from_slice(&x.to_le_bytes()),
            Value::I16(x) => o.extend_from_slice(&x.to_le_bytes()),
            Value::U32(x) => o.extend_from_slice(&x.to_le_bytes()),
            Value::I32(x) => o.extend_from_slice(&x.to_le_bytes()),
            Value::F32(x) => o.extend_from_slice(&x.to_le_bytes()),
            Value::Bool(x) => o.push(*x as u8),
            Value::String(s) => put_str(o, s),
            Value::U64(x) => o.extend_from_slice(&x.to_le_bytes()),
            Value::I64(x) => o.extend_from_slice(&x.to_le_bytes()),
            Value::F64(x) => o.extend_from_slice(&x.to_le_bytes()),
            Value::Array(a) => {
                let et = a.first().map(type_id).unwrap_or(4);
                o.extend_from_slice(&et.to_le_bytes());
                o.extend_from_slice(&(a.len() as u64).to_le_bytes());
                for x in a {
                    put_val(o, x, false);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_header_and_tensor() {
        let data: Vec<u8> = (0..64u8).collect();
        let bytes = write::Builder::new()
            .kv("general.architecture", Value::String("muse-glimmer".into()))
            .kv("muse-glimmer.block_count", Value::U32(52))
            .kv(
                "muse-glimmer.attention.sliding_window_pattern",
                Value::Array(vec![Value::Bool(true), Value::Bool(false)]),
            )
            .tensor("blk.0.attn_q.weight", &[32], GgmlType::F16, data[..64].to_vec())
            .build();
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.gguf");
        std::fs::write(&p, &bytes).unwrap();
        let g = Gguf::open(&p).unwrap();
        assert_eq!(g.architecture(), Some("muse-glimmer"));
        assert_eq!(g.arch_key("block_count").and_then(Value::as_u64), Some(52));
        let t = g.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(t.n_bytes(), 64);
        assert_eq!(g.tensor_bytes(t).unwrap(), &data[..]);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn split_sibling_names() {
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-split-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for i in 1..=2 {
            std::fs::write(dir.join(format!("M-UD-Q8_K_XL-{i:05}-of-00002.gguf")), b"x").unwrap();
        }
        let s = split_siblings(&dir.join("M-UD-Q8_K_XL-00001-of-00002.gguf"), 2);
        assert_eq!(s.len(), 2);
        std::fs::remove_dir_all(dir).ok();
    }

    /// Parse a real GGUF header: `TLLM_GGUF=/path/model.gguf cargo test -- --ignored`.
    /// A truncated download of just the first few MB is enough.
    #[test]
    #[ignore]
    fn real_header() {
        let p = std::env::var("TLLM_GGUF").expect("set TLLM_GGUF");
        let buf = std::fs::read(&p).unwrap();
        let (_, md, tensors, _) = parse_header(&buf, Path::new(&p)).unwrap();
        assert!(md.contains_key("general.architecture"));
        assert!(!tensors.is_empty());
    }
}
