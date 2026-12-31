//! Weights as `(buffer, byte offset)` views, and the WGSL rewrite that lets every weight-reading kernel
//! start at a word offset inside its bound buffer.
//!
//! llama.cpp's Metal backend wraps the mmapped GGUF in a few no-copy `MTLBuffer`s and hands each kernel a
//! `(buffer, byte offset)` pair (`ggml_backend_metal_buffer_from_ptr`, `ggml_metal_get_buffer`). wgpu storage
//! bindings may only start at multiples of `min_storage_buffer_offset_alignment` (256 on Metal) while GGUF
//! tensors are 32-byte aligned, so a [`WeightView`] binds the buffer at the nearest aligned offset below the
//! tensor and carries the remainder (in `u32` words) as `w_off` in the kernel's uniform params. The kernel
//! adds `params.w_off` to every weight index (see [`patch_weight_wgsl`]).

use std::borrow::Cow;

/// Something a weight kernel can bind: a whole owned buffer (offset 0) or a [`WeightView`].
pub trait AsWeight {
    /// Binding for the weight storage slot.
    fn binding(&self) -> wgpu::BindingResource<'_>;
    /// `w_off` for the kernel params.
    fn w_off(&self) -> u32;
}

impl AsWeight for wgpu::Buffer {
    fn binding(&self) -> wgpu::BindingResource<'_> {
        self.as_entire_binding()
    }
    fn w_off(&self) -> u32 {
        0
    }
}

impl AsWeight for WeightView {
    fn binding(&self) -> wgpu::BindingResource<'_> {
        WeightView::binding(self)
    }
    fn w_off(&self) -> u32 {
        WeightView::w_off(self)
    }
}

/// A tensor (or a row/expert range of one) living at `off..off + len` inside `buf`.
#[derive(Clone)]
pub struct WeightView {
    pub(crate) buf: wgpu::Buffer,
    /// Byte offset of the data inside `buf` (multiple of 4).
    pub(crate) off: u64,
    /// Data length in bytes.
    pub(crate) len: u64,
    /// Device `min_storage_buffer_offset_alignment`.
    align: u64,
}

impl From<wgpu::Buffer> for WeightView {
    fn from(buf: wgpu::Buffer) -> Self {
        Self::whole(buf)
    }
}

impl WeightView {
    /// A buffer that holds exactly this weight from byte 0 (the owned-copy path; `w_off` is 0).
    pub(crate) fn whole(buf: wgpu::Buffer) -> Self {
        let len = buf.size();
        Self { buf, off: 0, len, align: 256 }
    }

    pub(crate) fn at(buf: wgpu::Buffer, off: u64, len: u64, align: u64) -> Self {
        debug_assert!(off.is_multiple_of(4) && align.is_power_of_two());
        Self { buf, off, len, align }
    }

    fn aligned_off(&self) -> u64 {
        self.off / self.align * self.align
    }

    /// `u32` words between the bound start and the data (`w_off` in the kernel params).
    pub(crate) fn w_off(&self) -> u32 {
        ((self.off - self.aligned_off()) / 4) as u32
    }

    /// Bytes a binding of this view spans (remainder + data, 4-padded, clamped to the buffer).
    pub(crate) fn bind_len(&self) -> u64 {
        let want = (self.off - self.aligned_off() + self.len).div_ceil(4) * 4;
        want.min(self.buf.size() - self.aligned_off())
    }

    pub(crate) fn binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buf,
            offset: self.aligned_off(),
            size: std::num::NonZeroU64::new(self.bind_len().max(4)),
        })
    }
}

/// Index of the matching `]` for the `[` at `open`.
fn matching_bracket(b: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (i, &c) in b.iter().enumerate().skip(open) {
        match c {
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Rewrite one weight-reading kernel so it starts `params.w_off` words into its weight binding:
/// `w_u32[i]` becomes `w_u32[params.w_off + (i)]` (`w[i]` for F32 weights, `w4[i]` with `w_off >> 2` for the
/// `vec4` F32 GEMM), and `w_off` is added to `struct Params` (replacing a `_p1` pad word when there is one,
/// so MoE param blocks keep their size). Shaders that are not weight kernels (by pipeline label) are
/// returned unchanged.
pub(crate) fn patch_weight_wgsl<'a>(label: &str, src: &'a str) -> Cow<'a, str> {
    let patched = patch_weight_offset(label, src);
    match hoist_tables(&patched) {
        Some(h) => Cow::Owned(h),
        None => patched,
    }
}

/// Move the large `var<private> NAME: array<u32, N> = array<u32, N>(...)` lookup tables the i-quant kernels embed
/// (codebook grids, sign tables) into `var<workgroup>` arrays that the workgroup fills once at entry.
///
/// A private/const array that is indexed dynamically lives in per-thread local memory and is re-materialised for
/// every thread (a 4 KiB `IQ2_S` grid is 1024 loads+stores per thread, more traffic than the weights themselves:
/// measured 25-50x slower than the memory roofline on an RTX 4090 D). A workgroup table is initialised from
/// immediates, `N / threads` stores per thread, then read from shared memory. The fill is a `switch` on the thread
/// index so no table is ever indexed dynamically in the constant domain. Returns `None` (kernel unchanged) when
/// there is no such table or the module shape is not the expected single-entry one.
pub(crate) fn hoist_tables(src: &str) -> Option<String> {
    const DECL: &str = "var<private> ";
    if !src.contains(DECL) || src.matches("@compute").count() != 1 {
        return None;
    }
    // Threads per workgroup.
    let wg = src.find("@workgroup_size(")?;
    let wg_args = &src[wg + "@workgroup_size(".len()..];
    let wg_args = &wg_args[..wg_args.find(')')?];
    let threads: u32 =
        wg_args.split(',').map(|v| v.trim().parse::<u32>().ok()).collect::<Option<Vec<_>>>()?.iter().product();
    if threads == 0 || threads > 1024 {
        return None;
    }

    // Extract the tables.
    let mut tables: Vec<(String, Vec<u32>)> = Vec::new();
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(p) = rest.find(DECL) {
        let after = &rest[p + DECL.len()..];
        let is_table = after.find(": array<u32,").is_some_and(|c| {
            !after[..c].contains([' ', ';', '\n']) && after[c..].find('=').is_some_and(|e| after[c..c + e].len() < 24)
        });
        if !is_table {
            out.push_str(&rest[..p + DECL.len()]);
            rest = after;
            continue;
        }
        let colon = after.find(':')?;
        let name = after[..colon].trim().to_string();
        let open = after.find("= array<u32,")?;
        let open = open + after[open..].find('(')?;
        let end = open + after[open..].find(");")?;
        let vals: Option<Vec<u32>> = after[open + 1..end]
            .split(',')
            .map(|t| t.trim())
            .filter(|t| !t.is_empty())
            .map(|t| u32::from_str_radix(t.strip_prefix("0x")?.strip_suffix('u')?, 16).ok())
            .collect();
        let vals = vals?;
        out.push_str(&rest[..p]);
        out.push_str(&format!("var<workgroup> {name}: array<u32, {}>;", vals.len()));
        tables.push((name, vals));
        rest = &after[end + 2..];
    }
    if tables.is_empty() {
        return None;
    }
    out.push_str(rest);

    // The initialiser function.
    let mut init = String::from("\nfn tbl_init(t: u32) {\n    switch (t) {\n");
    for t in 0..threads {
        let mut body = String::new();
        for (name, vals) in &tables {
            let mut i = t as usize;
            while i < vals.len() {
                body.push_str(&format!(" {name}[{i}] = 0x{:08x}u;", vals[i]));
                i += threads as usize;
            }
        }
        if !body.is_empty() {
            init.push_str(&format!("        case {t}u: {{{body} }}\n"));
        }
    }
    init.push_str("        default: {}\n    }\n}\n");

    // Call it at the top of `main`, before any early return (the barrier must be reached uniformly).
    let f = out.find("fn main(")?;
    let params_open = f + "fn main(".len();
    let mut depth = 1usize;
    let mut params_close = None;
    for (i, ch) in out[params_open..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    params_close = Some(params_open + i);
                    break;
                }
            }
            _ => {}
        }
    }
    let params_close = params_close?;
    let params = &out[params_open..params_close];
    let (idx_name, params_fixed) = match params.find("@builtin(local_invocation_index)") {
        Some(b) => {
            let tail = &params[b + "@builtin(local_invocation_index)".len()..];
            let name: String = tail.trim_start().chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            (name, params.to_string())
        }
        None => {
            let trimmed = params.trim_end();
            let sep = if trimmed.ends_with(',') { "" } else { "," };
            ("tbl_lidx".to_string(), format!("{trimmed}{sep}\n    @builtin(local_invocation_index) tbl_lidx: u32,\n"))
        }
    };
    let body_open = params_close + out[params_close..].find('{')?;
    let mut res = String::with_capacity(out.len() + init.len() + 64);
    res.push_str(&out[..params_open]);
    res.push_str(&params_fixed);
    res.push_str(&out[params_close..=body_open]);
    res.push_str(&format!("\n    tbl_init({idx_name});\n    workgroupBarrier();"));
    res.push_str(&out[body_open + 1..]);
    res.push_str(&init);
    Some(res)
}

fn patch_weight_offset<'a>(label: &str, src: &'a str) -> Cow<'a, str> {
    let is_weight_kernel =
        label.starts_with("matvec_") || label.starts_with("gemm_") || label.starts_with("mul_mat_id_");
    if !is_weight_kernel || src.contains("params.w_off") {
        return Cow::Borrowed(src);
    }
    let Some(sp) = src.find("struct Params") else { return Cow::Borrowed(src) };
    let Some(close) = src[sp..].find("};").map(|i| i + sp) else { return Cow::Borrowed(src) };
    let body = &src[sp..close];
    let head = if let Some(p) = body.find("_p1: u32") {
        format!("{}w_off: u32{}", &src[..sp + p], &src[sp + p + "_p1: u32".len()..close])
    } else {
        format!("{}    w_off: u32,\n", &src[..close])
    };
    let src = format!("{head}{}", &src[close..]);

    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len() + 512);
    let mut i = 0usize;
    while i < bytes.len() {
        let rest = &src[i..];
        let prev_ident = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        let hit = if prev_ident {
            None
        } else if rest.starts_with("w_u32[") {
            Some(("w_u32[", "params.w_off"))
        } else if rest.starts_with("w4[") {
            Some(("w4[", "(params.w_off >> 2u)"))
        } else if rest.starts_with("w[") {
            Some(("w[", "params.w_off"))
        } else {
            None
        };
        if let Some((name, off)) = hit {
            let open = i + name.len() - 1;
            if let Some(end) = matching_bracket(bytes, open) {
                out.push_str(name);
                out.push_str(off);
                out.push_str(" + (");
                out.push_str(&src[open + 1..end]);
                out.push_str(")]");
                i = end + 1;
                continue;
            }
        }
        let ch = rest.chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_weight_indexing_and_params() {
        let src = "struct Params {\n    n: u32,\n};\nfn f(i: u32) -> u32 { return w_u32[i >> 2u] + other_w_u32[1u] + w_u32[a[b]]; }";
        let p = patch_weight_wgsl("matvec_x", src);
        assert!(p.contains("w_off: u32,"));
        assert!(p.contains("w_u32[params.w_off + (i >> 2u)]"));
        assert!(p.contains("other_w_u32[1u]"));
        assert!(p.contains("w_u32[params.w_off + (a[b])]"));
        let m = patch_weight_wgsl("mul_mat_id_x", "struct Params {\n    n: u32,\n    _p1: u32,\n    _p2: u32,\n};");
        assert!(m.contains("w_off: u32,\n    _p2"));
        assert!(matches!(patch_weight_wgsl("rms_norm", src), Cow::Borrowed(_)));
    }
}
