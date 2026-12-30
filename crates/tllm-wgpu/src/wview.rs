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
