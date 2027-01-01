//! Absorbed multi-head latent attention (MLA) over a **paged latent KV pool** - the vLLM / llama.cpp layout - as a
//! reusable module (Ling-3.2-Air / 3.3-flash today; GLM-5.x, DeepSeek-V4.1 and Mistral-Large-4 share the cache and the
//! absorbed-attention kernels).
//!
//! Per token the pool stores ONE row `[rms_norm(kv_latent) (kv_lora) | rope(k_pe) (rope)]` shared by every head, in
//! `f16`, in fixed-size blocks (`[n_blocks, block_size, kv_lora + rope]`); a sequence owns a list of block ids. Decode
//! reads the row once per head from L2, the cache is ~(576 * 2 B) per token and layer regardless of the head count.
//!
//! Attention itself is `softmax(q_abs . row) . latent` with `q_abs = [k_b . q_nope | rope(q_pe)]`; the latent context is
//! expanded per head by `v_b` (and optionally multiplied by a per-head sigmoid gate, Ling's `attn_gate`).
//! Kernels: `tllm-kernels/src/kernels/ling_k.rs` (`mla_*`).

use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

/// Shape of one absorbed-MLA layer family.
#[derive(Debug, Clone, Copy)]
pub struct MlaDims {
    pub n_heads: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_dim: usize,
}

impl MlaDims {
    /// Floats per cached row (`latent | k_pe`).
    pub fn row(&self) -> usize {
        self.kv_lora + self.qk_rope
    }

    /// Per-head query width (`nope | pe`).
    pub fn q_head(&self) -> usize {
        self.qk_nope + self.qk_rope
    }

    /// The attention kernels support `kv_lora == 512` with either `qk_rope == 64` (DeepSeek / Kimi / Ling / Hy4.1)
    /// or `qk_rope == 0` NoPE (GLM-5.3-Flash), any 4-aligned `qk_nope`, and any `v_dim`.
    pub fn kernel_supported(&self) -> bool {
        self.kv_lora == 512
            && (self.qk_rope == 64 || self.qk_rope == 0)
            && self.qk_nope > 0
            && self.qk_nope.is_multiple_of(4)
            && self.v_dim > 0
    }

    /// Whether the inline-PTX `bf16` absorbed-MLA projection kernels (`ld.global.cs.v4.u32`) support these dims.
    /// `qk_nope` and `kv_lora` must be multiples of 8 so every row of `CudaSlice<u16>` is 16-byte aligned.
    pub fn bf16_supported(&self) -> bool {
        self.kernel_supported() && self.qk_nope.is_multiple_of(8) && self.kv_lora.is_multiple_of(8)
    }
}

/// Paged latent pool of one MLA layer: `[n_blocks, block_size, row]` `f16` (stored as `u16`).
pub struct MlaPool {
    pub data: CudaSlice<u16>,
    pub n_blocks: usize,
    pub block_size: usize,
    pub row: usize,
}

impl MlaPool {
    pub fn new(s: &Arc<CudaStream>, n_blocks: usize, block_size: usize, row: usize) -> Result<Self> {
        let data = s.alloc_zeros::<u16>(n_blocks * block_size * row)?;
        Ok(Self { data, n_blocks, block_size, row })
    }

    pub fn bytes_per_block(block_size: usize, row: usize) -> usize {
        block_size * row * 2
    }
}

/// Free list of pool block ids, shared by every layer (all layers of a family use identical block ids).
pub struct BlockAllocator {
    free: Vec<u32>,
    pub total: usize,
}

impl BlockAllocator {
    pub fn new(n_blocks: usize) -> Self {
        Self { free: (0..n_blocks as u32).rev().collect(), total: n_blocks }
    }

    pub fn free_blocks(&self) -> usize {
        self.free.len()
    }

    /// Grow `table` to cover `tokens` tokens.
    pub fn ensure(&mut self, table: &mut Vec<u32>, tokens: usize, block_size: usize) -> Result<()> {
        let need = tokens.div_ceil(block_size);
        anyhow::ensure!(
            need.saturating_sub(table.len()) <= self.free.len(),
            "MLA latent KV pool exhausted (raise the KV budget or lower concurrency)"
        );
        while table.len() < need {
            table.push(
                self.free.pop().context("MLA latent KV pool exhausted (raise the KV budget or lower concurrency)")?,
            );
        }
        Ok(())
    }

    pub fn release(&mut self, table: &mut Vec<u32>) {
        self.free.extend(table.drain(..).rev());
    }
}

/// The four absorbed-MLA kernels.
/// Rows from which the batched prefill MLA kernels are used.
const PREFILL_ROWS: u32 = 16;

/// Inline PTX kernels for `bf16` absorbed-MLA projections (`mla_qabs_bf16` and `mla_vb_bf16`).
///
/// Uses `ld.global.cs.v4.u32` (8 `bf16` weights per 16-byte streaming load) and exact bit-level `bf16 -> f32`
/// expansion (`shl.b32 16` for low half, `and.b32 0xffff0000` for high half).
/// - `mla_qabs_bf16`: grid `(rows, nh, gz)`, block `256` (8 warps, warp per `lat` output row; `gz` splits `lat`
///   across `ctaid.z` with zero atomics, only `ctaid.z == 0` writes the RoPE tail).
///   Fast path caches `q[row, h, 0..nope]` in registers when `nope <= 256` (`128`, `192`, `256`).
///   Handles `rot == 0`, `rot == 64` (and any even `rot`), and any `nope % 8 == 0`.
/// - `mla_vb_bf16`: grid `(rows, nh, gz)`, block `256` (8 warps, warp per `vd` output row; `gz` splits `vd`
///   across `ctaid.z` with zero atomics).
///   Fast path caches `ctx[row, h, 0..512]` in registers when `lat == 512`.
///   Handles any `lat % 8 == 0` and any `vd > 0`, multiplying by `sigmoid(gate[row, h])`.
pub const MLA_BF16_PTX: &str = r#"
.version 7.0
.target sm_75
.address_size 64

.visible .entry mla_qabs_bf16(
	.param .u64 p_qv,
	.param .u64 p_q,
	.param .u64 p_kb,
	.param .u64 p_rope,
	.param .u32 p_nh,
	.param .u32 p_lat,
	.param .u32 p_nope,
	.param .u32 p_rot
)
{
	.reg .pred %p<6>;
	.reg .b32 %r<24>;
	.reg .b64 %rd<20>;
	.reg .f32 %f<28>;

	ld.param.u64 %rd0, [p_qv];
	ld.param.u64 %rd1, [p_q];
	ld.param.u64 %rd2, [p_kb];
	ld.param.u64 %rd3, [p_rope];
	cvta.to.global.u64 %rd0, %rd0;
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;

	ld.param.u32 %r0, [p_nh];
	ld.param.u32 %r1, [p_lat];
	ld.param.u32 %r2, [p_nope];
	ld.param.u32 %r3, [p_rot];

	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ctaid.y;
	mov.u32 %r6, %tid.x;
	and.b32 %r7, %r6, 31;
	shr.u32 %r8, %r6, 5;
	mov.u32 %r23, %ctaid.z;
	mad.lo.u32 %r8, %r23, 8, %r8;
	mov.u32 %r23, %nctaid.z;
	shl.b32 %r23, %r23, 3;
	setp.eq.u32 %p0, %r7, 0;

	mad.lo.u32 %r9, %r4, %r0, %r5;
	add.u32 %r10, %r2, %r3;
	add.u32 %r11, %r1, %r3;

	mul.wide.u32 %rd4, %r9, %r10;
	shl.b64 %rd4, %rd4, 2;
	add.u64 %rd5, %rd1, %rd4;

	mul.wide.u32 %rd6, %r9, %r11;
	shl.b64 %rd6, %rd6, 2;
	add.u64 %rd7, %rd0, %rd6;

	mul.wide.u32 %rd8, %r1, %r2;
	cvt.u64.u32 %rd9, %r5;
	mul.lo.u64 %rd8, %rd8, %rd9;
	shl.b64 %rd8, %rd8, 1;
	add.u64 %rd10, %rd2, %rd8;

	mul.wide.u32 %rd11, %r8, %r2;
	shl.b64 %rd11, %rd11, 1;
	add.u64 %rd11, %rd10, %rd11;

	mul.wide.u32 %rd12, %r2, %r23;
	shl.b64 %rd12, %rd12, 1;
	mul.wide.u32 %rd13, %r8, 4;
	add.u64 %rd13, %rd7, %rd13;

	shl.b32 %r12, %r7, 3;
	setp.le.u32 %p1, %r2, 256;
	@!%p1 bra QABS_GEN_START;

	// Fast path: nope <= 256 (128, 192, 256) - cache q[lane*8..+8] once in registers
	setp.lt.u32 %p2, %r12, %r2;
	setp.lt.u32 %p3, %r8, %r1;
	@!%p3 bra QABS_ROPE;

	@%p2 mul.wide.u32 %rd14, %r12, 4;
	@%p2 add.u64 %rd14, %rd5, %rd14;
	@%p2 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd14];
	@%p2 ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd14+16];

	mul.wide.u32 %rd15, %r12, 2;
	add.u64 %rd15, %rd11, %rd15;
	mov.u32 %r13, %r8;

QABS_FAST_O:
	mov.f32 %f8, 0f00000000;
	@%p2 ld.global.cs.v4.u32 {%r14, %r15, %r16, %r17}, [%rd15];

	@%p2 shl.b32 %r18, %r14, 16;
	@%p2 and.b32 %r19, %r14, 0xffff0000;
	@%p2 mov.b32 %f9, %r18;
	@%p2 mov.b32 %f10, %r19;
	@%p2 fma.rn.f32 %f8, %f9, %f0, %f8;
	@%p2 fma.rn.f32 %f8, %f10, %f1, %f8;

	@%p2 shl.b32 %r18, %r15, 16;
	@%p2 and.b32 %r19, %r15, 0xffff0000;
	@%p2 mov.b32 %f9, %r18;
	@%p2 mov.b32 %f10, %r19;
	@%p2 fma.rn.f32 %f8, %f9, %f2, %f8;
	@%p2 fma.rn.f32 %f8, %f10, %f3, %f8;

	@%p2 shl.b32 %r18, %r16, 16;
	@%p2 and.b32 %r19, %r16, 0xffff0000;
	@%p2 mov.b32 %f9, %r18;
	@%p2 mov.b32 %f10, %r19;
	@%p2 fma.rn.f32 %f8, %f9, %f4, %f8;
	@%p2 fma.rn.f32 %f8, %f10, %f5, %f8;

	@%p2 shl.b32 %r18, %r17, 16;
	@%p2 and.b32 %r19, %r17, 0xffff0000;
	@%p2 mov.b32 %f9, %r18;
	@%p2 mov.b32 %f10, %r19;
	@%p2 fma.rn.f32 %f8, %f9, %f6, %f8;
	@%p2 fma.rn.f32 %f8, %f10, %f7, %f8;

	shfl.sync.bfly.b32 %f11, %f8, 16, 31, 0xffffffff;
	add.f32 %f8, %f8, %f11;
	shfl.sync.bfly.b32 %f11, %f8, 8, 31, 0xffffffff;
	add.f32 %f8, %f8, %f11;
	shfl.sync.bfly.b32 %f11, %f8, 4, 31, 0xffffffff;
	add.f32 %f8, %f8, %f11;
	shfl.sync.bfly.b32 %f11, %f8, 2, 31, 0xffffffff;
	add.f32 %f8, %f8, %f11;
	shfl.sync.bfly.b32 %f11, %f8, 1, 31, 0xffffffff;
	add.f32 %f8, %f8, %f11;

	@%p0 st.global.f32 [%rd13], %f8;

	add.u64 %rd15, %rd15, %rd12;
	mad.wide.u32 %rd13, %r23, 4, %rd13;
	add.u32 %r13, %r13, %r23;
	setp.lt.u32 %p3, %r13, %r1;
	@%p3 bra QABS_FAST_O;
	bra QABS_ROPE;

QABS_GEN_START:
	mov.u32 %r13, %r8;
	setp.lt.u32 %p3, %r13, %r1;
	@!%p3 bra QABS_ROPE;

QABS_GEN_O:
	mov.f32 %f8, 0f00000000;
	mov.u32 %r20, %r12;
	mul.wide.u32 %rd14, %r12, 4;
	add.u64 %rd14, %rd5, %rd14;
	mul.wide.u32 %rd15, %r12, 2;
	add.u64 %rd15, %rd11, %rd15;
	setp.lt.u32 %p4, %r20, %r2;
	@!%p4 bra QABS_GEN_RED;

QABS_GEN_I:
	ld.global.cs.v4.u32 {%r14, %r15, %r16, %r17}, [%rd15];
	ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd14];
	ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd14+16];

	shl.b32 %r18, %r14, 16;
	and.b32 %r19, %r14, 0xffff0000;
	mov.b32 %f9, %r18;
	mov.b32 %f10, %r19;
	fma.rn.f32 %f8, %f9, %f0, %f8;
	fma.rn.f32 %f8, %f10, %f1, %f8;

	shl.b32 %r18, %r15, 16;
	and.b32 %r19, %r15, 0xffff0000;
	mov.b32 %f9, %r18;
	mov.b32 %f10, %r19;
	fma.rn.f32 %f8, %f9, %f2, %f8;
	fma.rn.f32 %f8, %f10, %f3, %f8;

	shl.b32 %r18, %r16, 16;
	and.b32 %r19, %r16, 0xffff0000;
	mov.b32 %f9, %r18;
	mov.b32 %f10, %r19;
	fma.rn.f32 %f8, %f9, %f4, %f8;
	fma.rn.f32 %f8, %f10, %f5, %f8;

	shl.b32 %r18, %r17, 16;
	and.b32 %r19, %r17, 0xffff0000;
	mov.b32 %f9, %r18;
	mov.b32 %f10, %r19;
	fma.rn.f32 %f8, %f9, %f6, %f8;
	fma.rn.f32 %f8, %f10, %f7, %f8;

	add.u64 %rd15, %rd15, 512;
	add.u64 %rd14, %rd14, 1024;
	add.u32 %r20, %r20, 256;
	setp.lt.u32 %p4, %r20, %r2;
	@%p4 bra QABS_GEN_I;

QABS_GEN_RED:
	shfl.sync.bfly.b32 %f11, %f8, 16, 31, 0xffffffff;
	add.f32 %f8, %f8, %f11;
	shfl.sync.bfly.b32 %f11, %f8, 8, 31, 0xffffffff;
	add.f32 %f8, %f8, %f11;
	shfl.sync.bfly.b32 %f11, %f8, 4, 31, 0xffffffff;
	add.f32 %f8, %f8, %f11;
	shfl.sync.bfly.b32 %f11, %f8, 2, 31, 0xffffffff;
	add.f32 %f8, %f8, %f11;
	shfl.sync.bfly.b32 %f11, %f8, 1, 31, 0xffffffff;
	add.f32 %f8, %f8, %f11;

	@%p0 st.global.f32 [%rd13], %f8;

	add.u64 %rd11, %rd11, %rd12;
	mad.wide.u32 %rd13, %r23, 4, %rd13;
	add.u32 %r13, %r13, %r23;
	setp.lt.u32 %p3, %r13, %r1;
	@%p3 bra QABS_GEN_O;

QABS_ROPE:
	mov.u32 %r22, %ctaid.z;
	setp.eq.u32 %p5, %r22, 0;
	@!%p5 bra QABS_DONE;
	shr.u32 %r21, %r3, 1;
	setp.lt.u32 %p5, %r6, %r21;
	@!%p5 bra QABS_DONE;

	mul.wide.u32 %rd16, %r4, %r3;
	shl.b64 %rd16, %rd16, 2;
	add.u64 %rd16, %rd3, %rd16;

	mul.wide.u32 %rd17, %r2, 4;
	add.u64 %rd17, %rd5, %rd17;

	mul.wide.u32 %rd18, %r1, 4;
	add.u64 %rd18, %rd7, %rd18;

	mul.wide.u32 %rd19, %r21, 4;
	mov.u32 %r22, %r6;

QABS_ROPE_LOOP:
	mul.wide.u32 %rd14, %r22, 4;
	add.u64 %rd15, %rd17, %rd14;
	ld.global.nc.f32 %f12, [%rd15];
	add.u64 %rd15, %rd15, %rd19;
	ld.global.nc.f32 %f13, [%rd15];

	add.u64 %rd15, %rd16, %rd14;
	ld.global.nc.f32 %f14, [%rd15];
	add.u64 %rd15, %rd15, %rd19;
	ld.global.nc.f32 %f15, [%rd15];

	mul.f32 %f16, %f13, %f15;
	neg.f32 %f16, %f16;
	fma.rn.f32 %f17, %f12, %f14, %f16;

	mul.f32 %f18, %f13, %f14;
	fma.rn.f32 %f19, %f12, %f15, %f18;

	add.u64 %rd15, %rd18, %rd14;
	st.global.f32 [%rd15], %f17;
	add.u64 %rd15, %rd15, %rd19;
	st.global.f32 [%rd15], %f19;

	add.u32 %r22, %r22, 256;
	setp.lt.u32 %p5, %r22, %r21;
	@%p5 bra QABS_ROPE_LOOP;

QABS_DONE:
	ret;
}

.visible .entry mla_vb_bf16(
	.param .u64 p_out,
	.param .u64 p_ctx,
	.param .u64 p_vb,
	.param .u64 p_gate,
	.param .u32 p_nh,
	.param .u32 p_lat,
	.param .u32 p_vd
)
{
	.reg .pred %p<5>;
	.reg .b32 %r<22>;
	.reg .b64 %rd<16>;
	.reg .f32 %f<32>;

	ld.param.u64 %rd0, [p_out];
	ld.param.u64 %rd1, [p_ctx];
	ld.param.u64 %rd2, [p_vb];
	ld.param.u64 %rd3, [p_gate];
	cvta.to.global.u64 %rd0, %rd0;
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;

	ld.param.u32 %r0, [p_nh];
	ld.param.u32 %r1, [p_lat];
	ld.param.u32 %r2, [p_vd];

	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ctaid.y;
	mov.u32 %r5, %tid.x;
	and.b32 %r6, %r5, 31;
	shr.u32 %r7, %r5, 5;
	mov.u32 %r18, %ctaid.z;
	mad.lo.u32 %r7, %r18, 8, %r7;
	mov.u32 %r18, %nctaid.z;
	shl.b32 %r18, %r18, 3;
	setp.eq.u32 %p0, %r6, 0;
	setp.lt.u32 %p1, %r7, %r2;
	@!%p1 bra VB_DONE;

	mad.lo.u32 %r8, %r3, %r0, %r4;

	// g = sigmoid(gate[row * nh + h])
	mul.wide.u32 %rd4, %r8, 4;
	add.u64 %rd4, %rd3, %rd4;
	ld.global.nc.f32 %f20, [%rd4];
	mov.f32 %f21, 0fC2B00000;
	mov.f32 %f22, 0f42B00000;
	mov.f32 %f23, 0fBFB8AA3B;
	mov.f32 %f24, 0f3F800000;
	max.f32 %f20, %f20, %f21;
	min.f32 %f20, %f20, %f22;
	mul.f32 %f20, %f20, %f23;
	ex2.approx.f32 %f20, %f20;
	add.f32 %f20, %f20, %f24;
	rcp.approx.f32 %f20, %f20;

	mul.wide.u32 %rd5, %r8, %r1;
	shl.b64 %rd5, %rd5, 2;
	add.u64 %rd5, %rd1, %rd5;

	mul.wide.u32 %rd6, %r8, %r2;
	shl.b64 %rd6, %rd6, 2;
	add.u64 %rd6, %rd0, %rd6;
	mul.wide.u32 %rd7, %r7, 4;
	add.u64 %rd6, %rd6, %rd7;

	mul.wide.u32 %rd8, %r2, %r1;
	cvt.u64.u32 %rd9, %r4;
	mul.lo.u64 %rd8, %rd8, %rd9;
	shl.b64 %rd8, %rd8, 1;
	add.u64 %rd10, %rd2, %rd8;

	mul.wide.u32 %rd11, %r7, %r1;
	shl.b64 %rd11, %rd11, 1;
	add.u64 %rd11, %rd10, %rd11;

	shl.b32 %r9, %r6, 3;

	setp.eq.u32 %p2, %r1, 512;
	@!%p2 bra VB_GEN_START;

	// Fast path: lat == 512 - cache all 16 ctx values (2 chunks of 8) per lane in registers
	mul.wide.u32 %rd13, %r9, 4;
	add.u64 %rd13, %rd5, %rd13;
	ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd13];
	ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd13+16];
	ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd13+1024];
	ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd13+1040];

	mul.wide.u32 %rd14, %r9, 2;
	add.u64 %rd14, %rd11, %rd14;
	mov.u32 %r10, %r7;

VB_FAST_D:
	mov.f32 %f16, 0f00000000;

	ld.global.cs.v4.u32 {%r11, %r12, %r13, %r14}, [%rd14];
	shl.b32 %r15, %r11, 16;
	and.b32 %r16, %r11, 0xffff0000;
	mov.b32 %f17, %r15;
	mov.b32 %f18, %r16;
	fma.rn.f32 %f16, %f17, %f0, %f16;
	fma.rn.f32 %f16, %f18, %f1, %f16;

	shl.b32 %r15, %r12, 16;
	and.b32 %r16, %r12, 0xffff0000;
	mov.b32 %f17, %r15;
	mov.b32 %f18, %r16;
	fma.rn.f32 %f16, %f17, %f2, %f16;
	fma.rn.f32 %f16, %f18, %f3, %f16;

	shl.b32 %r15, %r13, 16;
	and.b32 %r16, %r13, 0xffff0000;
	mov.b32 %f17, %r15;
	mov.b32 %f18, %r16;
	fma.rn.f32 %f16, %f17, %f4, %f16;
	fma.rn.f32 %f16, %f18, %f5, %f16;

	shl.b32 %r15, %r14, 16;
	and.b32 %r16, %r14, 0xffff0000;
	mov.b32 %f17, %r15;
	mov.b32 %f18, %r16;
	fma.rn.f32 %f16, %f17, %f6, %f16;
	fma.rn.f32 %f16, %f18, %f7, %f16;

	ld.global.cs.v4.u32 {%r11, %r12, %r13, %r14}, [%rd14+512];
	shl.b32 %r15, %r11, 16;
	and.b32 %r16, %r11, 0xffff0000;
	mov.b32 %f17, %r15;
	mov.b32 %f18, %r16;
	fma.rn.f32 %f16, %f17, %f8, %f16;
	fma.rn.f32 %f16, %f18, %f9, %f16;

	shl.b32 %r15, %r12, 16;
	and.b32 %r16, %r12, 0xffff0000;
	mov.b32 %f17, %r15;
	mov.b32 %f18, %r16;
	fma.rn.f32 %f16, %f17, %f10, %f16;
	fma.rn.f32 %f16, %f18, %f11, %f16;

	shl.b32 %r15, %r13, 16;
	and.b32 %r16, %r13, 0xffff0000;
	mov.b32 %f17, %r15;
	mov.b32 %f18, %r16;
	fma.rn.f32 %f16, %f17, %f12, %f16;
	fma.rn.f32 %f16, %f18, %f13, %f16;

	shl.b32 %r15, %r14, 16;
	and.b32 %r16, %r14, 0xffff0000;
	mov.b32 %f17, %r15;
	mov.b32 %f18, %r16;
	fma.rn.f32 %f16, %f17, %f14, %f16;
	fma.rn.f32 %f16, %f18, %f15, %f16;

	shfl.sync.bfly.b32 %f19, %f16, 16, 31, 0xffffffff;
	add.f32 %f16, %f16, %f19;
	shfl.sync.bfly.b32 %f19, %f16, 8, 31, 0xffffffff;
	add.f32 %f16, %f16, %f19;
	shfl.sync.bfly.b32 %f19, %f16, 4, 31, 0xffffffff;
	add.f32 %f16, %f16, %f19;
	shfl.sync.bfly.b32 %f19, %f16, 2, 31, 0xffffffff;
	add.f32 %f16, %f16, %f19;
	shfl.sync.bfly.b32 %f19, %f16, 1, 31, 0xffffffff;
	add.f32 %f16, %f16, %f19;

	mul.f32 %f16, %f16, %f20;
	@%p0 st.global.f32 [%rd6], %f16;

	mad.wide.u32 %rd14, %r18, 1024, %rd14;
	mad.wide.u32 %rd6, %r18, 4, %rd6;
	add.u32 %r10, %r10, %r18;
	setp.lt.u32 %p1, %r10, %r2;
	@%p1 bra VB_FAST_D;
	bra VB_DONE;

VB_GEN_START:
	mul.wide.u32 %rd12, %r1, %r18;
	shl.b64 %rd12, %rd12, 1;
	mov.u32 %r10, %r7;

VB_GEN_D:
	mov.f32 %f16, 0f00000000;
	mov.u32 %r17, %r9;
	mul.wide.u32 %rd13, %r9, 4;
	add.u64 %rd13, %rd5, %rd13;
	mul.wide.u32 %rd14, %r9, 2;
	add.u64 %rd14, %rd11, %rd14;
	setp.lt.u32 %p3, %r17, %r1;
	@!%p3 bra VB_GEN_RED;

VB_GEN_I:
	ld.global.cs.v4.u32 {%r11, %r12, %r13, %r14}, [%rd14];
	ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd13];
	ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd13+16];

	shl.b32 %r15, %r11, 16;
	and.b32 %r16, %r11, 0xffff0000;
	mov.b32 %f17, %r15;
	mov.b32 %f18, %r16;
	fma.rn.f32 %f16, %f17, %f0, %f16;
	fma.rn.f32 %f16, %f18, %f1, %f16;

	shl.b32 %r15, %r12, 16;
	and.b32 %r16, %r12, 0xffff0000;
	mov.b32 %f17, %r15;
	mov.b32 %f18, %r16;
	fma.rn.f32 %f16, %f17, %f2, %f16;
	fma.rn.f32 %f16, %f18, %f3, %f16;

	shl.b32 %r15, %r13, 16;
	and.b32 %r16, %r13, 0xffff0000;
	mov.b32 %f17, %r15;
	mov.b32 %f18, %r16;
	fma.rn.f32 %f16, %f17, %f4, %f16;
	fma.rn.f32 %f16, %f18, %f5, %f16;

	shl.b32 %r15, %r14, 16;
	and.b32 %r16, %r14, 0xffff0000;
	mov.b32 %f17, %r15;
	mov.b32 %f18, %r16;
	fma.rn.f32 %f16, %f17, %f6, %f16;
	fma.rn.f32 %f16, %f18, %f7, %f16;

	add.u64 %rd14, %rd14, 512;
	add.u64 %rd13, %rd13, 1024;
	add.u32 %r17, %r17, 256;
	setp.lt.u32 %p3, %r17, %r1;
	@%p3 bra VB_GEN_I;

VB_GEN_RED:
	shfl.sync.bfly.b32 %f19, %f16, 16, 31, 0xffffffff;
	add.f32 %f16, %f16, %f19;
	shfl.sync.bfly.b32 %f19, %f16, 8, 31, 0xffffffff;
	add.f32 %f16, %f16, %f19;
	shfl.sync.bfly.b32 %f19, %f16, 4, 31, 0xffffffff;
	add.f32 %f16, %f16, %f19;
	shfl.sync.bfly.b32 %f19, %f16, 2, 31, 0xffffffff;
	add.f32 %f16, %f16, %f19;
	shfl.sync.bfly.b32 %f19, %f16, 1, 31, 0xffffffff;
	add.f32 %f16, %f16, %f19;

	mul.f32 %f16, %f16, %f20;
	@%p0 st.global.f32 [%rd6], %f16;

	add.u64 %rd11, %rd11, %rd12;
	mad.wide.u32 %rd6, %r18, 4, %rd6;
	add.u32 %r10, %r10, %r18;
	setp.lt.u32 %p1, %r10, %r2;
	@%p1 bra VB_GEN_D;

VB_DONE:
	ret;
}
"#;

pub struct MlaKernels {
    store: CudaFunction,
    qabs: CudaFunction,
    attn: CudaFunction,
    attn_nope: CudaFunction,
    vb: CudaFunction,
    /// prefill variants (row / head batched)
    qabs8: CudaFunction,
    attn2: CudaFunction,
    attn2_nope: CudaFunction,
    vb8: CudaFunction,
    /// optional inline-PTX `bf16` absorbed projection kernels
    qabs_bf16: Option<CudaFunction>,
    vb_bf16: Option<CudaFunction>,
}

/// Per-step inputs of the kernels (device arrays, filled by the host once per step).
pub struct MlaStep<'a> {
    pub rows: usize,
    /// `[rows, rot]` `cos | sin` tables.
    pub rope: &'a CudaSlice<f32>,
    pub row_seg: &'a CudaSlice<u32>,
    pub row_pos: &'a CudaSlice<u32>,
    /// `[n_seg, table_stride]` block ids.
    pub tables: &'a CudaSlice<u32>,
    pub table_stride: usize,
}

/// Dense (dequantised) per-layer weights of the absorbed projections (`f32`).
pub struct MlaProj {
    /// `[n_heads][kv_lora][qk_nope]` f32.
    pub k_b: CudaSlice<f32>,
    /// `[n_heads][v_dim][kv_lora]` f32.
    pub v_b: CudaSlice<f32>,
    pub kv_norm: CudaSlice<f32>,
}

/// Dense per-layer weights of the absorbed projections stored as `bf16` (raw `u16` bits).
/// Cuts VRAM and DRAM bandwidth in half relative to [`MlaProj`] (`f32`).
pub struct MlaProjBf16 {
    /// `[n_heads][kv_lora][qk_nope]` bf16 (raw `u16` bits).
    pub k_b: CudaSlice<u16>,
    /// `[n_heads][v_dim][kv_lora]` bf16 (raw `u16` bits).
    pub v_b: CudaSlice<u16>,
    pub kv_norm: CudaSlice<f32>,
}

/// Absorbed-MLA projection weights in either `f32` or `bf16`.
pub enum MlaWeights {
    F32(MlaProj),
    Bf16(MlaProjBf16),
}

impl MlaWeights {
    pub fn kv_norm(&self) -> &CudaSlice<f32> {
        match self {
            Self::F32(p) => &p.kv_norm,
            Self::Bf16(p) => &p.kv_norm,
        }
    }
}

impl MlaKernels {
    pub fn load(module: &Arc<cudarc::driver::CudaModule>) -> Result<Self> {
        let f = |n: &str| module.load_function(n).with_context(|| format!("MLA kernel `{n}` missing from the PTX"));
        Ok(Self {
            store: f("mla_store_f32")?,
            qabs: f("mla_qabs_f32")?,
            attn: f("mla_attn_f32")?,
            attn_nope: f("mla_attn_nope_f32")?,
            vb: f("mla_vb_f32")?,
            qabs8: f("mla_qabs8_f32")?,
            attn2: f("mla_attn2_f32")?,
            attn2_nope: f("mla_attn2_nope_f32")?,
            vb8: f("mla_vb8_f32")?,
            qabs_bf16: None,
            vb_bf16: None,
        })
    }

    /// JIT-load the compact inline-PTX `bf16` projection kernels (`mla_qabs_bf16`, `mla_vb_bf16`).
    pub fn load_bf16(&mut self, ctx: &Arc<CudaContext>) -> Result<()> {
        let bf16_mod = ctx.load_module(Ptx::from_src(MLA_BF16_PTX)).context("JIT-load MLA bf16 inline PTX")?;
        let f = |n: &str| {
            bf16_mod.load_function(n).with_context(|| format!("inline MLA kernel `{n}` missing from MLA_BF16_PTX"))
        };
        self.qabs_bf16 = Some(f("mla_qabs_bf16")?);
        self.vb_bf16 = Some(f("mla_vb_bf16")?);
        Ok(())
    }

    /// Load both standard MLA kernels from `module` and the inline-PTX `bf16` projection kernels on `ctx`.
    pub fn load_with_bf16(module: &Arc<cudarc::driver::CudaModule>, ctx: &Arc<CudaContext>) -> Result<Self> {
        let mut k = Self::load(module)?;
        k.load_bf16(ctx)?;
        Ok(k)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_attn(
        &self,
        s: &Arc<CudaStream>,
        d: &MlaDims,
        pool: &mut MlaPool,
        step: &MlaStep,
        qv: &CudaSlice<f32>,
        ctx: &mut CudaSlice<f32>,
        scale: f32,
        batched: bool,
    ) -> Result<()> {
        let (nh, rows) = (d.n_heads as u32, step.rows as u32);
        let (tstride, bs) = (step.table_stride as u32, pool.block_size as u32);
        let attn_fn = match (d.qk_rope == 0, batched) {
            (true, true) => &self.attn2_nope,
            (true, false) => &self.attn_nope,
            (false, true) => &self.attn2,
            (false, false) => &self.attn,
        };
        let mut lb = s.launch_builder(attn_fn);
        lb.arg(&mut *ctx).arg(qv).arg(&mut pool.data).arg(step.tables).arg(step.row_seg).arg(step.row_pos);
        lb.arg(&nh).arg(&tstride).arg(&bs).arg(&scale);
        // SAFETY: buffers sized for `rows`; static shared memory only.
        let grid = if batched { (rows, nh / 16, 1) } else { (rows, nh, 1) };
        unsafe { lb.launch(LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }

    /// Normalise + rotate + store the new latent rows (`kv [rows, ldkv]`) into `pool`.
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        s: &Arc<CudaStream>,
        d: &MlaDims,
        pool: &mut MlaPool,
        step: &MlaStep,
        kv: &CudaSlice<f32>,
        ldkv: usize,
        kv_norm: &CudaSlice<f32>,
        eps: f32,
    ) -> Result<()> {
        let (lat, rot, tstride, bs) =
            (d.kv_lora as u32, d.qk_rope as u32, step.table_stride as u32, pool.block_size as u32);
        let ldkv = ldkv as u32;
        let mut lb = s.launch_builder(&self.store);
        lb.arg(&mut pool.data).arg(step.tables).arg(kv).arg(kv_norm).arg(step.rope).arg(step.row_seg).arg(step.row_pos);
        lb.arg(&lat).arg(&rot).arg(&ldkv).arg(&tstride).arg(&bs).arg(&eps);
        // SAFETY: buffers sized for `rows`; block tables cover every `row_pos`.
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (step.rows as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
        }?;
        Ok(())
    }

    /// Absorbed attention of the queries `q [rows, n_heads, nope + rope]` against the pool; writes the per-head latent
    /// context into `ctx [rows, n_heads, kv_lora]` (`qv` is scratch for the absorbed queries).
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        s: &Arc<CudaStream>,
        d: &MlaDims,
        pool: &mut MlaPool,
        step: &MlaStep,
        proj: &MlaProj,
        q: &CudaSlice<f32>,
        qv: &mut CudaSlice<f32>,
        ctx: &mut CudaSlice<f32>,
        scale: f32,
    ) -> Result<()> {
        ensure!(
            d.kernel_supported(),
            "MLA kernels require kv_lora=512, qk_rope in {{0,64}}, 4-aligned qk_nope>0, v_dim>0 (got {:?})",
            d
        );
        let (nh, lat, nope, rot) = (d.n_heads as u32, d.kv_lora as u32, d.qk_nope as u32, d.qk_rope as u32);
        let rows = step.rows as u32;
        // prefill (many rows): row / head batched kernels that read each weight / latent row once per 8 rows / 16 heads
        // Note: `mla_qabs8_f32` is specialized to `qk_nope == 128` (`lane * 4` once per warp lane).
        let batched = rows >= PREFILL_ROWS && nh.is_multiple_of(16);
        if batched && d.qk_nope == 128 {
            let mut lb = s.launch_builder(&self.qabs8);
            lb.arg(&mut *qv).arg(q).arg(&proj.k_b).arg(step.rope).arg(&rows).arg(&nh).arg(&lat).arg(&nope).arg(&rot);
            // SAFETY: as above.
            unsafe {
                lb.launch(LaunchConfig {
                    grid_dim: (rows.div_ceil(8), nh, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }?;
        } else {
            let mut lb = s.launch_builder(&self.qabs);
            lb.arg(&mut *qv).arg(q).arg(&proj.k_b).arg(step.rope).arg(&nh).arg(&lat).arg(&nope).arg(&rot);
            // SAFETY: as above.
            unsafe {
                lb.launch(LaunchConfig { grid_dim: (rows, nh, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
            }?;
        }
        self.launch_attn(s, d, pool, step, qv, ctx, scale, batched)
    }

    /// Absorbed attention using `bf16` `k_b` weights (`mla_qabs_bf16` inline PTX + shared `mla_attn*`).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_bf16(
        &self,
        s: &Arc<CudaStream>,
        d: &MlaDims,
        pool: &mut MlaPool,
        step: &MlaStep,
        proj: &MlaProjBf16,
        q: &CudaSlice<f32>,
        qv: &mut CudaSlice<f32>,
        ctx: &mut CudaSlice<f32>,
        scale: f32,
    ) -> Result<()> {
        ensure!(
            d.bf16_supported(),
            "MLA bf16 kernels require kv_lora=512, qk_rope in {{0,64}}, 8-aligned qk_nope>0, v_dim>0 (got {:?})",
            d
        );
        let qabs_bf16 = self
            .qabs_bf16
            .as_ref()
            .context("MLA bf16 kernels not loaded (call MlaKernels::load_with_bf16 or load_bf16)")?;
        let (nh, lat, nope, rot) = (d.n_heads as u32, d.kv_lora as u32, d.qk_nope as u32, d.qk_rope as u32);
        let rows = step.rows as u32;
        let gz = bf16_split_z(rows, lat);
        let batched = rows >= PREFILL_ROWS && nh.is_multiple_of(16);
        let mut lb = s.launch_builder(qabs_bf16);
        lb.arg(&mut *qv).arg(q).arg(&proj.k_b).arg(step.rope).arg(&nh).arg(&lat).arg(&nope).arg(&rot);
        // SAFETY: `d.bf16_supported()` guarantees `nope % 8 == 0` so `k_b` rows are 16-byte aligned for `v4.u32`.
        unsafe { lb.launch(LaunchConfig { grid_dim: (rows, nh, gz), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        self.launch_attn(s, d, pool, step, qv, ctx, scale, batched)
    }

    /// `out[row, h, :] = sigmoid(gate[row, h]) * v_b[h] . ctx[row, h]`.
    #[allow(clippy::too_many_arguments)]
    pub fn expand_v(
        &self,
        s: &Arc<CudaStream>,
        d: &MlaDims,
        rows: usize,
        proj: &MlaProj,
        ctx: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let (nh, lat, vd) = (d.n_heads as u32, d.kv_lora as u32, d.v_dim as u32);
        if rows as u32 >= PREFILL_ROWS {
            let r = rows as u32;
            let mut lb = s.launch_builder(&self.vb8);
            lb.arg(out).arg(ctx).arg(&proj.v_b).arg(gate).arg(&r).arg(&nh).arg(&lat).arg(&vd);
            // SAFETY: as above.
            unsafe {
                lb.launch(LaunchConfig {
                    grid_dim: (r.div_ceil(8), nh, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }?;
            return Ok(());
        }
        let mut lb = s.launch_builder(&self.vb);
        lb.arg(out).arg(ctx).arg(&proj.v_b).arg(gate).arg(&nh).arg(&lat).arg(&vd);
        // SAFETY: as above.
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (rows as u32, nh, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }?;
        Ok(())
    }

    /// `bf16` variant of [`Self::expand_v`] using `mla_vb_bf16` inline PTX.
    #[allow(clippy::too_many_arguments)]
    pub fn expand_v_bf16(
        &self,
        s: &Arc<CudaStream>,
        d: &MlaDims,
        rows: usize,
        proj: &MlaProjBf16,
        ctx: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        ensure!(
            d.bf16_supported(),
            "MLA bf16 kernels require kv_lora=512, qk_rope in {{0,64}}, 8-aligned qk_nope>0, v_dim>0 (got {:?})",
            d
        );
        let vb_bf16 = self
            .vb_bf16
            .as_ref()
            .context("MLA bf16 kernels not loaded (call MlaKernels::load_with_bf16 or load_bf16)")?;
        let (nh, lat, vd) = (d.n_heads as u32, d.kv_lora as u32, d.v_dim as u32);
        let rows = rows as u32;
        let gz = bf16_split_z(rows, vd);
        let mut lb = s.launch_builder(vb_bf16);
        lb.arg(out).arg(ctx).arg(&proj.v_b).arg(gate).arg(&nh).arg(&lat).arg(&vd);
        // SAFETY: `d.bf16_supported()` guarantees `lat % 8 == 0` so `v_b` rows are 16-byte aligned for `v4.u32`.
        unsafe { lb.launch(LaunchConfig { grid_dim: (rows, nh, gz), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }
}

/// Zero-atomic `grid.z` split for `mla_qabs_bf16` / `mla_vb_bf16` to raise SM occupancy at small batch sizes.
#[inline]
fn bf16_split_z(rows: u32, dim: u32) -> u32 {
    if rows <= 4 {
        if dim >= 64 {
            4
        } else if dim >= 32 {
            2
        } else {
            1
        }
    } else {
        1
    }
}

/// `[rows, rot]` rows of `cos[rot/2] | sin[rot/2]` at arbitrary `positions` (NEOX half-split pairs, consecutive
/// frequencies `theta^(-2 i / rot)`).
pub fn rope_rows(positions: &[usize], rot: usize, theta: f64) -> Vec<f32> {
    let half = rot / 2;
    let mut out = vec![0.0f32; positions.len() * rot];
    for (r, &pos) in positions.iter().enumerate() {
        for i in 0..half {
            let a = pos as f64 * theta.powf(-(2.0 * i as f64) / rot as f64);
            out[r * rot + i] = a.cos() as f32;
            out[r * rot + half + i] = a.sin() as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocator_grows_and_recycles() {
        let mut a = BlockAllocator::new(4);
        let mut t = Vec::new();
        a.ensure(&mut t, 130, 64).unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!(a.free_blocks(), 1);
        assert!(a.ensure(&mut Vec::new(), 129, 64).is_err());
        a.release(&mut t);
        assert_eq!(a.free_blocks(), 4);
        assert!(t.is_empty());
    }

    #[test]
    fn rope_rows_first_pair_is_unit_at_pos0() {
        let t = rope_rows(&[0, 1], 64, 6.0e6);
        assert_eq!(t[0], 1.0);
        assert_eq!(t[32], 0.0);
        assert!((t[64] - 1.0f32.cos()).abs() < 1e-6);
        assert!((t[64 + 32] - 1.0f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn dims_row_and_support() {
        let ling = MlaDims { n_heads: 32, kv_lora: 512, qk_nope: 128, qk_rope: 64, v_dim: 128 };
        assert_eq!(ling.row(), 576);
        assert_eq!(ling.q_head(), 192);
        assert!(ling.kernel_supported());
        let hy4 = MlaDims { n_heads: 32, kv_lora: 512, qk_nope: 192, qk_rope: 64, v_dim: 256 };
        assert_eq!(hy4.row(), 576);
        assert!(hy4.kernel_supported());
        let glm5 = MlaDims { n_heads: 64, kv_lora: 512, qk_nope: 256, qk_rope: 0, v_dim: 256 };
        assert_eq!(glm5.row(), 512);
        assert!(glm5.kernel_supported());
        let bad = MlaDims { n_heads: 32, kv_lora: 512, qk_nope: 128, qk_rope: 32, v_dim: 128 };
        assert!(!bad.kernel_supported());
        assert!(!bad.bf16_supported());
        assert!(ling.bf16_supported());
        assert!(hy4.bf16_supported());
        assert!(glm5.bf16_supported());
        let unaligned = MlaDims { n_heads: 32, kv_lora: 512, qk_nope: 132, qk_rope: 64, v_dim: 128 };
        assert!(unaligned.kernel_supported());
        assert!(!unaligned.bf16_supported());
    }

    #[test]
    fn bf16_ptx_sanity() {
        assert!(MLA_BF16_PTX.is_ascii(), "MLA_BF16_PTX must be pure ASCII for ptxas");
        assert!(MLA_BF16_PTX.contains(".version 7.0"));
        assert!(MLA_BF16_PTX.contains(".target sm_75"));
        assert!(MLA_BF16_PTX.contains(".address_size 64"));
        assert!(MLA_BF16_PTX.contains(".visible .entry mla_qabs_bf16("));
        assert!(MLA_BF16_PTX.contains(".visible .entry mla_vb_bf16("));
        assert!(MLA_BF16_PTX.contains("ld.global.cs.v4.u32"));
        assert!(MLA_BF16_PTX.contains("ld.global.nc.v4.f32"));
        assert!(MLA_BF16_PTX.contains("shl.b32"));
        assert!(MLA_BF16_PTX.contains("and.b32"));
        assert!(MLA_BF16_PTX.contains("shfl.sync.bfly.b32"));
        assert!(MLA_BF16_PTX.contains("%ctaid.z"));
        assert!(MLA_BF16_PTX.contains("%nctaid.z"));
        // Verify balanced braces across the PTX module.
        let opens = MLA_BF16_PTX.chars().filter(|&c| c == '{').count();
        let closes = MLA_BF16_PTX.chars().filter(|&c| c == '}').count();
        assert_eq!(opens, closes, "unbalanced braces in MLA_BF16_PTX");
    }

    #[test]
    fn bf16_split_z_policy() {
        assert_eq!(bf16_split_z(1, 512), 4);
        assert_eq!(bf16_split_z(4, 256), 4);
        assert_eq!(bf16_split_z(1, 64), 4);
        assert_eq!(bf16_split_z(1, 32), 2);
        assert_eq!(bf16_split_z(4, 63), 2);
        assert_eq!(bf16_split_z(1, 31), 1);
        assert_eq!(bf16_split_z(5, 512), 1);
        assert_eq!(bf16_split_z(32, 256), 1);
    }
}
