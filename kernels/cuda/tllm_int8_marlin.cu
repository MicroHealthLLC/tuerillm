/*
 * TLLM-INT8 Tensor-Core Engine (`mma.sync.aligned.m16n8k32.row.col.s32.s8.{s8,u8}.s32`
 * and `m16n8k16.s8` for per-16-scale `IQ2*`).
 *
 * All 14 priority models run on 1 unified canonical INT8 Tensor-Core contract:
 *   - RTX A5000 has 444 TOPS INT8 Tensor Core (2x FP16's 222 TFLOPS).
 *   - Reads `ActQ8` (`{f32 d, i32 sum_q, i8 qs[32]}`) DIRECTLY -> ZERO `cast_actq8_to_f16` launches!
 *   - Scale multiply `d_a * d_w` runs in `f32` AFTER `s32` MMA -> ZERO FP16 bias, ZERO `1024.0f`, ZERO `HSUB2`!
 *   - Minimal VRAM footprint:
 *       - `Q8_0`    : `1.000x` exact raw GGUF bytes (0 dequant ALU ops!)
 *       - `Q4_K`    : `1.028x` exact (`148 B/256 wt`, -1.24 GB vs TLLM-W4, `mma.s8.u8` + `ActQ8.sum_q`!)
 *       - `IQ3_S`   : `4.3125 bpw` (`1.255x` raw, 2-op `2*q4-15` -> `s8`, compact `s8+d16` scale!)
 *       - `IQ3_XXS` : `4.3125 bpw` (exact `prmt` 16-entry `s8` LUT, compact `s8+d16` scale!)
 *       - `IQ4_XS`  : `4.3125 bpw` (`1.015x` raw, exact `prmt` `IQ4NL` `s8` LUT, compact `s8+d16` scale!)
 *       - `IQ2*`    : `3.3125 bpw` (`IQ2_{XXS,XS,S}`, -1.95 GB vs TLLM-W4 on Ora!, `prmt(0x002B1908)` + `m16n8k16.s8`!)
 *
 * Tile layout for `lane = 0..31` (`grp = lane >> 2`, `t = lane & 3`):
 *   A: row `grp`/`grp+8`, k = `[t*4..+4)` (`a0`/`a1`) and `[t*4+16..+20)` (`a2`/`a3`).
 *   B: col `grp` (of each `n8` tile `j=0..7`), k = `[t*4..+4)` (`b0`) and `[t*4+16..+20)` (`b1`).
 *   D: row `grp`/`grp+8`, col `j*8 + t*2` / `+1`.
 */

#include <cuda_fp16.h>
#include <stdint.h>
#include "../common/w4_w8_spec.h"
#include "../common/iq_grids.h"

extern __shared__ float i8_sr[];

/* ---------------- unaligned + cache-hinted loads ---------------- */
__device__ __forceinline__ uint16_t i8_ld_u16_ua(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
__device__ __forceinline__ uint32_t i8_ld_u32_ua(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
__device__ __forceinline__ uint32_t i8_ksigns(uint32_t x) {
    uint32_t v = x & 0x7Fu;
    return v | (((uint32_t)__popc(v) & 1u) << 7);
}
__device__ __forceinline__ uint4 i8_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 i8_ld_cs_u2(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 i8_ld_ca_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

/* ---------------- Tensor-Core INT8 MMA primitives ---------------- */
__device__ __forceinline__ void mma_m16n8k32_s8s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
__device__ __forceinline__ void mma_m16n8k32_s8u8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
__device__ __forceinline__ void mma_m16n8k16_s8s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

/* ---------------- decode helpers (zero FP16, zero bias!) ---------------- */
__device__ __forceinline__ uint32_t iq3s_nibs_to_s8(uint32_t q) {
    return ((q << 1) + 0x71717171u) ^ 0x80808080u;
}
__device__ __forceinline__ uint32_t lut16_s8x4(uint32_t q, uint32_t lo0, uint32_t lo1, uint32_t hi0, uint32_t hi1) {
    uint32_t sel = (q & 0x7u) | (((q >> 8) & 0x7u) << 4) | (((q >> 16) & 0x7u) << 8) | (((q >> 24) & 0x7u) << 12);
    uint32_t a = __byte_perm(lo0, lo1, sel);
    uint32_t b = __byte_perm(hi0, hi1, sel);
    uint32_t m = ((q >> 3) & 0x01010101u) * 0xFFu;
    return (a & ~m) | (b & m);
}
__device__ __forceinline__ uint32_t iq3xxs_nibs_to_s8(uint32_t q) {
    /* TLLM_LUT_IQ3XXS = {-62,-52,-44,-36,-28,-20,-12,-4, 4,12,20,28,36,44,52,62} */
    return lut16_s8x4(q, 0xDCD4CCC2u, 0xFCF4ECE4u, 0x1C140C04u, 0x3E342C24u);
}
__device__ __forceinline__ uint32_t iq4nl_nibs_to_s8_exact(uint32_t q) {
    /* TLLM_LUT_IQ4NL = {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113} */
    return lut16_s8x4(q, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
}
__device__ __forceinline__ uint32_t iq2_apply_sign(uint32_t mag, uint32_t s4) {
    uint32_t m = ((s4 * 0x00204081u) & 0x01010101u) * 0xFFu;
    return __vsub4(mag ^ m, m);
}

__device__ __forceinline__ void shfl_row_pair(float v_me, int t, float& v0, float& v1) {
    v0 = __shfl_sync(0xFFFFFFFFu, v_me, ((t * 2) << 2) | t);
    v1 = __shfl_sync(0xFFFFFFFFu, v_me, ((t * 2 + 1) << 2) | t);
}

__device__ __forceinline__ void ld_act_q8_tile(
    const uint8_t* __restrict__ act, int M_loc, int K, int m0, int kg, int grp, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& da0, float& da1, int32_t& sa0, int32_t& sa1
) {
    const int k_blks = K >> 5;
    if (grp < M_loc) {
        const uint8_t* bp = act + ((size_t)(m0 + grp) * k_blks + kg) * 40;
        da0 = *reinterpret_cast<const float*>(bp);
        sa0 = *reinterpret_cast<const int32_t*>(bp + 4);
        a0  = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        a2  = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
    } else { da0 = 0.0f; sa0 = 0; a0 = 0; a2 = 0; }
    if (grp + 8 < M_loc) {
        const uint8_t* bp = act + ((size_t)(m0 + grp + 8) * k_blks + kg) * 40;
        da1 = *reinterpret_cast<const float*>(bp);
        sa1 = *reinterpret_cast<const int32_t*>(bp + 4);
        a1  = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        a3  = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
    } else { da1 = 0.0f; sa1 = 0; a1 = 0; a3 = 0; }
}

__device__ __forceinline__ void i8tc_epilogue_m16(
    float* __restrict__ out, float* sr, float acc[8][4],
    int warp, int grp, int t, int m0, int M, int n0, int N_real
) {
    if (warp > 0) {
        float* wp = sr + (warp - 1) * 1024;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c0 = j * 8 + t * 2;
            wp[grp * 64 + c0]           = acc[j][0];
            wp[grp * 64 + c0 + 1]       = acc[j][1];
            wp[(grp + 8) * 64 + c0]     = acc[j][2];
            wp[(grp + 8) * 64 + c0 + 1] = acc[j][3];
        }
    }
    __syncthreads();
    if (warp == 0) {
        int rm0 = m0 + grp, rm1 = rm0 + 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c0 = j * 8 + t * 2, col0 = n0 + c0;
            float s0 = acc[j][0], s1 = acc[j][1], s2 = acc[j][2], s3 = acc[j][3];
            #pragma unroll
            for (int w = 0; w < 3; ++w) {
                float* wp = sr + w * 1024;
                s0 += wp[grp * 64 + c0];
                s1 += wp[grp * 64 + c0 + 1];
                s2 += wp[(grp + 8) * 64 + c0];
                s3 += wp[(grp + 8) * 64 + c0 + 1];
            }
            if (rm0 < M && col0 < N_real)     atomicAdd(&out[(size_t)rm0 * N_real + col0],     s0);
            if (rm0 < M && col0 + 1 < N_real) atomicAdd(&out[(size_t)rm0 * N_real + col0 + 1], s1);
            if (rm1 < M && col0 < N_real)     atomicAdd(&out[(size_t)rm1 * N_real + col0],     s2);
            if (rm1 < M && col0 + 1 < N_real) atomicAdd(&out[(size_t)rm1 * N_real + col0 + 1], s3);
        }
    }
}

__device__ __forceinline__ void i8tc_epilogue_m32(
    float* __restrict__ out, float* sr, float acc0[8][4], float acc1[8][4],
    int warp, int grp, int t, int m0, int M, int n0, int N_real
) {
    /* Reuse 12 KB smem twice (rows 0..15, then rows 16..31) so occ stays high! */
    i8tc_epilogue_m16(out, sr, acc0, warp, grp, t, m0, M, n0, N_real);
    __syncthreads();
    i8tc_epilogue_m16(out, sr, acc1, warp, grp, t, m0 + 16, M, n0, N_real);
}

/* ============================================================================================
 * 1. TLLM-INT8 Q8_0 (`1.000x` exact raw VRAM, ZERO dequant!)
 *    Q: `[K/32, N_pad/64, 128]` uint4   S: `[K/32, N_pad/64, 8]` uint4 (8 f16 scales/grp)
 * ============================================================================================ */
extern "C" __global__ void tllm_repack_q8_0_i8tc(
    uint4* __restrict__ out_q, uint4* __restrict__ out_s,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)k_grps * 34;

    uint32_t b0[8], b1[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        if (row >= N_real) { b0[j] = 0u; b1[j] = 0u; }
        else {
            const uint8_t* bp = src + (size_t)row * row_bytes + (size_t)kg * 34 + 2;
            b0[j] = i8_ld_u32_ua(bp + t * 4);
            b1[j] = i8_ld_u32_ua(bp + 16 + t * 4);
        }
    }
    uint4* dst = out_q + (size_t)gid * 128;
    dst[lane]      = make_uint4(b0[0], b1[0], b0[1], b1[1]);
    dst[lane + 32] = make_uint4(b0[2], b1[2], b0[3], b1[3]);
    dst[lane + 64] = make_uint4(b0[4], b1[4], b0[5], b1[5]);
    dst[lane + 96] = make_uint4(b0[6], b1[6], b0[7], b1[7]);
    if (t == 0) {
        half sh[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) sh[j] = __float2half(0.0f);
            else {
                uint16_t u = i8_ld_u16_ua(src + (size_t)row * row_bytes + (size_t)kg * 34);
                sh[j] = *reinterpret_cast<const half*>(&u);
            }
        }
        out_s[(size_t)gid * 8 + grp] = *reinterpret_cast<uint4*>(sh);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_q8_0_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ S,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 128, s_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 128 + lane;
    const uint4* s_base = S + nb * 8 + grp;

    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 q0 = i8_ld_cs_u4(qp), q1 = i8_ld_cs_u4(qp + 32), q2 = i8_ld_cs_u4(qp + 64), q3 = i8_ld_cs_u4(qp + 96);
        uint4 sv = i8_ld_cs_u4(s_base + (size_t)kg * s_step);
        const half* sh = reinterpret_cast<const half*>(&sv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        const uint32_t b[8][2] = {{q0.x,q0.y},{q0.z,q0.w},{q1.x,q1.y},{q1.z,q1.w},{q2.x,q2.y},{q2.z,q2.w},{q3.x,q3.y},{q3.z,q3.w}};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b[j][0], b[j][1]);
            float sw0, sw1; shfl_row_pair(__half2float(sh[j]), t, sw0, sw1);
            acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
            acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
            acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
            acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 4) void tllm_i8tc_q8_0_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ S,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t q_step = (size_t)n_blks * 128, s_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 128 + lane;
    const uint4* s_base = S + nb * 8 + grp;

    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 q0 = i8_ld_cs_u4(qp), q1 = i8_ld_cs_u4(qp + 32), q2 = i8_ld_cs_u4(qp + 64), q3 = i8_ld_cs_u4(qp + 96);
        uint4 sv = i8_ld_cs_u4(s_base + (size_t)kg * s_step);
        const half* sh = reinterpret_cast<const half*>(&sv);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        const uint32_t b[8][2] = {{q0.x,q0.y},{q0.z,q0.w},{q1.x,q1.y},{q1.z,q1.w},{q2.x,q2.y},{q2.z,q2.w},{q3.x,q3.y},{q3.z,q3.w}};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float sw0, sw1; shfl_row_pair(__half2float(sh[j]), t, sw0, sw1);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b[j][0], b[j][1]);
            acc0[j][0] = fmaf(float(d0), da0 * sw0, acc0[j][0]);
            acc0[j][1] = fmaf(float(d1), da0 * sw1, acc0[j][1]);
            acc0[j][2] = fmaf(float(d2), da1 * sw0, acc0[j][2]);
            acc0[j][3] = fmaf(float(d3), da1 * sw1, acc0[j][3]);
            d0 = d1 = d2 = d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, c0, c1, c2, c3, b[j][0], b[j][1]);
            acc1[j][0] = fmaf(float(d0), dc0 * sw0, acc1[j][0]);
            acc1[j][1] = fmaf(float(d1), dc0 * sw1, acc1[j][1]);
            acc1[j][2] = fmaf(float(d2), dc1 * sw0, acc1[j][2]);
            acc1[j][3] = fmaf(float(d3), dc1 * sw1, acc1[j][3]);
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

/* ============================================================================================
 * 2. TLLM-INT8 Q4_K (`148 B / 256 wt = 1.028x` exact raw VRAM, `mma.s8.u8` + `ActQ8.sum_q`!)
 *    Q  : `[K/32,  N_pad/64, 64]` uint4 (4.000 bpw, interleaved lo=k[0..16), hi=k[16..32))
 *    SM : `[K/32,  N_pad/64,  8]` uint4 (8 s_u8 + 8 m_u8 per grp = 0.500 bpw)
 *    DD : `[K/256, N_pad/64, 16]` uint4 (8 d_f16 + 8 dmin_f16 per grp, amortized 8:1 = 0.125 bpw)
 * ============================================================================================ */
extern "C" __global__ void tllm_repack_q4k_i8tc(
    uint4* __restrict__ out_q, uint4* __restrict__ out_sm, uint4* __restrict__ out_dd,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks;
    const int sb = kg >> 3, ib = kg & 7;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)(K >> 8) * 144;

    uint32_t w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t pk = 0;
        if (row < N_real) {
            const uint8_t* qp = src + (size_t)row * row_bytes + (size_t)sb * 144 + 16 + (ib >> 1) * 32;
            uint32_t sft = (ib & 1) * 4;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t lo = (qp[t * 4 + e] >> sft) & 0xFu;
                uint32_t hi = (qp[16 + t * 4 + e] >> sft) & 0xFu;
                pk |= (lo | (hi << 4)) << (e * 8);
            }
        }
        w[j] = pk;
    }
    uint4* dst = out_q + (size_t)gid * 64;
    dst[lane]      = make_uint4(w[0], w[1], w[2], w[3]);
    dst[lane + 32] = make_uint4(w[4], w[5], w[6], w[7]);

    if (t == 0) {
        uint8_t su[8], mu[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) { su[j] = 0; mu[j] = 0; }
            else {
                const uint8_t* sc = src + (size_t)row * row_bytes + (size_t)sb * 144 + 4;
                if (ib < 4) { su[j] = sc[ib] & 63u; mu[j] = sc[ib + 4] & 63u; }
                else {
                    su[j] = (sc[ib + 4] & 0xFu) | ((sc[ib - 4] >> 6) << 4);
                    mu[j] = (sc[ib + 4] >> 4)   | ((sc[ib] >> 6) << 4);
                }
            }
        }
        uint4 smv;
        memcpy(&smv, su, 8);
        memcpy(reinterpret_cast<uint8_t*>(&smv) + 8, mu, 8);
        out_sm[(size_t)gid * 8 + grp] = smv;

        if (ib == 0) {
            half dh[8], mh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) { dh[j] = __float2half(0.0f); mh[j] = __float2half(0.0f); }
                else {
                    const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 144;
                    uint16_t ud = i8_ld_u16_ua(sp), um = i8_ld_u16_ua(sp + 2);
                    dh[j] = *reinterpret_cast<const half*>(&ud);
                    mh[j] = *reinterpret_cast<const half*>(&um);
                }
            }
            size_t base = ((size_t)sb * n_blks + nb) * 16 + grp * 2;
            out_dd[base]     = *reinterpret_cast<uint4*>(dh);
            out_dd[base + 1] = *reinterpret_cast<uint4*>(mh);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_q4k_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ SM, const uint4* __restrict__ DD,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint4* sm_base = SM + nb * 8 + grp;
    const uint4* dd_base = DD + nb * 16 + grp * 2;

    int prev_sb = -1;
    half dh[8], mh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 ddv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step);
            uint4 dmv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step + 1);
            memcpy(dh, &ddv, 16);
            memcpy(mh, &dmv, 16);
        }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint4 smv = i8_ld_cs_u4(sm_base + (size_t)kg * sm_step);
        const uint8_t* su = reinterpret_cast<const uint8_t*>(&smv);
        const uint8_t* mu = su + 8;
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j];
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8u8(d0, d1, d2, d3, a0, a1, a2, a3, u & 0x0F0F0F0Fu, (u >> 4) & 0x0F0F0F0Fu);
            float sw0, sw1, mn0, mn1;
            shfl_row_pair(__half2float(dh[j]) * float(su[j]), t, sw0, sw1);
            shfl_row_pair(__half2float(mh[j]) * float(mu[j]), t, mn0, mn1);
            acc[j][0] = fmaf(fmaf(float(d0), sw0, -float(sa0) * mn0), da0, acc[j][0]);
            acc[j][1] = fmaf(fmaf(float(d1), sw1, -float(sa0) * mn1), da0, acc[j][1]);
            acc[j][2] = fmaf(fmaf(float(d2), sw0, -float(sa1) * mn0), da1, acc[j][2]);
            acc[j][3] = fmaf(fmaf(float(d3), sw1, -float(sa1) * mn1), da1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 4) void tllm_i8tc_q4k_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ SM, const uint4* __restrict__ DD,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint4* sm_base = SM + nb * 8 + grp;
    const uint4* dd_base = DD + nb * 16 + grp * 2;

    int prev_sb = -1;
    half dh[8], mh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 ddv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step);
            uint4 dmv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step + 1);
            memcpy(dh, &ddv, 16);
            memcpy(mh, &dmv, 16);
        }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint4 smv = i8_ld_cs_u4(sm_base + (size_t)kg * sm_step);
        const uint8_t* su = reinterpret_cast<const uint8_t*>(&smv);
        const uint8_t* mu = su + 8;
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], b0 = u & 0x0F0F0F0Fu, b1 = (u >> 4) & 0x0F0F0F0Fu;
            float sw0, sw1, mn0, mn1;
            shfl_row_pair(__half2float(dh[j]) * float(su[j]), t, sw0, sw1);
            shfl_row_pair(__half2float(mh[j]) * float(mu[j]), t, mn0, mn1);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8u8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            acc0[j][0] = fmaf(fmaf(float(d0), sw0, -float(sa0) * mn0), da0, acc0[j][0]);
            acc0[j][1] = fmaf(fmaf(float(d1), sw1, -float(sa0) * mn1), da0, acc0[j][1]);
            acc0[j][2] = fmaf(fmaf(float(d2), sw0, -float(sa1) * mn0), da1, acc0[j][2]);
            acc0[j][3] = fmaf(fmaf(float(d3), sw1, -float(sa1) * mn1), da1, acc0[j][3]);
            d0 = d1 = d2 = d3 = 0;
            mma_m16n8k32_s8u8(d0, d1, d2, d3, c0, c1, c2, c3, b0, b1);
            acc1[j][0] = fmaf(fmaf(float(d0), sw0, -float(sc0) * mn0), dc0, acc1[j][0]);
            acc1[j][1] = fmaf(fmaf(float(d1), sw1, -float(sc0) * mn1), dc0, acc1[j][1]);
            acc1[j][2] = fmaf(fmaf(float(d2), sw0, -float(sc1) * mn0), dc1, acc1[j][2]);
            acc1[j][3] = fmaf(fmaf(float(d3), sw1, -float(sc1) * mn1), dc1, acc1[j][3]);
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

/* ============================================================================================
 * 3. TLLM-INT8 Q4-Compact (`4.3125 bpw`: IQ3_S, IQ3_XXS, IQ4_XS — -312 MB vs f16 scale!)
 *    Q  : `[K/32,  N_pad/64, 64]` uint4 (4.000 bpw)
 *    SC : `[K/32,  N_pad/64,  8]` uint2 (8 int8_t scales/grp = 0.250 bpw)
 *    D  : `[K/256, N_pad/64,  8]` uint4 (8 f16 superblock d/grp, amortized 8:1 = 0.0625 bpw)
 *    Kinds: 0 = IQ3_S (`2*q4-15`), 1 = IQ3_XXS (`lut16`), 2 = IQ4_XS (`IQ4NL lut16`)
 * ============================================================================================ */
template <int KIND>
__device__ __forceinline__ void repack_q4c_i8tc_impl(
    uint4* __restrict__ out_q, uint2* __restrict__ out_sc, uint4* __restrict__ out_d,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks, sb = kg >> 3, ib = kg & 7;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    constexpr size_t BSZ = (KIND == 0) ? 110 : ((KIND == 1) ? 98 : 136);
    const size_t row_bytes = (size_t)(K >> 8) * BSZ;

    auto dec_q = [&](const uint8_t* sp, int jj) -> uint32_t {
        if constexpr (KIND == 0) {
            int l = jj >> 2, e = jj & 3;
            uint32_t qs = sp[2 + 8 * ib + l], qh = sp[66 + ib];
            uint32_t idx = qs | ((qh << (8 - l)) & 0x100u);
            uint32_t mag = (IQ3S_GRID[idx] >> (8 * e)) & 0xFFu;
            uint32_t sgn = (sp[74 + 4 * ib + (l >> 1)] >> (4 * (l & 1) + e)) & 1u;
            return sgn ? ((15u - mag) >> 1) : ((15u + mag) >> 1);
        } else if constexpr (KIND == 1) {
            int g4 = jj >> 3, l = jj >> 2, e = jj & 3;
            uint32_t mag = (IQ3XXS_GRID[sp[2 + 8 * ib + l]] >> (8 * e)) & 0xFFu;
            uint32_t aux = i8_ld_u32_ua(sp + 66 + 4 * ib);
            uint32_t sgn = (i8_ksigns(aux >> (7 * g4)) >> (jj & 7)) & 1u;
            uint32_t mi = (mag == 62u) ? 7u : ((mag - 4u) >> 3);
            return sgn ? (7u - mi) : (8u + mi);
        } else {
            uint8_t b = sp[8 + 16 * ib + (jj & 15)];
            return (jj < 16) ? (b & 0xFu) : (b >> 4);
        }
    };

    uint32_t w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t pk = 0;
        if (row < N_real) {
            const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * BSZ;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                pk |= dec_q(sp, t * 4 + e) << (e * 8);
                pk |= dec_q(sp, 16 + t * 4 + e) << (e * 8 + 4);
            }
        }
        w[j] = pk;
    }
    uint4* dst = out_q + (size_t)gid * 64;
    dst[lane]      = make_uint4(w[0], w[1], w[2], w[3]);
    dst[lane + 32] = make_uint4(w[4], w[5], w[6], w[7]);

    if (t == 0) {
        int8_t scv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) scv[j] = 0;
            else {
                const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * BSZ;
                if constexpr (KIND == 0) {
                    scv[j] = (int8_t)(1u + 2u * ((sp[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu));
                } else if constexpr (KIND == 1) {
                    uint32_t aux = i8_ld_u32_ua(sp + 66 + 4 * ib);
                    scv[j] = (int8_t)(1u + 2u * (aux >> 28));
                } else {
                    uint32_t sh = i8_ld_u16_ua(sp + 2);
                    uint32_t ls = ((sp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
                    scv[j] = (int8_t)((int)ls - 32);
                }
            }
        }
        uint2 sv; memcpy(&sv, scv, 8);
        out_sc[(size_t)gid * 8 + grp] = sv;

        if (ib == 0) {
            half dh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) dh[j] = __float2half(0.0f);
                else {
                    uint16_t u = i8_ld_u16_ua(src + (size_t)row * row_bytes + (size_t)sb * BSZ);
                    half h = *reinterpret_cast<const half*>(&u);
                    if constexpr (KIND == 1) h = __hmul(h, __float2half_rn(0.25f));
                    dh[j] = h;
                }
            }
            out_d[((size_t)sb * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(dh);
        }
    }
}

template <int KIND>
__device__ __forceinline__ void dec_q4c_b(uint32_t u, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu;
    if constexpr (KIND == 0) { b0 = iq3s_nibs_to_s8(lo); b1 = iq3s_nibs_to_s8(hi); }
    else if constexpr (KIND == 1) { b0 = iq3xxs_nibs_to_s8(lo); b1 = iq3xxs_nibs_to_s8(hi); }
    else { b0 = iq4nl_nibs_to_s8_exact(lo); b1 = iq4nl_nibs_to_s8_exact(hi); }
}

template <int KIND>
__device__ __forceinline__ void i8tc_q4c_m16_impl(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint2* sc_base = SC + nb * 8 + grp;
    const uint4* d_base = D + nb * 8 + grp;

    int prev_sb = -1;
    half dh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step);
            memcpy(dh, &dv, 16);
        }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 sv = i8_ld_cs_u2(sc_base + (size_t)kg * sc_step);
        const int8_t* sc8 = reinterpret_cast<const int8_t*>(&sv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t b0, b1; dec_q4c_b<KIND>(qw[j], b0, b1);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            float sw0, sw1; shfl_row_pair(__half2float(dh[j]) * float(sc8[j]), t, sw0, sw1);
            acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
            acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
            acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
            acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

template <int KIND>
__device__ __forceinline__ void i8tc_q4c_m32_impl(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint2* sc_base = SC + nb * 8 + grp;
    const uint4* d_base = D + nb * 8 + grp;

    int prev_sb = -1;
    half dh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step);
            memcpy(dh, &dv, 16);
        }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 sv = i8_ld_cs_u2(sc_base + (size_t)kg * sc_step);
        const int8_t* sc8 = reinterpret_cast<const int8_t*>(&sv);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t b0, b1; dec_q4c_b<KIND>(qw[j], b0, b1);
            float sw0, sw1; shfl_row_pair(__half2float(dh[j]) * float(sc8[j]), t, sw0, sw1);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            acc0[j][0] = fmaf(float(d0), da0 * sw0, acc0[j][0]);
            acc0[j][1] = fmaf(float(d1), da0 * sw1, acc0[j][1]);
            acc0[j][2] = fmaf(float(d2), da1 * sw0, acc0[j][2]);
            acc0[j][3] = fmaf(float(d3), da1 * sw1, acc0[j][3]);
            d0 = d1 = d2 = d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, c0, c1, c2, c3, b0, b1);
            acc1[j][0] = fmaf(float(d0), dc0 * sw0, acc1[j][0]);
            acc1[j][1] = fmaf(float(d1), dc0 * sw1, acc1[j][1]);
            acc1[j][2] = fmaf(float(d2), dc1 * sw0, acc1[j][2]);
            acc1[j][3] = fmaf(float(d3), dc1 * sw1, acc1[j][3]);
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ void tllm_repack_iq3s_i8tc(uint4* q, uint2* sc, uint4* d, const uint8_t* s, int K, int nr, int np) { repack_q4c_i8tc_impl<0>(q, sc, d, s, K, nr, np); }
extern "C" __global__ void tllm_repack_iq3xxs_i8tc(uint4* q, uint2* sc, uint4* d, const uint8_t* s, int K, int nr, int np) { repack_q4c_i8tc_impl<1>(q, sc, d, s, K, nr, np); }
extern "C" __global__ void tllm_repack_iq4xs_i8tc(uint4* q, uint2* sc, uint4* d, const uint8_t* s, int K, int nr, int np) { repack_q4c_i8tc_impl<2>(q, sc, d, s, K, nr, np); }

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_iq3s_m16_at(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int M, int K, int nr, int kg) { i8tc_q4c_m16_impl<0>(o, a, q, sc, d, M, K, nr, kg); }
extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_iq3xxs_m16_at(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int M, int K, int nr, int kg) { i8tc_q4c_m16_impl<1>(o, a, q, sc, d, M, K, nr, kg); }
extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_iq4xs_m16_at(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int M, int K, int nr, int kg) { i8tc_q4c_m16_impl<2>(o, a, q, sc, d, M, K, nr, kg); }

extern "C" __global__ __launch_bounds__(128, 4) void tllm_i8tc_iq3s_m32_at(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int M, int K, int nr, int kg) { i8tc_q4c_m32_impl<0>(o, a, q, sc, d, M, K, nr, kg); }
extern "C" __global__ __launch_bounds__(128, 4) void tllm_i8tc_iq3xxs_m32_at(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int M, int K, int nr, int kg) { i8tc_q4c_m32_impl<1>(o, a, q, sc, d, M, K, nr, kg); }
extern "C" __global__ __launch_bounds__(128, 4) void tllm_i8tc_iq4xs_m32_at(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int M, int K, int nr, int kg) { i8tc_q4c_m32_impl<2>(o, a, q, sc, d, M, K, nr, kg); }

/* ============================================================================================
 * 4. TLLM-INT8 IQ2P3 (`3.3125 bpw`: IQ2_{XXS,XS,S}, -1.95 GB vs TLLM-W4 on Ora!)
 *    MAG : `[K/32,  N_pad/64, 32]` uint4 (2.000 bpw: 16B/lane = 8 n8 x 8 k x 2b interleaved for `prmt`)
 *    SGN : `[K/32,  N_pad/64, 32]` uint2 (1.000 bpw:  8B/lane = 8 n8 x (lo4 | hi4<<4))
 *    SC  : `[K/32,  N_pad/64,  8]` uint2 (0.250 bpw:  8B/grp  = 8 n8 x (sc_lo4 | sc_hi4<<4))
 *    D   : `[K/256, N_pad/64,  8]` uint4 (0.0625 bpw: 8 f16 (d * 0.125), amortized 8:1)
 * ============================================================================================ */
template <int IQ2_TY>
__device__ __forceinline__ void repack_iq2_i8tc_impl(
    uint4* __restrict__ out_mag, uint2* __restrict__ out_sgn,
    uint2* __restrict__ out_sc, uint4* __restrict__ out_d,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks, sb = kg >> 3, ib = kg & 7;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    constexpr size_t BSZ = (IQ2_TY == TLLM_GGML_IQ2XXS) ? 66 : ((IQ2_TY == TLLM_GGML_IQ2XS) ? 74 : 82);
    const size_t row_bytes = (size_t)(K >> 8) * BSZ;

    auto ld_ms = [&](const uint8_t* sp, int j32, uint32_t& m_out, uint32_t& s_out) {
        int g4 = j32 >> 3, e = j32 & 7;
        uint32_t g0, g1, sb8;
        if constexpr (IQ2_TY == TLLM_GGML_IQ2XXS) {
            uint32_t q2 = i8_ld_u32_ua(sp + 2 + 8 * ib), aux = i8_ld_u32_ua(sp + 6 + 8 * ib);
            uint32_t gi = (q2 >> (8 * g4)) & 0xFFu;
            g0 = IQ2XXS_GRID[gi * 2]; g1 = IQ2XXS_GRID[gi * 2 + 1];
            sb8 = i8_ksigns(aux >> (7 * g4));
        } else if constexpr (IQ2_TY == TLLM_GGML_IQ2XS) {
            uint32_t v = i8_ld_u16_ua(sp + 2 + (4 * ib + g4) * 2), gi = v & 0x1FFu;
            g0 = IQ2XS_GRID[gi * 2]; g1 = IQ2XS_GRID[gi * 2 + 1];
            sb8 = i8_ksigns(v >> 9);
        } else {
            uint32_t qs = sp[2 + 4 * ib + g4], qh = sp[66 + ib];
            uint32_t gi = qs | ((qh << (8 - 2 * g4)) & 0x300u);
            g0 = IQ2S_GRID[gi * 2]; g1 = IQ2S_GRID[gi * 2 + 1];
            sb8 = sp[34 + 4 * ib + g4];
        }
        uint32_t mag = (((e < 4) ? g0 : g1) >> (8 * (e & 3))) & 0xFFu;
        m_out = (mag == 8u) ? 0u : ((mag == 25u) ? 1u : 2u);
        s_out = (sb8 >> e) & 1u;
    };

    uint16_t mw[8];
    uint8_t  sw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t mp = 0, spb = 0;
        if (row < N_real) {
            const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * BSZ;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t m0, s0, m1, s1;
                ld_ms(sp, t * 4 + e, m0, s0);
                ld_ms(sp, 16 + t * 4 + e, m1, s1);
                mp |= (m0 << (e * 4)) | (m1 << (e * 4 + 2));
                spb |= (s0 << e) | (s1 << (e + 4));
            }
        }
        mw[j] = (uint16_t)mp;
        sw[j] = (uint8_t)spb;
    }
    uint4 mv; memcpy(&mv, mw, 16);
    uint2 sv; memcpy(&sv, sw, 8);
    out_mag[(size_t)gid * 32 + lane] = mv;
    out_sgn[(size_t)gid * 32 + lane] = sv;

    if (t == 0) {
        uint8_t scb[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) scb[j] = 0;
            else {
                const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * BSZ;
                if constexpr (IQ2_TY == TLLM_GGML_IQ2XXS) {
                    uint32_t sc = i8_ld_u32_ua(sp + 6 + 8 * ib) >> 28;
                    scb[j] = (uint8_t)(sc | (sc << 4));
                } else if constexpr (IQ2_TY == TLLM_GGML_IQ2XS) {
                    scb[j] = sp[66 + ib];
                } else {
                    scb[j] = sp[74 + ib];
                }
            }
        }
        uint2 scv; memcpy(&scv, scb, 8);
        out_sc[(size_t)gid * 8 + grp] = scv;

        if (ib == 0) {
            half dh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) dh[j] = __float2half(0.0f);
                else {
                    uint16_t u = i8_ld_u16_ua(src + (size_t)row * row_bytes + (size_t)sb * BSZ);
                    dh[j] = __hmul(*reinterpret_cast<const half*>(&u), __float2half_rn(0.125f));
                }
            }
            out_d[((size_t)sb * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(dh);
        }
    }
}

extern "C" __global__ void tllm_repack_iq2xxs_i8tc(uint4* m, uint2* sg, uint2* sc, uint4* d, const uint8_t* s, int K, int nr, int np) { repack_iq2_i8tc_impl<TLLM_GGML_IQ2XXS>(m, sg, sc, d, s, K, nr, np); }
extern "C" __global__ void tllm_repack_iq2xs_i8tc(uint4* m, uint2* sg, uint2* sc, uint4* d, const uint8_t* s, int K, int nr, int np) { repack_iq2_i8tc_impl<TLLM_GGML_IQ2XS>(m, sg, sc, d, s, K, nr, np); }
extern "C" __global__ void tllm_repack_iq2s_i8tc(uint4* m, uint2* sg, uint2* sc, uint4* d, const uint8_t* s, int K, int nr, int np) { repack_iq2_i8tc_impl<TLLM_GGML_IQ2S>(m, sg, sc, d, s, K, nr, np); }

__device__ __forceinline__ uint32_t iq2_q4_to_s8(uint32_t nibs16) {
    /* Map 4 nibbles `c in {0..5}` -> `{-43,-25,-8,8,25,43}` in 2 ops: AND + PRMT! */
    return __byte_perm(0x08F8E7D5u, 0x00002B19u, nibs16 & 0x7777u);
}

template <int IQ2_TY>
__device__ __forceinline__ void repack_iq2_q4_i8tc_impl(
    uint4* __restrict__ out_q, uint2* __restrict__ out_sc, uint4* __restrict__ out_d,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks, sb = kg >> 3, ib = kg & 7;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    constexpr size_t BSZ = (IQ2_TY == TLLM_GGML_IQ2XXS) ? 66 : ((IQ2_TY == TLLM_GGML_IQ2XS) ? 74 : 82);
    const size_t row_bytes = (size_t)(K >> 8) * BSZ;

    auto ld_c = [&](const uint8_t* sp, int j32) -> uint32_t {
        int g4 = j32 >> 3, e = j32 & 7;
        uint32_t g0, g1, sb8;
        if constexpr (IQ2_TY == TLLM_GGML_IQ2XXS) {
            uint32_t q2 = i8_ld_u32_ua(sp + 2 + 8 * ib), aux = i8_ld_u32_ua(sp + 6 + 8 * ib);
            uint32_t gi = (q2 >> (8 * g4)) & 0xFFu;
            g0 = IQ2XXS_GRID[gi * 2]; g1 = IQ2XXS_GRID[gi * 2 + 1];
            sb8 = i8_ksigns(aux >> (7 * g4));
        } else if constexpr (IQ2_TY == TLLM_GGML_IQ2XS) {
            uint32_t v = i8_ld_u16_ua(sp + 2 + (4 * ib + g4) * 2), gi = v & 0x1FFu;
            g0 = IQ2XS_GRID[gi * 2]; g1 = IQ2XS_GRID[gi * 2 + 1];
            sb8 = i8_ksigns(v >> 9);
        } else {
            uint32_t qs = sp[2 + 4 * ib + g4], qh = sp[66 + ib];
            uint32_t gi = qs | ((qh << (8 - 2 * g4)) & 0x300u);
            g0 = IQ2S_GRID[gi * 2]; g1 = IQ2S_GRID[gi * 2 + 1];
            sb8 = sp[34 + 4 * ib + g4];
        }
        uint32_t mag = (((e < 4) ? g0 : g1) >> (8 * (e & 3))) & 0xFFu;
        uint32_t m = (mag == 8u) ? 0u : ((mag == 25u) ? 1u : 2u);
        uint32_t s = (sb8 >> e) & 1u;
        return s ? (2u - m) : (3u + m); /* 0:-43, 1:-25, 2:-8, 3:+8, 4:+25, 5:+43 */
    };

    uint32_t w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t lo = 0, hi = 0;
        if (row < N_real) {
            const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * BSZ;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                lo |= ld_c(sp, t * 4 + e) << (e * 4);
                hi |= ld_c(sp, 16 + t * 4 + e) << (e * 4);
            }
        }
        w[j] = lo | (hi << 16);
    }
    uint4* dst = out_q + (size_t)gid * 64;
    dst[lane]      = make_uint4(w[0], w[1], w[2], w[3]);
    dst[lane + 32] = make_uint4(w[4], w[5], w[6], w[7]);

    if (t == 0) {
        uint8_t scb[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) scb[j] = 0;
            else {
                const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * BSZ;
                if constexpr (IQ2_TY == TLLM_GGML_IQ2XXS) {
                    uint32_t sc = i8_ld_u32_ua(sp + 6 + 8 * ib) >> 28;
                    scb[j] = (uint8_t)(1u + 2u * sc);
                } else if constexpr (IQ2_TY == TLLM_GGML_IQ2XS) {
                    scb[j] = sp[66 + ib];
                } else {
                    scb[j] = sp[74 + ib];
                }
            }
        }
        uint2 scv; memcpy(&scv, scb, 8);
        out_sc[(size_t)gid * 8 + grp] = scv;
        if (ib == 0) {
            half dh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) dh[j] = __float2half(0.0f);
                else {
                    uint16_t u = i8_ld_u16_ua(src + (size_t)row * row_bytes + (size_t)sb * BSZ);
                    dh[j] = __hmul(*reinterpret_cast<const half*>(&u), __float2half_rn(0.125f));
                }
            }
            out_d[((size_t)sb * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(dh);
        }
    }
}

extern "C" __global__ void tllm_repack_iq2xxs_q4_i8tc(uint4* q, uint2* sc, uint4* d, const uint8_t* s, int K, int nr, int np) { repack_iq2_q4_i8tc_impl<TLLM_GGML_IQ2XXS>(q, sc, d, s, K, nr, np); }
extern "C" __global__ void tllm_repack_iq2xs_q4_i8tc(uint4* q, uint2* sc, uint4* d, const uint8_t* s, int K, int nr, int np) { repack_iq2_q4_i8tc_impl<TLLM_GGML_IQ2XS>(q, sc, d, s, K, nr, np); }
extern "C" __global__ void tllm_repack_iq2s_q4_i8tc(uint4* q, uint2* sc, uint4* d, const uint8_t* s, int K, int nr, int np) { repack_iq2_q4_i8tc_impl<TLLM_GGML_IQ2S>(q, sc, d, s, K, nr, np); }

/* IQ2_XXS Q4 (1 scale per 32-K group -> 1 mma.m16n8k32.s8, 2-op PRMT decode!) */
extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_iq2xxs_q4_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint2* sc_base = SC + nb * 8 + grp;
    const uint4* d_base = D + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 sv = i8_ld_cs_u2(sc_base + (size_t)kg * sc_step);
        const uint8_t* sc8 = reinterpret_cast<const uint8_t*>(&sv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j];
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, iq2_q4_to_s8(u), iq2_q4_to_s8(u >> 16));
            float sw0, sw1; shfl_row_pair(__half2float(dh[j]) * float(sc8[j]), t, sw0, sw1);
            acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
            acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
            acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
            acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

/* IQ2_XS / IQ2_S Q4 (per-16 scale, 2-op PRMT decode, ZERO SGN load, ZERO iq2_apply_sign!) */
extern "C" __global__ __launch_bounds__(128, 5) void tllm_i8tc_iq2q4_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint2* sc_base = SC + nb * 8 + grp;
    const uint4* d_base = D + nb * 8 + grp;
    int prev_sb = -1; float d0_sb[8], d1_sb[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step);
            const half* dh = reinterpret_cast<const half*>(&dv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) shfl_row_pair(__half2float(dh[j]), t, d0_sb[j], d1_sb[j]);
        }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 sv = i8_ld_cs_u2(sc_base + (size_t)kg * sc_step);
        const uint8_t* scb = reinterpret_cast<const uint8_t*>(&sv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], scp = scb[j];
            int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, a0, a1, iq2_q4_to_s8(u));
            mma_m16n8k16_s8s8(h0, h1, h2, h3, a2, a3, iq2_q4_to_s8(u >> 16));
            uint32_t sc_me = (1u + 2u * (scp & 0xFu)) | ((1u + 2u * (scp >> 4)) << 8);
            uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
            uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
            int32_t slo0 = (int32_t)(p0 & 0xFFu), shi0 = (int32_t)(p0 >> 8);
            int32_t slo1 = (int32_t)(p1 & 0xFFu), shi1 = (int32_t)(p1 >> 8);
            acc[j][0] = fmaf(float(l0 * slo0 + h0 * shi0), da0 * d0_sb[j], acc[j][0]);
            acc[j][1] = fmaf(float(l1 * slo1 + h1 * shi1), da0 * d1_sb[j], acc[j][1]);
            acc[j][2] = fmaf(float(l2 * slo0 + h2 * shi0), da1 * d0_sb[j], acc[j][2]);
            acc[j][3] = fmaf(float(l3 * slo1 + h3 * shi1), da1 * d1_sb[j], acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 4) void tllm_i8tc_iq2xxs_q4_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint2* sc_base = SC + nb * 8 + grp;
    const uint4* d_base = D + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 sv = i8_ld_cs_u2(sc_base + (size_t)kg * sc_step);
        const uint8_t* sc8 = reinterpret_cast<const uint8_t*>(&sv);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], b0 = iq2_q4_to_s8(u), b1 = iq2_q4_to_s8(u >> 16);
            float sw0, sw1; shfl_row_pair(__half2float(dh[j]) * float(sc8[j]), t, sw0, sw1);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            acc0[j][0] = fmaf(float(d0), da0 * sw0, acc0[j][0]);
            acc0[j][1] = fmaf(float(d1), da0 * sw1, acc0[j][1]);
            acc0[j][2] = fmaf(float(d2), da1 * sw0, acc0[j][2]);
            acc0[j][3] = fmaf(float(d3), da1 * sw1, acc0[j][3]);
            d0 = d1 = d2 = d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, c0, c1, c2, c3, b0, b1);
            acc1[j][0] = fmaf(float(d0), dc0 * sw0, acc1[j][0]);
            acc1[j][1] = fmaf(float(d1), dc0 * sw1, acc1[j][1]);
            acc1[j][2] = fmaf(float(d2), dc1 * sw0, acc1[j][2]);
            acc1[j][3] = fmaf(float(d3), dc1 * sw1, acc1[j][3]);
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 3) void tllm_i8tc_iq2q4_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint2* sc_base = SC + nb * 8 + grp;
    const uint4* d_base = D + nb * 8 + grp;
    int prev_sb = -1; float d0_sb[8], d1_sb[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step);
            const half* dh = reinterpret_cast<const half*>(&dv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) shfl_row_pair(__half2float(dh[j]), t, d0_sb[j], d1_sb[j]);
        }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 sv = i8_ld_cs_u2(sc_base + (size_t)kg * sc_step);
        const uint8_t* scb = reinterpret_cast<const uint8_t*>(&sv);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], b0 = iq2_q4_to_s8(u), b1 = iq2_q4_to_s8(u >> 16), scp = scb[j];
            uint32_t sc_me = (1u + 2u * (scp & 0xFu)) | ((1u + 2u * (scp >> 4)) << 8);
            uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
            uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
            int32_t slo0 = (int32_t)(p0 & 0xFFu), shi0 = (int32_t)(p0 >> 8);
            int32_t slo1 = (int32_t)(p1 & 0xFFu), shi1 = (int32_t)(p1 >> 8);
            int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, a0, a1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, a2, a3, b1);
            acc0[j][0] = fmaf(float(l0 * slo0 + h0 * shi0), da0 * d0_sb[j], acc0[j][0]);
            acc0[j][1] = fmaf(float(l1 * slo1 + h1 * shi1), da0 * d1_sb[j], acc0[j][1]);
            acc0[j][2] = fmaf(float(l2 * slo0 + h2 * shi0), da1 * d0_sb[j], acc0[j][2]);
            acc0[j][3] = fmaf(float(l3 * slo1 + h3 * shi1), da1 * d1_sb[j], acc0[j][3]);
            l0 = l1 = l2 = l3 = h0 = h1 = h2 = h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, c0, c1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, c2, c3, b1);
            acc1[j][0] = fmaf(float(l0 * slo0 + h0 * shi0), dc0 * d0_sb[j], acc1[j][0]);
            acc1[j][1] = fmaf(float(l1 * slo1 + h1 * shi1), dc0 * d1_sb[j], acc1[j][1]);
            acc1[j][2] = fmaf(float(l2 * slo0 + h2 * shi0), dc1 * d0_sb[j], acc1[j][2]);
            acc1[j][3] = fmaf(float(l3 * slo1 + h3 * shi1), dc1 * d1_sb[j], acc1[j][3]);
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_iq2_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG, const uint2* __restrict__ SGN,
    const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG + nb * 32 + lane;
    const uint2* sgn_base = SGN + nb * 32 + lane;
    const uint2* sc_base  = SC  + nb * 8 + grp;
    const uint4* d_base   = D   + nb * 8 + grp;

    int prev_sb = -1;
    float d0_sb[8], d1_sb[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step);
            const half* dh = reinterpret_cast<const half*>(&dv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                shfl_row_pair(__half2float(dh[j]), t, d0_sb[j], d1_sb[j]);
            }
        }
        uint4 mv = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j], scp = scb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;
            int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, a0, a1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, a2, a3, b1);
            /* Pack (sc_lo, sc_hi) in 1 uint32_t -> 2 shfls total, exact int32 IMAD, zero H2F/F2H! */
            uint32_t sc_me = (1u + 2u * (scp & 0xFu)) | ((1u + 2u * (scp >> 4)) << 8);
            uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
            uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
            int32_t slo0 = (int32_t)(p0 & 0xFFu), shi0 = (int32_t)(p0 >> 8);
            int32_t slo1 = (int32_t)(p1 & 0xFFu), shi1 = (int32_t)(p1 >> 8);
            float w0 = da0 * d0_sb[j], w1 = da0 * d1_sb[j];
            float w2 = da1 * d0_sb[j], w3 = da1 * d1_sb[j];
            acc[j][0] = fmaf(float(l0 * slo0 + h0 * shi0), w0, acc[j][0]);
            acc[j][1] = fmaf(float(l1 * slo1 + h1 * shi1), w1, acc[j][1]);
            acc[j][2] = fmaf(float(l2 * slo0 + h2 * shi0), w2, acc[j][2]);
            acc[j][3] = fmaf(float(l3 * slo1 + h3 * shi1), w3, acc[j][3]);
        }
    }
    extern __shared__ float sr[];
    i8tc_epilogue_m16(out, sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 4) void tllm_i8tc_iq2_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG, const uint2* __restrict__ SGN,
    const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG + nb * 32 + lane;
    const uint2* sgn_base = SGN + nb * 32 + lane;
    const uint2* sc_base  = SC  + nb * 8 + grp;
    const uint4* d_base   = D   + nb * 8 + grp;

    int prev_sb = -1;
    half dh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step);
            memcpy(dh, &dv, 16);
        }
        uint4 mv = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j], scp = scb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            float dj = __half2float(dh[j]);
            float sl0, sl1, sh0, sh1;
            shfl_row_pair(dj * float(1u + 2u * (scp & 0xFu)), t, sl0, sl1);
            shfl_row_pair(dj * float(1u + 2u * (scp >> 4)),   t, sh0, sh1);
            int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, a0, a1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, a2, a3, b1);
            acc0[j][0] = fmaf(fmaf(float(l0), sl0, float(h0) * sh0), da0, acc0[j][0]);
            acc0[j][1] = fmaf(fmaf(float(l1), sl1, float(h1) * sh1), da0, acc0[j][1]);
            acc0[j][2] = fmaf(fmaf(float(l2), sl0, float(h2) * sh0), da1, acc0[j][2]);
            acc0[j][3] = fmaf(fmaf(float(l3), sl1, float(h3) * sh1), da1, acc0[j][3]);
            l0 = l1 = l2 = l3 = h0 = h1 = h2 = h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, c0, c1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, c2, c3, b1);
            acc1[j][0] = fmaf(fmaf(float(l0), sl0, float(h0) * sh0), dc0, acc1[j][0]);
            acc1[j][1] = fmaf(fmaf(float(l1), sl1, float(h1) * sh1), dc0, acc1[j][1]);
            acc1[j][2] = fmaf(fmaf(float(l2), sl0, float(h2) * sh0), dc1, acc1[j][2]);
            acc1[j][3] = fmaf(fmaf(float(l3), sl1, float(h3) * sh1), dc1, acc1[j][3]);
        }
    }
    extern __shared__ float sr[];
    i8tc_epilogue_m32(out, sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

/* ============================================================================================
 * 5. TLLM-INT8 Zero-Atomic `m=1` `dp4a` GEMV Suite (reuses EXACT same packed weights!)
 *    - ZERO `memset_zeros`, ZERO `atomicAdd`, ZERO `shfl_row_pair`, ZERO wasted MMA rows!
 *    - Native `dp4a.u32.s32` (`Q4_K`: u8 q4 x s8 ActQ8 in 1 instr!) and `dp4a.s32.s32`.
 *    - 1 CTA = 64 output rows (`4` warps split `K`, `1` final `3*64` smem reduce -> direct store).
 * ============================================================================================ */
__device__ __forceinline__ int32_t i8_dp4a_u8s8(uint32_t wu, uint32_t as, int32_t c) {
    int32_t d;
    asm volatile("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(wu), "r"(as), "r"(c));
    return d;
}
__device__ __forceinline__ int32_t i8_dp4a_s8s8(uint32_t ws, uint32_t as, int32_t c) {
    int32_t d;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(ws), "r"(as), "r"(c));
    return d;
}
__device__ __forceinline__ void i8_m1_epilogue(float* __restrict__ out, float acc[8], int warp, int grp, int t, int n0, int N_real) {
    if (warp > 0 && t == 0) {
        float* wp = i8_sr + (warp - 1) * 64 + grp;
        #pragma unroll
        for (int j = 0; j < 8; ++j) wp[j * 8] = acc[j];
    }
    __syncthreads();
    if (warp == 0 && t == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int col = n0 + j * 8 + grp;
            if (col < N_real) {
                float s = acc[j];
                #pragma unroll
                for (int w = 0; w < 3; ++w) s += i8_sr[w * 64 + j * 8 + grp];
                out[col] = s;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_q8_0(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ S, int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 128, s_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 128 + lane;
    const uint4* s_base = S + nb * 8 + grp;
    for (int kg = warp; kg < k_grps; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 q0 = i8_ld_cs_u4(qp), q1 = i8_ld_cs_u4(qp + 32), q2 = i8_ld_cs_u4(qp + 64), q3 = i8_ld_cs_u4(qp + 96);
        uint4 sv = i8_ld_cs_u4(s_base + (size_t)kg * s_step);
        const half* sh = reinterpret_cast<const half*>(&sv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        const uint32_t b[8][2] = {{q0.x,q0.y},{q0.z,q0.w},{q1.x,q1.y},{q1.z,q1.w},{q2.x,q2.y},{q2.z,q2.w},{q3.x,q3.y},{q3.z,q3.w}};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int32_t d = i8_dp4a_s8s8(b[j][1], a2, i8_dp4a_s8s8(b[j][0], a0, 0));
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (t == 0) acc[j] = fmaf(float(d), da * __half2float(sh[j]), acc[j]);
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_q4k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ SM, const uint4* __restrict__ DD,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 64, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint4* sm_base = SM + nb * 8 + grp;
    const uint4* dd_base = DD + nb * 16 + grp * 2;
    int prev_sb = -1; half dh[8], mh[8];
    for (int kg = warp; kg < k_grps; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step);
            uint4 mv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step + 1);
            memcpy(dh, &dv, 16); memcpy(mh, &mv, 16);
        }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint4 smv = i8_ld_cs_u4(sm_base + (size_t)kg * sm_step);
        const uint8_t* su = reinterpret_cast<const uint8_t*>(&smv);
        const uint8_t* mu = su + 8;
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        int32_t sa = *reinterpret_cast<const int32_t*>(bp + 4);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j];
            int32_t d = i8_dp4a_u8s8((u >> 4) & 0x0F0F0F0Fu, a2, i8_dp4a_u8s8(u & 0x0F0F0F0Fu, a0, 0));
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (t == 0) {
                float sw = __half2float(dh[j]) * float(su[j]);
                float mn = __half2float(mh[j]) * float(mu[j]);
                acc[j] = fmaf(fmaf(float(d), sw, -float(sa) * mn), da, acc[j]);
            }
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

template <int KIND>
__device__ __forceinline__ void i8_m1_q4c_impl(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint2* sc_base = SC + nb * 8 + grp;
    const uint4* d_base = D + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = warp; kg < k_grps; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 sv = i8_ld_cs_u2(sc_base + (size_t)kg * sc_step);
        const int8_t* sc8 = reinterpret_cast<const int8_t*>(&sv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], b0, b1;
            if constexpr (KIND == 3) { b0 = iq2_q4_to_s8(u); b1 = iq2_q4_to_s8(u >> 16); }
            else { dec_q4c_b<KIND>(u, b0, b1); }
            int32_t d = i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0));
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (t == 0) acc[j] = fmaf(float(d), da * __half2float(dh[j]) * float(sc8[j]), acc[j]);
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_iq3s(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int K, int nr) { i8_m1_q4c_impl<0>(o, a, q, sc, d, K, nr); }
extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_iq3xxs(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int K, int nr) { i8_m1_q4c_impl<1>(o, a, q, sc, d, K, nr); }
extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_iq4xs(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int K, int nr) { i8_m1_q4c_impl<2>(o, a, q, sc, d, K, nr); }
extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_iq2xxs_q4(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int K, int nr) { i8_m1_q4c_impl<3>(o, a, q, sc, d, K, nr); }

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_iq2q4(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint2* sc_base = SC + nb * 8 + grp;
    const uint4* d_base = D + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = warp; kg < k_grps; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 sv = i8_ld_cs_u2(sc_base + (size_t)kg * sc_step);
        const uint8_t* scb = reinterpret_cast<const uint8_t*>(&sv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], scp = scb[j];
            int32_t dl = i8_dp4a_s8s8(iq2_q4_to_s8(u), a0, 0);
            int32_t dh_i = i8_dp4a_s8s8(iq2_q4_to_s8(u >> 16), a2, 0);
            dl += __shfl_down_sync(0xFFFFFFFFu, dl, 2); dl += __shfl_down_sync(0xFFFFFFFFu, dl, 1);
            dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 2); dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 1);
            if (t == 0) {
                int32_t slo = (int32_t)(1u + 2u * (scp & 0xFu)), shi = (int32_t)(1u + 2u * (scp >> 4));
                acc[j] = fmaf(float(dl * slo + dh_i * shi), da * __half2float(dh[j]), acc[j]);
            }
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}


/* ============================================================================================
 * 6. TLLM-INT8 NVFP4 (`1.000x` exact raw VRAM: 4.50 bpw = 4.00 bpw Q + 0.50 bpw raw UE4M3!)
 *    - Exact doubled E2M1 decode (`{0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}`) via branchless
 *      2-PRMT + MSB sign-extend PRMT + LOP3 (adapted from Niko1221/Strata, MIT, iq_kernels.cu:2026-2077).
 *    - Exact `0.5 * ue4m3` scale decoded branchlessly in `f32` with zero I2F (zero FP16 bias, zero `D` plane!).
 *    - Covers `Dory2 4B NVFP4` (208/208 quantized matrices -> 2x Tensor-Core throughput!).
 * ============================================================================================ */
__device__ __forceinline__ uint32_t nvfp4_nibs_to_s8(uint32_t q) {
    /*
     * Branchless E2M1x4 (low nibble of each byte) -> doubled s8x4 decode.
     * Adapted from Niko1221/Strata (MIT, iq_kernels.cu:2026-2077).
     */
    uint32_t sel = (q & 0x7u) | (((q >> 8) & 0x7u) << 4) | (((q >> 16) & 0x7u) << 8) | (((q >> 24) & 0x7u) << 12);
    uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    uint32_t sm;
    // Inline PTX preserves selector bit 3 (0x8 = sign-replicate bit 7); CUDA `__byte_perm` strips `& 0x7777`!
    asm("prmt.b32 %0, %1, %2, 0xba98;" : "=r"(sm) : "r"(q << 4), "r"(0u));
    return (pos & ~sm) | (neg & sm);
}
__device__ __forceinline__ float i8_ue4m3_half(uint32_t x) {
    /*
     * Branchless zero-I2F UE4M3 -> 0.5 * f32 decode (bit-exact for all x in 0..255; 0x00, 0x7F -> 0.0f).
     * Adapted from Niko1221/Strata (MIT, iq_kernels.cu:2026-2077).
     */
    uint32_t u = (x & 0x7Fu) << 20;
    bool is_sub = (x & 0x78u) == 0u;
    float r = __uint_as_float(u + (is_sub ? 0x3C000000u : 0x3B800000u))
            - (is_sub ? (1.0f / 128.0f) : 0.0f);
    return (x == 0x7Fu) ? 0.0f : r;
}
__device__ __forceinline__ uint32_t ld_nvfp4_4nibs(const uint8_t* qp, int t) {
    /* Low nibbles of bytes 0..7 are elems 0..7; high nibbles of bytes 0..7 are elems 8..15. */
    uint32_t b = i8_ld_u32_ua(qp + ((t & 1) << 2));
    uint32_t sh = (t >= 2) ? 4u : 0u;
    return (b >> sh) & 0x0F0F0F0Fu;
}
__device__ __forceinline__ uint32_t pack_4nibs_16(uint32_t b4) {
    return (b4 & 0xFu) | (((b4 >> 8) & 0xFu) << 4) | (((b4 >> 16) & 0xFu) << 8) | (((b4 >> 24) & 0xFu) << 12);
}

extern "C" __global__ void tllm_repack_nvfp4_i8tc(
    uint4* __restrict__ out_q, uint4* __restrict__ out_sc,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks, blk = kg >> 1, s0 = (kg & 1) << 1, s1 = s0 + 1;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)(K >> 6) * 36;

    uint32_t w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        if (row >= N_real) w[j] = 0u;
        else {
            const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)blk * 36;
            uint32_t lo = pack_4nibs_16(ld_nvfp4_4nibs(sp + 4 + s0 * 8, t));
            uint32_t hi = pack_4nibs_16(ld_nvfp4_4nibs(sp + 4 + s1 * 8, t));
            w[j] = lo | (hi << 16);
        }
    }
    uint4* dst = out_q + (size_t)gid * 64;
    dst[lane]      = make_uint4(w[0], w[1], w[2], w[3]);
    dst[lane + 32] = make_uint4(w[4], w[5], w[6], w[7]);

    if (t == 0) {
        uint8_t scb[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) { scb[j * 2] = 0; scb[j * 2 + 1] = 0; }
            else {
                const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)blk * 36;
                scb[j * 2]     = sp[s0];
                scb[j * 2 + 1] = sp[s1];
            }
        }
        uint4 sv; memcpy(&sv, scb, 16);
        out_sc[(size_t)gid * 8 + grp] = sv;
    }
}

__device__ __forceinline__ uint32_t nvfp4_p16_to_s8(uint32_t p16) {
    /*
     * Branchless 4 packed 4-bit E2M1 nibbles (16b) -> 4 doubled s8 bytes (32b).
     * Uses p16 nibbles directly for PRMT LUT lookups and PRMT MSB sign-extend (0x9D8C).
     * Adapted from Niko1221/Strata (MIT, iq_kernels.cu:2026-2077).
     */
    uint32_t sel = p16 & 0x7777u;
    uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    uint32_t sm;
    // Inline PTX preserves selector bit 3 (0x8 = sign-replicate bit 7); CUDA `__byte_perm` strips `& 0x7777`!
    asm("prmt.b32 %0, %1, %2, 0x9d8c;" : "=r"(sm) : "r"(p16), "r"(p16 << 4));
    return (pos & ~sm) | (neg & sm);
}

extern "C" __global__ __launch_bounds__(128, 5) void tllm_i8tc_nvfp4_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ SC,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint4* sc_base = SC + nb * 8 + grp;
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint4 sv = i8_ld_cs_u4(sc_base + (size_t)kg * sc_step);
        const uint8_t* scb = reinterpret_cast<const uint8_t*>(&sv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j];
            int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, a0, a1, nvfp4_p16_to_s8(u));
            mma_m16n8k16_s8s8(h0, h1, h2, h3, a2, a3, nvfp4_p16_to_s8(u >> 16));
            float sl0, sl1, sh0, sh1;
            shfl_row_pair(i8_ue4m3_half(scb[j * 2]),     t, sl0, sl1);
            shfl_row_pair(i8_ue4m3_half(scb[j * 2 + 1]), t, sh0, sh1);
            acc[j][0] = fmaf(fmaf(float(l0), sl0, float(h0) * sh0), da0, acc[j][0]);
            acc[j][1] = fmaf(fmaf(float(l1), sl1, float(h1) * sh1), da0, acc[j][1]);
            acc[j][2] = fmaf(fmaf(float(l2), sl0, float(h2) * sh0), da1, acc[j][2]);
            acc[j][3] = fmaf(fmaf(float(l3), sl1, float(h3) * sh1), da1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 3) void tllm_i8tc_nvfp4_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ SC,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint4* sc_base = SC + nb * 8 + grp;
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint4 sv = i8_ld_cs_u4(sc_base + (size_t)kg * sc_step);
        const uint8_t* scb = reinterpret_cast<const uint8_t*>(&sv);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], b0 = nvfp4_p16_to_s8(u), b1 = nvfp4_p16_to_s8(u >> 16);
            float sl0, sl1, sh0, sh1;
            shfl_row_pair(i8_ue4m3_half(scb[j * 2]),     t, sl0, sl1);
            shfl_row_pair(i8_ue4m3_half(scb[j * 2 + 1]), t, sh0, sh1);
            int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, a0, a1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, a2, a3, b1);
            acc0[j][0] = fmaf(fmaf(float(l0), sl0, float(h0) * sh0), da0, acc0[j][0]);
            acc0[j][1] = fmaf(fmaf(float(l1), sl1, float(h1) * sh1), da0, acc0[j][1]);
            acc0[j][2] = fmaf(fmaf(float(l2), sl0, float(h2) * sh0), da1, acc0[j][2]);
            acc0[j][3] = fmaf(fmaf(float(l3), sl1, float(h3) * sh1), da1, acc0[j][3]);
            l0 = l1 = l2 = l3 = h0 = h1 = h2 = h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, c0, c1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, c2, c3, b1);
            acc1[j][0] = fmaf(fmaf(float(l0), sl0, float(h0) * sh0), dc0, acc1[j][0]);
            acc1[j][1] = fmaf(fmaf(float(l1), sl1, float(h1) * sh1), dc0, acc1[j][1]);
            acc1[j][2] = fmaf(fmaf(float(l2), sl0, float(h2) * sh0), dc1, acc1[j][2]);
            acc1[j][3] = fmaf(fmaf(float(l3), sl1, float(h3) * sh1), dc1, acc1[j][3]);
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_nvfp4(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ SC,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    const uint4* sc_base = SC + nb * 8 + grp;
    for (int kg = warp; kg < k_grps; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint4 sv = i8_ld_cs_u4(sc_base + (size_t)kg * sc_step);
        const uint8_t* scb = reinterpret_cast<const uint8_t*>(&sv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j];
            int32_t dl = i8_dp4a_s8s8(nvfp4_p16_to_s8(u), a0, 0);
            int32_t dh_i = i8_dp4a_s8s8(nvfp4_p16_to_s8(u >> 16), a2, 0);
            float sl = i8_ue4m3_half(scb[j * 2]), sh = i8_ue4m3_half(scb[j * 2 + 1]);
            acc[j] = fmaf(fmaf(float(dl), sl, float(dh_i) * sh), da, acc[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j] += __shfl_down_sync(0xFFFFFFFFu, acc[j], 2);
        acc[j] += __shfl_down_sync(0xFFFFFFFFu, acc[j], 1);
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}


/* ============================================================================================
 * 7. TLLM-INT8 Q2_K (`2.625 bpw = 1.000x` exact raw GGUF bytes!) & Q3_K (`3.5625 bpw = 1.036x`!)
 *    - Covers `Qwen4-35B-A3B-GSQ-RCO-Q3_K` (42 `Q2_K` + 71 `Q3_K` MoE expert tensors!).
 *    - `Q2_K`: exact `q2` (`u8` in `mma.s8.u8`) + per-16 `sc/min` + `dp4a` quad `sum_q_lo/hi`.
 *    - `Q3_K`: exact `q2` + `hm` (`__vsub4` -> `s8` in `{-4..3}`) + per-16 `i8` scale + `f16 d`.
 * ============================================================================================ */
__device__ __forceinline__ uint32_t q2_4_to_u8(uint32_t b) {
    return (b & 3u) | (((b >> 2) & 3u) << 8) | (((b >> 4) & 3u) << 16) | (((b >> 6) & 3u) << 24);
}
__device__ __forceinline__ uint32_t q3_4_to_s8(uint32_t b2, uint32_t hm4) {
    uint32_t u = q2_4_to_u8(b2);
    uint32_t sub = (((hm4 ^ 0xFu) * 0x00204081u) & 0x01010101u) << 2;
    return __vsub4(u, sub);
}
__device__ __forceinline__ int32_t i8_quad_sum_s8(uint32_t a) {
    int32_t s = i8_dp4a_s8s8(a, 0x01010101u, 0);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    return s;
}

extern "C" __global__ void tllm_repack_q2k_i8tc(
    uint4* __restrict__ out_q, uint4* __restrict__ out_sm, uint4* __restrict__ out_dd,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks, sb = kg >> 3, ib = kg & 7;
    const int half_i = ib >> 2, sh = (ib & 3) * 2;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)(K >> 8) * 84;

    uint16_t qw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t lo = 0, hi = 0;
        if (row < N_real) {
            const uint8_t* qp = src + (size_t)row * row_bytes + (size_t)sb * 84 + 16 + half_i * 32;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                lo |= ((uint32_t)((qp[t * 4 + e] >> sh) & 3u)) << (e * 2);
                hi |= ((uint32_t)((qp[16 + t * 4 + e] >> sh) & 3u)) << (e * 2);
            }
        }
        qw[j] = (uint16_t)(lo | (hi << 8));
    }
    uint4 qv; memcpy(&qv, qw, 16);
    out_q[(size_t)gid * 32 + lane] = qv;

    if (t == 0) {
        uint8_t smb[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) { smb[j * 2] = 0; smb[j * 2 + 1] = 0; }
            else {
                const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 84;
                smb[j * 2]     = sp[ib * 2];
                smb[j * 2 + 1] = sp[ib * 2 + 1];
            }
        }
        uint4 sv; memcpy(&sv, smb, 16);
        out_sm[(size_t)gid * 8 + grp] = sv;
        if (ib == 0) {
            half dh[8], mh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) { dh[j] = __float2half(0.0f); mh[j] = __float2half(0.0f); }
                else {
                    const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 84;
                    uint16_t ud = i8_ld_u16_ua(sp + 80), um = i8_ld_u16_ua(sp + 82);
                    dh[j] = *reinterpret_cast<const half*>(&ud);
                    mh[j] = *reinterpret_cast<const half*>(&um);
                }
            }
            size_t di = ((size_t)sb * n_blks + nb) * 16 + grp * 2;
            out_dd[di]     = *reinterpret_cast<uint4*>(dh);
            out_dd[di + 1] = *reinterpret_cast<uint4*>(mh);
        }
    }
}

extern "C" __global__ void tllm_repack_q3k_i8tc(
    uint4* __restrict__ out_q2, uint2* __restrict__ out_hm, uint4* __restrict__ out_scd,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks, sb = kg >> 3, ib = kg & 7;
    const int half_i = ib >> 2, sh = (ib & 3) * 2;
    const uint32_t mbit = 1u << ib;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)(K >> 8) * 110;

    uint16_t qw[8];
    uint8_t  hw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t lo = 0, hi = 0, hm = 0;
        if (row < N_real) {
            const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 110;
            const uint8_t* hmp = sp;
            const uint8_t* qp = sp + 32 + half_i * 32;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                lo |= ((uint32_t)((qp[t * 4 + e] >> sh) & 3u)) << (e * 2);
                hi |= ((uint32_t)((qp[16 + t * 4 + e] >> sh) & 3u)) << (e * 2);
                if (hmp[t * 4 + e] & mbit)      hm |= 1u << e;
                if (hmp[16 + t * 4 + e] & mbit) hm |= 1u << (e + 4);
            }
        }
        qw[j] = (uint16_t)(lo | (hi << 8));
        hw[j] = (uint8_t)hm;
    }
    uint4 qv; memcpy(&qv, qw, 16);
    uint2 hv; memcpy(&hv, hw, 8);
    out_q2[(size_t)gid * 32 + lane] = qv;
    out_hm[(size_t)gid * 32 + lane] = hv;

    if (t == 0) {
        int8_t scb[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) { scb[j * 2] = 0; scb[j * 2 + 1] = 0; }
            else {
                const uint8_t* sr = src + (size_t)row * row_bytes + (size_t)sb * 110 + 96;
                uint32_t a0 = i8_ld_u32_ua(sr), a1 = i8_ld_u32_ua(sr + 4), tmp = i8_ld_u32_ua(sr + 8);
                uint32_t u[4] = {
                    (a0 & 0x0F0F0F0Fu) | ((tmp & 0x03030303u) << 4),
                    (a1 & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4),
                    ((a0 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4),
                    ((a1 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4),
                };
                uint8_t sc16[16]; memcpy(sc16, u, 16);
                scb[j * 2]     = (int8_t)((int)sc16[ib * 2] - 32);
                scb[j * 2 + 1] = (int8_t)((int)sc16[ib * 2 + 1] - 32);
            }
        }
        uint4 sv; memcpy(&sv, scb, 16);
        out_scd[(size_t)gid * 8 + grp] = sv;
        if (ib == 0) {
            half dh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) dh[j] = __float2half(0.0f);
                else {
                    uint16_t ud = i8_ld_u16_ua(src + (size_t)row * row_bytes + (size_t)sb * 110 + 108);
                    dh[j] = *reinterpret_cast<const half*>(&ud);
                }
            }
            size_t d_base = (size_t)k_grps * n_blks * 8;
            out_scd[d_base + ((size_t)sb * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(dh);
        }
    }
}

__device__ __forceinline__ void mma_m16n8k16_s8u8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

extern "C" __global__ __launch_bounds__(128, 5) void tllm_i8tc_q2k_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ SM, const uint4* __restrict__ DD,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 32, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
    const uint4* q_base = Q + nb * 32 + lane;
    const uint4* sm_base = SM + nb * 8 + grp;
    const uint4* dd_base = DD + nb * 16 + grp * 2;
    int prev_sb = -1; half dh[8], mh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step);
            uint4 mv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step + 1);
            memcpy(dh, &dv, 16); memcpy(mh, &mv, 16);
        }
        uint4 qv = i8_ld_cs_u4(q_base + (size_t)kg * q_step);
        uint4 sv = i8_ld_cs_u4(sm_base + (size_t)kg * sm_step);
        const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
        const uint8_t* smb = reinterpret_cast<const uint8_t*>(&sv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        int32_t sl_a0 = i8_quad_sum_s8(a0), sl_a1 = i8_quad_sum_s8(a1);
        int32_t sh_a0 = i8_quad_sum_s8(a2), sh_a1 = i8_quad_sum_s8(a3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = qw[j], sm_lo = smb[j * 2], sm_hi = smb[j * 2 + 1];
            int32_t l0=0,l1=0,l2=0,l3=0, h0=0,h1=0,h2=0,h3=0;
            mma_m16n8k16_s8u8(l0,l1,l2,l3, a0,a1, q2_4_to_u8(q16));
            mma_m16n8k16_s8u8(h0,h1,h2,h3, a2,a3, q2_4_to_u8(q16 >> 8));
            float dj = __half2float(dh[j]), mj = __half2float(mh[j]);
            float dlo0, dlo1, dhi0, dhi1, mlo0, mlo1, mhi0, mhi1;
            shfl_row_pair(dj * float(sm_lo & 0xFu), t, dlo0, dlo1);
            shfl_row_pair(dj * float(sm_hi & 0xFu), t, dhi0, dhi1);
            shfl_row_pair(mj * float(sm_lo >> 4),   t, mlo0, mlo1);
            shfl_row_pair(mj * float(sm_hi >> 4),   t, mhi0, mhi1);
            acc[j][0] = fmaf(fmaf(float(l0), dlo0, float(h0) * dhi0) - (float(sl_a0) * mlo0 + float(sh_a0) * mhi0), da0, acc[j][0]);
            acc[j][1] = fmaf(fmaf(float(l1), dlo1, float(h1) * dhi1) - (float(sl_a0) * mlo1 + float(sh_a0) * mhi1), da0, acc[j][1]);
            acc[j][2] = fmaf(fmaf(float(l2), dlo0, float(h2) * dhi0) - (float(sl_a1) * mlo0 + float(sh_a1) * mhi0), da1, acc[j][2]);
            acc[j][3] = fmaf(fmaf(float(l3), dlo1, float(h3) * dhi1) - (float(sl_a1) * mlo1 + float(sh_a1) * mhi1), da1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 5) void tllm_i8tc_q3k_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q2, const uint2* __restrict__ HM, const uint4* __restrict__ SCD,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8;
    const uint4* q_base = Q2 + nb * 32 + lane;
    const uint2* hm_base = HM + nb * 32 + lane;
    const uint4* sc_base = SCD + nb * 8 + grp;
    const uint4* d_base  = SCD + (size_t)k_grps * n_blks * 8 + nb * 8 + grp;
    int prev_sb = -1; float d0_sb[8], d1_sb[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * sc_step);
            const half* dh = reinterpret_cast<const half*>(&dv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) shfl_row_pair(__half2float(dh[j]), t, d0_sb[j], d1_sb[j]);
        }
        uint4 qv = i8_ld_cs_u4(q_base + (size_t)kg * q_step);
        uint2 hv = i8_ld_cs_u2(hm_base + (size_t)kg * q_step);
        uint4 sv = i8_ld_cs_u4(sc_base + (size_t)kg * sc_step);
        const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
        const uint8_t* hmb = reinterpret_cast<const uint8_t*>(&hv);
        const int8_t* scb = reinterpret_cast<const int8_t*>(&sv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = qw[j], hm8 = hmb[j];
            int32_t l0=0,l1=0,l2=0,l3=0, h0=0,h1=0,h2=0,h3=0;
            mma_m16n8k16_s8s8(l0,l1,l2,l3, a0,a1, q3_4_to_s8(q16, hm8 & 0xFu));
            mma_m16n8k16_s8s8(h0,h1,h2,h3, a2,a3, q3_4_to_s8(q16 >> 8, hm8 >> 4));
            uint32_t sc_me = ((uint32_t)(uint8_t)scb[j * 2]) | (((uint32_t)(uint8_t)scb[j * 2 + 1]) << 8);
            uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
            uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
            int32_t slo0 = (int32_t)(int8_t)(p0 & 0xFFu), shi0 = (int32_t)(int8_t)(p0 >> 8);
            int32_t slo1 = (int32_t)(int8_t)(p1 & 0xFFu), shi1 = (int32_t)(int8_t)(p1 >> 8);
            acc[j][0] = fmaf(float(l0 * slo0 + h0 * shi0), da0 * d0_sb[j], acc[j][0]);
            acc[j][1] = fmaf(float(l1 * slo1 + h1 * shi1), da0 * d1_sb[j], acc[j][1]);
            acc[j][2] = fmaf(float(l2 * slo0 + h2 * shi0), da1 * d0_sb[j], acc[j][2]);
            acc[j][3] = fmaf(float(l3 * slo1 + h3 * shi1), da1 * d1_sb[j], acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_q2k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ SM, const uint4* __restrict__ DD,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 32, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
    const uint4* q_base = Q + nb * 32 + lane;
    const uint4* sm_base = SM + nb * 8 + grp;
    const uint4* dd_base = DD + nb * 16 + grp * 2;
    int prev_sb = -1; half dh[8], mh[8];
    for (int kg = warp; kg < k_grps; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step);
            uint4 mv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step + 1);
            memcpy(dh, &dv, 16); memcpy(mh, &mv, 16);
        }
        uint4 qv = i8_ld_cs_u4(q_base + (size_t)kg * q_step);
        uint4 sv = i8_ld_cs_u4(sm_base + (size_t)kg * sm_step);
        const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
        const uint8_t* smb = reinterpret_cast<const uint8_t*>(&sv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        int32_t sl = i8_quad_sum_s8(a0), sh_s = i8_quad_sum_s8(a2);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = qw[j], sm_lo = smb[j * 2], sm_hi = smb[j * 2 + 1];
            int32_t dl = i8_dp4a_u8s8(q2_4_to_u8(q16), a0, 0);
            int32_t dh_i = i8_dp4a_u8s8(q2_4_to_u8(q16 >> 8), a2, 0);
            dl += __shfl_down_sync(0xFFFFFFFFu, dl, 2); dl += __shfl_down_sync(0xFFFFFFFFu, dl, 1);
            dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 2); dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 1);
            if (t == 0) {
                float dj = __half2float(dh[j]), mj = __half2float(mh[j]);
                float pos = float(dl) * (dj * float(sm_lo & 0xFu)) + float(dh_i) * (dj * float(sm_hi & 0xFu));
                float neg = float(sl) * (mj * float(sm_lo >> 4))   + float(sh_s) * (mj * float(sm_hi >> 4));
                acc[j] = fmaf(pos - neg, da, acc[j]);
            }
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_q3k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q2, const uint2* __restrict__ HM, const uint4* __restrict__ SCD,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8;
    const uint4* q_base = Q2 + nb * 32 + lane;
    const uint2* hm_base = HM + nb * 32 + lane;
    const uint4* sc_base = SCD + nb * 8 + grp;
    const uint4* d_base  = SCD + (size_t)k_grps * n_blks * 8 + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = warp; kg < k_grps; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * sc_step); memcpy(dh, &dv, 16); }
        uint4 qv = i8_ld_cs_u4(q_base + (size_t)kg * q_step);
        uint2 hv = i8_ld_cs_u2(hm_base + (size_t)kg * q_step);
        uint4 sv = i8_ld_cs_u4(sc_base + (size_t)kg * sc_step);
        const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
        const uint8_t* hmb = reinterpret_cast<const uint8_t*>(&hv);
        const int8_t* scb = reinterpret_cast<const int8_t*>(&sv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = qw[j], hm8 = hmb[j];
            int32_t dl = i8_dp4a_s8s8(q3_4_to_s8(q16, hm8 & 0xFu), a0, 0);
            int32_t dh_i = i8_dp4a_s8s8(q3_4_to_s8(q16 >> 8, hm8 >> 4), a2, 0);
            dl += __shfl_down_sync(0xFFFFFFFFu, dl, 2); dl += __shfl_down_sync(0xFFFFFFFFu, dl, 1);
            dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 2); dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 1);
            if (t == 0) acc[j] = fmaf(float(dl * (int32_t)scb[j * 2] + dh_i * (int32_t)scb[j * 2 + 1]), da * __half2float(dh[j]), acc[j]);
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}


/* ============================================================================================
 * 8. TLLM-INT8 Q5_K (`1.023x`), Q6_K (`1.000x`), Q4_0 (`1.000x`), IQ4_NL (`1.000x`), MXFP4 (`1.000x`)
 *    Covers Gemma 4 (`Q6_K`=42), NemoChonk-95B (`Q5_K`=138, `Q6_K`=71), Qwen4, Ripple, Llama, etc.
 * ============================================================================================ */
__device__ __forceinline__ uint32_t q5_hi_u8(uint32_t h4) {
    return ((h4 * 0x00204081u) & 0x01010101u) << 4;
}
__device__ __forceinline__ uint32_t q6_to_s8(uint32_t lo4, uint32_t qh8) {
    return __vsub4(lo4 | (q2_4_to_u8(qh8) << 4), 0x20202020u);
}
__device__ __forceinline__ float i8_e8m0_half(uint32_t e) {
    return (e == 0u) ? (0.5f * 5.87747175e-39f) : __int_as_float((int)((e - 1u) << 23));
}

extern "C" __global__ void tllm_repack_q5k_i8tc(
    uint4* __restrict__ out_q_qh, uint4* __restrict__ out_sm, uint4* __restrict__ out_dd,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks, sb = kg >> 3, ib = kg & 7;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)(K >> 8) * 176;
    const uint32_t u1 = 1u << ((ib >> 1) * 2 + (ib & 1));
    const uint32_t m0 = 1u << (ib), m1 = 1u << (ib); (void)u1; (void)m0; (void)m1;
    const uint32_t mb0 = 1u << ((ib & ~1) + (ib & 1)); (void)mb0;
    /* In ops.rs: chunk = ib/2; if (ib&1)==0 -> bit (2*chunk) in qh[0..32], low nibble of qs[chunk*32..+32].
     * In ops.rs: chunk = ib/2; if (ib&1)==1 -> bit (2*chunk+1) in qh[0..32], high nibble of qs[chunk*32..+32].
     * That is literally bit `ib` of `qh`! */
    const uint32_t hbit = 1u << ib;

    uint32_t w[8];
    uint8_t  hb[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t pk = 0, hpk = 0;
        if (row < N_real) {
            const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 176;
            const uint8_t* qh = sp + 16;
            const uint8_t* qp = sp + 48 + (ib >> 1) * 32;
            uint32_t sft = (ib & 1) * 4;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t lo = (qp[t * 4 + e] >> sft) & 0xFu;
                uint32_t hi = (qp[16 + t * 4 + e] >> sft) & 0xFu;
                pk |= (lo | (hi << 4)) << (e * 8);
                if (qh[t * 4 + e] & hbit)      hpk |= 1u << e;
                if (qh[16 + t * 4 + e] & hbit) hpk |= 1u << (e + 4);
            }
        }
        w[j] = pk;
        hb[j] = (uint8_t)hpk;
    }
    uint4* q_dst = out_q_qh + (size_t)gid * 64;
    q_dst[lane]      = make_uint4(w[0], w[1], w[2], w[3]);
    q_dst[lane + 32] = make_uint4(w[4], w[5], w[6], w[7]);
    uint2* h_dst = reinterpret_cast<uint2*>(out_q_qh + (size_t)k_grps * n_blks * 64);
    uint2 hv; memcpy(&hv, hb, 8);
    h_dst[(size_t)gid * 32 + lane] = hv;

    if (t == 0) {
        uint8_t su[8], mu[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) { su[j] = 0; mu[j] = 0; }
            else {
                const uint8_t* sc = src + (size_t)row * row_bytes + (size_t)sb * 176 + 4;
                if (ib < 4) { su[j] = sc[ib] & 63u; mu[j] = sc[ib + 4] & 63u; }
                else {
                    su[j] = (sc[ib + 4] & 0xFu) | ((sc[ib - 4] >> 6) << 4);
                    mu[j] = (sc[ib + 4] >> 4)   | ((sc[ib] >> 6) << 4);
                }
            }
        }
        uint4 smv; memcpy(&smv, su, 8); memcpy(reinterpret_cast<uint8_t*>(&smv) + 8, mu, 8);
        out_sm[(size_t)gid * 8 + grp] = smv;
        if (ib == 0) {
            half dh[8], mh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) { dh[j] = __float2half(0.0f); mh[j] = __float2half(0.0f); }
                else {
                    const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 176;
                    uint16_t ud = i8_ld_u16_ua(sp), um = i8_ld_u16_ua(sp + 2);
                    dh[j] = *reinterpret_cast<const half*>(&ud);
                    mh[j] = *reinterpret_cast<const half*>(&um);
                }
            }
            size_t base = ((size_t)sb * n_blks + nb) * 16 + grp * 2;
            out_dd[base] = *reinterpret_cast<uint4*>(dh);
            out_dd[base + 1] = *reinterpret_cast<uint4*>(mh);
        }
    }
}

extern "C" __global__ void tllm_repack_q6k_i8tc(
    uint4* __restrict__ out_q_qh, uint4* __restrict__ out_sc, uint4* __restrict__ out_d,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks, sb = kg >> 3, ib = kg & 7;
    const int half_i = ib >> 2, sub = ib & 3;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)(K >> 8) * 210;
    const int ql_off = half_i * 64 + ((sub & 1) ? 32 : 0), ql_sh = (sub >= 2) ? 4 : 0;
    const int qh_off = 128 + half_i * 32, qh_sh = sub * 2;

    uint32_t w[8];
    uint16_t hw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t pk = 0, hpk = 0;
        if (row < N_real) {
            const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 210;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t lo = (sp[ql_off + t * 4 + e] >> ql_sh) & 0xFu;
                uint32_t hi = (sp[ql_off + 16 + t * 4 + e] >> ql_sh) & 0xFu;
                pk |= (lo | (hi << 4)) << (e * 8);
                uint32_t h0 = (sp[qh_off + t * 4 + e] >> qh_sh) & 3u;
                uint32_t h1 = (sp[qh_off + 16 + t * 4 + e] >> qh_sh) & 3u;
                hpk |= (h0 << (e * 2)) | (h1 << (8 + e * 2));
            }
        }
        w[j] = pk;
        hw[j] = (uint16_t)hpk;
    }
    uint4* q_dst = out_q_qh + (size_t)gid * 64;
    q_dst[lane]      = make_uint4(w[0], w[1], w[2], w[3]);
    q_dst[lane + 32] = make_uint4(w[4], w[5], w[6], w[7]);
    uint4* h_dst = out_q_qh + (size_t)k_grps * n_blks * 64;
    uint4 hv; memcpy(&hv, hw, 16);
    h_dst[(size_t)gid * 32 + lane] = hv;

    if (t == 0) {
        int8_t scb[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) { scb[j * 2] = 0; scb[j * 2 + 1] = 0; }
            else {
                const uint8_t* sc = src + (size_t)row * row_bytes + (size_t)sb * 210 + 192 + half_i * 8 + sub * 2;
                scb[j * 2]     = (int8_t)sc[0];
                scb[j * 2 + 1] = (int8_t)sc[1];
            }
        }
        uint4 sv; memcpy(&sv, scb, 16);
        out_sc[(size_t)gid * 8 + grp] = sv;
        if (ib == 0) {
            half dh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) dh[j] = __float2half(0.0f);
                else {
                    uint16_t ud = i8_ld_u16_ua(src + (size_t)row * row_bytes + (size_t)sb * 210 + 208);
                    dh[j] = *reinterpret_cast<const half*>(&ud);
                }
            }
            out_d[((size_t)sb * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(dh);
        }
    }
}

template <int TY32> /* 0=Q4_0, 1=IQ4_NL, 2=MXFP4 */
__device__ __forceinline__ void repack_b32_4_i8tc_impl(
    uint4* __restrict__ out_q, uint4* __restrict__ out_s,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    constexpr size_t BSZ = (TY32 == 2) ? 17 : 18;
    constexpr size_t QOFF = (TY32 == 2) ? 1 : 2;
    const size_t row_bytes = (size_t)k_grps * BSZ;

    uint32_t w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t pk = 0;
        if (row < N_real) {
            const uint8_t* qp = src + (size_t)row * row_bytes + (size_t)kg * BSZ + QOFF;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint8_t b0 = qp[t * 4 + e];
                pk |= (uint32_t)b0 << (e * 8);
            }
        }
        w[j] = pk;
    }
    uint4* dst = out_q + (size_t)gid * 64;
    dst[lane]      = make_uint4(w[0], w[1], w[2], w[3]);
    dst[lane + 32] = make_uint4(w[4], w[5], w[6], w[7]);
    if (t == 0) {
        if constexpr (TY32 == 2) {
            uint8_t sb[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                sb[j] = (row >= N_real) ? 0 : src[(size_t)row * row_bytes + (size_t)kg * BSZ];
            }
            uint2 sv; memcpy(&sv, sb, 8);
            reinterpret_cast<uint2*>(out_s)[(size_t)gid * 8 + grp] = sv;
        } else {
            half sh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) sh[j] = __float2half(0.0f);
                else {
                    uint16_t u = i8_ld_u16_ua(src + (size_t)row * row_bytes + (size_t)kg * BSZ);
                    sh[j] = *reinterpret_cast<const half*>(&u);
                }
            }
            out_s[(size_t)gid * 8 + grp] = *reinterpret_cast<uint4*>(sh);
        }
    }
}

extern "C" __global__ void tllm_repack_q4_0_i8tc(uint4* q, uint4* s, const uint8_t* src, int K, int nr, int np) { repack_b32_4_i8tc_impl<0>(q, s, src, K, nr, np); }
extern "C" __global__ void tllm_repack_iq4nl_i8tc(uint4* q, uint4* s, const uint8_t* src, int K, int nr, int np) { repack_b32_4_i8tc_impl<1>(q, s, src, K, nr, np); }
extern "C" __global__ void tllm_repack_mxfp4_i8tc(uint4* q, uint4* s, const uint8_t* src, int K, int nr, int np) { repack_b32_4_i8tc_impl<2>(q, s, src, K, nr, np); }

extern "C" __global__ __launch_bounds__(128, 5) void tllm_i8tc_q5k_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ SM, const uint4* __restrict__ DD,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
    const uint4* q_base = Q_QH + nb * 64 + lane;
    const uint2* h_base = reinterpret_cast<const uint2*>(Q_QH + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
    const uint4* sm_base = SM + nb * 8 + grp;
    const uint4* dd_base = DD + nb * 16 + grp * 2;
    int prev_sb = -1; half dh[8], mh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step);
            uint4 mv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step + 1);
            memcpy(dh, &dv, 16); memcpy(mh, &mv, 16);
        }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 hv = i8_ld_cs_u2(h_base + (size_t)kg * h_step);
        uint4 smv = i8_ld_cs_u4(sm_base + (size_t)kg * sm_step);
        const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
        const uint8_t* su = reinterpret_cast<const uint8_t*>(&smv);
        const uint8_t* mu = su + 8;
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], h8 = hb[j];
            uint32_t b0 = (u & 0x0F0F0F0Fu) | q5_hi_u8(h8 & 0xFu);
            uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | q5_hi_u8(h8 >> 4);
            int32_t d0=0,d1=0,d2=0,d3=0;
            mma_m16n8k32_s8u8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
            float sw0, sw1, mn0, mn1;
            shfl_row_pair(__half2float(dh[j]) * float(su[j]), t, sw0, sw1);
            shfl_row_pair(__half2float(mh[j]) * float(mu[j]), t, mn0, mn1);
            acc[j][0] = fmaf(fmaf(float(d0), sw0, -float(sa0) * mn0), da0, acc[j][0]);
            acc[j][1] = fmaf(fmaf(float(d1), sw1, -float(sa0) * mn1), da0, acc[j][1]);
            acc[j][2] = fmaf(fmaf(float(d2), sw0, -float(sa1) * mn0), da1, acc[j][2]);
            acc[j][3] = fmaf(fmaf(float(d3), sw1, -float(sa1) * mn1), da1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 5) void tllm_i8tc_q6k_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8;
    const uint4* q_base = Q_QH + nb * 64 + lane;
    const uint4* h_base = Q_QH + (size_t)k_grps * n_blks * 64 + nb * 32 + lane;
    const uint4* sc_base = SC + nb * 8 + grp;
    const uint4* d_base = D + nb * 8 + grp;
    int prev_sb = -1; float d0_sb[8], d1_sb[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * sc_step);
            const half* dh = reinterpret_cast<const half*>(&dv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) shfl_row_pair(__half2float(dh[j]), t, d0_sb[j], d1_sb[j]);
        }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint4 hv = i8_ld_cs_u4(h_base + (size_t)kg * h_step);
        uint4 sv = i8_ld_cs_u4(sc_base + (size_t)kg * sc_step);
        const uint16_t* hw = reinterpret_cast<const uint16_t*>(&hv);
        const int8_t* scb = reinterpret_cast<const int8_t*>(&sv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], h16 = hw[j];
            int32_t l0=0,l1=0,l2=0,l3=0, h0=0,h1=0,h2=0,h3=0;
            mma_m16n8k16_s8s8(l0,l1,l2,l3, a0,a1, q6_to_s8(u & 0x0F0F0F0Fu, h16 & 0xFFu));
            mma_m16n8k16_s8s8(h0,h1,h2,h3, a2,a3, q6_to_s8((u >> 4) & 0x0F0F0F0Fu, h16 >> 8));
            uint32_t sc_me = ((uint32_t)(uint8_t)scb[j * 2]) | (((uint32_t)(uint8_t)scb[j * 2 + 1]) << 8);
            uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
            uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
            int32_t slo0=(int32_t)(int8_t)(p0&0xFFu), shi0=(int32_t)(int8_t)(p0>>8);
            int32_t slo1=(int32_t)(int8_t)(p1&0xFFu), shi1=(int32_t)(int8_t)(p1>>8);
            acc[j][0] = fmaf(float(l0*slo0 + h0*shi0), da0*d0_sb[j], acc[j][0]);
            acc[j][1] = fmaf(float(l1*slo1 + h1*shi1), da0*d1_sb[j], acc[j][1]);
            acc[j][2] = fmaf(float(l2*slo0 + h2*shi0), da1*d0_sb[j], acc[j][2]);
            acc[j][3] = fmaf(float(l3*slo1 + h3*shi1), da1*d1_sb[j], acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

template <int TY32> /* 0=Q4_0, 1=IQ4_NL, 2=MXFP4 */
__device__ __forceinline__ void i8tc_b32_4_m16_impl(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ S,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, s_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        half sh[8]; uint8_t sb[8];
        if constexpr (TY32 == 2) {
            uint2 sv = i8_ld_cs_u2(reinterpret_cast<const uint2*>(S) + nb * 8 + grp + (size_t)kg * s_step);
            memcpy(sb, &sv, 8);
        } else {
            uint4 sv = i8_ld_cs_u4(S + nb * 8 + grp + (size_t)kg * s_step);
            memcpy(sh, &sv, 16);
        }
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu, b0, b1;
            if constexpr (TY32 == 0)      { b0 = __vsub4(lo, 0x08080808u); b1 = __vsub4(hi, 0x08080808u); }
            else if constexpr (TY32 == 1) { b0 = iq4nl_nibs_to_s8_exact(lo); b1 = iq4nl_nibs_to_s8_exact(hi); }
            else                          { b0 = nvfp4_nibs_to_s8(lo); b1 = nvfp4_nibs_to_s8(hi); }
            int32_t d0=0,d1=0,d2=0,d3=0;
            mma_m16n8k32_s8s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
            float dj = (TY32 == 2) ? i8_e8m0_half(sb[j]) : __half2float(sh[j]);
            float sw0, sw1; shfl_row_pair(dj, t, sw0, sw1);
            acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
            acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
            acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
            acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_q4_0_m16_at(float* o, const uint8_t* a, const uint4* q, const uint4* s, int M, int K, int nr, int kp) { i8tc_b32_4_m16_impl<0>(o, a, q, s, M, K, nr, kp); }
extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_iq4nl_m16_at(float* o, const uint8_t* a, const uint4* q, const uint4* s, int M, int K, int nr, int kp) { i8tc_b32_4_m16_impl<1>(o, a, q, s, M, K, nr, kp); }
extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_mxfp4_m16_at(float* o, const uint8_t* a, const uint4* q, const uint4* s, int M, int K, int nr, int kp) { i8tc_b32_4_m16_impl<2>(o, a, q, s, M, K, nr, kp); }

/* ============================================================================================
 * 9. TLLM-INT8 Zero-Atomic `m=1` `dp4a` GEMV: IQ2P3 (3.3125 bpw), Q5_K, Q6_K, Q4_0, IQ4_NL, MXFP4
 *    - Exact decode parity with the corresponding `tllm_i8tc_*_m16_at` kernels.
 *    - Zero `memset_zeros`, zero `atomicAdd`, reuses `i8_m1_epilogue`.
 * ============================================================================================ */
extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_iq2p3(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG, const uint2* __restrict__ SGN,
    const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG + nb * 32 + lane;
    const uint2* sgn_base = SGN + nb * 32 + lane;
    const uint2* sc_base  = SC  + nb * 8 + grp;
    const uint4* d_base   = D   + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = warp; kg < k_grps; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        uint4 mv = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j], scp = scb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            int32_t dl = i8_dp4a_s8s8(b0, a0, 0);
            int32_t dh_i = i8_dp4a_s8s8(b1, a2, 0);
            dl += __shfl_down_sync(0xFFFFFFFFu, dl, 2); dl += __shfl_down_sync(0xFFFFFFFFu, dl, 1);
            dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 2); dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 1);
            if (t == 0) {
                int32_t slo = (int32_t)(1u + 2u * (scp & 0xFu)), shi = (int32_t)(1u + 2u * (scp >> 4));
                acc[j] = fmaf(float(dl * slo + dh_i * shi), da * __half2float(dh[j]), acc[j]);
            }
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_q5k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ SM, const uint4* __restrict__ DD,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
    const uint4* q_base = Q_QH + nb * 64 + lane;
    const uint2* h_base = reinterpret_cast<const uint2*>(Q_QH + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
    const uint4* sm_base = SM + nb * 8 + grp;
    const uint4* dd_base = DD + nb * 16 + grp * 2;
    int prev_sb = -1; half dh[8], mh[8];
    for (int kg = warp; kg < k_grps; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step);
            uint4 mv = i8_ld_ca_u4(dd_base + (size_t)sb * dd_step + 1);
            memcpy(dh, &dv, 16); memcpy(mh, &mv, 16);
        }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 hv = i8_ld_cs_u2(h_base + (size_t)kg * h_step);
        uint4 smv = i8_ld_cs_u4(sm_base + (size_t)kg * sm_step);
        const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
        const uint8_t* su = reinterpret_cast<const uint8_t*>(&smv);
        const uint8_t* mu = su + 8;
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        int32_t sa = *reinterpret_cast<const int32_t*>(bp + 4);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], h8 = hb[j];
            uint32_t b0 = (u & 0x0F0F0F0Fu) | q5_hi_u8(h8 & 0xFu);
            uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | q5_hi_u8(h8 >> 4);
            int32_t d = i8_dp4a_u8s8(b1, a2, i8_dp4a_u8s8(b0, a0, 0));
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (t == 0) {
                float sw = __half2float(dh[j]) * float(su[j]);
                float mn = __half2float(mh[j]) * float(mu[j]);
                acc[j] = fmaf(fmaf(float(d), sw, -float(sa) * mn), da, acc[j]);
            }
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_q6k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ SC, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8;
    const uint4* q_base = Q_QH + nb * 64 + lane;
    const uint4* h_base = Q_QH + (size_t)k_grps * n_blks * 64 + nb * 32 + lane;
    const uint4* sc_base = SC + nb * 8 + grp;
    const uint4* d_base = D + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = warp; kg < k_grps; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * sc_step); memcpy(dh, &dv, 16); }
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint4 hv = i8_ld_cs_u4(h_base + (size_t)kg * h_step);
        uint4 sv = i8_ld_cs_u4(sc_base + (size_t)kg * sc_step);
        const uint16_t* hw = reinterpret_cast<const uint16_t*>(&hv);
        const int8_t* scb = reinterpret_cast<const int8_t*>(&sv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], h16 = hw[j];
            int32_t dl = i8_dp4a_s8s8(q6_to_s8(u & 0x0F0F0F0Fu, h16 & 0xFFu), a0, 0);
            int32_t dh_i = i8_dp4a_s8s8(q6_to_s8((u >> 4) & 0x0F0F0F0Fu, h16 >> 8), a2, 0);
            dl += __shfl_down_sync(0xFFFFFFFFu, dl, 2); dl += __shfl_down_sync(0xFFFFFFFFu, dl, 1);
            dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 2); dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 1);
            if (t == 0) acc[j] = fmaf(float(dl * (int32_t)scb[j * 2] + dh_i * (int32_t)scb[j * 2 + 1]), da * __half2float(dh[j]), acc[j]);
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

template <int TY32> /* 0=Q4_0, 1=IQ4_NL, 2=MXFP4 */
__device__ __forceinline__ void i8_m1_b32_4_impl(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ S,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 64, s_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 64 + lane;
    for (int kg = warp; kg < k_grps; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        half sh[8]; uint8_t sb[8];
        if constexpr (TY32 == 2) {
            uint2 sv = i8_ld_cs_u2(reinterpret_cast<const uint2*>(S) + nb * 8 + grp + (size_t)kg * s_step);
            memcpy(sb, &sv, 8);
        } else {
            uint4 sv = i8_ld_cs_u4(S + nb * 8 + grp + (size_t)kg * s_step);
            memcpy(sh, &sv, 16);
        }
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu, b0, b1;
            if constexpr (TY32 == 0)      { b0 = __vsub4(lo, 0x08080808u); b1 = __vsub4(hi, 0x08080808u); }
            else if constexpr (TY32 == 1) { b0 = iq4nl_nibs_to_s8_exact(lo); b1 = iq4nl_nibs_to_s8_exact(hi); }
            else                          { b0 = nvfp4_nibs_to_s8(lo); b1 = nvfp4_nibs_to_s8(hi); }
            int32_t d = i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0));
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (t == 0) {
                float dj = (TY32 == 2) ? i8_e8m0_half(sb[j]) : __half2float(sh[j]);
                acc[j] = fmaf(float(d), da * dj, acc[j]);
            }
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_q4_0(float* o, const uint8_t* a, const uint4* q, const uint4* s, int K, int nr) { i8_m1_b32_4_impl<0>(o, a, q, s, K, nr); }
extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_iq4nl(float* o, const uint8_t* a, const uint4* q, const uint4* s, int K, int nr) { i8_m1_b32_4_impl<1>(o, a, q, s, K, nr); }
extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_mxfp4(float* o, const uint8_t* a, const uint4* q, const uint4* s, int K, int nr) { i8_m1_b32_4_impl<2>(o, a, q, s, K, nr); }

/* ============================================================================================
 * 10. TLLM-INT8 IQ1_S (`3.3125 bpw`, 3-plane layout matching `I8tcWeight` & `I8MoeKernels`):
 *     Exact `8 * (iq1_grid_val(idx, j) ± 0.125)` ∈ `{-9, -7, -1, +1, +7, +9}` (3 mags + sign).
 *     MAG_SGN (p0): MAG `[K/32, N_pad/64, 32]` uint4 (2.00 bpw)
 *                   followed by SGN `[K/32, N_pad/64, 32]` uint2 (1.00 bpw)
 *     SC      (p1): `[K/32, N_pad/64, 8]` uint2 (0.25 bpw, raw `sc | (sc<<4)`, `sc=(qh>>12)&7`)
 *     D       (p2): `[K/256, N_pad/64, 8]` uint4 (0.0625 bpw, `f16 (d * 0.125f)`)
 *     Decode: `__byte_perm(0x00090701u, 0u, q16 & 0x3333u)` + `iq2_apply_sign`, scale `1+2*(scp&0xF)`.
 * ============================================================================================ */
extern "C" __global__ void tllm_repack_iq1s_i8tc(
    uint4* __restrict__ out_mag_sgn, uint2* __restrict__ out_sc, uint4* __restrict__ out_d,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks, sb = kg >> 3, ib = kg & 7;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)(K >> 8) * 50;

    auto ld_ms = [&](const uint8_t* sp, int j32, uint32_t& m_out, uint32_t& s_out) {
        int l = j32 >> 3, j = j32 & 7;
        uint32_t qh = i8_ld_u16_ua(sp + 34 + ib * 2);
        uint32_t idx = (uint32_t)sp[2 + ib * 4 + l] | (((qh >> (3 * l)) & 7u) << 8);
        uint32_t bit_pos = idx * 8u + (uint32_t)j;
        uint32_t gw = IQ1_GRID[bit_pos >> 4];
        uint32_t g = (gw >> ((bit_pos & 15u) * 2u)) & 3u;
        int32_t v = ((int32_t)(g << 30)) >> 30;
        int32_t q = v * 8 + ((qh & 0x8000u) ? -1 : 1);
        s_out = (q < 0) ? 1u : 0u;
        int32_t mag = (q < 0) ? -q : q;
        m_out = (mag == 1) ? 0u : ((mag == 7) ? 1u : 2u);
    };

    uint16_t mw[8];
    uint8_t  sw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t mp = 0, spb = 0;
        if (row < N_real) {
            const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 50;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t m0, s0, m1, s1;
                ld_ms(sp, t * 4 + e, m0, s0);
                ld_ms(sp, 16 + t * 4 + e, m1, s1);
                mp  |= (m0 << (e * 4)) | (m1 << (e * 4 + 2));
                spb |= (s0 << e) | (s1 << (e + 4));
            }
        }
        mw[j] = (uint16_t)mp;
        sw[j] = (uint8_t)spb;
    }
    uint4 mv; memcpy(&mv, mw, 16);
    uint2 sv; memcpy(&sv, sw, 8);
    out_mag_sgn[(size_t)gid * 32 + lane] = mv;
    uint2* sgn_dst = reinterpret_cast<uint2*>(out_mag_sgn + (size_t)k_grps * n_blks * 32);
    sgn_dst[(size_t)gid * 32 + lane] = sv;

    if (t == 0) {
        uint8_t scb[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) scb[j] = 0;
            else {
                const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 50;
                uint32_t sc = (i8_ld_u16_ua(sp + 34 + ib * 2) >> 12) & 7u;
                scb[j] = (uint8_t)(sc | (sc << 4));
            }
        }
        uint2 scv; memcpy(&scv, scb, 8);
        out_sc[(size_t)gid * 8 + grp] = scv;

        if (ib == 0) {
            half dh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) dh[j] = __float2half(0.0f);
                else {
                    uint16_t u = i8_ld_u16_ua(src + (size_t)row * row_bytes + (size_t)sb * 50);
                    dh[j] = __hmul(*reinterpret_cast<const half*>(&u), __float2half_rn(0.125f));
                }
            }
            out_d[((size_t)sb * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(dh);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_iq1s_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG_SGN, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG_SGN + nb * 32 + lane;
    const uint2* sgn_base = reinterpret_cast<const uint2*>(MAG_SGN + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
    const uint2* sc_base  = SC + nb * 8 + grp;
    const uint4* d_base   = D  + nb * 8 + grp;
    int prev_sb = -1;
    half dh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step);
            memcpy(dh, &dv, 16);
        }
        uint4 mv  = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x00090701u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x00090701u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            float sw0, sw1;
            shfl_row_pair(__half2float(dh[j]) * float(1u + 2u * (scb[j] & 0xFu)), t, sw0, sw1);
            acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
            acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
            acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
            acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_iq1s(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG_SGN, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG_SGN + nb * 32 + lane;
    const uint2* sgn_base = reinterpret_cast<const uint2*>(MAG_SGN + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
    const uint2* sc_base  = SC + nb * 8 + grp;
    const uint4* d_base   = D  + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = warp; kg < k_grps; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        uint4 mv  = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x00090701u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x00090701u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            int32_t d = i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0));
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (t == 0) acc[j] = fmaf(float(d), da * __half2float(dh[j]) * float(1u + 2u * (scb[j] & 0xFu)), acc[j]);
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

/* ============================================================================================
 * 11. TLLM-INT8 IQ2P3 3-Plane (`3.3125 bpw`, -23.2% vs IQ2_Q4 `4.3125 bpw`!):
 *     Exact same 3-plane convention as IQ1_S (`I8tcWeight` & `I8MoeKernels`, zero extra pointer).
 *     MAG_SGN (p0): MAG `[K/32, N_pad/64, 32]` uint4 (2.00 bpw)
 *                   followed by SGN `[K/32, N_pad/64, 32]` uint2 (1.00 bpw)
 *     SC      (p1): `[K/32, N_pad/64, 8]` uint2 (0.25 bpw; XXS: `sc|(sc<<4)`, XS/S: `sc_lo|sc_hi<<4`)
 *     D       (p2): `[K/256, N_pad/64, 8]` uint4 (0.0625 bpw, `f16 (d * 0.125f)`)
 *     Decode: `__byte_perm(0x002B1908u, 0u, q16 & 0x3333u)` ({8,25,43}) + `iq2_apply_sign`.
 * ============================================================================================ */
template <int IQ2_TY>
__device__ __forceinline__ void repack_iq2_p3_i8tc_impl(
    uint4* __restrict__ out_mag_sgn, uint2* __restrict__ out_sc, uint4* __restrict__ out_d,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks, sb = kg >> 3, ib = kg & 7;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    constexpr size_t BSZ = (IQ2_TY == TLLM_GGML_IQ2XXS) ? 66 : ((IQ2_TY == TLLM_GGML_IQ2XS) ? 74 : 82);
    const size_t row_bytes = (size_t)(K >> 8) * BSZ;

    auto ld_ms = [&](const uint8_t* sp, int j32, uint32_t& m_out, uint32_t& s_out) {
        int g4 = j32 >> 3, e = j32 & 7;
        uint32_t g0, g1, sb8;
        if constexpr (IQ2_TY == TLLM_GGML_IQ2XXS) {
            uint32_t q2 = i8_ld_u32_ua(sp + 2 + 8 * ib), aux = i8_ld_u32_ua(sp + 6 + 8 * ib);
            uint32_t gi = (q2 >> (8 * g4)) & 0xFFu;
            g0 = IQ2XXS_GRID[gi * 2]; g1 = IQ2XXS_GRID[gi * 2 + 1];
            sb8 = i8_ksigns(aux >> (7 * g4));
        } else if constexpr (IQ2_TY == TLLM_GGML_IQ2XS) {
            uint32_t v = i8_ld_u16_ua(sp + 2 + (4 * ib + g4) * 2), gi = v & 0x1FFu;
            g0 = IQ2XS_GRID[gi * 2]; g1 = IQ2XS_GRID[gi * 2 + 1];
            sb8 = i8_ksigns(v >> 9);
        } else {
            uint32_t qs = sp[2 + 4 * ib + g4], qh = sp[66 + ib];
            uint32_t gi = qs | ((qh << (8 - 2 * g4)) & 0x300u);
            g0 = IQ2S_GRID[gi * 2]; g1 = IQ2S_GRID[gi * 2 + 1];
            sb8 = sp[34 + 4 * ib + g4];
        }
        uint32_t mag = (((e < 4) ? g0 : g1) >> (8 * (e & 3))) & 0xFFu;
        m_out = (mag == 8u) ? 0u : ((mag == 25u) ? 1u : 2u);
        s_out = (sb8 >> e) & 1u;
    };

    uint16_t mw[8];
    uint8_t  sw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t mp = 0, spb = 0;
        if (row < N_real) {
            const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * BSZ;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t m0, s0, m1, s1;
                ld_ms(sp, t * 4 + e, m0, s0);
                ld_ms(sp, 16 + t * 4 + e, m1, s1);
                mp  |= (m0 << (e * 4)) | (m1 << (e * 4 + 2));
                spb |= (s0 << e) | (s1 << (e + 4));
            }
        }
        mw[j] = (uint16_t)mp;
        sw[j] = (uint8_t)spb;
    }
    uint4 mv; memcpy(&mv, mw, 16);
    uint2 sv; memcpy(&sv, sw, 8);
    out_mag_sgn[(size_t)gid * 32 + lane] = mv;
    uint2* sgn_dst = reinterpret_cast<uint2*>(out_mag_sgn + (size_t)k_grps * n_blks * 32);
    sgn_dst[(size_t)gid * 32 + lane] = sv;

    if (t == 0) {
        uint8_t scb[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) scb[j] = 0;
            else {
                const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * BSZ;
                if constexpr (IQ2_TY == TLLM_GGML_IQ2XXS) {
                    uint32_t sc = i8_ld_u32_ua(sp + 6 + 8 * ib) >> 28;
                    scb[j] = (uint8_t)(sc | (sc << 4));
                } else if constexpr (IQ2_TY == TLLM_GGML_IQ2XS) {
                    scb[j] = sp[66 + ib];
                } else {
                    scb[j] = sp[74 + ib];
                }
            }
        }
        uint2 scv; memcpy(&scv, scb, 8);
        out_sc[(size_t)gid * 8 + grp] = scv;

        if (ib == 0) {
            half dh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) dh[j] = __float2half(0.0f);
                else {
                    uint16_t u = i8_ld_u16_ua(src + (size_t)row * row_bytes + (size_t)sb * BSZ);
                    dh[j] = __hmul(*reinterpret_cast<const half*>(&u), __float2half_rn(0.125f));
                }
            }
            out_d[((size_t)sb * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(dh);
        }
    }
}

extern "C" __global__ void tllm_repack_iq2xxs_p3_i8tc(uint4* ms, uint2* sc, uint4* d, const uint8_t* s, int K, int nr, int np) { repack_iq2_p3_i8tc_impl<TLLM_GGML_IQ2XXS>(ms, sc, d, s, K, nr, np); }
extern "C" __global__ void tllm_repack_iq2xs_p3_i8tc(uint4* ms, uint2* sc, uint4* d, const uint8_t* s, int K, int nr, int np) { repack_iq2_p3_i8tc_impl<TLLM_GGML_IQ2XS>(ms, sc, d, s, K, nr, np); }
extern "C" __global__ void tllm_repack_iq2s_p3_i8tc(uint4* ms, uint2* sc, uint4* d, const uint8_t* s, int K, int nr, int np) { repack_iq2_p3_i8tc_impl<TLLM_GGML_IQ2S>(ms, sc, d, s, K, nr, np); }

/* IQ2_XXS 3-plane P3 (1 scale per 32-K group -> 1 mma.m16n8k32.s8!) */
extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_iq2xxs_p3_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG_SGN, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG_SGN + nb * 32 + lane;
    const uint2* sgn_base = reinterpret_cast<const uint2*>(MAG_SGN + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
    const uint2* sc_base  = SC + nb * 8 + grp;
    const uint4* d_base   = D  + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        uint4 mv  = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            float sw0, sw1;
            shfl_row_pair(__half2float(dh[j]) * float(1u + 2u * (scb[j] & 0xFu)), t, sw0, sw1);
            acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
            acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
            acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
            acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

/* IQ2_XS / IQ2_S 3-plane P3 (per-16 scale -> 2x mma.m16n8k16.s8) */
extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_iq2_p3_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG_SGN, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG_SGN + nb * 32 + lane;
    const uint2* sgn_base = reinterpret_cast<const uint2*>(MAG_SGN + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
    const uint2* sc_base  = SC + nb * 8 + grp;
    const uint4* d_base   = D  + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        uint4 mv  = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j], scp = scb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, a0, a1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, a2, a3, b1);
            float d0_j, d1_j;
            shfl_row_pair(__half2float(dh[j]), t, d0_j, d1_j);
            uint32_t sc_me = (1u + 2u * (scp & 0xFu)) | ((1u + 2u * (scp >> 4)) << 8);
            uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
            uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
            int32_t slo0 = (int32_t)(p0 & 0xFFu), shi0 = (int32_t)(p0 >> 8);
            int32_t slo1 = (int32_t)(p1 & 0xFFu), shi1 = (int32_t)(p1 >> 8);
            acc[j][0] = fmaf(float(l0 * slo0 + h0 * shi0), da0 * d0_j, acc[j][0]);
            acc[j][1] = fmaf(float(l1 * slo1 + h1 * shi1), da0 * d1_j, acc[j][1]);
            acc[j][2] = fmaf(float(l2 * slo0 + h2 * shi0), da1 * d0_j, acc[j][2]);
            acc[j][3] = fmaf(float(l3 * slo1 + h3 * shi1), da1 * d1_j, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 4) void tllm_i8tc_iq2xxs_p3_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG_SGN, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG_SGN + nb * 32 + lane;
    const uint2* sgn_base = reinterpret_cast<const uint2*>(MAG_SGN + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
    const uint2* sc_base  = SC + nb * 8 + grp;
    const uint4* d_base   = D  + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        uint4 mv  = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            float sw0, sw1;
            shfl_row_pair(__half2float(dh[j]) * float(1u + 2u * (scb[j] & 0xFu)), t, sw0, sw1);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            acc0[j][0] = fmaf(float(d0), da0 * sw0, acc0[j][0]);
            acc0[j][1] = fmaf(float(d1), da0 * sw1, acc0[j][1]);
            acc0[j][2] = fmaf(float(d2), da1 * sw0, acc0[j][2]);
            acc0[j][3] = fmaf(float(d3), da1 * sw1, acc0[j][3]);
            d0 = d1 = d2 = d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, c0, c1, c2, c3, b0, b1);
            acc1[j][0] = fmaf(float(d0), dc0 * sw0, acc1[j][0]);
            acc1[j][1] = fmaf(float(d1), dc0 * sw1, acc1[j][1]);
            acc1[j][2] = fmaf(float(d2), dc1 * sw0, acc1[j][2]);
            acc1[j][3] = fmaf(float(d3), dc1 * sw1, acc1[j][3]);
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 3) void tllm_i8tc_iq2_p3_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG_SGN, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG_SGN + nb * 32 + lane;
    const uint2* sgn_base = reinterpret_cast<const uint2*>(MAG_SGN + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
    const uint2* sc_base  = SC + nb * 8 + grp;
    const uint4* d_base   = D  + nb * 8 + grp;
    int prev_sb = -1; float d0_sb[8], d1_sb[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step);
            const half* dh = reinterpret_cast<const half*>(&dv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) shfl_row_pair(__half2float(dh[j]), t, d0_sb[j], d1_sb[j]);
        }
        uint4 mv  = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j], scp = scb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            uint32_t sc_me = (1u + 2u * (scp & 0xFu)) | ((1u + 2u * (scp >> 4)) << 8);
            uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
            uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
            int32_t slo0 = (int32_t)(p0 & 0xFFu), shi0 = (int32_t)(p0 >> 8);
            int32_t slo1 = (int32_t)(p1 & 0xFFu), shi1 = (int32_t)(p1 >> 8);
            int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, a0, a1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, a2, a3, b1);
            acc0[j][0] = fmaf(float(l0 * slo0 + h0 * shi0), da0 * d0_sb[j], acc0[j][0]);
            acc0[j][1] = fmaf(float(l1 * slo1 + h1 * shi1), da0 * d1_sb[j], acc0[j][1]);
            acc0[j][2] = fmaf(float(l2 * slo0 + h2 * shi0), da1 * d0_sb[j], acc0[j][2]);
            acc0[j][3] = fmaf(float(l3 * slo1 + h3 * shi1), da1 * d1_sb[j], acc0[j][3]);
            l0 = l1 = l2 = l3 = h0 = h1 = h2 = h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, c0, c1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, c2, c3, b1);
            acc1[j][0] = fmaf(float(l0 * slo0 + h0 * shi0), dc0 * d0_sb[j], acc1[j][0]);
            acc1[j][1] = fmaf(float(l1 * slo1 + h1 * shi1), dc0 * d1_sb[j], acc1[j][1]);
            acc1[j][2] = fmaf(float(l2 * slo0 + h2 * shi0), dc1 * d0_sb[j], acc1[j][2]);
            acc1[j][3] = fmaf(float(l3 * slo1 + h3 * shi1), dc1 * d1_sb[j], acc1[j][3]);
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_iq2xxs_p3(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG_SGN, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG_SGN + nb * 32 + lane;
    const uint2* sgn_base = reinterpret_cast<const uint2*>(MAG_SGN + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
    const uint2* sc_base  = SC + nb * 8 + grp;
    const uint4* d_base   = D  + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = warp; kg < k_grps; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        uint4 mv  = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            int32_t d = i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0));
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (t == 0) acc[j] = fmaf(float(d), da * __half2float(dh[j]) * float(1u + 2u * (scb[j] & 0xFu)), acc[j]);
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_iq2_p3(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG_SGN, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG_SGN + nb * 32 + lane;
    const uint2* sgn_base = reinterpret_cast<const uint2*>(MAG_SGN + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
    const uint2* sc_base  = SC + nb * 8 + grp;
    const uint4* d_base   = D  + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = warp; kg < k_grps; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        uint4 mv  = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j], scp = scb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x002B1908u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            int32_t dl = i8_dp4a_s8s8(b0, a0, 0);
            int32_t dh_i = i8_dp4a_s8s8(b1, a2, 0);
            dl += __shfl_down_sync(0xFFFFFFFFu, dl, 2); dl += __shfl_down_sync(0xFFFFFFFFu, dl, 1);
            dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 2); dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 1);
            if (t == 0) {
                int32_t slo = (int32_t)(1u + 2u * (scp & 0xFu)), shi = (int32_t)(1u + 2u * (scp >> 4));
                acc[j] = fmaf(float(dl * slo + dh_i * shi), da * __half2float(dh[j]), acc[j]);
            }
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

/* ============================================================================================
 * 12. TLLM-INT8 IQ1_M (`3.3125 bpw`, 3-plane layout matching `I8tcWeight` & `I8MoeKernels`):
 *     Exact `8 * (iq1_grid_val(idx, j) ± 0.125)` ∈ `{-9, -7, -1, +1, +7, +9}` (3 mags + sign),
 *     with per-16 3-bit scales (`sc_lo | (sc_hi << 4)` in p1, matching `IQ2_XS`/`IQ2_S` P3!).
 *     MAG_SGN (p0): MAG `[K/32, N_pad/64, 32]` uint4 (2.00 bpw)
 *                   followed by SGN `[K/32, N_pad/64, 32]` uint2 (1.00 bpw)
 *     SC      (p1): `[K/32, N_pad/64, 8]` uint2 (0.25 bpw, `sc_lo | (sc_hi << 4)`)
 *     D       (p2): `[K/256, N_pad/64, 8]` uint4 (0.0625 bpw, `f16 (d * 0.125f)`)
 *     Decode: `__byte_perm(0x00090701u, 0u, q16 & 0x3333u)` + `iq2_apply_sign`, 2x mma.m16n8k16.s8.
 * ============================================================================================ */
extern "C" __global__ void tllm_repack_iq1m_i8tc(
    uint4* __restrict__ out_mag_sgn, uint2* __restrict__ out_sc, uint4* __restrict__ out_d,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks, sb = kg >> 3, ib = kg & 7;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)(K >> 8) * 56;

    auto ld_ms = [&](const uint8_t* sp, int j32, uint32_t& m_out, uint32_t& s_out) {
        int l = j32 >> 3, j = j32 & 7;
        uint32_t qhl = ((uint32_t)sp[32 + ib * 2 + (l >> 1)] >> (4 * (l & 1))) & 0xFu;
        uint32_t idx = (uint32_t)sp[ib * 4 + l] | ((qhl & 7u) << 8);
        uint32_t bit_pos = idx * 8u + (uint32_t)j;
        uint32_t gw = IQ1_GRID[bit_pos >> 4];
        uint32_t g = (gw >> ((bit_pos & 15u) * 2u)) & 3u;
        int32_t v = ((int32_t)(g << 30)) >> 30;
        int32_t q = v * 8 + ((qhl & 8u) ? -1 : 1);
        s_out = (q < 0) ? 1u : 0u;
        int32_t mag = (q < 0) ? -q : q;
        m_out = (mag == 1) ? 0u : ((mag == 7) ? 1u : 2u);
    };

    uint16_t mw[8];
    uint8_t  sw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t mp = 0, spb = 0;
        if (row < N_real) {
            const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 56;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t m0, s0, m1, s1;
                ld_ms(sp, t * 4 + e, m0, s0);
                ld_ms(sp, 16 + t * 4 + e, m1, s1);
                mp  |= (m0 << (e * 4)) | (m1 << (e * 4 + 2));
                spb |= (s0 << e) | (s1 << (e + 4));
            }
        }
        mw[j] = (uint16_t)mp;
        sw[j] = (uint8_t)spb;
    }
    uint4 mv; memcpy(&mv, mw, 16);
    uint2 sv; memcpy(&sv, sw, 8);
    out_mag_sgn[(size_t)gid * 32 + lane] = mv;
    uint2* sgn_dst = reinterpret_cast<uint2*>(out_mag_sgn + (size_t)k_grps * n_blks * 32);
    sgn_dst[(size_t)gid * 32 + lane] = sv;

    if (t == 0) {
        uint8_t scb[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) scb[j] = 0;
            else {
                const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 56;
                uint16_t scw = i8_ld_u16_ua(sp + 48 + (ib >> 1) * 2);
                uint32_t tmp = (uint32_t)(scw >> (6 * (ib & 1)));
                scb[j] = (uint8_t)((tmp & 7u) | (((tmp >> 3) & 7u) << 4));
            }
        }
        uint2 scv; memcpy(&scv, scb, 8);
        out_sc[(size_t)gid * 8 + grp] = scv;

        if (ib == 0) {
            half dh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) dh[j] = __float2half(0.0f);
                else {
                    const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 56;
                    uint16_t sc0 = i8_ld_u16_ua(sp + 48);
                    uint16_t sc1 = i8_ld_u16_ua(sp + 50);
                    uint16_t sc2 = i8_ld_u16_ua(sp + 52);
                    uint16_t sc3 = i8_ld_u16_ua(sp + 54);
                    uint16_t u = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
                    dh[j] = __hmul(*reinterpret_cast<const half*>(&u), __float2half_rn(0.125f));
                }
            }
            out_d[((size_t)sb * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(dh);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_iq1m_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG_SGN, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG_SGN + nb * 32 + lane;
    const uint2* sgn_base = reinterpret_cast<const uint2*>(MAG_SGN + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
    const uint2* sc_base  = SC + nb * 8 + grp;
    const uint4* d_base   = D  + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        uint4 mv  = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j], scp = scb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x00090701u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x00090701u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, a0, a1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, a2, a3, b1);
            float d0_j, d1_j;
            shfl_row_pair(__half2float(dh[j]), t, d0_j, d1_j);
            uint32_t sc_me = (1u + 2u * (scp & 0xFu)) | ((1u + 2u * (scp >> 4)) << 8);
            uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
            uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
            int32_t slo0 = (int32_t)(p0 & 0xFFu), shi0 = (int32_t)(p0 >> 8);
            int32_t slo1 = (int32_t)(p1 & 0xFFu), shi1 = (int32_t)(p1 >> 8);
            acc[j][0] = fmaf(float(l0 * slo0 + h0 * shi0), da0 * d0_j, acc[j][0]);
            acc[j][1] = fmaf(float(l1 * slo1 + h1 * shi1), da0 * d1_j, acc[j][1]);
            acc[j][2] = fmaf(float(l2 * slo0 + h2 * shi0), da1 * d0_j, acc[j][2]);
            acc[j][3] = fmaf(float(l3 * slo1 + h3 * shi1), da1 * d1_j, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 3) void tllm_i8tc_iq1m_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG_SGN, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG_SGN + nb * 32 + lane;
    const uint2* sgn_base = reinterpret_cast<const uint2*>(MAG_SGN + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
    const uint2* sc_base  = SC + nb * 8 + grp;
    const uint4* d_base   = D  + nb * 8 + grp;
    int prev_sb = -1; float d0_sb[8], d1_sb[8];
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) {
            prev_sb = sb;
            uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step);
            const half* dh = reinterpret_cast<const half*>(&dv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) shfl_row_pair(__half2float(dh[j]), t, d0_sb[j], d1_sb[j]);
        }
        uint4 mv  = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j], scp = scb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x00090701u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x00090701u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            uint32_t sc_me = (1u + 2u * (scp & 0xFu)) | ((1u + 2u * (scp >> 4)) << 8);
            uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
            uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
            int32_t slo0 = (int32_t)(p0 & 0xFFu), shi0 = (int32_t)(p0 >> 8);
            int32_t slo1 = (int32_t)(p1 & 0xFFu), shi1 = (int32_t)(p1 >> 8);
            int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, a0, a1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, a2, a3, b1);
            acc0[j][0] = fmaf(float(l0 * slo0 + h0 * shi0), da0 * d0_sb[j], acc0[j][0]);
            acc0[j][1] = fmaf(float(l1 * slo1 + h1 * shi1), da0 * d1_sb[j], acc0[j][1]);
            acc0[j][2] = fmaf(float(l2 * slo0 + h2 * shi0), da1 * d0_sb[j], acc0[j][2]);
            acc0[j][3] = fmaf(float(l3 * slo1 + h3 * shi1), da1 * d1_sb[j], acc0[j][3]);
            l0 = l1 = l2 = l3 = h0 = h1 = h2 = h3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, c0, c1, b0);
            mma_m16n8k16_s8s8(h0, h1, h2, h3, c2, c3, b1);
            acc1[j][0] = fmaf(float(l0 * slo0 + h0 * shi0), dc0 * d0_sb[j], acc1[j][0]);
            acc1[j][1] = fmaf(float(l1 * slo1 + h1 * shi1), dc0 * d1_sb[j], acc1[j][1]);
            acc1[j][2] = fmaf(float(l2 * slo0 + h2 * shi0), dc1 * d0_sb[j], acc1[j][2]);
            acc1[j][3] = fmaf(float(l3 * slo1 + h3 * shi1), dc1 * d1_sb[j], acc1[j][3]);
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_iq1m(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG_SGN, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
    const uint4* mag_base = MAG_SGN + nb * 32 + lane;
    const uint2* sgn_base = reinterpret_cast<const uint2*>(MAG_SGN + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
    const uint2* sc_base  = SC + nb * 8 + grp;
    const uint4* d_base   = D  + nb * 8 + grp;
    int prev_sb = -1; half dh[8];
    for (int kg = warp; kg < k_grps; kg += 4) {
        int sb = kg >> 3;
        if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8_ld_ca_u4(d_base + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
        uint4 mv  = i8_ld_cs_u4(mag_base + (size_t)kg * m_step);
        uint2 sgv = i8_ld_cs_u2(sgn_base + (size_t)kg * m_step);
        uint2 scv = i8_ld_cs_u2(sc_base  + (size_t)kg * sc_step);
        const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
        const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
        const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&scv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = mw[j], sgb = swb[j], scp = scb[j];
            uint32_t b0 = iq2_apply_sign(__byte_perm(0x00090701u, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = iq2_apply_sign(__byte_perm(0x00090701u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            int32_t dl = i8_dp4a_s8s8(b0, a0, 0);
            int32_t dh_i = i8_dp4a_s8s8(b1, a2, 0);
            dl += __shfl_down_sync(0xFFFFFFFFu, dl, 2); dl += __shfl_down_sync(0xFFFFFFFFu, dl, 1);
            dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 2); dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 1);
            if (t == 0) {
                int32_t slo = (int32_t)(1u + 2u * (scp & 0xFu)), shi = (int32_t)(1u + 2u * (scp >> 4));
                acc[j] = fmaf(float(dl * slo + dh_i * shi), da * __half2float(dh[j]), acc[j]);
            }
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

/* ============================================================================================
 * 13. TLLM-INT8 Q2_0 (`2.250 bpw = 1.000x` exact raw GGUF bytes, ggml type 42):
 *     64 2-bit weights per 18-byte block (`f16 d`, `qs[16]`; `(q - 1) * d` for `q in 0..4`).
 *     Q (p0): `[K/32, N_pad/64, 32]` uint4 (2.000 bpw: 8 n8 x 8 k x 2b interleaved for `prmt`)
 *     D (p1): `[K/64, N_pad/64,  8]` uint4 (0.250 bpw: 8 f16 scales/grp, amortized 2:1)
 *     Decode: `__byte_perm(0x020100FFu, 0u, q16 & 0x3333u)` -> exact `{-1, 0, +1, +2}` in 1 op!
 * ============================================================================================ */
extern "C" __global__ void tllm_repack_q2_0_i8tc(
    uint4* __restrict__ out_q, uint4* __restrict__ out_d,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5, k_b64 = K >> 6;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks;
    const int blk64 = kg >> 1, half64 = kg & 1;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)k_b64 * 18;

    uint16_t qw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t mp = 0;
        if (row < N_real) {
            const uint8_t* qp = src + (size_t)row * row_bytes + (size_t)blk64 * 18 + 2 + half64 * 8;
            uint32_t b_lo = qp[t], b_hi = qp[4 + t];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t m0 = (b_lo >> (e * 2)) & 3u;
                uint32_t m1 = (b_hi >> (e * 2)) & 3u;
                mp |= (m0 << (e * 4)) | (m1 << (e * 4 + 2));
            }
        }
        qw[j] = (uint16_t)mp;
    }
    uint4 qv; memcpy(&qv, qw, 16);
    out_q[(size_t)gid * 32 + lane] = qv;

    if (t == 0 && half64 == 0) {
        half dh[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) dh[j] = __float2half(0.0f);
            else {
                uint16_t u = i8_ld_u16_ua(src + (size_t)row * row_bytes + (size_t)blk64 * 18);
                dh[j] = *reinterpret_cast<const half*>(&u);
            }
        }
        out_d[((size_t)blk64 * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(dh);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_q2_0_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 32 + lane;
    const uint4* d_base = D + nb * 8 + grp;
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        uint4 qv = i8_ld_cs_u4(q_base + (size_t)kg * q_step);
        uint4 dv = i8_ld_ca_u4(d_base + (size_t)(kg >> 1) * d_step);
        const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
        const half* dh = reinterpret_cast<const half*>(&dv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = qw[j];
            uint32_t b0 = __byte_perm(0x020100FFu, 0u, q16 & 0x3333u);
            uint32_t b1 = __byte_perm(0x020100FFu, 0u, (q16 >> 2) & 0x3333u);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            float sw0, sw1; shfl_row_pair(__half2float(dh[j]), t, sw0, sw1);
            acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
            acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
            acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
            acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 4) void tllm_i8tc_q2_0_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t q_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 32 + lane;
    const uint4* d_base = D + nb * 8 + grp;
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        uint4 qv = i8_ld_cs_u4(q_base + (size_t)kg * q_step);
        uint4 dv = i8_ld_ca_u4(d_base + (size_t)(kg >> 1) * d_step);
        const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
        const half* dh = reinterpret_cast<const half*>(&dv);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = qw[j];
            uint32_t b0 = __byte_perm(0x020100FFu, 0u, q16 & 0x3333u);
            uint32_t b1 = __byte_perm(0x020100FFu, 0u, (q16 >> 2) & 0x3333u);
            float sw0, sw1; shfl_row_pair(__half2float(dh[j]), t, sw0, sw1);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            acc0[j][0] = fmaf(float(d0), da0 * sw0, acc0[j][0]);
            acc0[j][1] = fmaf(float(d1), da0 * sw1, acc0[j][1]);
            acc0[j][2] = fmaf(float(d2), da1 * sw0, acc0[j][2]);
            acc0[j][3] = fmaf(float(d3), da1 * sw1, acc0[j][3]);
            d0 = d1 = d2 = d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, c0, c1, c2, c3, b0, b1);
            acc1[j][0] = fmaf(float(d0), dc0 * sw0, acc1[j][0]);
            acc1[j][1] = fmaf(float(d1), dc0 * sw1, acc1[j][1]);
            acc1[j][2] = fmaf(float(d2), dc1 * sw0, acc1[j][2]);
            acc1[j][3] = fmaf(float(d3), dc1 * sw1, acc1[j][3]);
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_q2_0(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q + nb * 32 + lane;
    const uint4* d_base = D + nb * 8 + grp;
    for (int kg = warp; kg < k_grps; kg += 4) {
        uint4 qv = i8_ld_cs_u4(q_base + (size_t)kg * q_step);
        uint4 dv = i8_ld_ca_u4(d_base + (size_t)(kg >> 1) * d_step);
        const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
        const half* dh = reinterpret_cast<const half*>(&dv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q16 = qw[j];
            uint32_t b0 = __byte_perm(0x020100FFu, 0u, q16 & 0x3333u);
            uint32_t b1 = __byte_perm(0x020100FFu, 0u, (q16 >> 2) & 0x3333u);
            int32_t d = i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0));
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (t == 0) acc[j] = fmaf(float(d), da * __half2float(dh[j]), acc[j]);
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

/* ============================================================================================
 * 13. TLLM-INT8 Q5_0 (`1.000x` exact raw GGUF VRAM: 5.500 bpw = 22 B / 32 elems)
 *     Covers Cascade-3 Q4_K_S (23/23 MoE layers!) and any non-256-aligned Q5_0 tensors.
 *     - p0: Q4 `[K/32, N_pad/64, 64]` uint4 (4.000 bpw)
 *           followed by QH `[K/32, N_pad/64, 32]` uint2 (1.000 bpw, 5th bit per weight)
 *     - p1: D  `[K/32, N_pad/64, 8]`  uint4 (0.500 bpw, f16 scale per 32 weights)
 *     - p2: None (exact signed s8 `(q4 | (hb << 4)) - 16` in [-16, 15], zero min correction!)
 * ============================================================================================ */
__device__ __forceinline__ uint32_t q5_to_s8(uint32_t lo4, uint32_t h4) {
    return __vsub4(lo4 | q5_hi_u8(h4), 0x10101010u);
}

extern "C" __global__ void tllm_repack_q5_0_i8tc(
    uint4* __restrict__ out_q_qh, uint4* __restrict__ out_d,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)k_grps * 22;

    uint32_t w[8];
    uint8_t  hb[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t pk = 0, hpk = 0;
        if (row < N_real) {
            const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)kg * 22;
            uint32_t qh = (uint32_t)i8_ld_u16_ua(sp + 2) | ((uint32_t)i8_ld_u16_ua(sp + 4) << 16);
            hpk = ((qh >> (t * 4)) & 0xFu) | (((qh >> (16 + t * 4)) & 0xFu) << 4);
            const uint8_t* qp = sp + 6;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                pk |= (uint32_t)qp[t * 4 + e] << (e * 8);
            }
        }
        w[j] = pk;
        hb[j] = (uint8_t)hpk;
    }
    uint4* q_dst = out_q_qh + (size_t)gid * 64;
    q_dst[lane]      = make_uint4(w[0], w[1], w[2], w[3]);
    q_dst[lane + 32] = make_uint4(w[4], w[5], w[6], w[7]);
    uint2* h_dst = reinterpret_cast<uint2*>(out_q_qh + (size_t)k_grps * n_blks * 64);
    uint2 hv; memcpy(&hv, hb, 8);
    h_dst[(size_t)gid * 32 + lane] = hv;

    if (t == 0) {
        half dh[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) dh[j] = __float2half(0.0f);
            else {
                uint16_t u = i8_ld_u16_ua(src + (size_t)row * row_bytes + (size_t)kg * 22);
                dh[j] = *reinterpret_cast<const half*>(&u);
            }
        }
        out_d[(size_t)gid * 8 + grp] = *reinterpret_cast<uint4*>(dh);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_q5_0_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q_QH + nb * 64 + lane;
    const uint2* h_base = reinterpret_cast<const uint2*>(Q_QH + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
    const uint4* d_base = D + nb * 8 + grp;
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 hv = i8_ld_cs_u2(h_base + (size_t)kg * h_step);
        uint4 dv = i8_ld_cs_u4(d_base + (size_t)kg * d_step);
        const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
        const half* dh = reinterpret_cast<const half*>(&dv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], h8 = hb[j];
            uint32_t b0 = q5_to_s8(u & 0x0F0F0F0Fu, h8 & 0xFu);
            uint32_t b1 = q5_to_s8((u >> 4) & 0x0F0F0F0Fu, h8 >> 4);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            float sw0, sw1; shfl_row_pair(__half2float(dh[j]), t, sw0, sw1);
            acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
            acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
            acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
            acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 4) void tllm_i8tc_q5_0_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q_QH + nb * 64 + lane;
    const uint2* h_base = reinterpret_cast<const uint2*>(Q_QH + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
    const uint4* d_base = D + nb * 8 + grp;
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        uint2 hv = i8_ld_cs_u2(h_base + (size_t)kg * h_step);
        uint4 dv = i8_ld_cs_u4(d_base + (size_t)kg * d_step);
        const half* dh = reinterpret_cast<const half*>(&dv);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        const uint4* qp = q_base + (size_t)kg * q_step;
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            uint4 qv = i8_ld_cs_u4(qp + hf * 32);
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            uint32_t h32 = hf ? hv.y : hv.x;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int j = hf * 4 + k;
                uint32_t u = qw[k], h8 = (h32 >> (k * 8)) & 0xFFu;
                uint32_t b0 = q5_to_s8(u & 0x0F0F0F0Fu, h8 & 0xFu);
                uint32_t b1 = q5_to_s8((u >> 4) & 0x0F0F0F0Fu, h8 >> 4);
                float sw0, sw1; shfl_row_pair(__half2float(dh[j]), t, sw0, sw1);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                acc0[j][0] = fmaf(float(d0), da0 * sw0, acc0[j][0]);
                acc0[j][1] = fmaf(float(d1), da0 * sw1, acc0[j][1]);
                acc0[j][2] = fmaf(float(d2), da1 * sw0, acc0[j][2]);
                acc0[j][3] = fmaf(float(d3), da1 * sw1, acc0[j][3]);
                d0 = d1 = d2 = d3 = 0;
                mma_m16n8k32_s8s8(d0, d1, d2, d3, c0, c1, c2, c3, b0, b1);
                acc1[j][0] = fmaf(float(d0), dc0 * sw0, acc1[j][0]);
                acc1[j][1] = fmaf(float(d1), dc0 * sw1, acc1[j][1]);
                acc1[j][2] = fmaf(float(d2), dc1 * sw0, acc1[j][2]);
                acc1[j][3] = fmaf(float(d3), dc1 * sw1, acc1[j][3]);
            }
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_q5_0(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
    const uint4* q_base = Q_QH + nb * 64 + lane;
    const uint2* h_base = reinterpret_cast<const uint2*>(Q_QH + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
    const uint4* d_base = D + nb * 8 + grp;
    for (int kg = warp; kg < k_grps; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 hv = i8_ld_cs_u2(h_base + (size_t)kg * h_step);
        uint4 dv = i8_ld_cs_u4(d_base + (size_t)kg * d_step);
        const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
        const half* dh = reinterpret_cast<const half*>(&dv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], h8 = hb[j];
            uint32_t b0 = q5_to_s8(u & 0x0F0F0F0Fu, h8 & 0xFu);
            uint32_t b1 = q5_to_s8((u >> 4) & 0x0F0F0F0Fu, h8 >> 4);
            int32_t d = i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0));
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (t == 0) acc[j] = fmaf(float(d), da * __half2float(dh[j]), acc[j]);
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

/* ============================================================================================
 * 13b. TLLM-INT8 Q5_1 (`1.000x` exact raw GGUF VRAM: 6.000 bpw = 24 B / 32 elems)
 *      Eliminates +41.7% Q5_1 -> Q8_0 bloat (24 B vs 34 B / 32 elems; saves 10 B / 32 elems).
 *      - p0: Q4 `[K/32, N_pad/64, 64]` uint4 (4.000 bpw)
 *            followed by QH `[K/32, N_pad/64, 32]` uint2 (1.000 bpw, 5th bit per weight)
 *      - p1: DM `[K/32, N_pad/64, 16]` uint4 (1.000 bpw, 8 packed `half2(d, m)` per grp)
 *      - p2: None (exact unsigned u8 `q = q4 | (hb << 4)` in [0, 31] + `m * ActQ8.sum_q`)
 * ============================================================================================ */
extern "C" __global__ void tllm_repack_q5_1_i8tc(
    uint4* __restrict__ out_q_qh, uint4* __restrict__ out_dm,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)k_grps * 24;

    uint32_t w[8];
    uint8_t  hb[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t pk = 0, hpk = 0;
        if (row < N_real) {
            const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)kg * 24;
            uint32_t qh = i8_ld_u32_ua(sp + 4);
            hpk = ((qh >> (t * 4)) & 0xFu) | (((qh >> (16 + t * 4)) & 0xFu) << 4);
            const uint8_t* qp = sp + 8;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                pk |= (uint32_t)qp[t * 4 + e] << (e * 8);
            }
        }
        w[j] = pk;
        hb[j] = (uint8_t)hpk;
    }
    uint4* q_dst = out_q_qh + (size_t)gid * 64;
    q_dst[lane]      = make_uint4(w[0], w[1], w[2], w[3]);
    q_dst[lane + 32] = make_uint4(w[4], w[5], w[6], w[7]);
    uint2* h_dst = reinterpret_cast<uint2*>(out_q_qh + (size_t)k_grps * n_blks * 64);
    uint2 hv; memcpy(&hv, hb, 8);
    h_dst[(size_t)gid * 32 + lane] = hv;

    if (t == 0) {
        uint32_t dm[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) dm[j] = 0u;
            else dm[j] = i8_ld_u32_ua(src + (size_t)row * row_bytes + (size_t)kg * 24);
        }
        size_t base = (size_t)gid * 16 + (grp << 1);
        out_dm[base]     = make_uint4(dm[0], dm[1], dm[2], dm[3]);
        out_dm[base + 1] = make_uint4(dm[4], dm[5], dm[6], dm[7]);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_q5_1_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ DM,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 16;
    const uint4* q_base = Q_QH + nb * 64 + lane;
    const uint2* h_base = reinterpret_cast<const uint2*>(Q_QH + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
    const uint4* d_base = DM + nb * 16 + (grp << 1);
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 hv = i8_ld_cs_u2(h_base + (size_t)kg * h_step);
        const uint4* dp = d_base + (size_t)kg * d_step;
        uint4 dmv0 = i8_ld_cs_u4(dp), dmv1 = i8_ld_cs_u4(dp + 1);
        const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
        const uint32_t dmw[8] = {dmv0.x, dmv0.y, dmv0.z, dmv0.w, dmv1.x, dmv1.y, dmv1.z, dmv1.w};
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], h8 = hb[j];
            uint32_t b0 = (u & 0x0F0F0F0Fu) | q5_hi_u8(h8 & 0xFu);
            uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | q5_hi_u8(h8 >> 4);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8u8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            float2 dmj = __half22float2(*reinterpret_cast<const half2*>(&dmw[j]));
            float sw0, sw1, mn0, mn1;
            shfl_row_pair(dmj.x, t, sw0, sw1);
            shfl_row_pair(dmj.y, t, mn0, mn1);
            acc[j][0] = fmaf(fmaf(float(d0), sw0, float(sa0) * mn0), da0, acc[j][0]);
            acc[j][1] = fmaf(fmaf(float(d1), sw1, float(sa0) * mn1), da0, acc[j][1]);
            acc[j][2] = fmaf(fmaf(float(d2), sw0, float(sa1) * mn0), da1, acc[j][2]);
            acc[j][3] = fmaf(fmaf(float(d3), sw1, float(sa1) * mn1), da1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 4) void tllm_i8tc_q5_1_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ DM,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 16;
    const uint4* q_base = Q_QH + nb * 64 + lane;
    const uint2* h_base = reinterpret_cast<const uint2*>(Q_QH + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
    const uint4* d_base = DM + nb * 16 + (grp << 1);
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        uint2 hv = i8_ld_cs_u2(h_base + (size_t)kg * h_step);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        const uint4* qp = q_base + (size_t)kg * q_step;
        const uint4* dp = d_base + (size_t)kg * d_step;
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            uint4 qv = i8_ld_cs_u4(qp + hf * 32);
            uint4 dmv = i8_ld_cs_u4(dp + hf);
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            const uint32_t dmw[4] = {dmv.x, dmv.y, dmv.z, dmv.w};
            uint32_t h32 = hf ? hv.y : hv.x;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int j = hf * 4 + k;
                uint32_t u = qw[k], h8 = (h32 >> (k * 8)) & 0xFFu;
                uint32_t b0 = (u & 0x0F0F0F0Fu) | q5_hi_u8(h8 & 0xFu);
                uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | q5_hi_u8(h8 >> 4);
                float2 dmj = __half22float2(*reinterpret_cast<const half2*>(&dmw[k]));
                float sw0, sw1, mn0, mn1;
                shfl_row_pair(dmj.x, t, sw0, sw1);
                shfl_row_pair(dmj.y, t, mn0, mn1);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k32_s8u8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                acc0[j][0] = fmaf(fmaf(float(d0), sw0, float(sa0) * mn0), da0, acc0[j][0]);
                acc0[j][1] = fmaf(fmaf(float(d1), sw1, float(sa0) * mn1), da0, acc0[j][1]);
                acc0[j][2] = fmaf(fmaf(float(d2), sw0, float(sa1) * mn0), da1, acc0[j][2]);
                acc0[j][3] = fmaf(fmaf(float(d3), sw1, float(sa1) * mn1), da1, acc0[j][3]);
                d0 = d1 = d2 = d3 = 0;
                mma_m16n8k32_s8u8(d0, d1, d2, d3, c0, c1, c2, c3, b0, b1);
                acc1[j][0] = fmaf(fmaf(float(d0), sw0, float(sc0) * mn0), dc0, acc1[j][0]);
                acc1[j][1] = fmaf(fmaf(float(d1), sw1, float(sc0) * mn1), dc0, acc1[j][1]);
                acc1[j][2] = fmaf(fmaf(float(d2), sw0, float(sc1) * mn0), dc1, acc1[j][2]);
                acc1[j][3] = fmaf(fmaf(float(d3), sw1, float(sc1) * mn1), dc1, acc1[j][3]);
            }
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_q5_1(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ DM,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 16;
    const uint4* q_base = Q_QH + nb * 64 + lane;
    const uint2* h_base = reinterpret_cast<const uint2*>(Q_QH + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
    const uint4* d_base = DM + nb * 16 + (grp << 1);
    for (int kg = warp; kg < k_grps; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 qlo = i8_ld_cs_u4(qp), qhi = i8_ld_cs_u4(qp + 32);
        uint2 hv = i8_ld_cs_u2(h_base + (size_t)kg * h_step);
        const uint4* dp = d_base + (size_t)kg * d_step;
        uint4 dmv0 = i8_ld_cs_u4(dp), dmv1 = i8_ld_cs_u4(dp + 1);
        const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
        const uint32_t dmw[8] = {dmv0.x, dmv0.y, dmv0.z, dmv0.w, dmv1.x, dmv1.y, dmv1.z, dmv1.w};
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        int32_t sa = *reinterpret_cast<const int32_t*>(bp + 4);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = qw[j], h8 = hb[j];
            uint32_t b0 = (u & 0x0F0F0F0Fu) | q5_hi_u8(h8 & 0xFu);
            uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | q5_hi_u8(h8 >> 4);
            int32_t d = i8_dp4a_u8s8(b1, a2, i8_dp4a_u8s8(b0, a0, 0));
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (t == 0) {
                float2 dmj = __half22float2(*reinterpret_cast<const half2*>(&dmw[j]));
                acc[j] = fmaf(fmaf(float(d), dmj.x, float(sa) * dmj.y), da, acc[j]);
            }
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

/* ============================================================================================
 * 14. TLLM-INT8 Q1_0 (`1.125 bpw = 1.000x` exact raw GGUF bytes, ggml type 41):
 *     128 1-bit weights per 18-byte block (`f16 d`, `qs[16]`; `bit ? +d : -d`).
 *     - p0: Q `[K/32, N_pad/64, 32]` uint2 (1.000 bpw: 8 n8 x 8 k x 1b, lo4=k[0..16), hi4=k[16..32))
 *     - p1: D `[K/128, N_pad/64, 8]` uint4 (0.125 bpw: 8 f16 scales/grp, amortized 4:1; requires K%128==0)
 *     - p2: None (zero sub-scales, zero mins, zero sign LUT)
 *     Decode: `q1_to_s8(n4)` expands 4 bits -> signed `{-1, +1}` bytes for `mma.m16n8k32.s8` / `dp4a`.
 * ============================================================================================ */
__device__ __forceinline__ uint32_t q1_to_s8(uint32_t n4) {
    uint32_t m = ((n4 ^ 0xFu) * 0x00204081u) & 0x01010101u;
    return (m * 0xFFu) | 0x01010101u;
}

extern "C" __global__ void tllm_repack_q1_0_i8tc(
    uint2* __restrict__ out_q, uint4* __restrict__ out_d,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6, k_grps = K >> 5, k_b128 = K >> 7;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;
    const int kg = gid / n_blks, nb = gid - kg * n_blks;
    const int blk128 = kg >> 2, sub32 = kg & 3;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3, n0 = nb << 6;
    const size_t row_bytes = (size_t)k_b128 * 18;

    uint8_t qb[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        uint32_t pk = 0;
        if (row < N_real) {
            const uint8_t* qp = src + (size_t)row * row_bytes + (size_t)blk128 * 18 + 2 + sub32 * 4;
            uint32_t b_lo = qp[t >> 1];
            uint32_t b_hi = qp[2 + (t >> 1)];
            uint32_t sh = (t & 1) * 4;
            pk = ((b_lo >> sh) & 0xFu) | (((b_hi >> sh) & 0xFu) << 4);
        }
        qb[j] = (uint8_t)pk;
    }
    uint2 qv; memcpy(&qv, qb, 8);
    out_q[(size_t)gid * 32 + lane] = qv;

    if (t == 0 && sub32 == 0) {
        half dh[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) dh[j] = __float2half(0.0f);
            else {
                uint16_t u = i8_ld_u16_ua(src + (size_t)row * row_bytes + (size_t)blk128 * 18);
                dh[j] = *reinterpret_cast<const half*>(&u);
            }
        }
        out_d[((size_t)blk128 * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(dh);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8tc_q1_0_m16_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint2* __restrict__ Q, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};
    const size_t q_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
    const uint2* q_base = Q + nb * 32 + lane;
    const uint4* d_base = D + nb * 8 + grp;
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        uint2 qv = i8_ld_cs_u2(q_base + (size_t)kg * q_step);
        uint4 dv = i8_ld_ca_u4(d_base + (size_t)(kg >> 2) * d_step);
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv);
        const half* dh = reinterpret_cast<const half*>(&dv);
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        ld_act_q8_tile(act, M_loc, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q8 = qb[j];
            uint32_t b0 = q1_to_s8(q8 & 0xFu);
            uint32_t b1 = q1_to_s8(q8 >> 4);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            float sw0, sw1; shfl_row_pair(__half2float(dh[j]), t, sw0, sw1);
            acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
            acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
            acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
            acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
        }
    }
    i8tc_epilogue_m16(out, i8_sr, acc, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 4) void tllm_i8tc_q1_0_m32_at(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint2* __restrict__ Q, const uint4* __restrict__ D,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int g_beg = sp * kg_ps, g_end = min(g_beg + kg_ps, k_grps);
    if (g_beg >= g_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc0[8][4] = {}, acc1[8][4] = {};
    const size_t q_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
    const uint2* q_base = Q + nb * 32 + lane;
    const uint4* d_base = D + nb * 8 + grp;
    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        uint2 qv = i8_ld_cs_u2(q_base + (size_t)kg * q_step);
        uint4 dv = i8_ld_ca_u4(d_base + (size_t)(kg >> 2) * d_step);
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv);
        const half* dh = reinterpret_cast<const half*>(&dv);
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3; float da0, da1, dc0, dc1; int32_t sa0, sa1, sc0, sc1;
        ld_act_q8_tile(act, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        ld_act_q8_tile(act, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3, dc0, dc1, sc0, sc1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q8 = qb[j];
            uint32_t b0 = q1_to_s8(q8 & 0xFu);
            uint32_t b1 = q1_to_s8(q8 >> 4);
            float sw0, sw1; shfl_row_pair(__half2float(dh[j]), t, sw0, sw1);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            acc0[j][0] = fmaf(float(d0), da0 * sw0, acc0[j][0]);
            acc0[j][1] = fmaf(float(d1), da0 * sw1, acc0[j][1]);
            acc0[j][2] = fmaf(float(d2), da1 * sw0, acc0[j][2]);
            acc0[j][3] = fmaf(float(d3), da1 * sw1, acc0[j][3]);
            d0 = d1 = d2 = d3 = 0;
            mma_m16n8k32_s8s8(d0, d1, d2, d3, c0, c1, c2, c3, b0, b1);
            acc1[j][0] = fmaf(float(d0), dc0 * sw0, acc1[j][0]);
            acc1[j][1] = fmaf(float(d1), dc0 * sw1, acc1[j][1]);
            acc1[j][2] = fmaf(float(d2), dc1 * sw0, acc1[j][2]);
            acc1[j][3] = fmaf(float(d3), dc1 * sw1, acc1[j][3]);
        }
    }
    i8tc_epilogue_m32(out, i8_sr, acc0, acc1, warp, grp, t, m0, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 8) void tllm_i8_m1_q1_0(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint2* __restrict__ Q, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8] = {};
    const size_t q_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
    const uint2* q_base = Q + nb * 32 + lane;
    const uint4* d_base = D + nb * 8 + grp;
    for (int kg = warp; kg < k_grps; kg += 4) {
        uint2 qv = i8_ld_cs_u2(q_base + (size_t)kg * q_step);
        uint4 dv = i8_ld_ca_u4(d_base + (size_t)(kg >> 2) * d_step);
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv);
        const half* dh = reinterpret_cast<const half*>(&dv);
        const uint8_t* bp = act + (size_t)kg * 40;
        float da = *reinterpret_cast<const float*>(bp);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q8 = qb[j];
            uint32_t b0 = q1_to_s8(q8 & 0xFu);
            uint32_t b1 = q1_to_s8(q8 >> 4);
            int32_t d = i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0));
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (t == 0) acc[j] = fmaf(float(d), da * __half2float(dh[j]), acc[j]);
        }
    }
    i8_m1_epilogue(out, acc, warp, grp, t, n0, N_real);
}

/* ============================================================================================
 * 15. TLLM-INT8 Zero-Atomic Split-CTA `m=1` `dp4a` GEMV Suite (Phase 19 `tllm_fp8_m1_f32` pattern!)
 *     - Reuses the EXACT same packed `(p0, p1, [p2])` weights and `ActQ8` input.
 *     - ZERO atomics, ZERO `memset_zeros`, ZERO split cache lines on `Q`!
 *     - Only splits along dimensions that map to FULL 512 B (32 x `uint4`) coalesced `Q` tiles:
 *         * `tllm_i8_m1x4_q8_0`  (`Q` = 128 `uint4` = 4 x 512 B `j`-pairs):
 *             `gridDim = (n_pad / 16, 1, 1)`, `blockDim = (256, 1, 1)`, `smem = 7 * 16 * 4 = 448 B`.
 *         * `tllm_i8_m1x2_*`     (`cols_per_cta = 32`, `gridDim = (n_pad / 32, 1, 1)`,
 *                                  `blockDim = (256, 1, 1)`, `smem = 7 * 32 * 4 = 896 B`):
 *             Covers ALL remaining 19 formats (20/20 `TLLM-INT8` split-CTA `m=1` coverage!):
 *             `q4k`, `iq3s`, `iq3xxs`, `iq4xs`, `nvfp4`, `q5k`, `q6k`, `q4_0`, `iq4nl`, `mxfp4`,
 *             `q5_0` (11 full-512B-coalesced `Q` formats), plus `iq2xxs_p3`, `iq2_p3`, `q2k`, `q3k`,
 *             `iq1s`, `iq1m`, `q2_0`, `q1_0` (8 compact-`Q` formats using read-only `__ldg` halves
 *             so sibling `jp=0`/`jp=1` CTAs share L2 lines with zero atomics).
 *     - Existing `tllm_i8_m1_*` kernels remain untouched for full ABI compatibility.
 * ============================================================================================ */
__device__ __forceinline__ int32_t i8_red4(int32_t d) {
    d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
    d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
    return d;
}

template <int JCNT>
__device__ __forceinline__ void i8_m1_w8_epilogue(
    float* __restrict__ out, const float acc[JCNT], int warp, int grp, int t, int n0, int N_real
) {
    constexpr int STRIDE = JCNT * 8;
    if (warp > 0 && t == 0) {
        float* wp = i8_sr + (warp - 1) * STRIDE + grp;
        #pragma unroll
        for (int j = 0; j < JCNT; ++j) wp[j * 8] = acc[j];
    }
    __syncthreads();
    if (warp == 0 && t == 0) {
        #pragma unroll
        for (int j = 0; j < JCNT; ++j) {
            int col = n0 + j * 8 + grp;
            if (col < N_real) {
                float s = acc[j];
                #pragma unroll
                for (int w = 0; w < 7; ++w) s += i8_sr[w * STRIDE + j * 8 + grp];
                out[col] = s;
            }
        }
    }
}

template <int JCNT>
__device__ __forceinline__ void i8_m1_w8_epilogue_red4(
    float* __restrict__ out, const float acc[JCNT], int warp, int grp, int t, int n0, int N_real
) {
    float r[JCNT];
    #pragma unroll
    for (int j = 0; j < JCNT; ++j) {
        float v = acc[j];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        r[j] = v;
    }
    i8_m1_w8_epilogue<JCNT>(out, r, warp, grp, t, n0, N_real);
}

__device__ __forceinline__ uint32_t q6_hi_u8(uint32_t qh8) {
    return ((qh8 * 0x00010010u) & 0x00300030u) | ((qh8 * 0x00400400u) & 0x30003000u);
}

/* Exact signed (q - 32) for unsigned q in [0, 63] packed 4 per uint32_t:
 * q + 0x60 in [0x60, 0x9F] (never carries across bytes), ^ 0x80 -> [0xE0, 0x1F] = [-32, 31]. */
__device__ __forceinline__ uint32_t i8_sub32_bytes(uint32_t v) {
    return (v + 0x60606060u) ^ 0x80808080u;
}

/* Unpack 2-bit high bits for word i in 0..3 from byte-striped I8sb qh word (zero multiplies)
 * and convert unsigned q6 in [0, 63] directly to signed s8 in [-32, 31]. */
__device__ __forceinline__ uint32_t i8sb_q6_s8_stripe(uint32_t lo4, uint32_t h_stripe, int i) {
    uint32_t hi2 = (i == 0) ? ((h_stripe << 4) & 0x30303030u)
                 : (i == 1) ? ((h_stripe << 2) & 0x30303030u)
                 : (i == 2) ? (h_stripe & 0x30303030u)
                            : ((h_stripe >> 2) & 0x30303030u);
    return i8_sub32_bytes(lo4 | hi2);
}

__device__ __forceinline__ void i8_ld_act_m1(
    const uint8_t* __restrict__ bp, int t, float& da, uint32_t& a0, uint32_t& a2
) {
    da = __ldg(reinterpret_cast<const float*>(bp));
    a0 = __ldg(reinterpret_cast<const uint32_t*>(bp + 8 + (t << 2)));
    a2 = __ldg(reinterpret_cast<const uint32_t*>(bp + 24 + (t << 2)));
}

__device__ __forceinline__ void i8_ld_half4(const uint2& v, float out_f[4]) {
    half2 h0 = *reinterpret_cast<const half2*>(&v.x);
    half2 h1 = *reinterpret_cast<const half2*>(&v.y);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    out_f[0] = f0.x; out_f[1] = f0.y;
    out_f[2] = f1.x; out_f[3] = f1.y;
}

__device__ __forceinline__ void i8_ld_half2(uint32_t v, float out_f[2]) {
    float2 f = __half22float2(*reinterpret_cast<const half2*>(&v));
    out_f[0] = f.x; out_f[1] = f.y;
}

__device__ __forceinline__ void i8_q8_0_step(
    float acc[2], const uint4& v, uint32_t sv, const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    int32_t d0 = i8_dp4a_s8s8(v.y, a2, i8_dp4a_s8s8(v.x, a0, 0));
    int32_t d1 = i8_dp4a_s8s8(v.w, a2, i8_dp4a_s8s8(v.z, a0, 0));
    float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&sv));
    acc[0] = fmaf(float(d0), da * s2.x, acc[0]);
    acc[1] = fmaf(float(d1), da * s2.y, acc[1]);
}

extern "C" __global__ __launch_bounds__(256, 6) void tllm_i8_m1x4_q8_0(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ S, int K, int N_real
) {
    const int jp = blockIdx.x & 3, nb = blockIdx.x >> 2;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 4);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[2] = {};
    const size_t q_step = (size_t)n_blks * 128, q_stride = q_step * 8;
    const size_t q_stride2 = q_stride * 2, q_stride3 = q_stride * 3, q_stride4 = q_stride * 4;
    const size_t s_step = (size_t)n_blks * 32,  s_stride = s_step * 8;
    const size_t s_stride2 = s_stride * 2, s_stride3 = s_stride * 3, s_stride4 = s_stride * 4;
    int kg = warp;
    const uint4* qp = Q + (size_t)nb * 128 + (jp << 5) + lane + (size_t)kg * q_step;
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(S + (size_t)nb * 8 + grp) + jp + (size_t)kg * s_step;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 24 < k_grps; kg += 32, qp += q_stride4, sp += s_stride4, bp += 1280) {
        uint4 v0 = i8_ld_cs_u4(qp);
        uint4 v1 = i8_ld_cs_u4(qp + q_stride);
        uint4 v2 = i8_ld_cs_u4(qp + q_stride2);
        uint4 v3 = i8_ld_cs_u4(qp + q_stride3);
        i8_q8_0_step(acc, v0, __ldg(sp),              bp,       t);
        i8_q8_0_step(acc, v1, __ldg(sp + s_stride),   bp + 320, t);
        i8_q8_0_step(acc, v2, __ldg(sp + s_stride2),  bp + 640, t);
        i8_q8_0_step(acc, v3, __ldg(sp + s_stride3),  bp + 960, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, sp += s_stride, bp += 320) {
        uint4 v = i8_ld_cs_u4(qp);
        i8_q8_0_step(acc, v, __ldg(sp), bp, t);
    }
    i8_m1_w8_epilogue_red4<2>(out, acc, warp, grp, t, n0, N_real);
}

__device__ __forceinline__ int32_t i8_dp4a_u8s8_nv(uint32_t wu, uint32_t as, int32_t c) {
    int32_t d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(wu), "r"(as), "r"(c));
    return d;
}

__device__ __forceinline__ void i8_q4k_step(
    float acc[4], const uint4& qv, uint32_t su4, uint32_t mu4,
    const uint2& dv, const uint2& mv,
    const uint8_t* __restrict__ bp, int t4, bool is_t0
) {
    uint2 ds = __ldg(reinterpret_cast<const uint2*>(bp));
    float da = __uint_as_float(ds.x);
    float sa_neg_da = is_t0 ? (-float((int32_t)ds.y) * da) : 0.0f;
    uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(bp + 8 + t4));
    uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(bp + 24 + t4));
    float df[4], mf[4];
    i8_ld_half4(dv, df);
    i8_ld_half4(mv, mf);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j];
        int32_t d = __dp4a((int32_t)(u & 0x0F0F0F0Fu), (int32_t)a0, 0);
        d         = __dp4a((int32_t)((u >> 4) & 0x0F0F0F0Fu), (int32_t)a2, d);
        int32_t su = (int32_t)((su4 >> (j << 3)) & 0xFFu);
        int32_t mu = (int32_t)((mu4 >> (j << 3)) & 0xFFu);
        acc[j] = fmaf(float(d * su), da * df[j], fmaf(float(mu), sa_neg_da * mf[j], acc[j]));
    }
}

__device__ __forceinline__ void i8_q4k_step2(
    float acc[2], const uint2& qv, uint32_t su2, uint32_t mu2,
    uint32_t dv, uint32_t mv, const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    int32_t sa = __ldg(reinterpret_cast<const int32_t*>(bp + 4));
    float df[2], mf[2];
    i8_ld_half2(dv, df);
    i8_ld_half2(mv, mf);
    const uint32_t qw[2] = {qv.x, qv.y};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t u = qw[j];
        int32_t d = i8_dp4a_u8s8((u >> 4) & 0x0F0F0F0Fu, a2, i8_dp4a_u8s8(u & 0x0F0F0F0Fu, a0, 0));
        float sw = df[j] * float((su2 >> (j << 3)) & 0xFFu);
        float mn = mf[j] * float((mu2 >> (j << 3)) & 0xFFu);
        float term = float(d) * sw;
        if (t == 0) term = fmaf(-float(sa), mn, term);
        acc[j] = fmaf(term, da, acc[j]);
    }
}

extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_q4k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ SM, const uint4* __restrict__ DD,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8, q_stride2 = q_stride * 2;
    const size_t sm_step_u32 = (size_t)n_blks * 32, sm_stride = sm_step_u32 * 8;
    const size_t dd_step_u2 = (size_t)n_blks * 32;
    int kg = warp;
    const uint4* qp = Q + (size_t)nb * 64 + (jp << 5) + lane + (size_t)kg * q_step;
    const uint32_t* smp = reinterpret_cast<const uint32_t*>(SM + (size_t)nb * 8 + grp) + jp + (size_t)kg * sm_step_u32;
    const uint2* ddp = reinterpret_cast<const uint2*>(DD + (size_t)nb * 16 + (grp << 1)) + jp + (size_t)(kg >> 3) * dd_step_u2;
    const uint8_t* bp = act + (size_t)kg * 40;
    const int t4 = t << 2;
    const bool is_t0 = (t == 0);
    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride2, smp += sm_stride * 2, ddp += dd_step_u2 * 2, bp += 640) {
        {
            uint4 v0 = i8_ld_cs_u4(qp);
            i8_q4k_step(acc, v0, __ldg(smp), __ldg(smp + 2), __ldg(ddp), __ldg(ddp + 2), bp, t4, is_t0);
        }
        {
            uint4 v1 = i8_ld_cs_u4(qp + q_stride);
            i8_q4k_step(acc, v1, __ldg(smp + sm_stride), __ldg(smp + sm_stride + 2),
                        __ldg(ddp + dd_step_u2), __ldg(ddp + dd_step_u2 + 2), bp + 320, t4, is_t0);
        }
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, smp += sm_stride, ddp += dd_step_u2, bp += 320) {
        uint4 v = i8_ld_cs_u4(qp);
        i8_q4k_step(acc, v, __ldg(smp), __ldg(smp + 2), __ldg(ddp), __ldg(ddp + 2), bp, t4, is_t0);
    }
    i8_m1_w8_epilogue_red4<4>(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(256, 6) void tllm_i8_m1x4_q4k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ SM, const uint4* __restrict__ DD,
    int K, int N_real
) {
    const int jp = blockIdx.x & 3, nb = blockIdx.x >> 2;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 4);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[2] = {};
    const size_t q_step_u2 = (size_t)n_blks * 128, q_stride = q_step_u2 * 8, q_stride2 = q_stride * 2;
    const size_t sm_step_u16 = (size_t)n_blks * 64, sm_stride = sm_step_u16 * 8;
    const size_t dd_step_u32 = (size_t)n_blks * 64;
    int kg = warp;
    const uint2* qp = reinterpret_cast<const uint2*>(Q + (size_t)nb * 64)
                    + ((jp & 2) << 5) + (lane << 1) + (jp & 1) + (size_t)kg * q_step_u2;
    const uint16_t* smp = reinterpret_cast<const uint16_t*>(SM + (size_t)nb * 8 + grp)
                        + jp + (size_t)kg * sm_step_u16;
    const uint32_t* ddp = reinterpret_cast<const uint32_t*>(DD + (size_t)nb * 16 + (grp << 1))
                        + jp + (size_t)(kg >> 3) * dd_step_u32;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride2, smp += sm_stride * 2, ddp += dd_step_u32 * 2, bp += 640) {
        uint2 v0 = __ldg(qp);
        uint2 v1 = __ldg(qp + q_stride);
        i8_q4k_step2(acc, v0, __ldg(smp), __ldg(smp + 4), __ldg(ddp), __ldg(ddp + 4), bp, t);
        i8_q4k_step2(acc, v1, __ldg(smp + sm_stride), __ldg(smp + sm_stride + 4),
                     __ldg(ddp + dd_step_u32), __ldg(ddp + dd_step_u32 + 4), bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, smp += sm_stride, ddp += dd_step_u32, bp += 320) {
        uint2 v = __ldg(qp);
        i8_q4k_step2(acc, v, __ldg(smp), __ldg(smp + 4), __ldg(ddp), __ldg(ddp + 4), bp, t);
    }
    i8_m1_w8_epilogue_red4<2>(out, acc, warp, grp, t, n0, N_real);
}

template <int KIND>
__device__ __forceinline__ void i8_q4c_step(
    float acc[4], const uint4& qv, uint32_t sc4, const uint2& dv,
    const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    float df[4];
    i8_ld_half4(dv, df);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t b0, b1;
        dec_q4c_b<KIND>(qw[j], b0, b1);
        int32_t d = i8_red4(i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0)));
        if (t == 0) {
            int32_t sc_i = (int32_t)(sc4 << (24 - (j << 3))) >> 24;
            acc[j] = fmaf(float(d), da * df[j] * float(sc_i), acc[j]);
        }
    }
}

template <int KIND>
__device__ __forceinline__ void i8_m1x2_q4c_impl(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8, q_stride2 = q_stride * 2;
    const size_t sc_step_u32 = (size_t)n_blks * 16, sc_stride = sc_step_u32 * 8;
    const size_t d_step_u2 = (size_t)n_blks * 16;
    int kg = warp;
    const uint4* qp = Q + (size_t)nb * 64 + (jp << 5) + lane + (size_t)kg * q_step;
    const uint32_t* scp = reinterpret_cast<const uint32_t*>(SC + (size_t)nb * 8 + grp) + jp + (size_t)kg * sc_step_u32;
    const uint2* dp = reinterpret_cast<const uint2*>(D + (size_t)nb * 8 + grp) + jp + (size_t)(kg >> 3) * d_step_u2;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride2, scp += sc_stride * 2, dp += d_step_u2 * 2, bp += 640) {
        uint4 v0 = i8_ld_cs_u4(qp);
        uint4 v1 = i8_ld_cs_u4(qp + q_stride);
        i8_q4c_step<KIND>(acc, v0, __ldg(scp),             __ldg(dp),              bp,       t);
        i8_q4c_step<KIND>(acc, v1, __ldg(scp + sc_stride), __ldg(dp + d_step_u2),  bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, scp += sc_stride, dp += d_step_u2, bp += 320) {
        uint4 v = i8_ld_cs_u4(qp);
        i8_q4c_step<KIND>(acc, v, __ldg(scp), __ldg(dp), bp, t);
    }
    i8_m1_w8_epilogue<4>(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_iq3s(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int K, int nr) { i8_m1x2_q4c_impl<0>(o, a, q, sc, d, K, nr); }
extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_iq3xxs(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int K, int nr) { i8_m1x2_q4c_impl<1>(o, a, q, sc, d, K, nr); }
extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_iq4xs(float* o, const uint8_t* a, const uint4* q, const uint2* sc, const uint4* d, int K, int nr) { i8_m1x2_q4c_impl<2>(o, a, q, sc, d, K, nr); }

__device__ __forceinline__ void i8_nvfp4_step(
    float acc[4], const uint4& qv, const uint2& scv, const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j];
        int32_t dl = i8_dp4a_s8s8(nvfp4_p16_to_s8(u), a0, 0);
        int32_t dh_i = i8_dp4a_s8s8(nvfp4_p16_to_s8(u >> 16), a2, 0);
        uint32_t sw = (j < 2) ? scv.x : scv.y;
        uint32_t sh = (j & 1) << 4;
        float sl = i8_ue4m3_half((sw >> sh) & 0xFFu);
        float sf = i8_ue4m3_half((sw >> (sh + 8)) & 0xFFu);
        acc[j] = fmaf(fmaf(float(dl), sl, float(dh_i) * sf), da, acc[j]);
    }
}

extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_nvfp4(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ SC,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const uint32_t q_step = (uint32_t)n_blks * 64u, q_stride = q_step * 8u;
    const uint32_t sc_step_u2 = (uint32_t)n_blks * 16u, sc_stride = sc_step_u2 * 8u;
    int kg = warp;
    const uint4* qp = Q + (size_t)nb * 64 + (jp << 5) + lane + (size_t)kg * q_step;
    const uint2* scp = reinterpret_cast<const uint2*>(SC + (size_t)nb * 8 + grp) + jp + (size_t)kg * sc_step_u2;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2u, scp += sc_stride * 2u, bp += 640) {
        uint4 v0 = i8_ld_cs_u4(qp);
        uint4 v1 = i8_ld_cs_u4(qp + q_stride);
        i8_nvfp4_step(acc, v0, __ldg(scp),             bp,       t);
        i8_nvfp4_step(acc, v1, __ldg(scp + sc_stride), bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, scp += sc_stride, bp += 320) {
        uint4 v = i8_ld_cs_u4(qp);
        i8_nvfp4_step(acc, v, __ldg(scp), bp, t);
    }
    i8_m1_w8_epilogue_red4<4>(out, acc, warp, grp, t, n0, N_real);
}

__device__ __forceinline__ void i8_q5k_step(
    float acc[4], const uint4& qv, uint32_t h4, uint32_t su4, uint32_t mu4,
    const uint2& dv, const uint2& mv, const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    int32_t sa = __ldg(reinterpret_cast<const int32_t*>(bp + 4));
    float df[4], mf[4];
    i8_ld_half4(dv, df);
    i8_ld_half4(mv, mf);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j], h8 = (h4 >> (j << 3)) & 0xFFu;
        uint32_t b0 = (u & 0x0F0F0F0Fu) | q5_hi_u8(h8 & 0xFu);
        uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | q5_hi_u8(h8 >> 4);
        int32_t d = i8_dp4a_u8s8(b1, a2, i8_dp4a_u8s8(b0, a0, 0));
        float sw = df[j] * float((su4 >> (j << 3)) & 0xFFu);
        float mn = mf[j] * float((mu4 >> (j << 3)) & 0xFFu);
        float term = float(d) * sw;
        if (t == 0) term = fmaf(-float(sa), mn, term);
        acc[j] = fmaf(term, da, acc[j]);
    }
}

__device__ __forceinline__ void i8_q5k_step2(
    float acc[2], const uint2& qv, uint32_t h2, uint32_t su2, uint32_t mu2,
    uint32_t dv, uint32_t mv, const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    int32_t sa = __ldg(reinterpret_cast<const int32_t*>(bp + 4));
    float df[2], mf[2];
    i8_ld_half2(dv, df);
    i8_ld_half2(mv, mf);
    const uint32_t qw[2] = {qv.x, qv.y};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t u = qw[j], h8 = (h2 >> (j << 3)) & 0xFFu;
        uint32_t b0 = (u & 0x0F0F0F0Fu) | q5_hi_u8(h8 & 0xFu);
        uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | q5_hi_u8(h8 >> 4);
        int32_t d = i8_dp4a_u8s8(b1, a2, i8_dp4a_u8s8(b0, a0, 0));
        float sw = df[j] * float((su2 >> (j << 3)) & 0xFFu);
        float mn = mf[j] * float((mu2 >> (j << 3)) & 0xFFu);
        float term = float(d) * sw;
        if (t == 0) term = fmaf(-float(sa), mn, term);
        acc[j] = fmaf(term, da, acc[j]);
    }
}

extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_q5k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ SM, const uint4* __restrict__ DD,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8, q_stride2 = q_stride * 2;
    const size_t h_step_u32 = (size_t)n_blks * 64, h_stride = h_step_u32 * 8;
    const size_t sm_step_u32 = (size_t)n_blks * 32, sm_stride = sm_step_u32 * 8;
    const size_t dd_step_u2 = (size_t)n_blks * 32;
    int kg = warp;
    const uint4* qp = Q_QH + (size_t)nb * 64 + (jp << 5) + lane + (size_t)kg * q_step;
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint2*>(Q_QH + (size_t)k_grps * n_blks * 64) + (size_t)nb * 32 + lane
    ) + jp + (size_t)kg * h_step_u32;
    const uint32_t* smp = reinterpret_cast<const uint32_t*>(SM + (size_t)nb * 8 + grp) + jp + (size_t)kg * sm_step_u32;
    const uint2* ddp = reinterpret_cast<const uint2*>(DD + (size_t)nb * 16 + (grp << 1)) + jp + (size_t)(kg >> 3) * dd_step_u2;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride2, hp += h_stride * 2, smp += sm_stride * 2, ddp += dd_step_u2 * 2, bp += 640) {
        uint4 v0 = i8_ld_cs_u4(qp);
        uint4 v1 = i8_ld_cs_u4(qp + q_stride);
        i8_q5k_step(acc, v0, __ldg(hp), __ldg(smp), __ldg(smp + 2), __ldg(ddp), __ldg(ddp + 2), bp, t);
        i8_q5k_step(acc, v1, __ldg(hp + h_stride), __ldg(smp + sm_stride), __ldg(smp + sm_stride + 2),
                    __ldg(ddp + dd_step_u2), __ldg(ddp + dd_step_u2 + 2), bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, hp += h_stride, smp += sm_stride, ddp += dd_step_u2, bp += 320) {
        uint4 v = i8_ld_cs_u4(qp);
        i8_q5k_step(acc, v, __ldg(hp), __ldg(smp), __ldg(smp + 2), __ldg(ddp), __ldg(ddp + 2), bp, t);
    }
    i8_m1_w8_epilogue_red4<4>(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(256, 6) void tllm_i8_m1x4_q5k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ SM, const uint4* __restrict__ DD,
    int K, int N_real
) {
    const int jp = blockIdx.x & 3, nb = blockIdx.x >> 2;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 4);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[2] = {};
    const size_t q_step_u2 = (size_t)n_blks * 128, q_stride = q_step_u2 * 8, q_stride2 = q_stride * 2;
    const size_t h_step_u16 = (size_t)n_blks * 128, h_stride = h_step_u16 * 8;
    const size_t sm_step_u16 = (size_t)n_blks * 64, sm_stride = sm_step_u16 * 8;
    const size_t dd_step_u32 = (size_t)n_blks * 64;
    int kg = warp;
    const uint2* qp = reinterpret_cast<const uint2*>(Q_QH + (size_t)nb * 64)
                    + ((jp & 2) << 5) + (lane << 1) + (jp & 1) + (size_t)kg * q_step_u2;
    const uint16_t* hp = reinterpret_cast<const uint16_t*>(
        reinterpret_cast<const uint2*>(Q_QH + (size_t)k_grps * n_blks * 64) + (size_t)nb * 32 + lane
    ) + jp + (size_t)kg * h_step_u16;
    const uint16_t* smp = reinterpret_cast<const uint16_t*>(SM + (size_t)nb * 8 + grp)
                        + jp + (size_t)kg * sm_step_u16;
    const uint32_t* ddp = reinterpret_cast<const uint32_t*>(DD + (size_t)nb * 16 + (grp << 1))
                        + jp + (size_t)(kg >> 3) * dd_step_u32;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride2, hp += h_stride * 2, smp += sm_stride * 2, ddp += dd_step_u32 * 2, bp += 640) {
        uint2 v0 = __ldg(qp);
        uint2 v1 = __ldg(qp + q_stride);
        i8_q5k_step2(acc, v0, __ldg(hp), __ldg(smp), __ldg(smp + 4), __ldg(ddp), __ldg(ddp + 4), bp, t);
        i8_q5k_step2(acc, v1, __ldg(hp + h_stride), __ldg(smp + sm_stride), __ldg(smp + sm_stride + 4),
                     __ldg(ddp + dd_step_u32), __ldg(ddp + dd_step_u32 + 4), bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, hp += h_stride, smp += sm_stride, ddp += dd_step_u32, bp += 320) {
        uint2 v = __ldg(qp);
        i8_q5k_step2(acc, v, __ldg(hp), __ldg(smp), __ldg(smp + 4), __ldg(ddp), __ldg(ddp + 4), bp, t);
    }
    i8_m1_w8_epilogue_red4<2>(out, acc, warp, grp, t, n0, N_real);
}

__device__ __forceinline__ void i8_q6k_step(
    float acc[4], const uint4& qv, const uint2& hv, const uint2& scv,
    const uint2& dv, const uint8_t* __restrict__ bp_da,
    const uint8_t* __restrict__ bp_a0, const uint8_t* __restrict__ bp_a2
) {
    float da = __ldg(reinterpret_cast<const float*>(bp_da));
    uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(bp_a0));
    uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(bp_a2));
    float df[4];
    i8_ld_half4(dv, df);
    // All 4 output rows share (a0, a2): 2 dp4a + 2 shl + 2 neg (6 ops) beats 8 x sub32_bytes (16 ops).
    const int32_t sa0_n = -(i8_dp4a_u8s8_nv(0x01010101u, a0, 0) << 5);
    const int32_t sa2_n = -(i8_dp4a_u8s8_nv(0x01010101u, a2, 0) << 5);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j];
        uint32_t hw = (j < 2) ? hv.x : hv.y;
        uint32_t h16 = (hw >> ((j & 1) << 4)) & 0xFFFFu;
        uint32_t u6_lo = (u & 0x0F0F0F0Fu) | q6_hi_u8(h16 & 0xFFu);
        uint32_t u6_hi = ((u >> 4) & 0x0F0F0F0Fu) | q6_hi_u8(h16 >> 8);
        int32_t dl = i8_dp4a_u8s8_nv(u6_lo, a0, sa0_n);
        int32_t dh = i8_dp4a_u8s8_nv(u6_hi, a2, sa2_n);
        uint32_t sw = (j < 2) ? scv.x : scv.y;
        uint32_t sh = (j & 1) << 4;
        int32_t sc0 = (int32_t)(int8_t)(sw >> sh);
        int32_t sc1 = (int32_t)(int8_t)(sw >> (sh + 8));
        acc[j] = fmaf(float(dl * sc0 + dh * sc1), da * df[j], acc[j]);
    }
}

__device__ __forceinline__ void i8_q6k_step2(
    float acc[2], const uint2& qv, uint32_t hv, uint32_t scv,
    uint32_t dv, const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    float df[2];
    i8_ld_half2(dv, df);
    const int32_t sa0_n = -(i8_dp4a_u8s8(0x01010101u, a0, 0) << 5);
    const int32_t sa2_n = -(i8_dp4a_u8s8(0x01010101u, a2, 0) << 5);
    const uint32_t qw[2] = {qv.x, qv.y};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t u = qw[j];
        uint32_t h16 = (hv >> (j << 4)) & 0xFFFFu;
        uint32_t u6_lo = (u & 0x0F0F0F0Fu) | q6_hi_u8(h16 & 0xFFu);
        uint32_t u6_hi = ((u >> 4) & 0x0F0F0F0Fu) | q6_hi_u8(h16 >> 8);
        int32_t dl = i8_dp4a_u8s8(u6_lo, a0, sa0_n);
        int32_t dh = i8_dp4a_u8s8(u6_hi, a2, sa2_n);
        uint32_t sh = j << 4;
        int32_t sc0 = (int32_t)(scv << (24 - sh)) >> 24;
        int32_t sc1 = (int32_t)(scv << (16 - sh)) >> 24;
        acc[j] = fmaf(float(dl * sc0 + dh * sc1), da * df[j], acc[j]);
    }
}

extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_q6k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ SC, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8;
    const size_t h_step_u2 = (size_t)n_blks * 64, h_stride = h_step_u2 * 8;
    const size_t sc_step_u2 = (size_t)n_blks * 16, sc_stride = sc_step_u2 * 8;
    const size_t d_step_u2 = (size_t)n_blks * 16;
    int kg = warp;
    const uint4* qp = Q_QH + (size_t)nb * 64 + (jp << 5) + lane + (size_t)kg * q_step;
    const uint2* hp = reinterpret_cast<const uint2*>(
        Q_QH + (size_t)k_grps * n_blks * 64 + (size_t)nb * 32 + lane
    ) + jp + (size_t)kg * h_step_u2;
    const uint2* scp = reinterpret_cast<const uint2*>(SC + (size_t)nb * 8 + grp) + jp + (size_t)kg * sc_step_u2;
    const uint2* dp = reinterpret_cast<const uint2*>(D + (size_t)nb * 8 + grp) + jp + (size_t)(kg >> 3) * d_step_u2;
    const uint8_t* bp = act + (size_t)kg * 40;
    const uint8_t* bp_a0 = bp + 8 + (t << 2);
    const uint8_t* bp_a2 = bp + 24 + (t << 2);

    #pragma unroll 1
    for (; kg < k_grps; kg += 8, qp += q_stride, hp += h_stride, scp += sc_stride, dp += d_step_u2, bp += 320, bp_a0 += 320, bp_a2 += 320) {
        uint4 v = i8_ld_cs_u4(qp);
        i8_q6k_step(acc, v, __ldg(hp), __ldg(scp), __ldg(dp), bp, bp_a0, bp_a2);
    }
    i8_m1_w8_epilogue_red4<4>(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(256, 6) void tllm_i8_m1x4_q6k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ SC, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int jp = blockIdx.x & 3, nb = blockIdx.x >> 2;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 4);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[2] = {};
    const uint32_t q_step_u2 = (uint32_t)n_blks * 128u, q_stride = q_step_u2 * 8u;
    const uint32_t sc_step_u32 = (uint32_t)n_blks * 32u, sc_stride = sc_step_u32 * 8u;
    const size_t q_off0 = (size_t)nb * 64;
    const size_t h_off0 = (size_t)k_grps * n_blks * 64 + (size_t)nb * 32 + lane;
    const uint2* qp = reinterpret_cast<const uint2*>(Q_QH + q_off0)
                    + ((jp & 2) << 5) + (lane << 1) + (jp & 1) + (size_t)warp * q_step_u2;
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(Q_QH + h_off0)
                       + jp + (size_t)warp * q_step_u2;
    const uint32_t* scp = reinterpret_cast<const uint32_t*>(SC + (size_t)nb * 8 + grp)
                        + jp + (size_t)warp * sc_step_u32;
    const uint32_t* dp = reinterpret_cast<const uint32_t*>(D + (size_t)nb * 8 + grp)
                       + jp + (size_t)(warp >> 3) * sc_step_u32;
    const uint8_t* bp = act + (size_t)warp * 40;

    int kg = warp;
    #pragma unroll 1
    for (; kg < k_grps; kg += 8, qp += q_stride, hp += q_stride, scp += sc_stride, dp += sc_step_u32, bp += 320) {
        uint2 v = __ldg(qp);
        i8_q6k_step2(acc, v, __ldg(hp), __ldg(scp), __ldg(dp), bp, t);
    }
    i8_m1_w8_epilogue_red4<2>(out, acc, warp, grp, t, n0, N_real);
}

template <int TY32> /* 0=Q4_0, 1=IQ4_NL, 2=MXFP4 */
__device__ __forceinline__ void i8_m1x2_b32_4_impl(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ S,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8;
    const size_t s_step = (size_t)n_blks * 16, s_stride = s_step * 8;
    int kg = warp;
    const uint4* qp = Q + (size_t)nb * 64 + (jp << 5) + lane + (size_t)kg * q_step;
    const uint32_t* sp_u32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint2*>(S) + (size_t)nb * 8 + grp) + jp + (size_t)kg * s_step;
    const uint2* sp_u2 = reinterpret_cast<const uint2*>(S + (size_t)nb * 8 + grp) + jp + (size_t)kg * s_step;
    const uint8_t* bp = act + (size_t)kg * 40;

    for (; kg < k_grps; kg += 8, qp += q_stride, sp_u32 += s_stride, sp_u2 += s_stride, bp += 320) {
        uint4 qv = i8_ld_cs_u4(qp);
        float sf[4]; uint32_t sb4 = 0u;
        if constexpr (TY32 == 2) { sb4 = __ldg(sp_u32); }
        else { i8_ld_half4(__ldg(sp_u2), sf); }
        float da; uint32_t a0, a2;
        i8_ld_act_m1(bp, t, da, a0, a2);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u = qw[j], lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu, b0, b1;
            if constexpr (TY32 == 0)      { b0 = __vsub4(lo, 0x08080808u); b1 = __vsub4(hi, 0x08080808u); }
            else if constexpr (TY32 == 1) { b0 = iq4nl_nibs_to_s8_exact(lo); b1 = iq4nl_nibs_to_s8_exact(hi); }
            else                          { b0 = nvfp4_nibs_to_s8(lo); b1 = nvfp4_nibs_to_s8(hi); }
            int32_t d = i8_red4(i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0)));
            if (t == 0) {
                float dj = (TY32 == 2) ? i8_e8m0_half((sb4 >> (j << 3)) & 0xFFu) : sf[j];
                acc[j] = fmaf(float(d), da * dj, acc[j]);
            }
        }
    }
    i8_m1_w8_epilogue<4>(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(256, 6) void tllm_i8_m1x2_q4_0(float* o, const uint8_t* a, const uint4* q, const uint4* s, int K, int nr) { i8_m1x2_b32_4_impl<0>(o, a, q, s, K, nr); }
extern "C" __global__ __launch_bounds__(256, 6) void tllm_i8_m1x2_iq4nl(float* o, const uint8_t* a, const uint4* q, const uint4* s, int K, int nr) { i8_m1x2_b32_4_impl<1>(o, a, q, s, K, nr); }
extern "C" __global__ __launch_bounds__(256, 6) void tllm_i8_m1x2_mxfp4(float* o, const uint8_t* a, const uint4* q, const uint4* s, int K, int nr) { i8_m1x2_b32_4_impl<2>(o, a, q, s, K, nr); }

__device__ __forceinline__ void i8_q5_0_step(
    float acc[4], const uint4& qv, uint32_t h4, const uint2& dv,
    const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    float df[4];
    i8_ld_half4(dv, df);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j], h8 = (h4 >> (j << 3)) & 0xFFu;
        uint32_t b0 = q5_to_s8(u & 0x0F0F0F0Fu, h8 & 0xFu);
        uint32_t b1 = q5_to_s8((u >> 4) & 0x0F0F0F0Fu, h8 >> 4);
        int32_t d = i8_red4(i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0)));
        if (t == 0) acc[j] = fmaf(float(d), da * df[j], acc[j]);
    }
}

extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_q5_0(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8, q_stride2 = q_stride * 2;
    const size_t h_step_u32 = (size_t)n_blks * 64, h_stride = h_step_u32 * 8;
    const size_t d_step_u2 = (size_t)n_blks * 16, d_stride = d_step_u2 * 8;
    int kg = warp;
    const uint4* qp = Q_QH + (size_t)nb * 64 + (jp << 5) + lane + (size_t)kg * q_step;
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint2*>(Q_QH + (size_t)k_grps * n_blks * 64) + (size_t)nb * 32 + lane
    ) + jp + (size_t)kg * h_step_u32;
    const uint2* dp = reinterpret_cast<const uint2*>(D + (size_t)nb * 8 + grp) + jp + (size_t)kg * d_step_u2;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride2, hp += h_stride * 2, dp += d_stride * 2, bp += 640) {
        uint4 v0 = i8_ld_cs_u4(qp);
        uint4 v1 = i8_ld_cs_u4(qp + q_stride);
        i8_q5_0_step(acc, v0, __ldg(hp), __ldg(dp), bp, t);
        i8_q5_0_step(acc, v1, __ldg(hp + h_stride), __ldg(dp + d_stride), bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, hp += h_stride, dp += d_stride, bp += 320) {
        uint4 v = i8_ld_cs_u4(qp);
        i8_q5_0_step(acc, v, __ldg(hp), __ldg(dp), bp, t);
    }
    i8_m1_w8_epilogue<4>(out, acc, warp, grp, t, n0, N_real);
}

__device__ __forceinline__ void i8_q5_1_step(
    float acc[4], const uint4& qv, uint32_t h4, const uint4& dmv,
    const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    int32_t sa = __ldg(reinterpret_cast<const int32_t*>(bp + 4));
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    const uint32_t dmw[4] = {dmv.x, dmv.y, dmv.z, dmv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j], h8 = (h4 >> (j << 3)) & 0xFFu;
        uint32_t b0 = (u & 0x0F0F0F0Fu) | q5_hi_u8(h8 & 0xFu);
        uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | q5_hi_u8(h8 >> 4);
        int32_t d = i8_dp4a_u8s8(b1, a2, i8_dp4a_u8s8(b0, a0, 0));
        float2 dmj = __half22float2(*reinterpret_cast<const half2*>(&dmw[j]));
        float term = float(d) * dmj.x;
        if (t == 0) term = fmaf(float(sa), dmj.y, term);
        acc[j] = fmaf(term, da, acc[j]);
    }
}

extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_q5_1(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q_QH, const uint4* __restrict__ DM,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8, q_stride2 = q_stride * 2;
    const size_t h_step_u32 = (size_t)n_blks * 64, h_stride = h_step_u32 * 8;
    const size_t d_step = (size_t)n_blks * 16, d_stride = d_step * 8;
    int kg = warp;
    const uint4* qp = Q_QH + (size_t)nb * 64 + (jp << 5) + lane + (size_t)kg * q_step;
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint2*>(Q_QH + (size_t)k_grps * n_blks * 64) + (size_t)nb * 32 + lane
    ) + jp + (size_t)kg * h_step_u32;
    const uint4* dp = DM + (size_t)nb * 16 + (grp << 1) + jp + (size_t)kg * d_step;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride2, hp += h_stride * 2, dp += d_stride * 2, bp += 640) {
        uint4 v0 = i8_ld_cs_u4(qp);
        uint4 v1 = i8_ld_cs_u4(qp + q_stride);
        i8_q5_1_step(acc, v0, __ldg(hp), __ldg(dp), bp, t);
        i8_q5_1_step(acc, v1, __ldg(hp + h_stride), __ldg(dp + d_stride), bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, hp += h_stride, dp += d_stride, bp += 320) {
        uint4 v = i8_ld_cs_u4(qp);
        i8_q5_1_step(acc, v, __ldg(hp), __ldg(dp), bp, t);
    }
    i8_m1_w8_epilogue_red4<4>(out, acc, warp, grp, t, n0, N_real);
}

/* ---- Remaining 8 compact-Q formats (completing 20/20 split-CTA m1x coverage) ---- */

template <uint32_t MAG_LUT, bool SPLIT_SC>
__device__ __forceinline__ void i8_iq_p3_step(
    float acc[4], const uint2& mv, uint32_t sgv, uint32_t scv, const uint2& dv,
    const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t mw = (j < 2) ? mv.x : mv.y;
        uint32_t q16 = (mw >> ((j & 1) << 4)) & 0xFFFFu;
        uint32_t sgb = (sgv >> (j << 3)) & 0xFFu;
        uint32_t scp = (scv >> (j << 3)) & 0xFFu;
        uint32_t b0 = iq2_apply_sign(__byte_perm(MAG_LUT, 0u, q16 & 0x3333u), sgb & 0xFu);
        uint32_t b1 = iq2_apply_sign(__byte_perm(MAG_LUT, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
        if constexpr (!SPLIT_SC) {
            int32_t d = i8_red4(i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0)));
            if (t == 0) {
                uint32_t hw = (j < 2) ? dv.x : dv.y;
                float dfj = __half2float(__ushort_as_half((uint16_t)(hw >> ((j & 1) << 4))));
                acc[j] = fmaf(float(d), da * dfj * float(1u + 2u * (scp & 0xFu)), acc[j]);
            }
        } else {
            int32_t dl = i8_red4(i8_dp4a_s8s8(b0, a0, 0));
            int32_t dh_i = i8_red4(i8_dp4a_s8s8(b1, a2, 0));
            if (t == 0) {
                uint32_t hw = (j < 2) ? dv.x : dv.y;
                float dfj = __half2float(__ushort_as_half((uint16_t)(hw >> ((j & 1) << 4))));
                int32_t slo = (int32_t)(1u + 2u * (scp & 0xFu)), shi = (int32_t)(1u + 2u * (scp >> 4));
                acc[j] = fmaf(float(dl * slo + dh_i * shi), da * dfj, acc[j]);
            }
        }
    }
}

template <uint32_t MAG_LUT, bool SPLIT_SC>
__device__ __forceinline__ void i8_m1x2_iq_p3_impl(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ MAG_SGN, const uint2* __restrict__ SC, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const uint32_t m_step_u2 = (uint32_t)n_blks * 64u, m_stride = m_step_u2 * 8u;
    const uint32_t sc_step_u32 = (uint32_t)n_blks * 16u, sc_stride = sc_step_u32 * 8u;
    const uint32_t d_step_u2 = (uint32_t)n_blks * 16u;
    int kg = warp;
    const uint2* magp = reinterpret_cast<const uint2*>(MAG_SGN + (size_t)nb * 32 + lane) + jp + (size_t)kg * m_step_u2;
    const uint32_t* sgnp = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint2*>(MAG_SGN + (size_t)k_grps * n_blks * 32) + (size_t)nb * 32 + lane
    ) + jp + (size_t)kg * m_step_u2;
    const uint32_t* scp = reinterpret_cast<const uint32_t*>(SC + (size_t)nb * 8 + grp) + jp + (size_t)kg * sc_step_u32;
    const uint2* dp = reinterpret_cast<const uint2*>(D + (size_t)nb * 8 + grp) + jp + (size_t)(kg >> 3) * d_step_u2;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, magp += m_stride * 2u, sgnp += m_stride * 2u, scp += sc_stride * 2u, dp += d_step_u2 * 2u, bp += 640) {
        uint2 m0 = __ldg(magp);
        uint2 m1 = __ldg(magp + m_stride);
        uint32_t s0 = __ldg(sgnp);
        uint32_t s1 = __ldg(sgnp + m_stride);
        i8_iq_p3_step<MAG_LUT, SPLIT_SC>(acc, m0, s0, __ldg(scp),             __ldg(dp),             bp,       t);
        i8_iq_p3_step<MAG_LUT, SPLIT_SC>(acc, m1, s1, __ldg(scp + sc_stride), __ldg(dp + d_step_u2), bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, magp += m_stride, sgnp += m_stride, scp += sc_stride, dp += d_step_u2, bp += 320) {
        uint2 mv = __ldg(magp);
        uint32_t sgv = __ldg(sgnp);
        i8_iq_p3_step<MAG_LUT, SPLIT_SC>(acc, mv, sgv, __ldg(scp), __ldg(dp), bp, t);
    }
    i8_m1_w8_epilogue<4>(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_iq2xxs_p3(float* o, const uint8_t* a, const uint4* ms, const uint2* sc, const uint4* d, int K, int nr) { i8_m1x2_iq_p3_impl<0x002B1908u, false>(o, a, ms, sc, d, K, nr); }
extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_iq2_p3(float* o, const uint8_t* a, const uint4* ms, const uint2* sc, const uint4* d, int K, int nr) { i8_m1x2_iq_p3_impl<0x002B1908u, true>(o, a, ms, sc, d, K, nr); }
extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_iq1s(float* o, const uint8_t* a, const uint4* ms, const uint2* sc, const uint4* d, int K, int nr) { i8_m1x2_iq_p3_impl<0x00090701u, false>(o, a, ms, sc, d, K, nr); }
extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_iq1m(float* o, const uint8_t* a, const uint4* ms, const uint2* sc, const uint4* d, int K, int nr) { i8_m1x2_iq_p3_impl<0x00090701u, true>(o, a, ms, sc, d, K, nr); }

__device__ __forceinline__ void i8_q2k_step(
    float acc[4], const uint2& qv, const uint2& sv, const uint2& dv, const uint2& mv,
    const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    int32_t sl = i8_quad_sum_s8(a0), sh_s = i8_quad_sum_s8(a2);
    float df[4], mf[4];
    i8_ld_half4(dv, df);
    i8_ld_half4(mv, mf);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t qw = (j < 2) ? qv.x : qv.y;
        uint32_t q16 = (qw >> ((j & 1) << 4)) & 0xFFFFu;
        uint32_t sw = (j < 2) ? sv.x : sv.y;
        uint32_t sm_pair = (sw >> ((j & 1) << 4)) & 0xFFFFu;
        uint32_t sm_lo = sm_pair & 0xFFu, sm_hi = sm_pair >> 8;
        int32_t dl = i8_red4(i8_dp4a_u8s8(q2_4_to_u8(q16), a0, 0));
        int32_t dh_i = i8_red4(i8_dp4a_u8s8(q2_4_to_u8(q16 >> 8), a2, 0));
        if (t == 0) {
            float dj = df[j], mj = mf[j];
            float pos = float(dl) * (dj * float(sm_lo & 0xFu)) + float(dh_i) * (dj * float(sm_hi & 0xFu));
            float neg = float(sl) * (mj * float(sm_lo >> 4))   + float(sh_s) * (mj * float(sm_hi >> 4));
            acc[j] = fmaf(pos - neg, da, acc[j]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_q2k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ SM, const uint4* __restrict__ DD,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const size_t q_step_u2 = (size_t)n_blks * 64, q_stride = q_step_u2 * 8;
    const size_t sm_step_u2 = (size_t)n_blks * 16, sm_stride = sm_step_u2 * 8;
    const size_t dd_step_u2 = (size_t)n_blks * 32;
    int kg = warp;
    const uint2* qp = reinterpret_cast<const uint2*>(Q + (size_t)nb * 32 + lane) + jp + (size_t)kg * q_step_u2;
    const uint2* smp = reinterpret_cast<const uint2*>(SM + (size_t)nb * 8 + grp) + jp + (size_t)kg * sm_step_u2;
    const uint2* ddp = reinterpret_cast<const uint2*>(DD + (size_t)nb * 16 + (grp << 1)) + jp + (size_t)(kg >> 3) * dd_step_u2;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, smp += sm_stride * 2, ddp += dd_step_u2 * 2, bp += 640) {
        uint2 v0 = __ldg(qp);
        uint2 v1 = __ldg(qp + q_stride);
        i8_q2k_step(acc, v0, __ldg(smp), __ldg(ddp), __ldg(ddp + 2), bp, t);
        i8_q2k_step(acc, v1, __ldg(smp + sm_stride), __ldg(ddp + dd_step_u2), __ldg(ddp + dd_step_u2 + 2), bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, smp += sm_stride, ddp += dd_step_u2, bp += 320) {
        uint2 v = __ldg(qp);
        i8_q2k_step(acc, v, __ldg(smp), __ldg(ddp), __ldg(ddp + 2), bp, t);
    }
    i8_m1_w8_epilogue<4>(out, acc, warp, grp, t, n0, N_real);
}

__device__ __forceinline__ void i8_q3k_step(
    float acc[4], const uint2& qv, uint32_t hmv, const uint2& scv, const uint2& dv,
    const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t qw = (j < 2) ? qv.x : qv.y;
        uint32_t q16 = (qw >> ((j & 1) << 4)) & 0xFFFFu;
        uint32_t hm8 = (hmv >> (j << 3)) & 0xFFu;
        int32_t dl = i8_red4(i8_dp4a_s8s8(q3_4_to_s8(q16, hm8 & 0xFu), a0, 0));
        int32_t dh_i = i8_red4(i8_dp4a_s8s8(q3_4_to_s8(q16 >> 8, hm8 >> 4), a2, 0));
        if (t == 0) {
            uint32_t sw = (j < 2) ? scv.x : scv.y;
            uint32_t sh = (j & 1) << 4;
            int32_t sc0 = (int32_t)(sw << (24 - sh)) >> 24;
            int32_t sc1 = (int32_t)(sw << (16 - sh)) >> 24;
            uint32_t hw = (j < 2) ? dv.x : dv.y;
            float dfj = __half2float(__ushort_as_half((uint16_t)(hw >> sh)));
            acc[j] = fmaf(float(dl * sc0 + dh_i * sc1), da * dfj, acc[j]);
        }
    }
}

__device__ __forceinline__ void i8_q3k_step2(
    float acc[2], uint32_t qv, uint32_t hmv, uint32_t scv, uint32_t dv,
    const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    float df[2];
    i8_ld_half2(dv, df);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t q16 = (qv >> (j << 4)) & 0xFFFFu;
        uint32_t hm8 = (hmv >> (j << 3)) & 0xFFu;
        int32_t dl = i8_dp4a_s8s8(q3_4_to_s8(q16, hm8 & 0xFu), a0, 0);
        int32_t dh_i = i8_dp4a_s8s8(q3_4_to_s8(q16 >> 8, hm8 >> 4), a2, 0);
        uint32_t sh = j << 4;
        int32_t sc0 = (int32_t)(scv << (24 - sh)) >> 24;
        int32_t sc1 = (int32_t)(scv << (16 - sh)) >> 24;
        acc[j] = fmaf(float(dl * sc0 + dh_i * sc1), da * df[j], acc[j]);
    }
}

extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_q3k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q2, const uint2* __restrict__ HM, const uint4* __restrict__ SCD,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const uint32_t q_step_u2 = (uint32_t)n_blks * 64u, q_stride = q_step_u2 * 8u;
    const uint32_t sc_step_u2 = (uint32_t)n_blks * 16u, sc_stride = sc_step_u2 * 8u;
    const uint32_t d_step_u2 = (uint32_t)n_blks * 16u;
    int kg = warp;
    const uint2* qp = reinterpret_cast<const uint2*>(Q2 + (size_t)nb * 32 + lane) + jp + (size_t)kg * q_step_u2;
    const uint32_t* hmp = reinterpret_cast<const uint32_t*>(HM + (size_t)nb * 32 + lane) + jp + (size_t)kg * q_step_u2;
    const uint2* scp = reinterpret_cast<const uint2*>(SCD + (size_t)nb * 8 + grp) + jp + (size_t)kg * sc_step_u2;
    const uint2* dp = reinterpret_cast<const uint2*>(SCD + (size_t)k_grps * n_blks * 8 + (size_t)nb * 8 + grp) + jp + (size_t)(kg >> 3) * d_step_u2;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2u, hmp += q_stride * 2u, scp += sc_stride * 2u, dp += d_step_u2 * 2u, bp += 640) {
        uint2 v0 = __ldg(qp);
        uint2 v1 = __ldg(qp + q_stride);
        i8_q3k_step(acc, v0, __ldg(hmp), __ldg(scp), __ldg(dp), bp, t);
        i8_q3k_step(acc, v1, __ldg(hmp + q_stride), __ldg(scp + sc_stride), __ldg(dp + d_step_u2), bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, hmp += q_stride, scp += sc_stride, dp += d_step_u2, bp += 320) {
        uint2 v = __ldg(qp);
        i8_q3k_step(acc, v, __ldg(hmp), __ldg(scp), __ldg(dp), bp, t);
    }
    i8_m1_w8_epilogue<4>(out, acc, warp, grp, t, n0, N_real);
}

extern "C" __global__ __launch_bounds__(256, 6) void tllm_i8_m1x4_q3k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q2, const uint2* __restrict__ HM, const uint4* __restrict__ SCD,
    int K, int N_real
) {
    const int jp = blockIdx.x & 3, nb = blockIdx.x >> 2;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 4);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[2] = {};
    const uint32_t q_step_u32 = (uint32_t)n_blks * 128u, q_stride = q_step_u32 * 8u;
    const uint32_t sc_step_u32 = (uint32_t)n_blks * 32u, sc_stride = sc_step_u32 * 8u;
    int kg = warp;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(Q2 + (size_t)nb * 32 + lane) + jp + (size_t)kg * q_step_u32;
    const uint16_t* hmp = reinterpret_cast<const uint16_t*>(HM + (size_t)nb * 32 + lane) + jp + (size_t)kg * q_step_u32;
    const uint32_t* scp = reinterpret_cast<const uint32_t*>(SCD + (size_t)nb * 8 + grp) + jp + (size_t)kg * sc_step_u32;
    const uint32_t* dp = reinterpret_cast<const uint32_t*>(SCD + (size_t)k_grps * n_blks * 8 + (size_t)nb * 8 + grp) + jp + (size_t)(kg >> 3) * sc_step_u32;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2u, hmp += q_stride * 2u, scp += sc_stride * 2u, dp += sc_step_u32 * 2u, bp += 640) {
        uint32_t v0 = __ldg(qp);
        uint32_t v1 = __ldg(qp + q_stride);
        i8_q3k_step2(acc, v0, __ldg(hmp), __ldg(scp), __ldg(dp), bp, t);
        i8_q3k_step2(acc, v1, __ldg(hmp + q_stride), __ldg(scp + sc_stride), __ldg(dp + sc_step_u32), bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, hmp += q_stride, scp += sc_stride, dp += sc_step_u32, bp += 320) {
        uint32_t v = __ldg(qp);
        i8_q3k_step2(acc, v, __ldg(hmp), __ldg(scp), __ldg(dp), bp, t);
    }
    i8_m1_w8_epilogue_red4<2>(out, acc, warp, grp, t, n0, N_real);
}

__device__ __forceinline__ void i8_q2_0_step(
    float acc[4], const uint2& qv, const uint2& dv, const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    float df[4];
    i8_ld_half4(dv, df);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t qw = (j < 2) ? qv.x : qv.y;
        uint32_t q16 = (qw >> ((j & 1) << 4)) & 0xFFFFu;
        uint32_t b0 = __byte_perm(0x020100FFu, 0u, q16 & 0x3333u);
        uint32_t b1 = __byte_perm(0x020100FFu, 0u, (q16 >> 2) & 0x3333u);
        int32_t d = i8_red4(i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0)));
        if (t == 0) acc[j] = fmaf(float(d), da * df[j], acc[j]);
    }
}

extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_q2_0(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint4* __restrict__ Q, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const size_t q_step_u2 = (size_t)n_blks * 64, q_stride = q_step_u2 * 8;
    const size_t d_step_u2 = (size_t)n_blks * 16, d_stride = d_step_u2 * 4;
    int kg = warp;
    const uint2* qp = reinterpret_cast<const uint2*>(Q + (size_t)nb * 32 + lane) + jp + (size_t)kg * q_step_u2;
    const uint2* dp = reinterpret_cast<const uint2*>(D + (size_t)nb * 8 + grp) + jp + (size_t)(kg >> 1) * d_step_u2;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, dp += d_stride * 2, bp += 640) {
        uint2 v0 = __ldg(qp);
        uint2 v1 = __ldg(qp + q_stride);
        i8_q2_0_step(acc, v0, __ldg(dp), bp, t);
        i8_q2_0_step(acc, v1, __ldg(dp + d_stride), bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, dp += d_stride, bp += 320) {
        uint2 v = __ldg(qp);
        i8_q2_0_step(acc, v, __ldg(dp), bp, t);
    }
    i8_m1_w8_epilogue<4>(out, acc, warp, grp, t, n0, N_real);
}

__device__ __forceinline__ void i8_q1_0_step(
    float acc[4], uint32_t qv, const uint2& dv, const uint8_t* __restrict__ bp, int t
) {
    float da; uint32_t a0, a2;
    i8_ld_act_m1(bp, t, da, a0, a2);
    float df[4];
    i8_ld_half4(dv, df);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t q8 = (qv >> (j << 3)) & 0xFFu;
        uint32_t b0 = q1_to_s8(q8 & 0xFu);
        uint32_t b1 = q1_to_s8(q8 >> 4);
        int32_t d = i8_red4(i8_dp4a_s8s8(b1, a2, i8_dp4a_s8s8(b0, a0, 0)));
        if (t == 0) acc[j] = fmaf(float(d), da * df[j], acc[j]);
    }
}

extern "C" __global__ __launch_bounds__(256, 5) void tllm_i8_m1x2_q1_0(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint2* __restrict__ Q, const uint4* __restrict__ D,
    int K, int N_real
) {
    const int jp = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[4] = {};
    const size_t q_step_u32 = (size_t)n_blks * 64, q_stride = q_step_u32 * 8;
    const size_t d_step_u2 = (size_t)n_blks * 16, d_stride = d_step_u2 * 2;
    int kg = warp;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(Q + (size_t)nb * 32 + lane) + jp + (size_t)kg * q_step_u32;
    const uint2* dp = reinterpret_cast<const uint2*>(D + (size_t)nb * 8 + grp) + jp + (size_t)(kg >> 2) * d_step_u2;
    const uint8_t* bp = act + (size_t)kg * 40;

    #pragma unroll 1
    for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, dp += d_stride * 2, bp += 640) {
        uint32_t v0 = __ldg(qp);
        uint32_t v1 = __ldg(qp + q_stride);
        i8_q1_0_step(acc, v0, __ldg(dp), bp, t);
        i8_q1_0_step(acc, v1, __ldg(dp + d_stride), bp + 320, t);
    }
    for (; kg < k_grps; kg += 8, qp += q_stride, dp += d_stride, bp += 320) {
        uint32_t v = __ldg(qp);
        i8_q1_0_step(acc, v, __ldg(dp), bp, t);
    }
    i8_m1_w8_epilogue<4>(out, acc, warp, grp, t, n0, N_real);
}

/* ============================================================================================
 * 16. TLLM-INT8 Single-Stream Super-Block (`I8sb`) `[N_pad/8, K/256]` for dense Q4_K/Q5_K/Q6_K
 *     Single contiguous buffer (`p0`), 1 `LDG.128` fetches 4 `kg`s, 0 duplicate buffers:
 *       - Q4_K (`1184 B` = 37 x 32 B): +0 Q0[32]u4, +512 Q1[32]u4, +1024 SM[8]u4, +1152 DD[8]u32
 *       - Q5_K (`1440 B` = 45 x 32 B): +0 Q0[32]u4, +512 QH0[32]u32, +640 Q1[32]u4,
 *                                      +1152 QH1[32]u32, +1280 SM[8]u4, +1408 DD[8]u32
 *       - Q6_K (`1696 B` = 53 x 32 B): +0 Q0[32]u4, +512 QH0[32]u2, +768 Q1[32]u4,
 *                                      +1280 QH1[32]u2, +1536 SC[8]u4, +1664 D[8]u16 + 16 B pad
 * ============================================================================================ */
__device__ __forceinline__ uint32_t i8_ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

extern "C" __global__ void tllm_repack_q4k_i8sb(
    uint8_t* __restrict__ out_p0,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_sb = K >> 8, n8_cnt = N_pad >> 3;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= n8_cnt * n_sb) return;
    const int n8 = gid / n_sb, sb = gid - n8 * n_sb;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const int row = (n8 << 3) + grp;
    const size_t row_bytes = (size_t)n_sb * 144;
    uint8_t* tile = out_p0 + (size_t)gid * 1184;

    uint32_t w[8];
    if (row < N_real) {
        const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 144;
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* qp = sp + 16 + (ib >> 1) * 32;
            uint32_t sft = (ib & 1) * 4, pk = 0;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t lo = (qp[t * 4 + e] >> sft) & 0xFu;
                uint32_t hi = (qp[16 + t * 4 + e] >> sft) & 0xFu;
                pk |= (lo | (hi << 4)) << (e * 8);
            }
            w[ib] = pk;
        }
        if (t == 0) {
            const uint8_t* sc = sp + 4;
            uint8_t su[8], mu[8];
            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                if (ib < 4) { su[ib] = sc[ib] & 63u; mu[ib] = sc[ib + 4] & 63u; }
                else {
                    su[ib] = (sc[ib + 4] & 0xFu) | ((sc[ib - 4] >> 6) << 4);
                    mu[ib] = (sc[ib + 4] >> 4)   | ((sc[ib] >> 6) << 4);
                }
            }
            uint4 smv;
            memcpy(&smv, su, 8);
            memcpy(reinterpret_cast<uint8_t*>(&smv) + 8, mu, 8);
            reinterpret_cast<uint4*>(tile + 1024)[grp] = smv;
            uint32_t ud = i8_ld_u16_ua(sp), um = i8_ld_u16_ua(sp + 2);
            reinterpret_cast<uint32_t*>(tile + 1152)[grp] = ud | (um << 16);
        }
    } else {
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) w[ib] = 0u;
        if (t == 0) {
            reinterpret_cast<uint4*>(tile + 1024)[grp] = make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint32_t*>(tile + 1152)[grp] = 0u;
        }
    }
    reinterpret_cast<uint4*>(tile)[lane]       = make_uint4(w[0], w[1], w[2], w[3]);
    reinterpret_cast<uint4*>(tile + 512)[lane] = make_uint4(w[4], w[5], w[6], w[7]);
}

extern "C" __global__ void tllm_repack_q5k_i8sb(
    uint8_t* __restrict__ out_p0,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_sb = K >> 8, n8_cnt = N_pad >> 3;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= n8_cnt * n_sb) return;
    const int n8 = gid / n_sb, sb = gid - n8 * n_sb;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const int row = (n8 << 3) + grp;
    const size_t row_bytes = (size_t)n_sb * 176;
    uint8_t* tile = out_p0 + (size_t)gid * 1440;

    uint32_t w[8], qh0 = 0u, qh1 = 0u;
    if (row < N_real) {
        const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 176;
        const uint8_t* qh = sp + 16;
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* qp = sp + 48 + (ib >> 1) * 32;
            uint32_t sft = (ib & 1) * 4, hbit = 1u << ib, pk = 0u, hpk = 0u;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t lo = (qp[t * 4 + e] >> sft) & 0xFu;
                uint32_t hi = (qp[16 + t * 4 + e] >> sft) & 0xFu;
                pk |= (lo | (hi << 4)) << (e * 8);
                if (qh[t * 4 + e] & hbit)      hpk |= 1u << e;
                if (qh[16 + t * 4 + e] & hbit) hpk |= 1u << (e + 4);
            }
            w[ib] = pk;
            if (ib < 4) qh0 |= hpk << (ib << 3);
            else        qh1 |= hpk << ((ib - 4) << 3);
        }
        if (t == 0) {
            const uint8_t* sc = sp + 4;
            uint8_t su[8], mu[8];
            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                if (ib < 4) { su[ib] = sc[ib] & 63u; mu[ib] = sc[ib + 4] & 63u; }
                else {
                    su[ib] = (sc[ib + 4] & 0xFu) | ((sc[ib - 4] >> 6) << 4);
                    mu[ib] = (sc[ib + 4] >> 4)   | ((sc[ib] >> 6) << 4);
                }
            }
            uint4 smv;
            memcpy(&smv, su, 8);
            memcpy(reinterpret_cast<uint8_t*>(&smv) + 8, mu, 8);
            reinterpret_cast<uint4*>(tile + 1280)[grp] = smv;
            uint32_t ud = i8_ld_u16_ua(sp), um = i8_ld_u16_ua(sp + 2);
            reinterpret_cast<uint32_t*>(tile + 1408)[grp] = ud | (um << 16);
        }
    } else {
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) w[ib] = 0u;
        if (t == 0) {
            reinterpret_cast<uint4*>(tile + 1280)[grp] = make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint32_t*>(tile + 1408)[grp] = 0u;
        }
    }
    reinterpret_cast<uint4*>(tile)[lane]           = make_uint4(w[0], w[1], w[2], w[3]);
    reinterpret_cast<uint32_t*>(tile + 512)[lane]  = qh0;
    reinterpret_cast<uint4*>(tile + 640)[lane]     = make_uint4(w[4], w[5], w[6], w[7]);
    reinterpret_cast<uint32_t*>(tile + 1152)[lane] = qh1;
}

extern "C" __global__ void tllm_repack_q6k_i8sb(
    uint8_t* __restrict__ out_p0,
    const uint8_t* __restrict__ src, int K, int N_real, int N_pad
) {
    const int n_sb = K >> 8, n8_cnt = N_pad >> 3;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= n8_cnt * n_sb) return;
    const int n8 = gid / n_sb, sb = gid - n8 * n_sb;
    const int lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const int row = (n8 << 3) + grp;
    const size_t row_bytes = (size_t)n_sb * 210;
    uint8_t* tile = out_p0 + (size_t)gid * 1696;

    uint32_t w[8];
    uint32_t hlo0 = 0u, hhi0 = 0u, hlo1 = 0u, hhi1 = 0u;
    if (row < N_real) {
        const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 210;
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            int half_i = ib >> 2, sub = ib & 3;
            int ql_off = half_i * 64 + ((sub & 1) ? 32 : 0), ql_sh = (sub >= 2) ? 4 : 0;
            int qh_off = 128 + half_i * 32, qh_sh = sub * 2;
            uint32_t pk = 0u, hlo = 0u, hhi = 0u;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t lo = (sp[ql_off + t * 4 + e] >> ql_sh) & 0xFu;
                uint32_t hi = (sp[ql_off + 16 + t * 4 + e] >> ql_sh) & 0xFu;
                pk |= (lo | (hi << 4)) << (e * 8);
                uint32_t h0 = (sp[qh_off + t * 4 + e] >> qh_sh) & 3u;
                uint32_t h1 = (sp[qh_off + 16 + t * 4 + e] >> qh_sh) & 3u;
                hlo |= h0 << (e * 8 + sub * 2);
                hhi |= h1 << (e * 8 + sub * 2);
            }
            w[ib] = pk;
            if (half_i == 0) { hlo0 |= hlo; hhi0 |= hhi; }
            else             { hlo1 |= hlo; hhi1 |= hhi; }
        }
        if (t == 0) {
            uint4 sv;
            memcpy(&sv, sp + 192, 16);
            reinterpret_cast<uint4*>(tile + 1536)[grp] = sv;
            reinterpret_cast<uint16_t*>(tile + 1664)[grp] = i8_ld_u16_ua(sp + 208);
        }
    } else {
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) w[ib] = 0u;
        if (t == 0) {
            reinterpret_cast<uint4*>(tile + 1536)[grp] = make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint16_t*>(tile + 1664)[grp] = 0u;
        }
    }
    if (lane == 0) {
        *reinterpret_cast<uint4*>(tile + 1680) = make_uint4(0, 0, 0, 0);
    }
    reinterpret_cast<uint4*>(tile)[lane]       = make_uint4(w[0], w[1], w[2], w[3]);
    reinterpret_cast<uint2*>(tile + 512)[lane] = make_uint2(hlo0, hhi0);
    reinterpret_cast<uint4*>(tile + 768)[lane] = make_uint4(w[4], w[5], w[6], w[7]);
    reinterpret_cast<uint2*>(tile + 1280)[lane] = make_uint2(hlo1, hhi1);
}

/* ---------------- I8sb M = 1 Zero-Atomic GEMV (1 float acc, dynamic NW warps split sb) ---------------- */
__device__ __forceinline__ void i8sb_m1_epilogue(
    float* __restrict__ out, float acc, int warp, int nw, int grp, int t, int n8, int N_real
) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (nw == 1) {
        if (t == 0) {
            int col = (n8 << 3) + grp;
            if (col < N_real) out[col] = acc;
        }
        return;
    }
    if (warp > 0 && t == 0) i8_sr[(warp - 1) * 8 + grp] = acc;
    __syncthreads();
    if (warp == 0 && t == 0) {
        int col = (n8 << 3) + grp;
        if (col < N_real) {
            float s = acc;
            for (int w = 0; w < nw - 1; ++w) s += i8_sr[w * 8 + grp];
            out[col] = s;
        }
    }
}

__device__ __forceinline__ void i8sb_q4k_dot4(
    float& sb_d, float& sb_m, uint4 qv, uint32_t su4, uint32_t mu4,
    const uint8_t* __restrict__ bp_ds, const uint8_t* __restrict__ bp_a0,
    const uint8_t* __restrict__ bp_a2, bool is_t0
) {
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(bp_a0 + i * 40));
        uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(bp_a2 + i * 40));
        uint32_t u = qw[i];
        int32_t d = __dp4a((int32_t)(u & 0x0F0F0F0Fu), (int32_t)a0, 0);
        d         = __dp4a((int32_t)((u >> 4) & 0x0F0F0F0Fu), (int32_t)a2, d);
        int32_t su = (int32_t)((su4 >> (i << 3)) & 0xFFu);
        if (is_t0) {
            uint2 ds = __ldg(reinterpret_cast<const uint2*>(bp_ds + i * 40));
            float da = __uint_as_float(ds.x);
            int32_t mu = (int32_t)((mu4 >> (i << 3)) & 0xFFu);
            sb_d = fmaf(float(d * su), da, sb_d);
            sb_m = fmaf(float((int32_t)ds.y * mu), da, sb_m);
        } else {
            float da = __ldg(reinterpret_cast<const float*>(bp_ds + i * 40));
            sb_d = fmaf(float(d * su), da, sb_d);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 6) void tllm_i8sb_m1_q4k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint8_t* __restrict__ p0, int K, int N_real
) {
    const int n8 = blockIdx.x, n_sb = K >> 8;
    const int nw = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const bool is_t0 = (t == 0);
    float acc = 0.0f;
    const size_t stride = (size_t)nw * 1184;
    const size_t act_stride = (size_t)nw * 320;
    const uint8_t* tp = p0 + ((size_t)n8 * n_sb + warp) * 1184;
    const uint8_t* bp = act + (size_t)warp * 320;
    const uint8_t* bp_a0 = bp + 8 + (t << 2);
    const uint8_t* bp_a2 = bp + 24 + (t << 2);

    #pragma unroll 1
    for (int sb = warp; sb < n_sb; sb += nw, tp += stride, bp += act_stride, bp_a0 += act_stride, bp_a2 += act_stride) {
        uint4 smv = __ldg(reinterpret_cast<const uint4*>(tp + 1024) + grp);
        uint32_t ddv = __ldg(reinterpret_cast<const uint32_t*>(tp + 1152) + grp);
        float sb_d = 0.0f, sb_m = 0.0f;
        {
            uint4 q0 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(tp) + lane);
            i8sb_q4k_dot4(sb_d, sb_m, q0, smv.x, smv.z, bp, bp_a0, bp_a2, is_t0);
        }
        {
            uint4 q1 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(tp + 512) + lane);
            i8sb_q4k_dot4(sb_d, sb_m, q1, smv.y, smv.w, bp + 160, bp_a0 + 160, bp_a2 + 160, is_t0);
        }
        float2 dm = __half22float2(*reinterpret_cast<const half2*>(&ddv));
        if (is_t0) acc = fmaf(sb_m, -dm.y, acc);
        acc = fmaf(sb_d, dm.x, acc);
    }
    i8sb_m1_epilogue(out, acc, warp, nw, grp, t, n8, N_real);
}

__device__ __forceinline__ void i8sb_q5k_dot4(
    float& acc, uint4 qv, uint32_t qh4, uint32_t su4, uint32_t mu4, float d_f, float m_f,
    const uint8_t* __restrict__ bp, int t
) {
    float da[4]; int32_t sa[4]; uint32_t a0[4], a2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t* p = bp + i * 40;
        da[i] = __ldg(reinterpret_cast<const float*>(p));
        sa[i] = __ldg(reinterpret_cast<const int32_t*>(p + 4));
        a0[i] = __ldg(reinterpret_cast<const uint32_t*>(p + 8 + (t << 2)));
        a2[i] = __ldg(reinterpret_cast<const uint32_t*>(p + 24 + (t << 2)));
    }
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u = qw[i], h8 = (qh4 >> (i << 3)) & 0xFFu;
        uint32_t b0 = (u & 0x0F0F0F0Fu) | q5_hi_u8(h8 & 0xFu);
        uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | q5_hi_u8(h8 >> 4);
        int32_t d = i8_dp4a_u8s8(b1, a2[i], i8_dp4a_u8s8(b0, a0[i], 0));
        float sw = d_f * float((su4 >> (i << 3)) & 0xFFu);
        float mn = m_f * float((mu4 >> (i << 3)) & 0xFFu);
        float term = float(d) * sw;
        if (t == 0) term = fmaf(-float(sa[i]), mn, term);
        acc = fmaf(term, da[i], acc);
    }
}

extern "C" __global__ __launch_bounds__(256, 6) void tllm_i8sb_m1_q5k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint8_t* __restrict__ p0, int K, int N_real
) {
    const int n8 = blockIdx.x, n_sb = K >> 8;
    const int nw = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc = 0.0f;
    const size_t stride = (size_t)nw * 1440;
    const size_t act_stride = (size_t)nw * 320;
    const uint8_t* tp = p0 + ((size_t)n8 * n_sb + warp) * 1440;
    const uint8_t* bp = act + (size_t)warp * 320;

    #pragma unroll 1
    for (int sb = warp; sb < n_sb; sb += nw, tp += stride, bp += act_stride) {
        uint4 q0     = i8_ld_cs_u4(reinterpret_cast<const uint4*>(tp) + lane);
        uint32_t qh0 = i8_ld_cs_u32(reinterpret_cast<const uint32_t*>(tp + 512) + lane);
        uint4 q1     = i8_ld_cs_u4(reinterpret_cast<const uint4*>(tp + 640) + lane);
        uint32_t qh1 = i8_ld_cs_u32(reinterpret_cast<const uint32_t*>(tp + 1152) + lane);
        uint4 smv    = __ldg(reinterpret_cast<const uint4*>(tp + 1280) + grp);
        uint32_t ddv = __ldg(reinterpret_cast<const uint32_t*>(tp + 1408) + grp);
        float2 dm = __half22float2(*reinterpret_cast<const half2*>(&ddv));
        i8sb_q5k_dot4(acc, q0, qh0, smv.x, smv.z, dm.x, dm.y, bp,       t);
        i8sb_q5k_dot4(acc, q1, qh1, smv.y, smv.w, dm.x, dm.y, bp + 160, t);
    }
    i8sb_m1_epilogue(out, acc, warp, nw, grp, t, n8, N_real);
}

__device__ __forceinline__ void i8sb_q6k_dot4(
    float& sb_acc, uint4 qv, uint2 hv, uint2 scv,
    const uint8_t* __restrict__ bp_da, const uint8_t* __restrict__ bp_a0,
    const uint8_t* __restrict__ bp_a2
) {
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float da = __ldg(reinterpret_cast<const float*>(bp_da + i * 40));
        uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(bp_a0 + i * 40));
        uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(bp_a2 + i * 40));
        uint32_t u = qw[i];
        uint32_t s8_lo = i8sb_q6_s8_stripe(u & 0x0F0F0F0Fu, hv.x, i);
        uint32_t s8_hi = i8sb_q6_s8_stripe((u >> 4) & 0x0F0F0F0Fu, hv.y, i);
        int32_t dl = __dp4a((int32_t)s8_lo, (int32_t)a0, 0);
        int32_t dh = __dp4a((int32_t)s8_hi, (int32_t)a2, 0);
        uint32_t sw = (i < 2) ? scv.x : scv.y;
        uint32_t sh = (i & 1) << 4;
        int32_t sc0 = (int32_t)(int8_t)(sw >> sh);
        int32_t sc1 = (int32_t)(int8_t)(sw >> (sh + 8));
        sb_acc = fmaf(float(dl * sc0 + dh * sc1), da, sb_acc);
    }
}

extern "C" __global__ __launch_bounds__(256, 6) void tllm_i8sb_m1_q6k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint8_t* __restrict__ p0, int K, int N_real
) {
    const int n8 = blockIdx.x, n_sb = K >> 8;
    const int nw = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc = 0.0f;
    const size_t stride = (size_t)nw * 1696;
    const size_t act_stride = (size_t)nw * 320;
    const uint8_t* tp = p0 + ((size_t)n8 * n_sb + warp) * 1696;
    const uint8_t* bp = act + (size_t)warp * 320;
    const uint8_t* bp_a0 = bp + 8 + (t << 2);
    const uint8_t* bp_a2 = bp + 24 + (t << 2);

    #pragma unroll 1
    for (int sb = warp; sb < n_sb; sb += nw, tp += stride, bp += act_stride, bp_a0 += act_stride, bp_a2 += act_stride) {
        uint4 scv = __ldg(reinterpret_cast<const uint4*>(tp + 1536) + grp);
        uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(tp + 1664) + grp);
        float sb_acc = 0.0f;
        {
            uint4 q0  = i8_ld_cs_u4(reinterpret_cast<const uint4*>(tp) + lane);
            uint2 qh0 = i8_ld_cs_u2(reinterpret_cast<const uint2*>(tp + 512) + lane);
            i8sb_q6k_dot4(sb_acc, q0, qh0, make_uint2(scv.x, scv.y), bp, bp_a0, bp_a2);
        }
        {
            uint4 q1  = i8_ld_cs_u4(reinterpret_cast<const uint4*>(tp + 768) + lane);
            uint2 qh1 = i8_ld_cs_u2(reinterpret_cast<const uint2*>(tp + 1280) + lane);
            i8sb_q6k_dot4(sb_acc, q1, qh1, make_uint2(scv.z, scv.w), bp + 160, bp_a0 + 160, bp_a2 + 160);
        }
        float d_f = __half2float(*reinterpret_cast<const half*>(&dh));
        acc = fmaf(sb_acc, d_f, acc);
    }
    i8sb_m1_epilogue(out, acc, warp, nw, grp, t, n8, N_real);
}

/* ---------------- I8sb M >= 2 Tensor-Core GEMM (4 warps, 1 warp = 2 n8 tiles = 16 cols) ---------------- */
/* Bank-conflict-free ActQ8 shared-memory tile for 4 k-groups (half super-block), 16 rows:
 *   - q[i][k_hi][r_hi][t*8 + grp]: 32 threads hit 32 distinct banks -> 0-way conflicts!
 *   - da[i][r], sa[i][r]: broadcast across t=0..3 -> 0-way conflicts!
 *   - Size = 2,560 B per buffer (double-buffered ping-pong = 5 KB for m16, 10 KB for m32). */
struct I8sbActSmem16 {
    float    da[4][16];
    int32_t  sa[4][16];
    uint32_t q[4][2][2][32];
};

__device__ __forceinline__ void i8sb_stage_act16(
    I8sbActSmem16& s, const uint8_t* __restrict__ act, int M_loc, int k_blks, int m0, int kg0
) {
    const int tid = threadIdx.x;
    const int sub = tid & 1, blk = tid >> 1;
    const int i = blk & 3, r = blk >> 2;
    const int r_hi = r >> 3, grp = r & 7;
    if (r < M_loc) {
        const uint8_t* bp = act + ((size_t)(m0 + r) * k_blks + (kg0 + i)) * 40;
        if (sub == 0) {
            uint2 u0 = __ldg(reinterpret_cast<const uint2*>(bp));
            uint2 u1 = __ldg(reinterpret_cast<const uint2*>(bp + 8));
            uint2 u2 = __ldg(reinterpret_cast<const uint2*>(bp + 16));
            s.da[i][r] = __uint_as_float(u0.x);
            s.sa[i][r] = (int32_t)u0.y;
            s.q[i][0][r_hi][grp]      = u1.x;
            s.q[i][0][r_hi][8 + grp]  = u1.y;
            s.q[i][0][r_hi][16 + grp] = u2.x;
            s.q[i][0][r_hi][24 + grp] = u2.y;
        } else {
            uint2 u3 = __ldg(reinterpret_cast<const uint2*>(bp + 24));
            uint2 u4 = __ldg(reinterpret_cast<const uint2*>(bp + 32));
            s.q[i][1][r_hi][grp]      = u3.x;
            s.q[i][1][r_hi][8 + grp]  = u3.y;
            s.q[i][1][r_hi][16 + grp] = u4.x;
            s.q[i][1][r_hi][24 + grp] = u4.y;
        }
    } else {
        if (sub == 0) {
            s.da[i][r] = 0.0f;
            s.sa[i][r] = 0;
            s.q[i][0][r_hi][grp]      = 0u;
            s.q[i][0][r_hi][8 + grp]  = 0u;
            s.q[i][0][r_hi][16 + grp] = 0u;
            s.q[i][0][r_hi][24 + grp] = 0u;
        } else {
            s.q[i][1][r_hi][grp]      = 0u;
            s.q[i][1][r_hi][8 + grp]  = 0u;
            s.q[i][1][r_hi][16 + grp] = 0u;
            s.q[i][1][r_hi][24 + grp] = 0u;
        }
    }
}

__device__ __forceinline__ void i8sb_ld_act_smem(
    const I8sbActSmem16& s, int i, int grp, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& da0, float& da1, int32_t& sa0, int32_t& sa1
) {
    int idx = (t << 3) | grp;
    da0 = s.da[i][grp];
    sa0 = s.sa[i][grp];
    da1 = s.da[i][grp + 8];
    sa1 = s.sa[i][grp + 8];
    a0  = s.q[i][0][0][idx];
    a1  = s.q[i][0][1][idx];
    a2  = s.q[i][1][0][idx];
    a3  = s.q[i][1][1][idx];
}

__device__ __forceinline__ void i8sb_store_m16(
    float* __restrict__ out, float acc[2][4], int n8_base, int m0, int M, int N_real, int grp, int t
) {
    int rm0 = m0 + grp, rm1 = rm0 + 8;
    bool split = (gridDim.y > 1);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int col0 = ((n8_base + j) << 3) + t * 2;
        if (!split) {
            if (rm0 < M && col0 < N_real)     out[(size_t)rm0 * N_real + col0]     = acc[j][0];
            if (rm0 < M && col0 + 1 < N_real) out[(size_t)rm0 * N_real + col0 + 1] = acc[j][1];
            if (rm1 < M && col0 < N_real)     out[(size_t)rm1 * N_real + col0]     = acc[j][2];
            if (rm1 < M && col0 + 1 < N_real) out[(size_t)rm1 * N_real + col0 + 1] = acc[j][3];
        } else {
            if (rm0 < M && col0 < N_real)     atomicAdd(&out[(size_t)rm0 * N_real + col0],     acc[j][0]);
            if (rm0 < M && col0 + 1 < N_real) atomicAdd(&out[(size_t)rm0 * N_real + col0 + 1], acc[j][1]);
            if (rm1 < M && col0 < N_real)     atomicAdd(&out[(size_t)rm1 * N_real + col0],     acc[j][2]);
            if (rm1 < M && col0 + 1 < N_real) atomicAdd(&out[(size_t)rm1 * N_real + col0 + 1], acc[j][3]);
        }
    }
}

__device__ __forceinline__ void i8sb_q4k_mma4(
    float acc[2][4], const I8sbActSmem16& s_act,
    int grp, int t, uint4 q0, uint4 q1, uint32_t su0, uint32_t mu0, uint32_t su1, uint32_t mu1,
    float2 dm0, float2 dm1
) {
    const uint32_t qw0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t qw1[4] = {q1.x, q1.y, q1.z, q1.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        i8sb_ld_act_smem(s_act, i, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        int sh = i << 3;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t u = (j == 0) ? qw0[i] : qw1[i];
            float df = (j == 0) ? dm0.x : dm1.x;
            float mf = (j == 0) ? dm0.y : dm1.y;
            uint32_t su = ((j == 0 ? su0 : su1) >> sh) & 0xFFu;
            uint32_t mu = ((j == 0 ? mu0 : mu1) >> sh) & 0xFFu;
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8u8(d0, d1, d2, d3, a0, a1, a2, a3, u & 0x0F0F0F0Fu, (u >> 4) & 0x0F0F0F0Fu);
            float sw0, sw1, mn0, mn1;
            shfl_row_pair(df * float(su), t, sw0, sw1);
            shfl_row_pair(mf * float(mu), t, mn0, mn1);
            acc[j][0] = fmaf(fmaf(float(d0), sw0, -float(sa0) * mn0), da0, acc[j][0]);
            acc[j][1] = fmaf(fmaf(float(d1), sw1, -float(sa0) * mn1), da0, acc[j][1]);
            acc[j][2] = fmaf(fmaf(float(d2), sw0, -float(sa1) * mn0), da1, acc[j][2]);
            acc[j][3] = fmaf(fmaf(float(d3), sw1, -float(sa1) * mn1), da1, acc[j][3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8sb_m16_at_q4k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint8_t* __restrict__ p0, int M, int K, int N_real, int sb_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_sb = K >> 8, k_blks = K >> 5;
    const int sb_beg = sp * sb_ps, sb_end = min(sb_beg + sb_ps, n_sb);
    if (sb_beg >= sb_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const int n8_base = (nb << 3) + (warp << 1);
    I8sbActSmem16* s_act = reinterpret_cast<I8sbActSmem16*>(i8_sr);
    float acc[2][4] = {};
    const size_t sb_stride = (size_t)n_sb * 1184;
    const uint8_t* t0 = p0 + ((size_t)n8_base * n_sb + sb_beg) * 1184;
    const uint8_t* t1 = t0 + sb_stride;

    #pragma unroll 1
    for (int sb = sb_beg; sb < sb_end; ++sb, t0 += 1184, t1 += 1184) {
        uint4 sm0 = __ldg(reinterpret_cast<const uint4*>(t0 + 1024) + grp);
        uint4 sm1 = __ldg(reinterpret_cast<const uint4*>(t1 + 1024) + grp);
        uint32_t dd0 = __ldg(reinterpret_cast<const uint32_t*>(t0 + 1152) + grp);
        uint32_t dd1 = __ldg(reinterpret_cast<const uint32_t*>(t1 + 1152) + grp);
        float2 dm0 = __half22float2(*reinterpret_cast<const half2*>(&dd0));
        float2 dm1 = __half22float2(*reinterpret_cast<const half2*>(&dd1));
        uint4 q00 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t0) + lane);
        uint4 q10 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t1) + lane);
        i8sb_stage_act16(s_act[0], act, M_loc, k_blks, m0, (sb << 3));
        __syncthreads();
        i8sb_q4k_mma4(acc, s_act[0], grp, t, q00, q10, sm0.x, sm0.z, sm1.x, sm1.z, dm0, dm1);
        uint4 q01 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t0 + 512) + lane);
        uint4 q11 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t1 + 512) + lane);
        i8sb_stage_act16(s_act[1], act, M_loc, k_blks, m0, (sb << 3) + 4);
        __syncthreads();
        i8sb_q4k_mma4(acc, s_act[1], grp, t, q01, q11, sm0.y, sm0.w, sm1.y, sm1.w, dm0, dm1);
    }
    i8sb_store_m16(out, acc, n8_base, m0, M, N_real, grp, t);
}

extern "C" __global__ __launch_bounds__(128, 5) void tllm_i8sb_m32_at_q4k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint8_t* __restrict__ p0, int M, int K, int N_real, int sb_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_sb = K >> 8, k_blks = K >> 5;
    const int sb_beg = sp * sb_ps, sb_end = min(sb_beg + sb_ps, n_sb);
    if (sb_beg >= sb_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const int n8_base = (nb << 3) + (warp << 1);
    I8sbActSmem16* s_act = reinterpret_cast<I8sbActSmem16*>(i8_sr);
    float acc0[2][4] = {}, acc1[2][4] = {};
    const size_t sb_stride = (size_t)n_sb * 1184;
    const uint8_t* t0 = p0 + ((size_t)n8_base * n_sb + sb_beg) * 1184;
    const uint8_t* t1 = t0 + sb_stride;

    #pragma unroll 1
    for (int sb = sb_beg; sb < sb_end; ++sb, t0 += 1184, t1 += 1184) {
        uint4 sm0 = __ldg(reinterpret_cast<const uint4*>(t0 + 1024) + grp);
        uint4 sm1 = __ldg(reinterpret_cast<const uint4*>(t1 + 1024) + grp);
        uint32_t dd0 = __ldg(reinterpret_cast<const uint32_t*>(t0 + 1152) + grp);
        uint32_t dd1 = __ldg(reinterpret_cast<const uint32_t*>(t1 + 1152) + grp);
        float2 dm0 = __half22float2(*reinterpret_cast<const half2*>(&dd0));
        float2 dm1 = __half22float2(*reinterpret_cast<const half2*>(&dd1));
        uint4 q00 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t0) + lane);
        uint4 q10 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t1) + lane);
        i8sb_stage_act16(s_act[0], act, M_l0, k_blks, m0,      (sb << 3));
        i8sb_stage_act16(s_act[1], act, M_l1, k_blks, m0 + 16, (sb << 3));
        __syncthreads();
        i8sb_q4k_mma4(acc0, s_act[0], grp, t, q00, q10, sm0.x, sm0.z, sm1.x, sm1.z, dm0, dm1);
        i8sb_q4k_mma4(acc1, s_act[1], grp, t, q00, q10, sm0.x, sm0.z, sm1.x, sm1.z, dm0, dm1);
        uint4 q01 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t0 + 512) + lane);
        uint4 q11 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t1 + 512) + lane);
        i8sb_stage_act16(s_act[2], act, M_l0, k_blks, m0,      (sb << 3) + 4);
        i8sb_stage_act16(s_act[3], act, M_l1, k_blks, m0 + 16, (sb << 3) + 4);
        __syncthreads();
        i8sb_q4k_mma4(acc0, s_act[2], grp, t, q01, q11, sm0.y, sm0.w, sm1.y, sm1.w, dm0, dm1);
        i8sb_q4k_mma4(acc1, s_act[3], grp, t, q01, q11, sm0.y, sm0.w, sm1.y, sm1.w, dm0, dm1);
    }
    i8sb_store_m16(out, acc0, n8_base, m0,      M, N_real, grp, t);
    i8sb_store_m16(out, acc1, n8_base, m0 + 16, M, N_real, grp, t);
}

__device__ __forceinline__ void i8sb_q5k_mma4(
    float acc[2][4], const I8sbActSmem16& s_act,
    int grp, int t, uint4 q0, uint32_t qh0, uint4 q1, uint32_t qh1,
    uint32_t su0, uint32_t mu0, uint32_t su1, uint32_t mu1, float2 dm0, float2 dm1
) {
    const uint32_t qw0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t qw1[4] = {q1.x, q1.y, q1.z, q1.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        i8sb_ld_act_smem(s_act, i, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        int sh = i << 3;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t u = (j == 0) ? qw0[i] : qw1[i];
            uint32_t h8 = ((j == 0 ? qh0 : qh1) >> sh) & 0xFFu;
            uint32_t b0 = (u & 0x0F0F0F0Fu) | q5_hi_u8(h8 & 0xFu);
            uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | q5_hi_u8(h8 >> 4);
            float df = (j == 0) ? dm0.x : dm1.x;
            float mf = (j == 0) ? dm0.y : dm1.y;
            uint32_t su = ((j == 0 ? su0 : su1) >> sh) & 0xFFu;
            uint32_t mu = ((j == 0 ? mu0 : mu1) >> sh) & 0xFFu;
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8u8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            float sw0, sw1, mn0, mn1;
            shfl_row_pair(df * float(su), t, sw0, sw1);
            shfl_row_pair(mf * float(mu), t, mn0, mn1);
            acc[j][0] = fmaf(fmaf(float(d0), sw0, -float(sa0) * mn0), da0, acc[j][0]);
            acc[j][1] = fmaf(fmaf(float(d1), sw1, -float(sa0) * mn1), da0, acc[j][1]);
            acc[j][2] = fmaf(fmaf(float(d2), sw0, -float(sa1) * mn0), da1, acc[j][2]);
            acc[j][3] = fmaf(fmaf(float(d3), sw1, -float(sa1) * mn1), da1, acc[j][3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_i8sb_m16_at_q5k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint8_t* __restrict__ p0, int M, int K, int N_real, int sb_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_sb = K >> 8, k_blks = K >> 5;
    const int sb_beg = sp * sb_ps, sb_end = min(sb_beg + sb_ps, n_sb);
    if (sb_beg >= sb_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const int n8_base = (nb << 3) + (warp << 1);
    I8sbActSmem16* s_act = reinterpret_cast<I8sbActSmem16*>(i8_sr);
    float acc[2][4] = {};
    const size_t sb_stride = (size_t)n_sb * 1440;
    const uint8_t* t0 = p0 + ((size_t)n8_base * n_sb + sb_beg) * 1440;
    const uint8_t* t1 = t0 + sb_stride;

    #pragma unroll 1
    for (int sb = sb_beg; sb < sb_end; ++sb, t0 += 1440, t1 += 1440) {
        uint4 sm0 = __ldg(reinterpret_cast<const uint4*>(t0 + 1280) + grp);
        uint4 sm1 = __ldg(reinterpret_cast<const uint4*>(t1 + 1280) + grp);
        uint32_t dd0 = __ldg(reinterpret_cast<const uint32_t*>(t0 + 1408) + grp);
        uint32_t dd1 = __ldg(reinterpret_cast<const uint32_t*>(t1 + 1408) + grp);
        float2 dm0 = __half22float2(*reinterpret_cast<const half2*>(&dd0));
        float2 dm1 = __half22float2(*reinterpret_cast<const half2*>(&dd1));
        uint4 q00 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t0) + lane);
        uint32_t h00 = i8_ld_cs_u32(reinterpret_cast<const uint32_t*>(t0 + 512) + lane);
        uint4 q10 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t1) + lane);
        uint32_t h10 = i8_ld_cs_u32(reinterpret_cast<const uint32_t*>(t1 + 512) + lane);
        i8sb_stage_act16(s_act[0], act, M_loc, k_blks, m0, (sb << 3));
        __syncthreads();
        i8sb_q5k_mma4(acc, s_act[0], grp, t, q00, h00, q10, h10, sm0.x, sm0.z, sm1.x, sm1.z, dm0, dm1);
        uint4 q01 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t0 + 640) + lane);
        uint32_t h01 = i8_ld_cs_u32(reinterpret_cast<const uint32_t*>(t0 + 1152) + lane);
        uint4 q11 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t1 + 640) + lane);
        uint32_t h11 = i8_ld_cs_u32(reinterpret_cast<const uint32_t*>(t1 + 1152) + lane);
        i8sb_stage_act16(s_act[1], act, M_loc, k_blks, m0, (sb << 3) + 4);
        __syncthreads();
        i8sb_q5k_mma4(acc, s_act[1], grp, t, q01, h01, q11, h11, sm0.y, sm0.w, sm1.y, sm1.w, dm0, dm1);
    }
    i8sb_store_m16(out, acc, n8_base, m0, M, N_real, grp, t);
}

extern "C" __global__ __launch_bounds__(128, 5) void tllm_i8sb_m32_at_q5k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint8_t* __restrict__ p0, int M, int K, int N_real, int sb_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_sb = K >> 8, k_blks = K >> 5;
    const int sb_beg = sp * sb_ps, sb_end = min(sb_beg + sb_ps, n_sb);
    if (sb_beg >= sb_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const int n8_base = (nb << 3) + (warp << 1);
    I8sbActSmem16* s_act = reinterpret_cast<I8sbActSmem16*>(i8_sr);
    float acc0[2][4] = {}, acc1[2][4] = {};
    const size_t sb_stride = (size_t)n_sb * 1440;
    const uint8_t* t0 = p0 + ((size_t)n8_base * n_sb + sb_beg) * 1440;
    const uint8_t* t1 = t0 + sb_stride;

    #pragma unroll 1
    for (int sb = sb_beg; sb < sb_end; ++sb, t0 += 1440, t1 += 1440) {
        uint4 sm0 = __ldg(reinterpret_cast<const uint4*>(t0 + 1280) + grp);
        uint4 sm1 = __ldg(reinterpret_cast<const uint4*>(t1 + 1280) + grp);
        uint32_t dd0 = __ldg(reinterpret_cast<const uint32_t*>(t0 + 1408) + grp);
        uint32_t dd1 = __ldg(reinterpret_cast<const uint32_t*>(t1 + 1408) + grp);
        float2 dm0 = __half22float2(*reinterpret_cast<const half2*>(&dd0));
        float2 dm1 = __half22float2(*reinterpret_cast<const half2*>(&dd1));
        uint4 q00 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t0) + lane);
        uint32_t h00 = i8_ld_cs_u32(reinterpret_cast<const uint32_t*>(t0 + 512) + lane);
        uint4 q10 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t1) + lane);
        uint32_t h10 = i8_ld_cs_u32(reinterpret_cast<const uint32_t*>(t1 + 512) + lane);
        i8sb_stage_act16(s_act[0], act, M_l0, k_blks, m0,      (sb << 3));
        i8sb_stage_act16(s_act[1], act, M_l1, k_blks, m0 + 16, (sb << 3));
        __syncthreads();
        i8sb_q5k_mma4(acc0, s_act[0], grp, t, q00, h00, q10, h10, sm0.x, sm0.z, sm1.x, sm1.z, dm0, dm1);
        i8sb_q5k_mma4(acc1, s_act[1], grp, t, q00, h00, q10, h10, sm0.x, sm0.z, sm1.x, sm1.z, dm0, dm1);
        uint4 q01 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t0 + 640) + lane);
        uint32_t h01 = i8_ld_cs_u32(reinterpret_cast<const uint32_t*>(t0 + 1152) + lane);
        uint4 q11 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t1 + 640) + lane);
        uint32_t h11 = i8_ld_cs_u32(reinterpret_cast<const uint32_t*>(t1 + 1152) + lane);
        i8sb_stage_act16(s_act[2], act, M_l0, k_blks, m0,      (sb << 3) + 4);
        i8sb_stage_act16(s_act[3], act, M_l1, k_blks, m0 + 16, (sb << 3) + 4);
        __syncthreads();
        i8sb_q5k_mma4(acc0, s_act[2], grp, t, q01, h01, q11, h11, sm0.y, sm0.w, sm1.y, sm1.w, dm0, dm1);
        i8sb_q5k_mma4(acc1, s_act[3], grp, t, q01, h01, q11, h11, sm0.y, sm0.w, sm1.y, sm1.w, dm0, dm1);
    }
    i8sb_store_m16(out, acc0, n8_base, m0,      M, N_real, grp, t);
    i8sb_store_m16(out, acc1, n8_base, m0 + 16, M, N_real, grp, t);
}

__device__ __forceinline__ void i8sb_q6k_mma4(
    float acc[2][4], const I8sbActSmem16& s_act,
    int grp, int t, uint4 q0, uint2 h0, uint4 q1, uint2 h1,
    uint2 sc0v, uint2 sc1v, float d0_s0, float d0_s1, float d1_s0, float d1_s1
) {
    const uint32_t qw0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t qw1[4] = {q1.x, q1.y, q1.z, q1.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
        i8sb_ld_act_smem(s_act, i, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
        uint32_t sh = (i & 1) << 4;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t u = (j == 0) ? qw0[i] : qw1[i];
            int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, hi0 = 0, hi1 = 0, hi2 = 0, hi3 = 0;
            mma_m16n8k16_s8s8(l0, l1, l2, l3, a0, a1, i8sb_q6_s8_stripe(u & 0x0F0F0F0Fu, (j == 0) ? h0.x : h1.x, i));
            mma_m16n8k16_s8s8(hi0, hi1, hi2, hi3, a2, a3, i8sb_q6_s8_stripe((u >> 4) & 0x0F0F0F0Fu, (j == 0) ? h0.y : h1.y, i));
            uint32_t scw = (j == 0) ? ((i < 2) ? sc0v.x : sc0v.y) : ((i < 2) ? sc1v.x : sc1v.y);
            uint32_t sc_me = (scw >> sh) & 0xFFFFu;
            uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
            uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
            int32_t slo0 = (int32_t)(int8_t)(p0 & 0xFFu), shi0 = (int32_t)(int8_t)(p0 >> 8);
            int32_t slo1 = (int32_t)(int8_t)(p1 & 0xFFu), shi1 = (int32_t)(int8_t)(p1 >> 8);
            float ds0 = (j == 0) ? d0_s0 : d1_s0;
            float ds1 = (j == 0) ? d0_s1 : d1_s1;
            acc[j][0] = fmaf(float(l0 * slo0 + hi0 * shi0), da0 * ds0, acc[j][0]);
            acc[j][1] = fmaf(float(l1 * slo1 + hi1 * shi1), da0 * ds1, acc[j][1]);
            acc[j][2] = fmaf(float(l2 * slo0 + hi2 * shi0), da1 * ds0, acc[j][2]);
            acc[j][3] = fmaf(float(l3 * slo1 + hi3 * shi1), da1 * ds1, acc[j][3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 5) void tllm_i8sb_m16_at_q6k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint8_t* __restrict__ p0, int M, int K, int N_real, int sb_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc = min(M - m0, 16);
    const int n_sb = K >> 8, k_blks = K >> 5;
    const int sb_beg = sp * sb_ps, sb_end = min(sb_beg + sb_ps, n_sb);
    if (sb_beg >= sb_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const int n8_base = (nb << 3) + (warp << 1);
    I8sbActSmem16* s_act = reinterpret_cast<I8sbActSmem16*>(i8_sr);
    float acc[2][4] = {};
    const size_t sb_stride = (size_t)n_sb * 1696;
    const uint8_t* t0 = p0 + ((size_t)n8_base * n_sb + sb_beg) * 1696;
    const uint8_t* t1 = t0 + sb_stride;

    #pragma unroll 1
    for (int sb = sb_beg; sb < sb_end; ++sb, t0 += 1696, t1 += 1696) {
        uint16_t dh0 = __ldg(reinterpret_cast<const uint16_t*>(t0 + 1664) + grp);
        uint16_t dh1 = __ldg(reinterpret_cast<const uint16_t*>(t1 + 1664) + grp);
        float d0_s0, d0_s1, d1_s0, d1_s1;
        shfl_row_pair(__half2float(*reinterpret_cast<const half*>(&dh0)), t, d0_s0, d0_s1);
        shfl_row_pair(__half2float(*reinterpret_cast<const half*>(&dh1)), t, d1_s0, d1_s1);
        uint2 sc0l = __ldg(reinterpret_cast<const uint2*>(t0 + 1536) + grp * 2);
        uint2 sc1l = __ldg(reinterpret_cast<const uint2*>(t1 + 1536) + grp * 2);
        uint4 q00 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t0) + lane);
        uint2 h00 = i8_ld_cs_u2(reinterpret_cast<const uint2*>(t0 + 512) + lane);
        uint4 q10 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t1) + lane);
        uint2 h10 = i8_ld_cs_u2(reinterpret_cast<const uint2*>(t1 + 512) + lane);
        i8sb_stage_act16(s_act[0], act, M_loc, k_blks, m0, (sb << 3));
        __syncthreads();
        i8sb_q6k_mma4(acc, s_act[0], grp, t, q00, h00, q10, h10,
                      sc0l, sc1l, d0_s0, d0_s1, d1_s0, d1_s1);
        uint2 sc0h = __ldg(reinterpret_cast<const uint2*>(t0 + 1536) + grp * 2 + 1);
        uint2 sc1h = __ldg(reinterpret_cast<const uint2*>(t1 + 1536) + grp * 2 + 1);
        uint4 q01 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t0 + 768) + lane);
        uint2 h01 = i8_ld_cs_u2(reinterpret_cast<const uint2*>(t0 + 1280) + lane);
        uint4 q11 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t1 + 768) + lane);
        uint2 h11 = i8_ld_cs_u2(reinterpret_cast<const uint2*>(t1 + 1280) + lane);
        i8sb_stage_act16(s_act[1], act, M_loc, k_blks, m0, (sb << 3) + 4);
        __syncthreads();
        i8sb_q6k_mma4(acc, s_act[1], grp, t, q01, h01, q11, h11,
                      sc0h, sc1h, d0_s0, d0_s1, d1_s0, d1_s1);
    }
    i8sb_store_m16(out, acc, n8_base, m0, M, N_real, grp, t);
}

extern "C" __global__ __launch_bounds__(128, 5) void tllm_i8sb_m32_at_q6k(
    float* __restrict__ out, const uint8_t* __restrict__ act,
    const uint8_t* __restrict__ p0, int M, int K, int N_real, int sb_ps
) {
    const int nb = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0 = min(M - m0, 16), M_l1 = max(0, min(M - (m0 + 16), 16));
    const int n_sb = K >> 8, k_blks = K >> 5;
    const int sb_beg = sp * sb_ps, sb_end = min(sb_beg + sb_ps, n_sb);
    if (sb_beg >= sb_end) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const int n8_base = (nb << 3) + (warp << 1);
    I8sbActSmem16* s_act = reinterpret_cast<I8sbActSmem16*>(i8_sr);
    float acc0[2][4] = {}, acc1[2][4] = {};
    const size_t sb_stride = (size_t)n_sb * 1696;
    const uint8_t* t0 = p0 + ((size_t)n8_base * n_sb + sb_beg) * 1696;
    const uint8_t* t1 = t0 + sb_stride;

    #pragma unroll 1
    for (int sb = sb_beg; sb < sb_end; ++sb, t0 += 1696, t1 += 1696) {
        uint4 sc0 = __ldg(reinterpret_cast<const uint4*>(t0 + 1536) + grp);
        uint4 sc1 = __ldg(reinterpret_cast<const uint4*>(t1 + 1536) + grp);
        uint16_t dh0 = __ldg(reinterpret_cast<const uint16_t*>(t0 + 1664) + grp);
        uint16_t dh1 = __ldg(reinterpret_cast<const uint16_t*>(t1 + 1664) + grp);
        float d0_s0, d0_s1, d1_s0, d1_s1;
        shfl_row_pair(__half2float(*reinterpret_cast<const half*>(&dh0)), t, d0_s0, d0_s1);
        shfl_row_pair(__half2float(*reinterpret_cast<const half*>(&dh1)), t, d1_s0, d1_s1);
        uint4 q00 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t0) + lane);
        uint2 h00 = i8_ld_cs_u2(reinterpret_cast<const uint2*>(t0 + 512) + lane);
        uint4 q10 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t1) + lane);
        uint2 h10 = i8_ld_cs_u2(reinterpret_cast<const uint2*>(t1 + 512) + lane);
        i8sb_stage_act16(s_act[0], act, M_l0, k_blks, m0,      (sb << 3));
        i8sb_stage_act16(s_act[1], act, M_l1, k_blks, m0 + 16, (sb << 3));
        __syncthreads();
        i8sb_q6k_mma4(acc0, s_act[0], grp, t, q00, h00, q10, h10,
                      make_uint2(sc0.x, sc0.y), make_uint2(sc1.x, sc1.y), d0_s0, d0_s1, d1_s0, d1_s1);
        i8sb_q6k_mma4(acc1, s_act[1], grp, t, q00, h00, q10, h10,
                      make_uint2(sc0.x, sc0.y), make_uint2(sc1.x, sc1.y), d0_s0, d0_s1, d1_s0, d1_s1);
        uint4 q01 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t0 + 768) + lane);
        uint2 h01 = i8_ld_cs_u2(reinterpret_cast<const uint2*>(t0 + 1280) + lane);
        uint4 q11 = i8_ld_cs_u4(reinterpret_cast<const uint4*>(t1 + 768) + lane);
        uint2 h11 = i8_ld_cs_u2(reinterpret_cast<const uint2*>(t1 + 1280) + lane);
        i8sb_stage_act16(s_act[2], act, M_l0, k_blks, m0,      (sb << 3) + 4);
        i8sb_stage_act16(s_act[3], act, M_l1, k_blks, m0 + 16, (sb << 3) + 4);
        __syncthreads();
        i8sb_q6k_mma4(acc0, s_act[2], grp, t, q01, h01, q11, h11,
                      make_uint2(sc0.z, sc0.w), make_uint2(sc1.z, sc1.w), d0_s0, d0_s1, d1_s0, d1_s1);
        i8sb_q6k_mma4(acc1, s_act[3], grp, t, q01, h01, q11, h11,
                      make_uint2(sc0.z, sc0.w), make_uint2(sc1.z, sc1.w), d0_s0, d0_s1, d1_s0, d1_s1);
    }
    i8sb_store_m16(out, acc0, n8_base, m0,      M, N_real, grp, t);
    i8sb_store_m16(out, acc1, n8_base, m0 + 16, M, N_real, grp, t);
}

/* ============================================================================================
 * 17. Wave 10A: 2-Launch Fused Qwen4-35B Hyper-Connections (`m=1`, `hc=4`, `d=2048`, `hc_lr=256`)
 *     Replaces 6 launches (`hc_norm + memset_zeros + hc_down + hc_act + hc_up + hc_mix`)
 *     with 2 zero-atomic launches reusing existing `I8tcWeight` `(p0, p1, [p2])`:
 *       - Launch 1 (`tllm_hc_norm_down_m1_<kind>`): deferred-scale per-half-stream RMS norm
 *         -> `ActQ8` in smem -> `down` dot -> `cnp[8, n_out]`, `cns[8]`.
 *       - Launch 2 (`tllm_hc_act_up_mix_m1_<kind>`): `rs_s` + `silu` + `injw` + `ActQ8(lo)`
 *         in smem -> `up` dot -> `mixed[2048]` + `a_mixed[64]`.
 *     KIND: 0=Q8_0, 1=Q4K, 2=Q5K, 3=Q6K, 4=Q3K
 * ============================================================================================ */
__device__ __forceinline__ void hc_quant_warp(uint8_t* dst, float v, int lane) {
    float av = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float x = __shfl_xor_sync(0xFFFFFFFFu, av, o);
        av = (x > av) ? x : av;
    }
    float d  = (av > 0.0f) ? __fdiv_rn(av, 127.0f) : 0.0f;
    float id = (av > 0.0f) ? __fdiv_rn(127.0f, av) : 0.0f;
    float sc = v * id;
    int qi = (sc >= 0.0f) ? (int)(sc + 0.5f) : (int)(sc - 0.5f);
    if (isnan(sc)) qi = 0;
    if (qi > 127) qi = 127;
    else if (qi < -127) qi = -127;
    int sq = qi;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
    if (lane == 0) {
        *reinterpret_cast<float*>(dst) = d;
        *reinterpret_cast<int32_t*>(dst + 4) = sq;
    }
    dst[8 + lane] = (uint8_t)(int8_t)qi;
}

__device__ __forceinline__ void hc_ld_act_s(
    const uint8_t* bp, int t, float& da, int32_t& sa, uint32_t& a0, uint32_t& a2
) {
    da = *reinterpret_cast<const float*>(bp);
    sa = *reinterpret_cast<const int32_t*>(bp + 4);
    a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + (t << 2));
    a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + (t << 2));
}

template <int KIND>
__device__ __forceinline__ void hc_i8_step4(
    float acc[4], const uint4* p0, const uint4* p1, const uint4* p2,
    int k_grps, int n_blks, int kg, int nb, int jp, int lane, int grp, int t,
    float da, int32_t sa, uint32_t a0, uint32_t a2
) {
    const size_t gid = (size_t)kg * n_blks + nb;
    const int sb = kg >> 3;
    if constexpr (KIND == 0) {
        const uint4* qp = p0 + gid * 128 + (jp << 6) + lane;
        uint4 q0 = i8_ld_cs_u4(qp);
        uint4 q1 = i8_ld_cs_u4(qp + 32);
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(p1 + gid * 8 + grp) + jp);
        float sf[4];
        i8_ld_half4(sv, sf);
        const uint32_t qw[4][2] = {{q0.x, q0.y}, {q0.z, q0.w}, {q1.x, q1.y}, {q1.z, q1.w}};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int32_t d = i8_dp4a_s8s8(qw[j][1], a2, i8_dp4a_s8s8(qw[j][0], a0, 0));
            acc[j] = fmaf(float(d), da * sf[j], acc[j]);
        }
    } else if constexpr (KIND == 1) {
        uint4 qv = i8_ld_cs_u4(p0 + gid * 64 + (jp << 5) + lane);
        const uint32_t* smp = reinterpret_cast<const uint32_t*>(p1 + gid * 8 + grp) + jp;
        uint32_t su4 = __ldg(smp), mu4 = __ldg(smp + 2);
        const uint2* ddp = reinterpret_cast<const uint2*>(p2 + ((size_t)sb * n_blks + nb) * 16 + (grp << 1)) + jp;
        float df[4], mf[4];
        i8_ld_half4(__ldg(ddp), df);
        i8_ld_half4(__ldg(ddp + 2), mf);
        float sa_neg_da = (t == 0) ? (-float(sa) * da) : 0.0f;
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u = qw[j];
            int32_t d = i8_dp4a_u8s8((u >> 4) & 0x0F0F0F0Fu, a2, i8_dp4a_u8s8(u & 0x0F0F0F0Fu, a0, 0));
            int32_t su = (int32_t)((su4 >> (j << 3)) & 0xFFu);
            int32_t mu = (int32_t)((mu4 >> (j << 3)) & 0xFFu);
            acc[j] = fmaf(float(d * su), da * df[j], fmaf(float(mu), sa_neg_da * mf[j], acc[j]));
        }
    } else if constexpr (KIND == 2) {
        uint4 qv = i8_ld_cs_u4(p0 + gid * 64 + (jp << 5) + lane);
        uint32_t h4 = __ldg(reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint2*>(p0 + (size_t)k_grps * n_blks * 64) + gid * 32 + lane
        ) + jp);
        const uint32_t* smp = reinterpret_cast<const uint32_t*>(p1 + gid * 8 + grp) + jp;
        uint32_t su4 = __ldg(smp), mu4 = __ldg(smp + 2);
        const uint2* ddp = reinterpret_cast<const uint2*>(p2 + ((size_t)sb * n_blks + nb) * 16 + (grp << 1)) + jp;
        float df[4], mf[4];
        i8_ld_half4(__ldg(ddp), df);
        i8_ld_half4(__ldg(ddp + 2), mf);
        float sa_neg_da = (t == 0) ? (-float(sa) * da) : 0.0f;
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u = qw[j], h8 = (h4 >> (j << 3)) & 0xFFu;
            uint32_t b0 = (u & 0x0F0F0F0Fu) | q5_hi_u8(h8 & 0xFu);
            uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | q5_hi_u8(h8 >> 4);
            int32_t d = i8_dp4a_u8s8(b1, a2, i8_dp4a_u8s8(b0, a0, 0));
            int32_t su = (int32_t)((su4 >> (j << 3)) & 0xFFu);
            int32_t mu = (int32_t)((mu4 >> (j << 3)) & 0xFFu);
            acc[j] = fmaf(float(d * su), da * df[j], fmaf(float(mu), sa_neg_da * mf[j], acc[j]));
        }
    } else if constexpr (KIND == 3) {
        uint4 qv = i8_ld_cs_u4(p0 + gid * 64 + (jp << 5) + lane);
        uint2 hv = __ldg(reinterpret_cast<const uint2*>(p0 + (size_t)k_grps * n_blks * 64 + gid * 32 + lane) + jp);
        uint2 scv = __ldg(reinterpret_cast<const uint2*>(p1 + gid * 8 + grp) + jp);
        uint2 dv = __ldg(reinterpret_cast<const uint2*>(p2 + ((size_t)sb * n_blks + nb) * 8 + grp) + jp);
        float df[4];
        i8_ld_half4(dv, df);
        const int32_t sa0_n = -(i8_dp4a_u8s8_nv(0x01010101u, a0, 0) << 5);
        const int32_t sa2_n = -(i8_dp4a_u8s8_nv(0x01010101u, a2, 0) << 5);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u = qw[j];
            uint32_t hw = (j < 2) ? hv.x : hv.y;
            uint32_t h16 = (hw >> ((j & 1) << 4)) & 0xFFFFu;
            uint32_t u6_lo = (u & 0x0F0F0F0Fu) | q6_hi_u8(h16 & 0xFFu);
            uint32_t u6_hi = ((u >> 4) & 0x0F0F0F0Fu) | q6_hi_u8(h16 >> 8);
            int32_t dl = i8_dp4a_u8s8_nv(u6_lo, a0, sa0_n);
            int32_t dh = i8_dp4a_u8s8_nv(u6_hi, a2, sa2_n);
            uint32_t sw = (j < 2) ? scv.x : scv.y;
            uint32_t sh = (j & 1) << 4;
            int32_t sc0 = (int32_t)(int8_t)(sw >> sh);
            int32_t sc1 = (int32_t)(int8_t)(sw >> (sh + 8));
            acc[j] = fmaf(float(dl * sc0 + dh * sc1), da * df[j], acc[j]);
        }
    } else {
        const uint2* q2p = reinterpret_cast<const uint2*>(p0);
        const uint2* hmp = reinterpret_cast<const uint2*>(p1);
        uint2 qv = __ldg(q2p + gid * 64 + (lane << 1) + jp);
        uint32_t hmv = __ldg(reinterpret_cast<const uint32_t*>(hmp + gid * 32 + lane) + jp);
        uint2 scv = __ldg(reinterpret_cast<const uint2*>(p2 + gid * 8 + grp) + jp);
        uint2 dv = __ldg(reinterpret_cast<const uint2*>(p2 + (size_t)k_grps * n_blks * 8 + ((size_t)sb * n_blks + nb) * 8 + grp) + jp);
        float df[4];
        i8_ld_half4(dv, df);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t qw = (j < 2) ? qv.x : qv.y;
            uint32_t q16 = (qw >> ((j & 1) << 4)) & 0xFFFFu;
            uint32_t hm8 = (hmv >> (j << 3)) & 0xFFu;
            int32_t dl = i8_dp4a_s8s8(q3_4_to_s8(q16, hm8 & 0xFu), a0, 0);
            int32_t dh_i = i8_dp4a_s8s8(q3_4_to_s8(q16 >> 8, hm8 >> 4), a2, 0);
            uint32_t sw = (j < 2) ? scv.x : scv.y;
            uint32_t sh = (j & 1) << 4;
            int32_t sc0 = (int32_t)(int8_t)(sw >> sh);
            int32_t sc1 = (int32_t)(int8_t)(sw >> (sh + 8));
            acc[j] = fmaf(float(dl * sc0 + dh_i * sc1), da * df[j], acc[j]);
        }
    }
}

template <int KIND>
__device__ __forceinline__ void hc_norm_down_m1_impl(
    float* __restrict__ cnp, float* __restrict__ cns,
    const float* __restrict__ res, const float* __restrict__ w_norm,
    const uint4* __restrict__ p0, const uint4* __restrict__ p1, const uint4* __restrict__ p2,
    int n_out
) {
    const int hs = blockIdx.x;
    const int jp = blockIdx.y & 1, nb = blockIdx.y >> 1;
    const int tok = blockIdx.z;
    const int n0 = (nb << 6) + (jp << 5);
    if (n0 >= n_out) return;
    const float* res_t = res + (size_t)tok * 8192;
    float* cnp_t = cnp + (size_t)tok * 8 * n_out;
    float* cns_t = cns + (size_t)tok * 8;
    __shared__ __align__(16) uint8_t s_act[32 * 40];
    __shared__ float s_ss[8];
    __shared__ float s_red[7 * 32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const int base = hs * 1024;
    float ss_acc = 0.0f;
    #pragma unroll
    for (int g = warp; g < 32; g += 8) {
        int idx = base + g * 32 + lane;
        float r = __ldg(res_t + idx);
        float wn = __ldg(w_norm + idx);
        ss_acc = fmaf(r, r, ss_acc);
        hc_quant_warp(s_act + g * 40, r * wn, lane);
    }
    if (blockIdx.y == 0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss_acc += __shfl_xor_sync(0xFFFFFFFFu, ss_acc, o);
        if (lane == 0) s_ss[warp] = ss_acc;
    }
    __syncthreads();
    if (blockIdx.y == 0 && warp == 0) {
        float tot = (lane < 8) ? s_ss[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
        if (lane == 0) cns_t[hs] = tot;
    }
    const int n_blks = (n_out + 63) >> 6;
    const int k_grps = 256;
    float acc[4] = {};
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int k_loc = warp + it * 8;
        int kg = hs * 32 + k_loc;
        float da; int32_t sa; uint32_t a0, a2;
        hc_ld_act_s(s_act + k_loc * 40, t, da, sa, a0, a2);
        hc_i8_step4<KIND>(acc, p0, p1, p2, k_grps, n_blks, kg, nb, jp, lane, grp, t, da, sa, a0, a2);
    }
    float r[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = acc[j];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        r[j] = v;
    }
    if (warp > 0 && t == 0) {
        float* wp = s_red + (warp - 1) * 32 + grp;
        #pragma unroll
        for (int j = 0; j < 4; ++j) wp[j * 8] = r[j];
    }
    __syncthreads();
    if (warp == 0 && t == 0) {
        float* out = cnp_t + (size_t)hs * n_out;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = n0 + j * 8 + grp;
            if (col < n_out) {
                float s = r[j];
                #pragma unroll
                for (int w = 0; w < 7; ++w) s += s_red[w * 32 + j * 8 + grp];
                out[col] = s;
            }
        }
    }
}

template <int KIND>
__device__ __forceinline__ void hc_act_up_mix_m1_impl(
    float* __restrict__ mixed, uint8_t* __restrict__ a_mixed, float* __restrict__ injw,
    const float* __restrict__ cnp, const float* __restrict__ cns,
    const float* __restrict__ res, const float* __restrict__ w_norm,
    const uint4* __restrict__ p0, const uint4* __restrict__ p1, const uint4* __restrict__ p2,
    int cnp_stride, int inject, float eps
) {
    const int tok = blockIdx.z;
    const float* cnp_t = cnp + (size_t)tok * 8 * cnp_stride;
    const float* cns_t = cns + (size_t)tok * 8;
    const float* res_t = res + (size_t)tok * 8192;
    float* mixed_t = mixed + (size_t)tok * 2048;
    uint8_t* a_mixed_t = a_mixed + (size_t)tok * (64 * 40);
    float* injw_t = injw + (size_t)tok * 4;
    __shared__ float s_rs[4];
    __shared__ __align__(16) uint8_t s_act[8 * 40];
    __shared__ float s_gate[4 * 8 * 32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, grp = lane >> 2, t = lane & 3;
    const int c0 = blockIdx.x * 32;
    const int jp = blockIdx.x & 1;
    if (tid < 4) {
        float ss = __ldg(cns_t + tid * 2) + __ldg(cns_t + tid * 2 + 1);
        s_rs[tid] = __fdiv_rn(1.0f, sqrtf(ss * (1.0f / 2048.0f) + eps));
    }
    __syncthreads();
    {
        float v = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float p = __ldg(cnp_t + (s * 2) * cnp_stride + tid) + __ldg(cnp_t + (s * 2 + 1) * cnp_stride + tid);
            v = fmaf(s_rs[s], p, v);
        }
        float x = v * 0.25f;
        float lo_val = x * __fdiv_rn(1.0f, 1.0f + __expf(-x));
        hc_quant_warp(s_act + warp * 40, lo_val, lane);
    }
    if (blockIdx.x == 0 && inject != 0 && tid < 4) {
        int col = 256 + tid;
        float v = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float p = __ldg(cnp_t + (s * 2) * cnp_stride + col) + __ldg(cnp_t + (s * 2 + 1) * cnp_stride + col);
            v = fmaf(s_rs[s], p, v);
        }
        float x = v * 0.25f;
        injw_t[tid] = 2.0f * __fdiv_rn(1.0f, 1.0f + __expf(-x));
    }
    __syncthreads();
    float da; int32_t sa; uint32_t a0, a2;
    hc_ld_act_s(s_act + warp * 40, t, da, sa, a0, a2);
    const int n_blks = 128;
    const int k_grps = 8;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float acc[4] = {};
        int nb = (s << 5) + (blockIdx.x >> 1);
        hc_i8_step4<KIND>(acc, p0, p1, p2, k_grps, n_blks, warp, nb, jp, lane, grp, t, da, sa, a0, a2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = acc[j];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (t == 0) s_gate[s * 256 + warp * 32 + j * 8 + grp] = v;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float acc_m = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float g = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) g += s_gate[s * 256 + w * 32 + lane];
            float sig = __fdiv_rn(1.0f, 1.0f + __expf(-g));
            int idx = s * 2048 + c0 + lane;
            float r = __ldg(res_t + idx);
            float wn = __ldg(w_norm + idx);
            acc_m = fmaf(r * s_rs[s] * wn, sig, acc_m);
        }
        float v = acc_m * 0.25f;
        mixed_t[c0 + lane] = v;
        hc_quant_warp(a_mixed_t + (size_t)blockIdx.x * 40, v, lane);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void tllm_hc_norm_down_m1_q8_0(
    float* cnp, float* cns, const float* res, const float* wn, const uint4* p0, const uint4* p1, int n_out
) { hc_norm_down_m1_impl<0>(cnp, cns, res, wn, p0, p1, nullptr, n_out); }
extern "C" __global__ __launch_bounds__(256, 4) void tllm_hc_norm_down_m1_q4k(
    float* cnp, float* cns, const float* res, const float* wn, const uint4* p0, const uint4* p1, const uint4* p2, int n_out
) { hc_norm_down_m1_impl<1>(cnp, cns, res, wn, p0, p1, p2, n_out); }
extern "C" __global__ __launch_bounds__(256, 4) void tllm_hc_norm_down_m1_q5k(
    float* cnp, float* cns, const float* res, const float* wn, const uint4* p0, const uint4* p1, const uint4* p2, int n_out
) { hc_norm_down_m1_impl<2>(cnp, cns, res, wn, p0, p1, p2, n_out); }
extern "C" __global__ __launch_bounds__(256, 4) void tllm_hc_norm_down_m1_q6k(
    float* cnp, float* cns, const float* res, const float* wn, const uint4* p0, const uint4* p1, const uint4* p2, int n_out
) { hc_norm_down_m1_impl<3>(cnp, cns, res, wn, p0, p1, p2, n_out); }
extern "C" __global__ __launch_bounds__(256, 4) void tllm_hc_norm_down_m1_q3k(
    float* cnp, float* cns, const float* res, const float* wn, const uint4* p0, const uint4* p1, const uint4* p2, int n_out
) { hc_norm_down_m1_impl<4>(cnp, cns, res, wn, p0, p1, p2, n_out); }

extern "C" __global__ __launch_bounds__(256, 4) void tllm_hc_act_up_mix_m1_q8_0(
    float* m, uint8_t* am, float* ij, const float* cnp, const float* cns, const float* res, const float* wn,
    const uint4* p0, const uint4* p1, int cs, int inj, float eps
) { hc_act_up_mix_m1_impl<0>(m, am, ij, cnp, cns, res, wn, p0, p1, nullptr, cs, inj, eps); }
extern "C" __global__ __launch_bounds__(256, 4) void tllm_hc_act_up_mix_m1_q4k(
    float* m, uint8_t* am, float* ij, const float* cnp, const float* cns, const float* res, const float* wn,
    const uint4* p0, const uint4* p1, const uint4* p2, int cs, int inj, float eps
) { hc_act_up_mix_m1_impl<1>(m, am, ij, cnp, cns, res, wn, p0, p1, p2, cs, inj, eps); }
extern "C" __global__ __launch_bounds__(256, 4) void tllm_hc_act_up_mix_m1_q5k(
    float* m, uint8_t* am, float* ij, const float* cnp, const float* cns, const float* res, const float* wn,
    const uint4* p0, const uint4* p1, const uint4* p2, int cs, int inj, float eps
) { hc_act_up_mix_m1_impl<2>(m, am, ij, cnp, cns, res, wn, p0, p1, p2, cs, inj, eps); }
extern "C" __global__ __launch_bounds__(256, 4) void tllm_hc_act_up_mix_m1_q6k(
    float* m, uint8_t* am, float* ij, const float* cnp, const float* cns, const float* res, const float* wn,
    const uint4* p0, const uint4* p1, const uint4* p2, int cs, int inj, float eps
) { hc_act_up_mix_m1_impl<3>(m, am, ij, cnp, cns, res, wn, p0, p1, p2, cs, inj, eps); }
extern "C" __global__ __launch_bounds__(256, 4) void tllm_hc_act_up_mix_m1_q3k(
    float* m, uint8_t* am, float* ij, const float* cnp, const float* cns, const float* res, const float* wn,
    const uint4* p0, const uint4* p1, const uint4* p2, int cs, int inj, float eps
) { hc_act_up_mix_m1_impl<4>(m, am, ij, cnp, cns, res, wn, p0, p1, p2, cs, inj, eps); }
