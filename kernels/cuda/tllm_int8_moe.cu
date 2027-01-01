/*
 * TLLM-INT8 Grouped-by-Expert Tensor-Core MoE Engine (`mma.m16n8k{32,16}.s8` / `s8.u8`).
 *
 * Covers 10 of the 14 priority models (`Qwen4-35B`, `Nemotron-Cascade`, `Inkling2-Small/Mini`,
 * `NemoChonk-95B/422B`, `GLM-5.3-Flash`, `Ling-3.3-Flash`, `DeepSeek-V4.1-Flash`, `Hy4.1-Flash`):
 *   - Uses the EXACT SAME `(p0, p1, p2)` bytes as `kernels/cuda/tllm_int8_marlin.cu` ->
 *     zero-repack desktop VRAM/RAM/NVMe expert streaming!
 *   - Reads `ActQ8` (`{f32 d, i32 sum_q, i8 qs[32]}`) DIRECTLY -> ZERO FP16 activation cast!
 *   - 444 TOPS INT8 Tensor Core (2x FP16's 222 TFLOPS) on RTX A5000 / A6000!
 *   - Cold-expert null-ptr skip (`if (!p0 || !p1) return;`) for overflow streaming arenas.
 *   - `tllm_i8_moe_sort` packs `(tok, slot)` pairs into `BM=16` expert tiles so every active
 *     expert's weights are read from DRAM ONCE across all tokens routed to it!
 */

#include <cuda_fp16.h>
#include <stdint.h>
#include "../common/w4_w8_spec.h"

extern __shared__ float i8m_sr[];

__device__ __forceinline__ uint4 i8m_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 i8m_ld_cs_u2(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 i8m_ld_ca_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void i8m_mma_k32_s8s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
__device__ __forceinline__ void i8m_mma_k32_s8u8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
__device__ __forceinline__ void i8m_mma_k16_s8s8(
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
__device__ __forceinline__ void i8m_mma_k16_s8u8(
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
__device__ __forceinline__ uint32_t i8m_q2_u8(uint32_t b) {
    return (b & 3u) | (((b >> 2) & 3u) << 8) | (((b >> 4) & 3u) << 16) | (((b >> 6) & 3u) << 24);
}
__device__ __forceinline__ uint32_t i8m_q3_s8(uint32_t b2, uint32_t hm4) {
    uint32_t sub = (((hm4 ^ 0xFu) * 0x00204081u) & 0x01010101u) << 2;
    return __vsub4(i8m_q2_u8(b2), sub);
}
__device__ __forceinline__ uint32_t i8m_q5_hi_u8(uint32_t h4) {
    return ((h4 * 0x00204081u) & 0x01010101u) << 4;
}
__device__ __forceinline__ uint32_t i8m_q5_to_s8(uint32_t lo4, uint32_t h4) {
    return __vsub4(lo4 | i8m_q5_hi_u8(h4), 0x10101010u);
}
__device__ __forceinline__ uint32_t i8m_q6_to_s8(uint32_t lo4, uint32_t qh8) {
    return __vsub4(lo4 | (i8m_q2_u8(qh8) << 4), 0x20202020u);
}
__device__ __forceinline__ float i8m_e8m0_half(uint32_t e) {
    return (e == 0u) ? (0.5f * 5.87747175e-39f) : __int_as_float((int)((e - 1u) << 23));
}
__device__ __forceinline__ uint32_t i8m_q1_to_s8(uint32_t n4) {
    uint32_t m = ((n4 ^ 0xFu) * 0x00204081u) & 0x01010101u;
    return (m * 0xFFu) | 0x01010101u;
}
__device__ __forceinline__ int32_t i8m_quad_sum(uint32_t a) {
    int32_t s;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(s) : "r"(a), "r"(0x01010101u), "r"(0));
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    return s;
}

__device__ __forceinline__ uint32_t i8m_iq3s_s8(uint32_t q) { return ((q << 1) + 0x71717171u) ^ 0x80808080u; }
__device__ __forceinline__ uint32_t i8m_lut16(uint32_t q, uint32_t lo0, uint32_t lo1, uint32_t hi0, uint32_t hi1) {
    uint32_t sel = (q & 0x7u) | (((q >> 8) & 0x7u) << 4) | (((q >> 16) & 0x7u) << 8) | (((q >> 24) & 0x7u) << 12);
    uint32_t a = __byte_perm(lo0, lo1, sel);
    uint32_t b = __byte_perm(hi0, hi1, sel);
    uint32_t m = ((q >> 3) & 0x01010101u) * 0xFFu;
    return (a & ~m) | (b & m);
}
__device__ __forceinline__ uint32_t i8m_iq2_q4_s8(uint32_t nibs16) {
    return __byte_perm(0x08F8E7D5u, 0x00002B19u, nibs16 & 0x7777u);
}
__device__ __forceinline__ uint32_t i8m_iq2_apply_sign(uint32_t mag, uint32_t s4) {
    uint32_t m = ((s4 * 0x00204081u) & 0x01010101u) * 0xFFu;
    return __vsub4(mag ^ m, m);
}
__device__ __forceinline__ uint32_t i8m_iq4nl_nibs_to_s8(uint32_t q) {
    return i8m_lut16(q, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
}
__device__ __forceinline__ uint32_t i8m_nvfp4_nibs_to_s8(uint32_t q) {
    return i8m_lut16(q, 0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu);
}
__device__ __forceinline__ uint32_t i8m_nvfp4_p16_to_s8(uint32_t p16) {
    uint32_t b4 = (p16 & 0xFu) | (((p16 >> 4) & 0xFu) << 8) | (((p16 >> 8) & 0xFu) << 16) | (((p16 >> 12) & 0xFu) << 24);
    return i8m_nvfp4_nibs_to_s8(b4);
}
__device__ __forceinline__ float i8m_ue4m3_half(uint32_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint32_t e = (x >> 3) & 0xFu, m = x & 7u;
    float r = (e == 0u) ? (float(m) * (1.0f / 512.0f))
                        : __int_as_float((int)((e + 120u) << 23)) * (1.0f + float(m) * 0.125f);
    return r * 0.5f;
}
__device__ __forceinline__ void i8m_shfl_pair(float v, int t, float& v0, float& v1) {
    v0 = __shfl_sync(0xFFFFFFFFu, v, ((t * 2) << 2) | t);
    v1 = __shfl_sync(0xFFFFFFFFu, v, ((t * 2 + 1) << 2) | t);
}

/* Load up to 16 arbitrary `ActQ8` rows indexed by `perm[tile_off + r]`. */
__device__ __forceinline__ void i8m_ld_act_rows(
    const uint8_t* __restrict__ act, const uint32_t* __restrict__ perm,
    int tile_off, int tile_cnt, int K, int kg, int grp, int t, int top_k, int x_per_pair,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& da0, float& da1, int32_t& sa0, int32_t& sa1
) {
    const int k_blks = K >> 5;
    if (grp < tile_cnt) {
        int pair = (int)perm[tile_off + grp];
        int ar = x_per_pair ? pair : (pair / top_k);
        const uint8_t* bp = act + ((size_t)ar * k_blks + kg) * 40;
        da0 = *reinterpret_cast<const float*>(bp);
        sa0 = *reinterpret_cast<const int32_t*>(bp + 4);
        a0  = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        a2  = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
    } else { da0 = 0.0f; sa0 = 0; a0 = 0; a2 = 0; }
    if (grp + 8 < tile_cnt) {
        int pair = (int)perm[tile_off + grp + 8];
        int ar = x_per_pair ? pair : (pair / top_k);
        const uint8_t* bp = act + ((size_t)ar * k_blks + kg) * 40;
        da1 = *reinterpret_cast<const float*>(bp);
        sa1 = *reinterpret_cast<const int32_t*>(bp + 4);
        a1  = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        a3  = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
    } else { da1 = 0.0f; sa1 = 0; a1 = 0; a3 = 0; }
}

/*
 * Fast single-CTA counting-sort into `BM=16` expert tiles (`n_experts <= 512`).
 *   tiles[t] = (eid, start_in_perm, count, 0)
 *   tmeta[0] = total_tiles
 */
extern "C" __global__ __launch_bounds__(256) void tllm_i8_moe_sort(
    uint32_t* __restrict__ perm,
    uint4* __restrict__ tiles,
    uint32_t* __restrict__ tmeta,
    const uint32_t* __restrict__ eids,
    int n_experts, int n_pairs, int tile_m
) {
    __shared__ uint32_t cnt[512];
    __shared__ uint32_t off[512];
    __shared__ uint32_t cur[512];
    __shared__ uint32_t tbase[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < n_experts; e += 256) cnt[e] = 0;
    __syncthreads();
    for (int p = tid; p < n_pairs; p += 256) {
        uint32_t e = eids[p];
        if (e < (uint32_t)n_experts) atomicAdd(&cnt[e], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t po = 0, to = 0;
        for (int e = 0; e < n_experts; ++e) {
            uint32_t c = cnt[e];
            off[e] = po; cur[e] = po; tbase[e] = to;
            po += c;
            to += (c + (uint32_t)tile_m - 1u) / (uint32_t)tile_m;
        }
        tmeta[0] = to;
    }
    __syncthreads();
    for (int p = tid; p < n_pairs; p += 256) {
        uint32_t e = eids[p];
        if (e < (uint32_t)n_experts) {
            uint32_t pos = atomicAdd(&cur[e], 1u);
            perm[pos] = (uint32_t)p;
        }
    }
    for (int e = tid; e < n_experts; e += 256) {
        uint32_t c = cnt[e], po = off[e], tb = tbase[e];
        uint32_t nt = (c + (uint32_t)tile_m - 1u) / (uint32_t)tile_m;
        for (uint32_t i = 0; i < nt; ++i) {
            uint32_t s = i * (uint32_t)tile_m;
            uint32_t mc = min((uint32_t)tile_m, c - s);
            tiles[tb + i] = make_uint4((uint32_t)e, po + s, mc, 0u);
        }
    }
}

template <bool ACCUM_OUT>
__device__ __forceinline__ void i8m_epilogue(
    float* __restrict__ out, const uint32_t* __restrict__ perm, const float* __restrict__ weights,
    float acc[8][4], int warp, int grp, int t, int t_off, int t_cnt, int n0, int N_real, int top_k
) {
    if (warp > 0) {
        float* wp = i8m_sr + (warp - 1) * 1024;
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
        auto emit = [&](int r_loc, int c0, float v0, float v1) {
            if (r_loc >= t_cnt) return;
            int pair = (int)perm[t_off + r_loc];
            int orow = ACCUM_OUT ? (pair / top_k) : pair;
            float rw = weights ? weights[pair] : 1.0f;
            int col0 = n0 + c0;
            if (ACCUM_OUT) {
                if (col0 < N_real)     atomicAdd(&out[(size_t)orow * N_real + col0],     v0 * rw);
                if (col0 + 1 < N_real) atomicAdd(&out[(size_t)orow * N_real + col0 + 1], v1 * rw);
            } else {
                if (col0 < N_real)     out[(size_t)orow * N_real + col0]     = v0 * rw;
                if (col0 + 1 < N_real) out[(size_t)orow * N_real + col0 + 1] = v1 * rw;
            }
        };
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c0 = j * 8 + t * 2;
            float s0 = acc[j][0], s1 = acc[j][1], s2 = acc[j][2], s3 = acc[j][3];
            #pragma unroll
            for (int w = 0; w < 3; ++w) {
                float* wp = i8m_sr + w * 1024;
                s0 += wp[grp * 64 + c0];
                s1 += wp[grp * 64 + c0 + 1];
                s2 += wp[(grp + 8) * 64 + c0];
                s3 += wp[(grp + 8) * 64 + c0 + 1];
            }
            emit(grp,     c0, s0, s1);
            emit(grp + 8, c0, s2, s3);
        }
    }
}

/* Kind: 0=Q8_0, 1=Q4_K, 2=IQ3_S, 3=IQ3_XXS, 4=IQ4_XS, 5=IQ2_XXS_Q4, 6=IQ2_Q4, 7=Q2_K, 8=Q3_K, 9=IQ1_S, 10=IQ1_M, 11=Q2_0, 12=NVFP4, 13=Q5_0, 14=Q1_0, 15=Q5_K, 16=Q6_K, 17=Q4_0, 18=IQ4_NL, 19=MXFP4 */
template <int KIND, bool ACCUM_OUT>
__device__ __forceinline__ void i8m_grp_impl(
    float* __restrict__ out,
    const uint8_t* __restrict__ act,
    const uint4* __restrict__ tiles,
    const uint32_t* __restrict__ tmeta,
    const uint32_t* __restrict__ perm,
    const uint64_t* __restrict__ p0_ptrs,
    const uint64_t* __restrict__ p1_ptrs,
    const uint64_t* __restrict__ p2_ptrs,
    const float* __restrict__ weights,
    int K, int N_real, int top_k, int x_per_pair
) {
    const int tid_tile = blockIdx.y;
    if (tid_tile >= (int)tmeta[0]) return;
    const uint4 tinfo = tiles[tid_tile];
    const uint32_t eid = tinfo.x;
    const int t_off = (int)tinfo.y;
    const int t_cnt = (int)tinfo.z;

    const void* vp0 = reinterpret_cast<const void*>(p0_ptrs[eid]);
    const void* vp1 = reinterpret_cast<const void*>(p1_ptrs[eid]);
    if (!vp0 || !vp1) return; /* Cold expert not resident — desktop arena handles it. */
    const void* vp2 = p2_ptrs ? reinterpret_cast<const void*>(p2_ptrs[eid]) : nullptr;

    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    float acc[8][4] = {};

    if constexpr (KIND == 0) {
        const uint4* Q = static_cast<const uint4*>(vp0) + nb * 128 + lane;
        const uint4* S = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 128, s_step = (size_t)n_blks * 8;
        for (int kg = warp; kg < k_grps; kg += 4) {
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 q0 = i8m_ld_cs_u4(qp), q1 = i8m_ld_cs_u4(qp + 32), q2 = i8m_ld_cs_u4(qp + 64), q3 = i8m_ld_cs_u4(qp + 96);
            uint4 sv = i8m_ld_cs_u4(S + (size_t)kg * s_step);
            const half* sh = reinterpret_cast<const half*>(&sv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            const uint32_t b[8][2] = {{q0.x,q0.y},{q0.z,q0.w},{q1.x,q1.y},{q1.z,q1.w},{q2.x,q2.y},{q2.z,q2.w},{q3.x,q3.y},{q3.z,q3.w}};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k32_s8s8(d0,d1,d2,d3, a0,a1,a2,a3, b[j][0],b[j][1]);
                float sw0, sw1; i8m_shfl_pair(__half2float(sh[j]), t, sw0, sw1);
                acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
                acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
                acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
                acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
            }
        }
    } else if constexpr (KIND == 1) {
        const uint4* Q  = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint4* SM = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const uint4* DD = static_cast<const uint4*>(vp2) + nb * 16 + grp * 2;
        const size_t q_step = (size_t)n_blks * 64, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
        int prev_sb = -1; half dh[8], mh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) {
                prev_sb = sb;
                uint4 dv = i8m_ld_ca_u4(DD + (size_t)sb * dd_step);
                uint4 mv = i8m_ld_ca_u4(DD + (size_t)sb * dd_step + 1);
                memcpy(dh, &dv, 16); memcpy(mh, &mv, 16);
            }
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint4 smv = i8m_ld_cs_u4(SM + (size_t)kg * sm_step);
            const uint8_t* su = reinterpret_cast<const uint8_t*>(&smv);
            const uint8_t* mu = su + 8;
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j];
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k32_s8u8(d0,d1,d2,d3, a0,a1,a2,a3, u & 0x0F0F0F0Fu, (u >> 4) & 0x0F0F0F0Fu);
                float sw0, sw1, mn0, mn1;
                i8m_shfl_pair(__half2float(dh[j]) * float(su[j]), t, sw0, sw1);
                i8m_shfl_pair(__half2float(mh[j]) * float(mu[j]), t, mn0, mn1);
                acc[j][0] = fmaf(fmaf(float(d0), sw0, -float(sa0) * mn0), da0, acc[j][0]);
                acc[j][1] = fmaf(fmaf(float(d1), sw1, -float(sa0) * mn1), da0, acc[j][1]);
                acc[j][2] = fmaf(fmaf(float(d2), sw0, -float(sa1) * mn0), da1, acc[j][2]);
                acc[j][3] = fmaf(fmaf(float(d3), sw1, -float(sa1) * mn1), da1, acc[j][3]);
            }
        }
    } else if constexpr (KIND == 5) {
        /* IQ2_XXS (3.3125 bpw, 3-plane: p0 = MAG|SGN, p1 = SC, p2 = D) */
        const uint4* MAG = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint2* SGN = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
        const uint2* SC  = static_cast<const uint2*>(vp1) + nb * 8 + grp;
        const uint4* D   = static_cast<const uint4*>(vp2) + nb * 8 + grp;
        const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
        int prev_sb = -1; half dh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
            uint4 mv  = i8m_ld_cs_u4(MAG + (size_t)kg * m_step);
            uint2 sgv = i8m_ld_cs_u2(SGN + (size_t)kg * m_step);
            uint2 sv  = i8m_ld_cs_u2(SC  + (size_t)kg * sc_step);
            const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
            const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
            const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&sv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = mw[j], sgb = swb[j];
                uint32_t b0 = i8m_iq2_apply_sign(__byte_perm(0x002B1908u, 0u, q16 & 0x3333u), sgb & 0xFu);
                uint32_t b1 = i8m_iq2_apply_sign(__byte_perm(0x002B1908u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k32_s8s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                float sw0, sw1; i8m_shfl_pair(__half2float(dh[j]) * float(1u + 2u * (scb[j] & 0xFu)), t, sw0, sw1);
                acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
                acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
                acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
                acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
            }
        }
    } else if constexpr (KIND == 6 || KIND == 10) {
        /* IQ2_XS / IQ2_S (KIND 6) & IQ1_M (KIND 10): 3.3125 bpw, 3-plane p0=MAG|SGN, p1=SC (per-16), p2=D */
        constexpr uint32_t MAG_LUT = (KIND == 10) ? 0x00090701u : 0x002B1908u;
        const uint4* MAG = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint2* SGN = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
        const uint2* SC  = static_cast<const uint2*>(vp1) + nb * 8 + grp;
        const uint4* D   = static_cast<const uint4*>(vp2) + nb * 8 + grp;
        const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
        int prev_sb = -1; float d0_sb[8], d1_sb[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) {
                prev_sb = sb;
                uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * d_step);
                const half* dh = reinterpret_cast<const half*>(&dv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) i8m_shfl_pair(__half2float(dh[j]), t, d0_sb[j], d1_sb[j]);
            }
            uint4 mv  = i8m_ld_cs_u4(MAG + (size_t)kg * m_step);
            uint2 sgv = i8m_ld_cs_u2(SGN + (size_t)kg * m_step);
            uint2 sv  = i8m_ld_cs_u2(SC  + (size_t)kg * sc_step);
            const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
            const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
            const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&sv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = mw[j], sgb = swb[j], scp = scb[j];
                uint32_t b0 = i8m_iq2_apply_sign(__byte_perm(MAG_LUT, 0u, q16 & 0x3333u), sgb & 0xFu);
                uint32_t b1 = i8m_iq2_apply_sign(__byte_perm(MAG_LUT, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
                int32_t l0=0,l1=0,l2=0,l3=0,h0=0,h1=0,h2=0,h3=0;
                i8m_mma_k16_s8s8(l0,l1,l2,l3, a0,a1, b0);
                i8m_mma_k16_s8s8(h0,h1,h2,h3, a2,a3, b1);
                uint32_t sc_me = (1u + 2u * (scp & 0xFu)) | ((1u + 2u * (scp >> 4)) << 8);
                uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
                uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
                int32_t slo0=(int32_t)(p0&0xFFu), shi0=(int32_t)(p0>>8);
                int32_t slo1=(int32_t)(p1&0xFFu), shi1=(int32_t)(p1>>8);
                acc[j][0] = fmaf(float(l0*slo0 + h0*shi0), da0*d0_sb[j], acc[j][0]);
                acc[j][1] = fmaf(float(l1*slo1 + h1*shi1), da0*d1_sb[j], acc[j][1]);
                acc[j][2] = fmaf(float(l2*slo0 + h2*shi0), da1*d0_sb[j], acc[j][2]);
                acc[j][3] = fmaf(float(l3*slo1 + h3*shi1), da1*d1_sb[j], acc[j][3]);
            }
        }
    } else if constexpr (KIND == 7) {
        /* Q2_K (2.625 bpw = 1.000x exact raw GGUF bytes!) */
        const uint4* Q  = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint4* SM = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const uint4* DD = static_cast<const uint4*>(vp2) + nb * 16 + grp * 2;
        const size_t q_step = (size_t)n_blks * 32, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
        int prev_sb = -1; half dh[8], mh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) {
                prev_sb = sb;
                uint4 dv = i8m_ld_ca_u4(DD + (size_t)sb * dd_step);
                uint4 mv = i8m_ld_ca_u4(DD + (size_t)sb * dd_step + 1);
                memcpy(dh, &dv, 16); memcpy(mh, &mv, 16);
            }
            uint4 qv = i8m_ld_cs_u4(Q + (size_t)kg * q_step);
            uint4 sv = i8m_ld_cs_u4(SM + (size_t)kg * sm_step);
            const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
            const uint8_t* smb = reinterpret_cast<const uint8_t*>(&sv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            int32_t sl_a0 = i8m_quad_sum(a0), sl_a1 = i8m_quad_sum(a1);
            int32_t sh_a0 = i8m_quad_sum(a2), sh_a1 = i8m_quad_sum(a3);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = qw[j], sm_lo = smb[j * 2], sm_hi = smb[j * 2 + 1];
                int32_t l0=0,l1=0,l2=0,l3=0,h0=0,h1=0,h2=0,h3=0;
                i8m_mma_k16_s8u8(l0,l1,l2,l3, a0,a1, i8m_q2_u8(q16));
                i8m_mma_k16_s8u8(h0,h1,h2,h3, a2,a3, i8m_q2_u8(q16 >> 8));
                float dj = __half2float(dh[j]), mj = __half2float(mh[j]);
                float dlo0,dlo1,dhi0,dhi1,mlo0,mlo1,mhi0,mhi1;
                i8m_shfl_pair(dj * float(sm_lo & 0xFu), t, dlo0, dlo1);
                i8m_shfl_pair(dj * float(sm_hi & 0xFu), t, dhi0, dhi1);
                i8m_shfl_pair(mj * float(sm_lo >> 4),   t, mlo0, mlo1);
                i8m_shfl_pair(mj * float(sm_hi >> 4),   t, mhi0, mhi1);
                acc[j][0] = fmaf(fmaf(float(l0), dlo0, float(h0)*dhi0) - (float(sl_a0)*mlo0 + float(sh_a0)*mhi0), da0, acc[j][0]);
                acc[j][1] = fmaf(fmaf(float(l1), dlo1, float(h1)*dhi1) - (float(sl_a0)*mlo1 + float(sh_a0)*mhi1), da0, acc[j][1]);
                acc[j][2] = fmaf(fmaf(float(l2), dlo0, float(h2)*dhi0) - (float(sl_a1)*mlo0 + float(sh_a1)*mhi0), da1, acc[j][2]);
                acc[j][3] = fmaf(fmaf(float(l3), dlo1, float(h3)*dhi1) - (float(sl_a1)*mlo1 + float(sh_a1)*mhi1), da1, acc[j][3]);
            }
        }
    } else if constexpr (KIND == 8) {
        /* Q3_K (3.5625 bpw = 1.036x raw GGUF bytes!) */
        const uint4* Q2  = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint2* HM  = static_cast<const uint2*>(vp1) + nb * 32 + lane;
        const uint4* SCD = static_cast<const uint4*>(vp2);
        const uint4* SC  = SCD + nb * 8 + grp;
        const uint4* D   = SCD + (size_t)k_grps * n_blks * 8 + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8;
        int prev_sb = -1; float d0_sb[8], d1_sb[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) {
                prev_sb = sb;
                uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * sc_step);
                const half* dh = reinterpret_cast<const half*>(&dv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) i8m_shfl_pair(__half2float(dh[j]), t, d0_sb[j], d1_sb[j]);
            }
            uint4 qv = i8m_ld_cs_u4(Q2 + (size_t)kg * q_step);
            uint2 hv = i8m_ld_cs_u2(HM + (size_t)kg * q_step);
            uint4 sv = i8m_ld_cs_u4(SC + (size_t)kg * sc_step);
            const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
            const uint8_t* hmb = reinterpret_cast<const uint8_t*>(&hv);
            const int8_t* scb = reinterpret_cast<const int8_t*>(&sv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = qw[j], hm8 = hmb[j];
                int32_t l0=0,l1=0,l2=0,l3=0,h0=0,h1=0,h2=0,h3=0;
                i8m_mma_k16_s8s8(l0,l1,l2,l3, a0,a1, i8m_q3_s8(q16, hm8 & 0xFu));
                i8m_mma_k16_s8s8(h0,h1,h2,h3, a2,a3, i8m_q3_s8(q16 >> 8, hm8 >> 4));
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
    } else if constexpr (KIND == 9) {
        /* IQ1_S (3.3125 bpw, 3-plane: p0 = MAG|SGN, p1 = SC, p2 = D) */
        const uint4* MAG = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint2* SGN = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
        const uint2* SC  = static_cast<const uint2*>(vp1) + nb * 8 + grp;
        const uint4* D   = static_cast<const uint4*>(vp2) + nb * 8 + grp;
        const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
        int prev_sb = -1; half dh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
            uint4 mv  = i8m_ld_cs_u4(MAG + (size_t)kg * m_step);
            uint2 sgv = i8m_ld_cs_u2(SGN + (size_t)kg * m_step);
            uint2 sv  = i8m_ld_cs_u2(SC  + (size_t)kg * sc_step);
            const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
            const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
            const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&sv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = mw[j], sgb = swb[j];
                uint32_t b0 = i8m_iq2_apply_sign(__byte_perm(0x00090701u, 0u, q16 & 0x3333u), sgb & 0xFu);
                uint32_t b1 = i8m_iq2_apply_sign(__byte_perm(0x00090701u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k32_s8s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                float sw0, sw1; i8m_shfl_pair(__half2float(dh[j]) * float(1u + 2u * (scb[j] & 0xFu)), t, sw0, sw1);
                acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
                acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
                acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
                acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
            }
        }
    } else if constexpr (KIND == 11) {
        /* Q2_0 (2.250 bpw = 1.000x exact raw GGUF bytes: p0 = Q, p1 = D [K/64, N/64, 8] uint4) */
        const uint4* Q = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint4* D = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
        for (int kg = warp; kg < k_grps; kg += 4) {
            uint4 qv = i8m_ld_cs_u4(Q + (size_t)kg * q_step);
            uint4 dv = i8m_ld_ca_u4(D + (size_t)(kg >> 1) * d_step);
            const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
            const half* dh = reinterpret_cast<const half*>(&dv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = qw[j];
                uint32_t b0 = __byte_perm(0x020100FFu, 0u, q16 & 0x3333u);
                uint32_t b1 = __byte_perm(0x020100FFu, 0u, (q16 >> 2) & 0x3333u);
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k32_s8s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                float sw0, sw1; i8m_shfl_pair(__half2float(dh[j]), t, sw0, sw1);
                acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
                acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
                acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
                acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
            }
        }
    } else if constexpr (KIND == 12) {
        /* NVFP4 (4.50 bpw = 1.000x exact raw VRAM: p0 = Q, p1 = SC [K/32, N/64, 8] uint4, p2 = nullptr) */
        const uint4* Q  = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint4* SC = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8;
        for (int kg = warp; kg < k_grps; kg += 4) {
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint4 sv = i8m_ld_cs_u4(SC + (size_t)kg * sc_step);
            const uint8_t* scb = reinterpret_cast<const uint8_t*>(&sv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j];
                int32_t l0=0,l1=0,l2=0,l3=0,h0=0,h1=0,h2=0,h3=0;
                i8m_mma_k16_s8s8(l0,l1,l2,l3, a0,a1, i8m_nvfp4_p16_to_s8(u));
                i8m_mma_k16_s8s8(h0,h1,h2,h3, a2,a3, i8m_nvfp4_p16_to_s8(u >> 16));
                float sl0, sl1, sh0, sh1;
                i8m_shfl_pair(i8m_ue4m3_half(scb[j * 2]),     t, sl0, sl1);
                i8m_shfl_pair(i8m_ue4m3_half(scb[j * 2 + 1]), t, sh0, sh1);
                acc[j][0] = fmaf(fmaf(float(l0), sl0, float(h0) * sh0), da0, acc[j][0]);
                acc[j][1] = fmaf(fmaf(float(l1), sl1, float(h1) * sh1), da0, acc[j][1]);
                acc[j][2] = fmaf(fmaf(float(l2), sl0, float(h2) * sh0), da1, acc[j][2]);
                acc[j][3] = fmaf(fmaf(float(l3), sl1, float(h3) * sh1), da1, acc[j][3]);
            }
        }
    } else if constexpr (KIND == 13) {
        /* Q5_0 (5.500 bpw = 1.000x exact raw GGUF VRAM: p0 = Q4|QH, p1 = D [K/32, N/64, 8] uint4, p2 = nullptr) */
        const uint4* Q = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint2* H = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
        const uint4* D = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
        for (int kg = warp; kg < k_grps; kg += 4) {
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint2 hv = i8m_ld_cs_u2(H + (size_t)kg * h_step);
            uint4 dv = i8m_ld_cs_u4(D + (size_t)kg * d_step);
            const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
            const half* dh = reinterpret_cast<const half*>(&dv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], h8 = hb[j];
                uint32_t b0 = i8m_q5_to_s8(u & 0x0F0F0F0Fu, h8 & 0xFu);
                uint32_t b1 = i8m_q5_to_s8((u >> 4) & 0x0F0F0F0Fu, h8 >> 4);
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k32_s8s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                float sw0, sw1; i8m_shfl_pair(__half2float(dh[j]), t, sw0, sw1);
                acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
                acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
                acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
                acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
            }
        }
    } else if constexpr (KIND == 14) {
        /* Q1_0 (1.125 bpw = 1.000x exact raw GGUF bytes: p0 = Q [K/32, N/64, 32] uint2, p1 = D [K/128, N/64, 8] uint4, p2 = nullptr) */
        const uint2* Q = static_cast<const uint2*>(vp0) + nb * 32 + lane;
        const uint4* D = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
        for (int kg = warp; kg < k_grps; kg += 4) {
            uint2 qv = i8m_ld_cs_u2(Q + (size_t)kg * q_step);
            uint4 dv = i8m_ld_ca_u4(D + (size_t)(kg >> 2) * d_step);
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv);
            const half* dh = reinterpret_cast<const half*>(&dv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q8 = qb[j];
                uint32_t b0 = i8m_q1_to_s8(q8 & 0xFu);
                uint32_t b1 = i8m_q1_to_s8(q8 >> 4);
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k32_s8s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                float sw0, sw1; i8m_shfl_pair(__half2float(dh[j]), t, sw0, sw1);
                acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
                acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
                acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
                acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
            }
        }
    } else if constexpr (KIND == 15) {
        /* Q5_K (1.023x raw GGUF: p0 = Q|QH, p1 = SM, p2 = DD) */
        const uint4* Q  = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint2* H  = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
        const uint4* SM = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const uint4* DD = static_cast<const uint4*>(vp2) + nb * 16 + grp * 2;
        const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
        int prev_sb = -1; half dh[8], mh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) {
                prev_sb = sb;
                uint4 dv = i8m_ld_ca_u4(DD + (size_t)sb * dd_step);
                uint4 mv = i8m_ld_ca_u4(DD + (size_t)sb * dd_step + 1);
                memcpy(dh, &dv, 16); memcpy(mh, &mv, 16);
            }
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint2 hv = i8m_ld_cs_u2(H + (size_t)kg * h_step);
            uint4 smv = i8m_ld_cs_u4(SM + (size_t)kg * sm_step);
            const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
            const uint8_t* su = reinterpret_cast<const uint8_t*>(&smv);
            const uint8_t* mu = su + 8;
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], h8 = hb[j];
                uint32_t b0 = (u & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 & 0xFu);
                uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 >> 4);
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k32_s8u8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                float sw0, sw1, mn0, mn1;
                i8m_shfl_pair(__half2float(dh[j]) * float(su[j]), t, sw0, sw1);
                i8m_shfl_pair(__half2float(mh[j]) * float(mu[j]), t, mn0, mn1);
                acc[j][0] = fmaf(fmaf(float(d0), sw0, -float(sa0) * mn0), da0, acc[j][0]);
                acc[j][1] = fmaf(fmaf(float(d1), sw1, -float(sa0) * mn1), da0, acc[j][1]);
                acc[j][2] = fmaf(fmaf(float(d2), sw0, -float(sa1) * mn0), da1, acc[j][2]);
                acc[j][3] = fmaf(fmaf(float(d3), sw1, -float(sa1) * mn1), da1, acc[j][3]);
            }
        }
    } else if constexpr (KIND == 16) {
        /* Q6_K (1.000x raw GGUF: p0 = Q|QH, p1 = SC, p2 = D) */
        const uint4* Q  = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint4* H  = static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64 + nb * 32 + lane;
        const uint4* SC = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const uint4* D  = static_cast<const uint4*>(vp2) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8;
        int prev_sb = -1; half dh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) {
                prev_sb = sb;
                uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * sc_step);
                memcpy(dh, &dv, 16);
            }
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint4 hv = i8m_ld_cs_u4(H + (size_t)kg * h_step);
            uint4 sv = i8m_ld_cs_u4(SC + (size_t)kg * sc_step);
            const uint16_t* hw = reinterpret_cast<const uint16_t*>(&hv);
            const int8_t* scb = reinterpret_cast<const int8_t*>(&sv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], h16 = hw[j];
                int32_t l0=0,l1=0,l2=0,l3=0, h0=0,h1=0,h2=0,h3=0;
                i8m_mma_k16_s8s8(l0,l1,l2,l3, a0,a1, i8m_q6_to_s8(u & 0x0F0F0F0Fu, h16 & 0xFFu));
                i8m_mma_k16_s8s8(h0,h1,h2,h3, a2,a3, i8m_q6_to_s8((u >> 4) & 0x0F0F0F0Fu, h16 >> 8));
                uint32_t sc_me = ((uint32_t)(uint8_t)scb[j * 2]) | (((uint32_t)(uint8_t)scb[j * 2 + 1]) << 8);
                uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
                uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
                int32_t slo0=(int32_t)(int8_t)(p0&0xFFu), shi0=(int32_t)(int8_t)(p0>>8);
                int32_t slo1=(int32_t)(int8_t)(p1&0xFFu), shi1=(int32_t)(int8_t)(p1>>8);
                float d0j, d1j; i8m_shfl_pair(__half2float(dh[j]), t, d0j, d1j);
                acc[j][0] = fmaf(float(l0*slo0 + h0*shi0), da0*d0j, acc[j][0]);
                acc[j][1] = fmaf(float(l1*slo1 + h1*shi1), da0*d1j, acc[j][1]);
                acc[j][2] = fmaf(float(l2*slo0 + h2*shi0), da1*d0j, acc[j][2]);
                acc[j][3] = fmaf(float(l3*slo1 + h3*shi1), da1*d1j, acc[j][3]);
            }
        }
    } else if constexpr (KIND == 17 || KIND == 18 || KIND == 19) {
        /* 17=Q4_0, 18=IQ4_NL, 19=MXFP4 (1.000x raw GGUF: p0 = Q, p1 = S, p2 = nullptr) */
        const uint4* Q = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const size_t q_step = (size_t)n_blks * 64, s_step = (size_t)n_blks * 8;
        for (int kg = warp; kg < k_grps; kg += 4) {
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            half sh[8]; uint8_t sb[8];
            if constexpr (KIND == 19) {
                uint2 sv = i8m_ld_cs_u2(static_cast<const uint2*>(vp1) + nb * 8 + grp + (size_t)kg * s_step);
                memcpy(sb, &sv, 8);
            } else {
                uint4 sv = i8m_ld_cs_u4(static_cast<const uint4*>(vp1) + nb * 8 + grp + (size_t)kg * s_step);
                memcpy(sh, &sv, 16);
            }
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu, b0, b1;
                if constexpr (KIND == 17)      { b0 = __vsub4(lo, 0x08080808u); b1 = __vsub4(hi, 0x08080808u); }
                else if constexpr (KIND == 18) { b0 = i8m_iq4nl_nibs_to_s8(lo); b1 = i8m_iq4nl_nibs_to_s8(hi); }
                else                           { b0 = i8m_nvfp4_nibs_to_s8(lo); b1 = i8m_nvfp4_nibs_to_s8(hi); }
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k32_s8s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                float dj = (KIND == 19) ? i8m_e8m0_half(sb[j]) : __half2float(sh[j]);
                float sw0, sw1; i8m_shfl_pair(dj, t, sw0, sw1);
                acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
                acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
                acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
                acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
            }
        }
    } else {
        const uint4* Q  = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint2* SC = static_cast<const uint2*>(vp1) + nb * 8 + grp;
        const uint4* D  = static_cast<const uint4*>(vp2) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
        int prev_sb = -1; half dh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint2 sv = i8m_ld_cs_u2(SC + (size_t)kg * sc_step);
            const int8_t* sc8 = reinterpret_cast<const int8_t*>(&sv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows(act, perm, t_off, t_cnt, K, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1, sa0, sa1);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu, b0, b1;
                if constexpr (KIND == 2)      { b0 = i8m_iq3s_s8(lo); b1 = i8m_iq3s_s8(hi); }
                else if constexpr (KIND == 3) { b0 = i8m_lut16(lo, 0xDCD4CCC2u,0xFCF4ECE4u,0x1C140C04u,0x3E342C24u); b1 = i8m_lut16(hi, 0xDCD4CCC2u,0xFCF4ECE4u,0x1C140C04u,0x3E342C24u); }
                else if constexpr (KIND == 4) { b0 = i8m_lut16(lo, 0xBFAD9881u,0xF6EADDCFu,0x26190D01u,0x71594535u); b1 = i8m_lut16(hi, 0xBFAD9881u,0xF6EADDCFu,0x26190D01u,0x71594535u); }
                else                          { b0 = i8m_iq2_q4_s8(u); b1 = i8m_iq2_q4_s8(u >> 16); }
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k32_s8s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                float sw0, sw1; i8m_shfl_pair(__half2float(dh[j]) * float(sc8[j]), t, sw0, sw1);
                acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
                acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
                acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
                acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
            }
        }
    }
    i8m_epilogue<ACCUM_OUT>(out, perm, weights, acc, warp, grp, t, t_off, t_cnt, n0, N_real, top_k);
}

#define DECL_I8_MOE(name, K, ACC) \
extern "C" __global__ __launch_bounds__(128, 5) void name( \
    float* o, const uint8_t* a, const uint4* ti, const uint32_t* tm, const uint32_t* pe, \
    const uint64_t* p0, const uint64_t* p1, const uint64_t* p2, const float* w, \
    int KK, int N, int tk, int xpp \
) { i8m_grp_impl<K, ACC>(o, a, ti, tm, pe, p0, p1, p2, w, KK, N, tk, xpp); }

DECL_I8_MOE(tllm_i8_moe_q8_0,     0, false)
DECL_I8_MOE(tllm_i8_moe_q8_0_acc, 0, true)
DECL_I8_MOE(tllm_i8_moe_q4k,      1, false)
DECL_I8_MOE(tllm_i8_moe_q4k_acc,  1, true)
DECL_I8_MOE(tllm_i8_moe_iq3s,     2, false)
DECL_I8_MOE(tllm_i8_moe_iq3s_acc, 2, true)
DECL_I8_MOE(tllm_i8_moe_iq3xxs,     3, false)
DECL_I8_MOE(tllm_i8_moe_iq3xxs_acc, 3, true)
DECL_I8_MOE(tllm_i8_moe_iq4xs,     4, false)
DECL_I8_MOE(tllm_i8_moe_iq4xs_acc, 4, true)
DECL_I8_MOE(tllm_i8_moe_iq2xxs,     5, false)
DECL_I8_MOE(tllm_i8_moe_iq2xxs_acc, 5, true)
DECL_I8_MOE(tllm_i8_moe_iq2,     6, false)
DECL_I8_MOE(tllm_i8_moe_iq2_acc, 6, true)
DECL_I8_MOE(tllm_i8_moe_q2k,     7, false)
DECL_I8_MOE(tllm_i8_moe_q2k_acc, 7, true)
DECL_I8_MOE(tllm_i8_moe_q3k,     8, false)
DECL_I8_MOE(tllm_i8_moe_q3k_acc, 8, true)
DECL_I8_MOE(tllm_i8_moe_iq1s,     9, false)
DECL_I8_MOE(tllm_i8_moe_iq1s_acc, 9, true)
DECL_I8_MOE(tllm_i8_moe_iq1m,     10, false)
DECL_I8_MOE(tllm_i8_moe_iq1m_acc, 10, true)
DECL_I8_MOE(tllm_i8_moe_q2_0,     11, false)
DECL_I8_MOE(tllm_i8_moe_q2_0_acc, 11, true)
DECL_I8_MOE(tllm_i8_moe_nvfp4,     12, false)
DECL_I8_MOE(tllm_i8_moe_nvfp4_acc, 12, true)
DECL_I8_MOE(tllm_i8_moe_q5_0,      13, false)
DECL_I8_MOE(tllm_i8_moe_q5_0_acc,  13, true)
DECL_I8_MOE(tllm_i8_moe_q1_0,      14, false)
DECL_I8_MOE(tllm_i8_moe_q1_0_acc,  14, true)
DECL_I8_MOE(tllm_i8_moe_q5k,       15, false)
DECL_I8_MOE(tllm_i8_moe_q5k_acc,   15, true)
DECL_I8_MOE(tllm_i8_moe_q6k,       16, false)
DECL_I8_MOE(tllm_i8_moe_q6k_acc,   16, true)
DECL_I8_MOE(tllm_i8_moe_q4_0,      17, false)
DECL_I8_MOE(tllm_i8_moe_q4_0_acc,  17, true)
DECL_I8_MOE(tllm_i8_moe_iq4nl,     18, false)
DECL_I8_MOE(tllm_i8_moe_iq4nl_acc, 18, true)
DECL_I8_MOE(tllm_i8_moe_mxfp4,     19, false)
DECL_I8_MOE(tllm_i8_moe_mxfp4_acc, 19, true)


/* ============================================================================================
 * TLLM-INT8 Zero-Sort, Zero-Atomic `M=1` `dp4a` MoE Decode Suite (reuses EXACT `(p0,p1,p2)`!)
 *   - Eliminates `tllm_i8_moe_sort` (40-52 launches/tok saved!) and `memset_zeros` on gate/up.
 *   - Eliminates 15/16 wasted Tensor-Core MMA rows at `M=1` -> hits `dp4a` peak at `occ=8`!
 *   - Cold-expert null-ptr skip (`if (!vp0 || !vp1) return;`) matches grouped kernels.
 *   - `grid_dim = (ceil(N_real/64), top_k, 1)`, `block_dim = (128, 1, 1)`, `smem = 3*64*4`.
 * ============================================================================================ */
__device__ __forceinline__ int32_t i8m_dp4a_s8s8(uint32_t ws, uint32_t as, int32_t c) {
    int32_t d;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(ws), "r"(as), "r"(c));
    return d;
}
__device__ __forceinline__ int32_t i8m_dp4a_u8s8(uint32_t wu, uint32_t as, int32_t c) {
    int32_t d;
    asm volatile("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(wu), "r"(as), "r"(c));
    return d;
}

template <int KIND, bool ACCUM_OUT>
__device__ __forceinline__ void i8m_m1_impl(
    float* __restrict__ out,
    const uint8_t* __restrict__ act,
    const uint32_t* __restrict__ eids,
    const uint64_t* __restrict__ p0_ptrs,
    const uint64_t* __restrict__ p1_ptrs,
    const uint64_t* __restrict__ p2_ptrs,
    const float* __restrict__ weights,
    int K, int N_real, int x_per_pair
) {
    const int slot = blockIdx.y;
    const uint32_t eid = eids[slot];
    const void* vp0 = reinterpret_cast<const void*>(p0_ptrs[eid]);
    const void* vp1 = reinterpret_cast<const void*>(p1_ptrs[eid]);
    if (!vp0 || !vp1) return;
    const void* vp2 = p2_ptrs ? reinterpret_cast<const void*>(p2_ptrs[eid]) : nullptr;

    const int nb = blockIdx.x, n_blks = (N_real + 63) >> 6, k_grps = K >> 5, n0 = nb << 6;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const uint8_t* act_row = act + (x_per_pair ? ((size_t)slot * k_grps * 40) : 0);
    float acc[8] = {};

    if constexpr (KIND == 0) {
        const uint4* Q = static_cast<const uint4*>(vp0) + nb * 128 + lane;
        const uint4* S = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 128, s_step = (size_t)n_blks * 8;
        for (int kg = warp; kg < k_grps; kg += 4) {
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 q0 = i8m_ld_cs_u4(qp), q1 = i8m_ld_cs_u4(qp + 32), q2 = i8m_ld_cs_u4(qp + 64), q3 = i8m_ld_cs_u4(qp + 96);
            uint4 sv = i8m_ld_cs_u4(S + (size_t)kg * s_step);
            const half* sh = reinterpret_cast<const half*>(&sv);
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            const uint32_t b[8][2] = {{q0.x,q0.y},{q0.z,q0.w},{q1.x,q1.y},{q1.z,q1.w},{q2.x,q2.y},{q2.z,q2.w},{q3.x,q3.y},{q3.z,q3.w}};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int32_t d = i8m_dp4a_s8s8(b[j][1], a2, i8m_dp4a_s8s8(b[j][0], a0, 0));
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2); d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (t == 0) acc[j] = fmaf(float(d), da * __half2float(sh[j]), acc[j]);
            }
        }
    } else if constexpr (KIND == 1) {
        const uint4* Q  = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint4* SM = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const uint4* DD = static_cast<const uint4*>(vp2) + nb * 16 + grp * 2;
        const size_t q_step = (size_t)n_blks * 64, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
        int prev_sb = -1; half dh[8], mh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) {
                prev_sb = sb;
                uint4 dv = i8m_ld_ca_u4(DD + (size_t)sb * dd_step);
                uint4 mv = i8m_ld_ca_u4(DD + (size_t)sb * dd_step + 1);
                memcpy(dh, &dv, 16); memcpy(mh, &mv, 16);
            }
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint4 smv = i8m_ld_cs_u4(SM + (size_t)kg * sm_step);
            const uint8_t* su = reinterpret_cast<const uint8_t*>(&smv);
            const uint8_t* mu = su + 8;
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            int32_t sa = *reinterpret_cast<const int32_t*>(bp + 4);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j];
                int32_t d = i8m_dp4a_u8s8((u >> 4) & 0x0F0F0F0Fu, a2, i8m_dp4a_u8s8(u & 0x0F0F0F0Fu, a0, 0));
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2); d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (t == 0) {
                    float sw = __half2float(dh[j]) * float(su[j]);
                    float mn = __half2float(mh[j]) * float(mu[j]);
                    acc[j] = fmaf(fmaf(float(d), sw, -float(sa) * mn), da, acc[j]);
                }
            }
        }
    } else if constexpr (KIND == 5) {
        /* IQ2_XXS (3.3125 bpw, 3-plane: p0 = MAG|SGN, p1 = SC, p2 = D) */
        const uint4* MAG = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint2* SGN = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
        const uint2* SC  = static_cast<const uint2*>(vp1) + nb * 8 + grp;
        const uint4* D   = static_cast<const uint4*>(vp2) + nb * 8 + grp;
        const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
        int prev_sb = -1; half dh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
            uint4 mv  = i8m_ld_cs_u4(MAG + (size_t)kg * m_step);
            uint2 sgv = i8m_ld_cs_u2(SGN + (size_t)kg * m_step);
            uint2 sv  = i8m_ld_cs_u2(SC  + (size_t)kg * sc_step);
            const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
            const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
            const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&sv);
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = mw[j], sgb = swb[j];
                uint32_t b0 = i8m_iq2_apply_sign(__byte_perm(0x002B1908u, 0u, q16 & 0x3333u), sgb & 0xFu);
                uint32_t b1 = i8m_iq2_apply_sign(__byte_perm(0x002B1908u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
                int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2); d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (t == 0) acc[j] = fmaf(float(d), da * __half2float(dh[j]) * float(1u + 2u * (scb[j] & 0xFu)), acc[j]);
            }
        }
    } else if constexpr (KIND == 6 || KIND == 10) {
        /* IQ2_XS / IQ2_S (KIND 6) & IQ1_M (KIND 10): 3.3125 bpw, 3-plane p0=MAG|SGN, p1=SC (per-16), p2=D */
        constexpr uint32_t MAG_LUT = (KIND == 10) ? 0x00090701u : 0x002B1908u;
        const uint4* MAG = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint2* SGN = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
        const uint2* SC  = static_cast<const uint2*>(vp1) + nb * 8 + grp;
        const uint4* D   = static_cast<const uint4*>(vp2) + nb * 8 + grp;
        const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
        int prev_sb = -1; half dh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
            uint4 mv  = i8m_ld_cs_u4(MAG + (size_t)kg * m_step);
            uint2 sgv = i8m_ld_cs_u2(SGN + (size_t)kg * m_step);
            uint2 sv  = i8m_ld_cs_u2(SC  + (size_t)kg * sc_step);
            const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
            const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
            const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&sv);
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = mw[j], sgb = swb[j], scp = scb[j];
                uint32_t b0 = i8m_iq2_apply_sign(__byte_perm(MAG_LUT, 0u, q16 & 0x3333u), sgb & 0xFu);
                uint32_t b1 = i8m_iq2_apply_sign(__byte_perm(MAG_LUT, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
                int32_t dl = i8m_dp4a_s8s8(b0, a0, 0);
                int32_t dh_i = i8m_dp4a_s8s8(b1, a2, 0);
                dl += __shfl_down_sync(0xFFFFFFFFu, dl, 2); dl += __shfl_down_sync(0xFFFFFFFFu, dl, 1);
                dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 2); dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 1);
                if (t == 0) {
                    int32_t slo = (int32_t)(1u + 2u * (scp & 0xFu)), shi = (int32_t)(1u + 2u * (scp >> 4));
                    acc[j] = fmaf(float(dl * slo + dh_i * shi), da * __half2float(dh[j]), acc[j]);
                }
            }
        }
    } else if constexpr (KIND == 7) {
        const uint4* Q  = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint4* SM = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const uint4* DD = static_cast<const uint4*>(vp2) + nb * 16 + grp * 2;
        const size_t q_step = (size_t)n_blks * 32, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
        int prev_sb = -1; half dh[8], mh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) {
                prev_sb = sb;
                uint4 dv = i8m_ld_ca_u4(DD + (size_t)sb * dd_step);
                uint4 mv = i8m_ld_ca_u4(DD + (size_t)sb * dd_step + 1);
                memcpy(dh, &dv, 16); memcpy(mh, &mv, 16);
            }
            uint4 qv = i8m_ld_cs_u4(Q + (size_t)kg * q_step);
            uint4 sv = i8m_ld_cs_u4(SM + (size_t)kg * sm_step);
            const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
            const uint8_t* smb = reinterpret_cast<const uint8_t*>(&sv);
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            int32_t sl = i8m_quad_sum(a0), sh_s = i8m_quad_sum(a2);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = qw[j], sm_lo = smb[j * 2], sm_hi = smb[j * 2 + 1];
                int32_t dl = i8m_dp4a_u8s8(i8m_q2_u8(q16), a0, 0);
                int32_t dh_i = i8m_dp4a_u8s8(i8m_q2_u8(q16 >> 8), a2, 0);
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
    } else if constexpr (KIND == 8) {
        const uint4* Q2  = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint2* HM  = static_cast<const uint2*>(vp1) + nb * 32 + lane;
        const uint4* SCD = static_cast<const uint4*>(vp2);
        const uint4* SC  = SCD + nb * 8 + grp;
        const uint4* D   = SCD + (size_t)k_grps * n_blks * 8 + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8;
        int prev_sb = -1; half dh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * sc_step); memcpy(dh, &dv, 16); }
            uint4 qv = i8m_ld_cs_u4(Q2 + (size_t)kg * q_step);
            uint2 hv = i8m_ld_cs_u2(HM + (size_t)kg * q_step);
            uint4 sv = i8m_ld_cs_u4(SC + (size_t)kg * sc_step);
            const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
            const uint8_t* hmb = reinterpret_cast<const uint8_t*>(&hv);
            const int8_t* scb = reinterpret_cast<const int8_t*>(&sv);
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = qw[j], hm8 = hmb[j];
                int32_t dl = i8m_dp4a_s8s8(i8m_q3_s8(q16, hm8 & 0xFu), a0, 0);
                int32_t dh_i = i8m_dp4a_s8s8(i8m_q3_s8(q16 >> 8, hm8 >> 4), a2, 0);
                dl += __shfl_down_sync(0xFFFFFFFFu, dl, 2); dl += __shfl_down_sync(0xFFFFFFFFu, dl, 1);
                dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 2); dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 1);
                if (t == 0) acc[j] = fmaf(float(dl * (int32_t)scb[j * 2] + dh_i * (int32_t)scb[j * 2 + 1]), da * __half2float(dh[j]), acc[j]);
            }
        }
    } else if constexpr (KIND == 9) {
        /* IQ1_S (3.3125 bpw, 3-plane: p0 = MAG|SGN, p1 = SC, p2 = D) */
        const uint4* MAG = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint2* SGN = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 32) + nb * 32 + lane;
        const uint2* SC  = static_cast<const uint2*>(vp1) + nb * 8 + grp;
        const uint4* D   = static_cast<const uint4*>(vp2) + nb * 8 + grp;
        const size_t m_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
        int prev_sb = -1; half dh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
            uint4 mv  = i8m_ld_cs_u4(MAG + (size_t)kg * m_step);
            uint2 sgv = i8m_ld_cs_u2(SGN + (size_t)kg * m_step);
            uint2 sv  = i8m_ld_cs_u2(SC  + (size_t)kg * sc_step);
            const uint16_t* mw  = reinterpret_cast<const uint16_t*>(&mv);
            const uint8_t*  swb = reinterpret_cast<const uint8_t*>(&sgv);
            const uint8_t*  scb = reinterpret_cast<const uint8_t*>(&sv);
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = mw[j], sgb = swb[j];
                uint32_t b0 = i8m_iq2_apply_sign(__byte_perm(0x00090701u, 0u, q16 & 0x3333u), sgb & 0xFu);
                uint32_t b1 = i8m_iq2_apply_sign(__byte_perm(0x00090701u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
                int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2); d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (t == 0) acc[j] = fmaf(float(d), da * __half2float(dh[j]) * float(1u + 2u * (scb[j] & 0xFu)), acc[j]);
            }
        }
    } else if constexpr (KIND == 11) {
        /* Q2_0 (2.250 bpw = 1.000x exact raw GGUF bytes: p0 = Q, p1 = D [K/64, N/64, 8] uint4) */
        const uint4* Q = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint4* D = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
        for (int kg = warp; kg < k_grps; kg += 4) {
            uint4 qv = i8m_ld_cs_u4(Q + (size_t)kg * q_step);
            uint4 dv = i8m_ld_ca_u4(D + (size_t)(kg >> 1) * d_step);
            const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
            const half* dh = reinterpret_cast<const half*>(&dv);
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = qw[j];
                uint32_t b0 = __byte_perm(0x020100FFu, 0u, q16 & 0x3333u);
                uint32_t b1 = __byte_perm(0x020100FFu, 0u, (q16 >> 2) & 0x3333u);
                int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2); d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (t == 0) acc[j] = fmaf(float(d), da * __half2float(dh[j]), acc[j]);
            }
        }
    } else if constexpr (KIND == 12) {
        /* NVFP4 (4.50 bpw = 1.000x exact raw VRAM: p0 = Q, p1 = SC [K/32, N/64, 8] uint4, p2 = nullptr) */
        const uint4* Q  = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint4* SC = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8;
        for (int kg = warp; kg < k_grps; kg += 4) {
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint4 sv = i8m_ld_cs_u4(SC + (size_t)kg * sc_step);
            const uint8_t* scb = reinterpret_cast<const uint8_t*>(&sv);
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j];
                int32_t dl = i8m_dp4a_s8s8(i8m_nvfp4_p16_to_s8(u), a0, 0);
                int32_t dh_i = i8m_dp4a_s8s8(i8m_nvfp4_p16_to_s8(u >> 16), a2, 0);
                dl += __shfl_down_sync(0xFFFFFFFFu, dl, 2); dl += __shfl_down_sync(0xFFFFFFFFu, dl, 1);
                dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 2); dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 1);
                if (t == 0) {
                    float sl = i8m_ue4m3_half(scb[j * 2]), sh = i8m_ue4m3_half(scb[j * 2 + 1]);
                    acc[j] = fmaf(fmaf(float(dl), sl, float(dh_i) * sh), da, acc[j]);
                }
            }
        }
    } else if constexpr (KIND == 13) {
        /* Q5_0 (5.500 bpw = 1.000x exact raw GGUF VRAM: p0 = Q4|QH, p1 = D [K/32, N/64, 8] uint4, p2 = nullptr) */
        const uint4* Q = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint2* H = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
        const uint4* D = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
        for (int kg = warp; kg < k_grps; kg += 4) {
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint2 hv = i8m_ld_cs_u2(H + (size_t)kg * h_step);
            uint4 dv = i8m_ld_cs_u4(D + (size_t)kg * d_step);
            const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
            const half* dh = reinterpret_cast<const half*>(&dv);
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], h8 = hb[j];
                uint32_t b0 = i8m_q5_to_s8(u & 0x0F0F0F0Fu, h8 & 0xFu);
                uint32_t b1 = i8m_q5_to_s8((u >> 4) & 0x0F0F0F0Fu, h8 >> 4);
                int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2); d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (t == 0) acc[j] = fmaf(float(d), da * __half2float(dh[j]), acc[j]);
            }
        }
    } else if constexpr (KIND == 14) {
        /* Q1_0 (1.125 bpw = 1.000x exact raw GGUF bytes: p0 = Q [K/32, N/64, 32] uint2, p1 = D [K/128, N/64, 8] uint4, p2 = nullptr) */
        const uint2* Q = static_cast<const uint2*>(vp0) + nb * 32 + lane;
        const uint4* D = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 8;
        for (int kg = warp; kg < k_grps; kg += 4) {
            uint2 qv = i8m_ld_cs_u2(Q + (size_t)kg * q_step);
            uint4 dv = i8m_ld_ca_u4(D + (size_t)(kg >> 2) * d_step);
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv);
            const half* dh = reinterpret_cast<const half*>(&dv);
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q8 = qb[j];
                uint32_t b0 = i8m_q1_to_s8(q8 & 0xFu);
                uint32_t b1 = i8m_q1_to_s8(q8 >> 4);
                int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2); d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (t == 0) acc[j] = fmaf(float(d), da * __half2float(dh[j]), acc[j]);
            }
        }
    } else if constexpr (KIND == 15) {
        /* Q5_K (1.023x raw GGUF: p0 = Q|QH, p1 = SM, p2 = DD) */
        const uint4* Q  = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint2* H  = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
        const uint4* SM = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const uint4* DD = static_cast<const uint4*>(vp2) + nb * 16 + grp * 2;
        const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, sm_step = (size_t)n_blks * 8, dd_step = (size_t)n_blks * 16;
        int prev_sb = -1; half dh[8], mh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) {
                prev_sb = sb;
                uint4 dv = i8m_ld_ca_u4(DD + (size_t)sb * dd_step);
                uint4 mv = i8m_ld_ca_u4(DD + (size_t)sb * dd_step + 1);
                memcpy(dh, &dv, 16); memcpy(mh, &mv, 16);
            }
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint2 hv = i8m_ld_cs_u2(H + (size_t)kg * h_step);
            uint4 smv = i8m_ld_cs_u4(SM + (size_t)kg * sm_step);
            const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
            const uint8_t* su = reinterpret_cast<const uint8_t*>(&smv);
            const uint8_t* mu = su + 8;
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            int32_t sa = *reinterpret_cast<const int32_t*>(bp + 4);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], h8 = hb[j];
                uint32_t b0 = (u & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 & 0xFu);
                uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 >> 4);
                int32_t d = i8m_dp4a_u8s8(b1, a2, i8m_dp4a_u8s8(b0, a0, 0));
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2); d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (t == 0) {
                    float sw = __half2float(dh[j]) * float(su[j]);
                    float mn = __half2float(mh[j]) * float(mu[j]);
                    acc[j] = fmaf(fmaf(float(d), sw, -float(sa) * mn), da, acc[j]);
                }
            }
        }
    } else if constexpr (KIND == 16) {
        /* Q6_K (1.000x raw GGUF: p0 = Q|QH, p1 = SC, p2 = D) */
        const uint4* Q  = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint4* H  = static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64 + nb * 32 + lane;
        const uint4* SC = static_cast<const uint4*>(vp1) + nb * 8 + grp;
        const uint4* D  = static_cast<const uint4*>(vp2) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, sc_step = (size_t)n_blks * 8;
        int prev_sb = -1; half dh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * sc_step); memcpy(dh, &dv, 16); }
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint4 hv = i8m_ld_cs_u4(H + (size_t)kg * h_step);
            uint4 sv = i8m_ld_cs_u4(SC + (size_t)kg * sc_step);
            const uint16_t* hw = reinterpret_cast<const uint16_t*>(&hv);
            const int8_t* scb = reinterpret_cast<const int8_t*>(&sv);
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], h16 = hw[j];
                int32_t dl = i8m_dp4a_s8s8(i8m_q6_to_s8(u & 0x0F0F0F0Fu, h16 & 0xFFu), a0, 0);
                int32_t dh_i = i8m_dp4a_s8s8(i8m_q6_to_s8((u >> 4) & 0x0F0F0F0Fu, h16 >> 8), a2, 0);
                dl += __shfl_down_sync(0xFFFFFFFFu, dl, 2); dl += __shfl_down_sync(0xFFFFFFFFu, dl, 1);
                dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 2); dh_i += __shfl_down_sync(0xFFFFFFFFu, dh_i, 1);
                if (t == 0) acc[j] = fmaf(float(dl * (int32_t)scb[j * 2] + dh_i * (int32_t)scb[j * 2 + 1]), da * __half2float(dh[j]), acc[j]);
            }
        }
    } else if constexpr (KIND == 17 || KIND == 18 || KIND == 19) {
        /* 17=Q4_0, 18=IQ4_NL, 19=MXFP4 (1.000x raw GGUF: p0 = Q, p1 = S, p2 = nullptr) */
        const uint4* Q = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const size_t q_step = (size_t)n_blks * 64, s_step = (size_t)n_blks * 8;
        for (int kg = warp; kg < k_grps; kg += 4) {
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            half sh[8]; uint8_t sb[8];
            if constexpr (KIND == 19) {
                uint2 sv = i8m_ld_cs_u2(static_cast<const uint2*>(vp1) + nb * 8 + grp + (size_t)kg * s_step);
                memcpy(sb, &sv, 8);
            } else {
                uint4 sv = i8m_ld_cs_u4(static_cast<const uint4*>(vp1) + nb * 8 + grp + (size_t)kg * s_step);
                memcpy(sh, &sv, 16);
            }
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu, b0, b1;
                if constexpr (KIND == 17)      { b0 = __vsub4(lo, 0x08080808u); b1 = __vsub4(hi, 0x08080808u); }
                else if constexpr (KIND == 18) { b0 = i8m_iq4nl_nibs_to_s8(lo); b1 = i8m_iq4nl_nibs_to_s8(hi); }
                else                           { b0 = i8m_nvfp4_nibs_to_s8(lo); b1 = i8m_nvfp4_nibs_to_s8(hi); }
                int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2); d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (t == 0) {
                    float dj = (KIND == 19) ? i8m_e8m0_half(sb[j]) : __half2float(sh[j]);
                    acc[j] = fmaf(float(d), da * dj, acc[j]);
                }
            }
        }
    } else {
        const uint4* Q  = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint2* SC = static_cast<const uint2*>(vp1) + nb * 8 + grp;
        const uint4* D  = static_cast<const uint4*>(vp2) + nb * 8 + grp;
        const size_t q_step = (size_t)n_blks * 64, sc_step = (size_t)n_blks * 8, d_step = (size_t)n_blks * 8;
        int prev_sb = -1; half dh[8];
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            if (sb != prev_sb) { prev_sb = sb; uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * d_step); memcpy(dh, &dv, 16); }
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint2 sv = i8m_ld_cs_u2(SC + (size_t)kg * sc_step);
            const int8_t* sc8 = reinterpret_cast<const int8_t*>(&sv);
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu, b0, b1;
                if constexpr (KIND == 2)      { b0 = i8m_iq3s_s8(lo); b1 = i8m_iq3s_s8(hi); }
                else if constexpr (KIND == 3) { b0 = i8m_lut16(lo, 0xDCD4CCC2u,0xFCF4ECE4u,0x1C140C04u,0x3E342C24u); b1 = i8m_lut16(hi, 0xDCD4CCC2u,0xFCF4ECE4u,0x1C140C04u,0x3E342C24u); }
                else if constexpr (KIND == 4) { b0 = i8m_lut16(lo, 0xBFAD9881u,0xF6EADDCFu,0x26190D01u,0x71594535u); b1 = i8m_lut16(hi, 0xBFAD9881u,0xF6EADDCFu,0x26190D01u,0x71594535u); }
                else                          { b0 = i8m_iq2_q4_s8(u); b1 = i8m_iq2_q4_s8(u >> 16); }
                int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2); d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (t == 0) acc[j] = fmaf(float(d), da * __half2float(dh[j]) * float(sc8[j]), acc[j]);
            }
        }
    }

    if (warp > 0 && t == 0) {
        float* wp = i8m_sr + (warp - 1) * 64 + grp;
        #pragma unroll
        for (int j = 0; j < 8; ++j) wp[j * 8] = acc[j];
    }
    __syncthreads();
    if (warp == 0 && t == 0) {
        float rw = weights ? weights[slot] : 1.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int col = n0 + j * 8 + grp;
            if (col < N_real) {
                float s = acc[j];
                #pragma unroll
                for (int w = 0; w < 3; ++w) s += i8m_sr[w * 64 + j * 8 + grp];
                if (ACCUM_OUT) atomicAdd(&out[col], s * rw);
                else out[(size_t)slot * N_real + col] = s * rw;
            }
        }
    }
}

#define DECL_I8_MOE_M1(name, K, ACC) \
extern "C" __global__ __launch_bounds__(128, 8) void name( \
    float* o, const uint8_t* a, const uint32_t* e, \
    const uint64_t* p0, const uint64_t* p1, const uint64_t* p2, const float* w, \
    int KK, int N, int xpp \
) { i8m_m1_impl<K, ACC>(o, a, e, p0, p1, p2, w, KK, N, xpp); }

DECL_I8_MOE_M1(tllm_i8_moe_m1_q8_0,     0, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q8_0_acc, 0, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q4k,      1, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q4k_acc,  1, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq3s,     2, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq3s_acc, 2, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq3xxs,     3, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq3xxs_acc, 3, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq4xs,     4, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq4xs_acc, 4, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq2xxs,     5, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq2xxs_acc, 5, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq2,     6, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq2_acc, 6, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q2k,     7, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q2k_acc, 7, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q3k,     8, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q3k_acc, 8, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq1s,     9, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq1s_acc, 9, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq1m,     10, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq1m_acc, 10, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q2_0,     11, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q2_0_acc, 11, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_nvfp4,     12, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_nvfp4_acc, 12, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q5_0,      13, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q5_0_acc,  13, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q1_0,      14, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q1_0_acc,  14, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q5k,       15, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q5k_acc,   15, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q6k,       16, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q6k_acc,   16, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q4_0,      17, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q4_0_acc,  17, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq4nl,     18, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_iq4nl_acc, 18, true)
DECL_I8_MOE_M1(tllm_i8_moe_m1_mxfp4,     19, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_mxfp4_acc, 19, true)
