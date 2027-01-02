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
__device__ __forceinline__ uint32_t i8m_q6_hi_u8(uint32_t qh8) {
    return ((qh8 * 0x00010010u) & 0x00300030u) | ((qh8 * 0x00400400u) & 0x30003000u);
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

/* Load up to 16 arbitrary `ActQ8` rows using loop-invariant precomputed row indices in `i8m_sr[0..15]`. */
__device__ __forceinline__ void i8m_ld_act_rows_fast(
    const uint8_t* __restrict__ act, int k_grps, int kg, int grp, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& da0, float& da1, int32_t& sa0, int32_t& sa1
) {
    const int32_t* ar_sm = reinterpret_cast<const int32_t*>(i8m_sr);
    const int32_t ar0 = ar_sm[grp];
    const int32_t ar1 = ar_sm[grp + 8];
    const int t4 = t << 2;
    if (ar0 >= 0) {
        const uint8_t* bp = act + ((size_t)ar0 * k_grps + kg) * 40;
        da0 = __ldg(reinterpret_cast<const float*>(bp));
        sa0 = __ldg(reinterpret_cast<const int32_t*>(bp + 4));
        a0  = __ldg(reinterpret_cast<const uint32_t*>(bp + 8 + t4));
        a2  = __ldg(reinterpret_cast<const uint32_t*>(bp + 24 + t4));
    } else { da0 = 0.0f; sa0 = 0; a0 = 0; a2 = 0; }
    if (ar1 >= 0) {
        const uint8_t* bp = act + ((size_t)ar1 * k_grps + kg) * 40;
        da1 = __ldg(reinterpret_cast<const float*>(bp));
        sa1 = __ldg(reinterpret_cast<const int32_t*>(bp + 4));
        a1  = __ldg(reinterpret_cast<const uint32_t*>(bp + 8 + t4));
        a3  = __ldg(reinterpret_cast<const uint32_t*>(bp + 24 + t4));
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

/* Quantize 32 non-negative (post-sqrelu) values across one warp (1 value/lane) into a 40-byte ActQ8 block. */
__device__ __forceinline__ void i8m_warp_store_act_q8_nonneg(
    uint8_t* __restrict__ dst, int lane, float v
) {
    float amax = v;
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float d  = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t qi = (amax > 0.0f) ? min(127, (int32_t)(v * id + 0.5f)) : 0;
    int32_t sum_q = qi;
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 16);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 8);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 4);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
    if (lane == 0) {
        *reinterpret_cast<float*>(dst) = d;
        *reinterpret_cast<int32_t*>(dst + 4) = sum_q;
    }
    dst[8 + lane] = (uint8_t)(int8_t)qi;
}

/* EPILOGUE: 0 = store f32, 1 = atomicAdd f32, 2 = fused relu(x)^2 + ActQ8 store (no f32 round-trip!) */
template <int EPILOGUE>
__device__ __forceinline__ void i8m_epilogue(
    void* __restrict__ out_v, const uint32_t* __restrict__ perm, const float* __restrict__ weights,
    float acc[8][4], int warp, int lane, int grp, int t, int t_off, int t_cnt, int n0, int N_real, int top_k
) {
    __syncthreads();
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
    if constexpr (EPILOGUE == 2) {
        if (warp == 0) {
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
                i8m_sr[grp * 64 + c0]           = (s0 > 0.0f) ? (s0 * s0) : 0.0f;
                i8m_sr[grp * 64 + c0 + 1]       = (s1 > 0.0f) ? (s1 * s1) : 0.0f;
                i8m_sr[(grp + 8) * 64 + c0]     = (s2 > 0.0f) ? (s2 * s2) : 0.0f;
                i8m_sr[(grp + 8) * 64 + c0 + 1] = (s3 > 0.0f) ? (s3 * s3) : 0.0f;
            }
        }
        __syncthreads();
        uint8_t* out_act = static_cast<uint8_t*>(out_v);
        const int n_qblks = t_cnt * 2;
        const int k_blks_out = N_real >> 5;
        const int blk_base = n0 >> 5;
        for (int qb = warp; qb < n_qblks; qb += 4) {
            int r_loc = qb >> 1;
            int half_c = qb & 1;
            int blk_col = blk_base + half_c;
            if (blk_col < k_blks_out) {
                int col = (blk_col << 5) + lane;
                float v = (col < N_real) ? i8m_sr[r_loc * 64 + (half_c << 5) + lane] : 0.0f;
                int pair = (int)perm[t_off + r_loc];
                uint8_t* dst = out_act + ((size_t)pair * k_blks_out + blk_col) * 40;
                i8m_warp_store_act_q8_nonneg(dst, lane, v);
            }
        }
    } else {
        constexpr bool ACCUM_OUT = (EPILOGUE == 1);
        float* out = static_cast<float*>(out_v);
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
}

/* Kind: 0=Q8_0, 1=Q4_K, 2=IQ3_S, 3=IQ3_XXS, 4=IQ4_XS, 5=IQ2_XXS_Q4, 6=IQ2_Q4, 7=Q2_K, 8=Q3_K, 9=IQ1_S, 10=IQ1_M, 11=Q2_0, 12=NVFP4, 13=Q5_0, 14=Q1_0, 15=Q5_K, 16=Q6_K, 17=Q4_0, 18=IQ4_NL, 19=MXFP4, 20=Q5_1 */
template <int KIND, int EPILOGUE>
__device__ __forceinline__ void i8m_grp_impl(
    void* __restrict__ out,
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
    if (threadIdx.x < 16) {
        int32_t r = (int32_t)threadIdx.x;
        int32_t ar = -1;
        if (r < t_cnt) {
            int pair = (int)perm[t_off + r];
            ar = x_per_pair ? pair : (pair / top_k);
        }
        reinterpret_cast<int32_t*>(i8m_sr)[r] = ar;
    }
    __syncthreads();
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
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
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            uint4 dv = i8m_ld_ca_u4(DD + (size_t)sb * n_blks * 16);
            uint4 mv = i8m_ld_ca_u4(DD + (size_t)sb * n_blks * 16 + 1);
            const half* dh = reinterpret_cast<const half*>(&dv);
            const half* mh = reinterpret_cast<const half*>(&mv);
            uint4 qv = i8m_ld_cs_u4(Q + (size_t)kg * n_blks * 32);
            uint4 sv = i8m_ld_cs_u4(SM + (size_t)kg * n_blks * 8);
            const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
            const uint8_t* smb = reinterpret_cast<const uint8_t*>(&sv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
            int32_t sl_a0 = i8m_quad_sum(a0), sl_a1 = i8m_quad_sum(a1);
            int32_t sh_a0 = i8m_quad_sum(a2), sh_a1 = i8m_quad_sum(a3);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = qw[j], sm_lo = smb[j * 2], sm_hi = smb[j * 2 + 1];
                float dj = __half2float(dh[j]), mj = __half2float(mh[j]);
                float sc0, sc1, mn0, mn1;
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k16_s8u8(d0,d1,d2,d3, a0,a1, i8m_q2_u8(q16));
                i8m_shfl_pair(dj * float(sm_lo & 0xFu), t, sc0, sc1);
                i8m_shfl_pair(mj * float(sm_lo >> 4),   t, mn0, mn1);
                acc[j][0] = fmaf(fmaf(float(d0), sc0, -float(sl_a0) * mn0), da0, acc[j][0]);
                acc[j][1] = fmaf(fmaf(float(d1), sc1, -float(sl_a0) * mn1), da0, acc[j][1]);
                acc[j][2] = fmaf(fmaf(float(d2), sc0, -float(sl_a1) * mn0), da1, acc[j][2]);
                acc[j][3] = fmaf(fmaf(float(d3), sc1, -float(sl_a1) * mn1), da1, acc[j][3]);
                d0=0; d1=0; d2=0; d3=0;
                i8m_mma_k16_s8u8(d0,d1,d2,d3, a2,a3, i8m_q2_u8(q16 >> 8));
                i8m_shfl_pair(dj * float(sm_hi & 0xFu), t, sc0, sc1);
                i8m_shfl_pair(mj * float(sm_hi >> 4),   t, mn0, mn1);
                acc[j][0] = fmaf(fmaf(float(d0), sc0, -float(sh_a0) * mn0), da0, acc[j][0]);
                acc[j][1] = fmaf(fmaf(float(d1), sc1, -float(sh_a0) * mn1), da0, acc[j][1]);
                acc[j][2] = fmaf(fmaf(float(d2), sc0, -float(sh_a1) * mn0), da1, acc[j][2]);
                acc[j][3] = fmaf(fmaf(float(d3), sc1, -float(sh_a1) * mn1), da1, acc[j][3]);
            }
        }
    } else if constexpr (KIND == 8) {
        /* Q3_K (3.5625 bpw = 1.036x raw GGUF bytes!) */
        const uint4* Q2  = static_cast<const uint4*>(vp0) + nb * 32 + lane;
        const uint2* HM  = static_cast<const uint2*>(vp1) + nb * 32 + lane;
        const uint4* SCD = static_cast<const uint4*>(vp2);
        const uint4* SC  = SCD + nb * 8 + grp;
        const uint4* D   = SCD + (size_t)k_grps * n_blks * 8 + nb * 8 + grp;
        for (int kg = warp; kg < k_grps; kg += 4) {
            int sb = kg >> 3;
            uint4 dv = i8m_ld_ca_u4(D + (size_t)sb * n_blks * 8);
            const half* dh = reinterpret_cast<const half*>(&dv);
            uint4 qv = i8m_ld_cs_u4(Q2 + (size_t)kg * n_blks * 32);
            uint2 hv = i8m_ld_cs_u2(HM + (size_t)kg * n_blks * 32);
            uint4 sv = i8m_ld_cs_u4(SC + (size_t)kg * n_blks * 8);
            const uint16_t* qw = reinterpret_cast<const uint16_t*>(&qv);
            const uint8_t* hmb = reinterpret_cast<const uint8_t*>(&hv);
            const int8_t* scb = reinterpret_cast<const int8_t*>(&sv);
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = qw[j], hm8 = hmb[j];
                float d0j, d1j; i8m_shfl_pair(__half2float(dh[j]), t, d0j, d1j);
                uint32_t sc_me = ((uint32_t)(uint8_t)scb[j * 2]) | (((uint32_t)(uint8_t)scb[j * 2 + 1]) << 8);
                uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
                uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k16_s8s8(d0,d1,d2,d3, a0,a1, i8m_q3_s8(q16, hm8 & 0xFu));
                int32_t s0=(int32_t)(int8_t)(p0&0xFFu), s1=(int32_t)(int8_t)(p1&0xFFu);
                acc[j][0] = fmaf(float(d0*s0), da0*d0j, acc[j][0]);
                acc[j][1] = fmaf(float(d1*s1), da0*d1j, acc[j][1]);
                acc[j][2] = fmaf(float(d2*s0), da1*d0j, acc[j][2]);
                acc[j][3] = fmaf(float(d3*s1), da1*d1j, acc[j][3]);
                d0=0; d1=0; d2=0; d3=0;
                i8m_mma_k16_s8s8(d0,d1,d2,d3, a2,a3, i8m_q3_s8(q16 >> 8, hm8 >> 4));
                s0=(int32_t)(int8_t)(p0>>8); s1=(int32_t)(int8_t)(p1>>8);
                acc[j][0] = fmaf(float(d0*s0), da0*d0j, acc[j][0]);
                acc[j][1] = fmaf(float(d1*s1), da0*d1j, acc[j][1]);
                acc[j][2] = fmaf(float(d2*s0), da1*d0j, acc[j][2]);
                acc[j][3] = fmaf(float(d3*s1), da1*d1j, acc[j][3]);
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], h16 = hw[j];
                float d0j, d1j; i8m_shfl_pair(__half2float(dh[j]), t, d0j, d1j);
                uint32_t sc_me = ((uint32_t)(uint8_t)scb[j * 2]) | (((uint32_t)(uint8_t)scb[j * 2 + 1]) << 8);
                uint32_t p0 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2) << 2) | t);
                uint32_t p1 = __shfl_sync(0xFFFFFFFFu, sc_me, ((t * 2 + 1) << 2) | t);
                int32_t d0=0,d1=0,d2=0,d3=0;
                i8m_mma_k16_s8s8(d0,d1,d2,d3, a0,a1, i8m_q6_to_s8(u & 0x0F0F0F0Fu, h16 & 0xFFu));
                int32_t s0=(int32_t)(int8_t)(p0&0xFFu), s1=(int32_t)(int8_t)(p1&0xFFu);
                acc[j][0] = fmaf(float(d0*s0), da0*d0j, acc[j][0]);
                acc[j][1] = fmaf(float(d1*s1), da0*d1j, acc[j][1]);
                acc[j][2] = fmaf(float(d2*s0), da1*d0j, acc[j][2]);
                acc[j][3] = fmaf(float(d3*s1), da1*d1j, acc[j][3]);
                d0=0; d1=0; d2=0; d3=0;
                i8m_mma_k16_s8s8(d0,d1,d2,d3, a2,a3, i8m_q6_to_s8((u >> 4) & 0x0F0F0F0Fu, h16 >> 8));
                s0=(int32_t)(int8_t)(p0>>8); s1=(int32_t)(int8_t)(p1>>8);
                acc[j][0] = fmaf(float(d0*s0), da0*d0j, acc[j][0]);
                acc[j][1] = fmaf(float(d1*s1), da0*d1j, acc[j][1]);
                acc[j][2] = fmaf(float(d2*s0), da1*d0j, acc[j][2]);
                acc[j][3] = fmaf(float(d3*s1), da1*d1j, acc[j][3]);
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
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
    } else if constexpr (KIND == 20) {
        /* Q5_1 (6.000 bpw = 1.000x raw GGUF: p0 = Q4|QH, p1 = DM [K/32, N/64, 16] uint4, p2 = nullptr) */
        const uint4* Q = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint2* H = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
        const uint4* DM = static_cast<const uint4*>(vp1) + nb * 16 + (grp << 1);
        const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 16;
        for (int kg = warp; kg < k_grps; kg += 4) {
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint2 hv = i8m_ld_cs_u2(H + (size_t)kg * h_step);
            const uint4* dp = DM + (size_t)kg * d_step;
            uint4 dmv0 = i8m_ld_cs_u4(dp), dmv1 = i8m_ld_cs_u4(dp + 1);
            const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
            const uint32_t dmw[8] = {dmv0.x, dmv0.y, dmv0.z, dmv0.w, dmv1.x, dmv1.y, dmv1.z, dmv1.w};
            uint32_t a0, a1, a2, a3; float da0, da1; int32_t sa0, sa1;
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
            const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], h8 = hb[j];
                uint32_t b0 = (u & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 & 0xFu);
                uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 >> 4);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                i8m_mma_k32_s8u8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                float2 dmj = __half22float2(*reinterpret_cast<const half2*>(&dmw[j]));
                float sw0, sw1, mn0, mn1;
                i8m_shfl_pair(dmj.x, t, sw0, sw1);
                i8m_shfl_pair(dmj.y, t, mn0, mn1);
                acc[j][0] = fmaf(fmaf(float(d0), sw0, float(sa0) * mn0), da0, acc[j][0]);
                acc[j][1] = fmaf(fmaf(float(d1), sw1, float(sa0) * mn1), da0, acc[j][1]);
                acc[j][2] = fmaf(fmaf(float(d2), sw0, float(sa1) * mn0), da1, acc[j][2]);
                acc[j][3] = fmaf(fmaf(float(d3), sw1, float(sa1) * mn1), da1, acc[j][3]);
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
            i8m_ld_act_rows_fast(act, k_grps, kg, grp, t, a0, a1, a2, a3, da0, da1, sa0, sa1);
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
    i8m_epilogue<EPILOGUE>(out, perm, weights, acc, warp, lane, grp, t, t_off, t_cnt, n0, N_real, top_k);
}

#define DECL_I8_MOE(name, K, ACC) \
extern "C" __global__ __launch_bounds__(128, 5) void name( \
    float* o, const uint8_t* a, const uint4* ti, const uint32_t* tm, const uint32_t* pe, \
    const uint64_t* p0, const uint64_t* p1, const uint64_t* p2, const float* w, \
    int KK, int N, int tk, int xpp \
) { i8m_grp_impl<K, (ACC) ? 1 : 0>(o, a, ti, tm, pe, p0, p1, p2, w, KK, N, tk, xpp); }

#define DECL_I8_MOE_SQRELU_Q8(name, K) \
extern "C" __global__ __launch_bounds__(128, 5) void name( \
    uint8_t* o, const uint8_t* a, const uint4* ti, const uint32_t* tm, const uint32_t* pe, \
    const uint64_t* p0, const uint64_t* p1, const uint64_t* p2, const float* w, \
    int KK, int N, int tk, int xpp \
) { i8m_grp_impl<K, 2>(o, a, ti, tm, pe, p0, p1, p2, w, KK, N, tk, xpp); }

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
DECL_I8_MOE(tllm_i8_moe_q5_1,      20, false)
DECL_I8_MOE(tllm_i8_moe_q5_1_acc,  20, true)

DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_q8_0_sqrelu_q8,   0)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_q4k_sqrelu_q8,    1)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_iq3s_sqrelu_q8,   2)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_iq3xxs_sqrelu_q8, 3)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_iq4xs_sqrelu_q8,  4)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_iq2xxs_sqrelu_q8, 5)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_iq2_sqrelu_q8,    6)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_q2k_sqrelu_q8,    7)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_q3k_sqrelu_q8,    8)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_iq1s_sqrelu_q8,   9)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_iq1m_sqrelu_q8,   10)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_q2_0_sqrelu_q8,   11)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_nvfp4_sqrelu_q8,  12)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_q5_0_sqrelu_q8,   13)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_q1_0_sqrelu_q8,   14)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_q5k_sqrelu_q8,    15)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_q6k_sqrelu_q8,    16)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_q4_0_sqrelu_q8,   17)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_iq4nl_sqrelu_q8,  18)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_mxfp4_sqrelu_q8,  19)
DECL_I8_MOE_SQRELU_Q8(tllm_i8_moe_q5_1_sqrelu_q8,   20)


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
                acc[j] = fmaf(float(d), da * __half2float(sh[j]), acc[j]);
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
                float sw = __half2float(dh[j]) * float(su[j]);
                float mn = __half2float(mh[j]) * float(mu[j]);
                float term = float(d) * sw;
                if (t == 0) term = fmaf(-float(sa), mn, term);
                acc[j] = fmaf(term, da, acc[j]);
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
                acc[j] = fmaf(float(d), da * __half2float(dh[j]) * float(1u + 2u * (scb[j] & 0xFu)), acc[j]);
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
                int32_t slo = (int32_t)(1u + 2u * (scp & 0xFu)), shi = (int32_t)(1u + 2u * (scp >> 4));
                acc[j] = fmaf(float(dl * slo + dh_i * shi), da * __half2float(dh[j]), acc[j]);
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
            int32_t sl = i8m_dp4a_u8s8(0x01010101u, a0, 0);
            int32_t sh_s = i8m_dp4a_u8s8(0x01010101u, a2, 0);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t q16 = qw[j], sm_lo = smb[j * 2], sm_hi = smb[j * 2 + 1];
                int32_t dl = i8m_dp4a_u8s8(i8m_q2_u8(q16), a0, 0);
                int32_t dh_i = i8m_dp4a_u8s8(i8m_q2_u8(q16 >> 8), a2, 0);
                float dj = __half2float(dh[j]), mj = __half2float(mh[j]);
                float pos = float(dl) * (dj * float(sm_lo & 0xFu)) + float(dh_i) * (dj * float(sm_hi & 0xFu));
                float neg = float(sl) * (mj * float(sm_lo >> 4))   + float(sh_s) * (mj * float(sm_hi >> 4));
                acc[j] = fmaf(pos - neg, da, acc[j]);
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
                acc[j] = fmaf(float(dl * (int32_t)scb[j * 2] + dh_i * (int32_t)scb[j * 2 + 1]), da * __half2float(dh[j]), acc[j]);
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
                acc[j] = fmaf(float(d), da * __half2float(dh[j]) * float(1u + 2u * (scb[j] & 0xFu)), acc[j]);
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
                acc[j] = fmaf(float(d), da * __half2float(dh[j]), acc[j]);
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
                float sl = i8m_ue4m3_half(scb[j * 2]), sh = i8m_ue4m3_half(scb[j * 2 + 1]);
                acc[j] = fmaf(fmaf(float(dl), sl, float(dh_i) * sh), da, acc[j]);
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
                acc[j] = fmaf(float(d), da * __half2float(dh[j]), acc[j]);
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
                acc[j] = fmaf(float(d), da * __half2float(dh[j]), acc[j]);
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
                float sw = __half2float(dh[j]) * float(su[j]);
                float mn = __half2float(mh[j]) * float(mu[j]);
                float term = float(d) * sw;
                if (t == 0) term = fmaf(-float(sa), mn, term);
                acc[j] = fmaf(term, da, acc[j]);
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
            const int32_t sa0_n = -(i8m_dp4a_u8s8(0x01010101u, a0, 0) << 5);
            const int32_t sa2_n = -(i8m_dp4a_u8s8(0x01010101u, a2, 0) << 5);
            const uint32_t qw[8] = {qlo.x,qlo.y,qlo.z,qlo.w,qhi.x,qhi.y,qhi.z,qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], h16 = hw[j];
                uint32_t u6_lo = (u & 0x0F0F0F0Fu) | i8m_q6_hi_u8(h16 & 0xFFu);
                uint32_t u6_hi = ((u >> 4) & 0x0F0F0F0Fu) | i8m_q6_hi_u8(h16 >> 8);
                int32_t dl = i8m_dp4a_u8s8(u6_lo, a0, sa0_n);
                int32_t dh_i = i8m_dp4a_u8s8(u6_hi, a2, sa2_n);
                acc[j] = fmaf(float(dl * (int32_t)scb[j * 2] + dh_i * (int32_t)scb[j * 2 + 1]), da * __half2float(dh[j]), acc[j]);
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
                float dj = (KIND == 19) ? i8m_e8m0_half(sb[j]) : __half2float(sh[j]);
                acc[j] = fmaf(float(d), da * dj, acc[j]);
            }
        }
    } else if constexpr (KIND == 20) {
        /* Q5_1 (6.000 bpw = 1.000x raw GGUF: p0 = Q4|QH, p1 = DM [K/32, N/64, 16] uint4, p2 = nullptr) */
        const uint4* Q = static_cast<const uint4*>(vp0) + nb * 64 + lane;
        const uint2* H = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64) + nb * 32 + lane;
        const uint4* DM = static_cast<const uint4*>(vp1) + nb * 16 + (grp << 1);
        const size_t q_step = (size_t)n_blks * 64, h_step = (size_t)n_blks * 32, d_step = (size_t)n_blks * 16;
        for (int kg = warp; kg < k_grps; kg += 4) {
            const uint4* qp = Q + (size_t)kg * q_step;
            uint4 qlo = i8m_ld_cs_u4(qp), qhi = i8m_ld_cs_u4(qp + 32);
            uint2 hv = i8m_ld_cs_u2(H + (size_t)kg * h_step);
            const uint4* dp = DM + (size_t)kg * d_step;
            uint4 dmv0 = i8m_ld_cs_u4(dp), dmv1 = i8m_ld_cs_u4(dp + 1);
            const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
            const uint32_t dmw[8] = {dmv0.x, dmv0.y, dmv0.z, dmv0.w, dmv1.x, dmv1.y, dmv1.z, dmv1.w};
            const uint8_t* bp = act_row + (size_t)kg * 40;
            float da = *reinterpret_cast<const float*>(bp);
            int32_t sa = *reinterpret_cast<const int32_t*>(bp + 4);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
            const uint32_t qw[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = qw[j], h8 = hb[j];
                uint32_t b0 = (u & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 & 0xFu);
                uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 >> 4);
                int32_t d = i8m_dp4a_u8s8(b1, a2, i8m_dp4a_u8s8(b0, a0, 0));
                float2 dmj = __half22float2(*reinterpret_cast<const half2*>(&dmw[j]));
                float term = float(d) * dmj.x;
                if (t == 0) term = fmaf(float(sa), dmj.y, term);
                acc[j] = fmaf(term, da, acc[j]);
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
                acc[j] = fmaf(float(d), da * __half2float(dh[j]) * float(sc8[j]), acc[j]);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j] += __shfl_down_sync(0xFFFFFFFFu, acc[j], 2);
        acc[j] += __shfl_down_sync(0xFFFFFFFFu, acc[j], 1);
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
DECL_I8_MOE_M1(tllm_i8_moe_m1_q5_1,      20, false)
DECL_I8_MOE_M1(tllm_i8_moe_m1_q5_1_acc,  20, true)


/* ============================================================================================
 * TLLM-INT8 Split-CTA Zero-Sort `M=1` `dp4a` MoE Decode (`m1x2`: 32 cols/CTA, 8 warps/CTA)
 *   - Halves columns per CTA (64 -> 32) and doubles warps per CTA (4 -> 8, striding `kg += 8`),
 *     giving 4x more active warps/SM on small `n_ff=512, top_k=8` MoE models!
 *   - Every 64-col block `nb` splits into `nh = blockIdx.x & 1`, `nb = blockIdx.x >> 1`,
 *     reading strictly contiguous 512 B (`32 * 16 B`) Q half-blocks with zero wasted DRAM bytes
 *     for all 4-bit/5-bit/6-bit formats and L2-shared `__ldg` halves for compact formats.
 *   - `grid_dim = (ceil(N_real/32), top_k, 1)`, `block_dim = (256, 1, 1)`, `smem = 7*32*4 = 896 B`.
 *   - Existing `tllm_i8_moe_m1_*` kernels remain untouched for clean A/B (`TLLM_I8_MOE_M1X2=0`).
 * ============================================================================================ */
__device__ __forceinline__ int32_t i8m_red4(int32_t d) {
    d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
    d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
    return d;
}

__device__ __forceinline__ void i8m_ld_half4(const uint2& v, float out_f[4]) {
    half2 h0 = *reinterpret_cast<const half2*>(&v.x);
    half2 h1 = *reinterpret_cast<const half2*>(&v.y);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    out_f[0] = f0.x; out_f[1] = f0.y;
    out_f[2] = f1.x; out_f[3] = f1.y;
}

__device__ __forceinline__ void i8m_ld_act_m1x2(
    const uint8_t* __restrict__ bp, int t, uint32_t& a0, uint32_t& a2
) {
    a0 = __ldg(reinterpret_cast<const uint32_t*>(bp + 8 + (t << 2)));
    a2 = __ldg(reinterpret_cast<const uint32_t*>(bp + 24 + (t << 2)));
}

__device__ __forceinline__ void i8m_m1x2_q8_0_step(
    float acc[4], const uint4& qlo, const uint4& qhi, const uint2* __restrict__ sp,
    const uint8_t* __restrict__ bp, int t
) {
    float da = __ldg(reinterpret_cast<const float*>(bp));
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    float sf[4]; i8m_ld_half4(__ldg(sp), sf);
    int32_t d0 = i8m_dp4a_s8s8(qlo.y, a2, i8m_dp4a_s8s8(qlo.x, a0, 0));
    int32_t d1 = i8m_dp4a_s8s8(qlo.w, a2, i8m_dp4a_s8s8(qlo.z, a0, 0));
    int32_t d2 = i8m_dp4a_s8s8(qhi.y, a2, i8m_dp4a_s8s8(qhi.x, a0, 0));
    int32_t d3 = i8m_dp4a_s8s8(qhi.w, a2, i8m_dp4a_s8s8(qhi.z, a0, 0));
    acc[0] = fmaf(float(d0), da * sf[0], acc[0]);
    acc[1] = fmaf(float(d1), da * sf[1], acc[1]);
    acc[2] = fmaf(float(d2), da * sf[2], acc[2]);
    acc[3] = fmaf(float(d3), da * sf[3], acc[3]);
}

__device__ __forceinline__ void i8m_m1x2_q4k_step(
    float acc[4], const uint4& qv, const uint32_t* __restrict__ smp,
    const uint2* __restrict__ ddp, const uint8_t* __restrict__ bp, int t
) {
    uint2 ds = __ldg(reinterpret_cast<const uint2*>(bp));
    float da = __uint_as_float(ds.x);
    float sa_neg_da = (t == 0) ? (-float((int32_t)ds.y) * da) : 0.0f;
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    uint32_t su4 = __ldg(smp), mu4 = __ldg(smp + 2);
    float df[4], mf[4];
    i8m_ld_half4(__ldg(ddp), df);
    i8m_ld_half4(__ldg(ddp + 2), mf);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j];
        int32_t d = i8m_dp4a_u8s8((u >> 4) & 0x0F0F0F0Fu, a2, i8m_dp4a_u8s8(u & 0x0F0F0F0Fu, a0, 0));
        int32_t su = (int32_t)((su4 >> (j << 3)) & 0xFFu);
        int32_t mu = (int32_t)((mu4 >> (j << 3)) & 0xFFu);
        acc[j] = fmaf(float(d * su), da * df[j], fmaf(float(mu), sa_neg_da * mf[j], acc[j]));
    }
}

template <int KIND>
__device__ __forceinline__ void i8m_m1x2_q4c_step(
    float acc[4], const uint4& qv, const uint32_t* __restrict__ scp,
    const uint2* __restrict__ dp, const uint8_t* __restrict__ bp, int t
) {
    float da = __ldg(reinterpret_cast<const float*>(bp));
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    uint32_t sc4 = __ldg(scp);
    float df[4]; i8m_ld_half4(__ldg(dp), df);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j], lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu, b0, b1;
        if constexpr (KIND == 2)      { b0 = i8m_iq3s_s8(lo); b1 = i8m_iq3s_s8(hi); }
        else if constexpr (KIND == 3) { b0 = i8m_lut16(lo, 0xDCD4CCC2u,0xFCF4ECE4u,0x1C140C04u,0x3E342C24u); b1 = i8m_lut16(hi, 0xDCD4CCC2u,0xFCF4ECE4u,0x1C140C04u,0x3E342C24u); }
        else                          { b0 = i8m_lut16(lo, 0xBFAD9881u,0xF6EADDCFu,0x26190D01u,0x71594535u); b1 = i8m_lut16(hi, 0xBFAD9881u,0xF6EADDCFu,0x26190D01u,0x71594535u); }
        int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
        int32_t sc_i = (int32_t)(sc4 << (24 - (j << 3))) >> 24;
        acc[j] = fmaf(float(d), da * df[j] * float(sc_i), acc[j]);
    }
}

template <uint32_t MAG_LUT, bool SPLIT_SC>
__device__ __forceinline__ void i8m_m1x2_iq_p3_step(
    float acc[4], const uint2& mv, uint32_t sgv, uint32_t scv,
    const uint2& dv, const uint8_t* __restrict__ bp, int t
) {
    float da = __ldg(reinterpret_cast<const float*>(bp));
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    if constexpr (!SPLIT_SC) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t mw = (j < 2) ? mv.x : mv.y;
            uint32_t q16 = (mw >> ((j & 1) << 4)) & 0xFFFFu;
            uint32_t sgb = (sgv >> (j << 3)) & 0xFFu;
            uint32_t b0 = i8m_iq2_apply_sign(__byte_perm(MAG_LUT, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = i8m_iq2_apply_sign(__byte_perm(MAG_LUT, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
            uint32_t dw = (j < 2) ? dv.x : dv.y;
            float2 df2 = __half22float2(*reinterpret_cast<const half2*>(&dw));
            float dfj = (j & 1) ? df2.y : df2.x;
            uint32_t scj = (scv >> (j << 3)) & 0xFFu;
            acc[j] = fmaf(float(d), da * dfj * float(1u + 2u * (scj & 0xFu)), acc[j]);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t mw = (j < 2) ? mv.x : mv.y;
            uint32_t q16 = (mw >> ((j & 1) << 4)) & 0xFFFFu;
            uint32_t sgb = (sgv >> (j << 3)) & 0xFFu;
            uint32_t b0 = i8m_iq2_apply_sign(__byte_perm(MAG_LUT, 0u, q16 & 0x3333u), sgb & 0xFu);
            uint32_t b1 = i8m_iq2_apply_sign(__byte_perm(MAG_LUT, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
            int32_t dl = i8m_dp4a_s8s8(b0, a0, 0);
            int32_t dh_i = i8m_dp4a_s8s8(b1, a2, 0);
            uint32_t dw = (j < 2) ? dv.x : dv.y;
            float2 df2 = __half22float2(*reinterpret_cast<const half2*>(&dw));
            float dfj = (j & 1) ? df2.y : df2.x;
            uint32_t scj = (scv >> (j << 3)) & 0xFFu;
            int32_t slo = (int32_t)(1u + 2u * (scj & 0xFu)), shi = (int32_t)(1u + 2u * (scj >> 4));
            acc[j] = fmaf(float(dl * slo + dh_i * shi), da * dfj, acc[j]);
        }
    }
}

__device__ __forceinline__ void i8m_m1x2_q2k_step(
    float acc[4], const uint2& qv, const uint2* __restrict__ smp,
    const uint2* __restrict__ ddp, const uint8_t* __restrict__ bp, int t
) {
    float da = __ldg(reinterpret_cast<const float*>(bp));
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    uint2 sv = __ldg(smp);
    float df[4], mf[4];
    i8m_ld_half4(__ldg(ddp), df);
    i8m_ld_half4(__ldg(ddp + 2), mf);
    int32_t sl = i8m_dp4a_u8s8(0x01010101u, a0, 0);
    int32_t sh_s = i8m_dp4a_u8s8(0x01010101u, a2, 0);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t qw = (j < 2) ? qv.x : qv.y;
        uint32_t q16 = (qw >> ((j & 1) << 4)) & 0xFFFFu;
        int32_t dl = i8m_dp4a_u8s8(i8m_q2_u8(q16), a0, 0);
        int32_t dh_i = i8m_dp4a_u8s8(i8m_q2_u8(q16 >> 8), a2, 0);
        uint32_t sw = (j < 2) ? sv.x : sv.y;
        uint32_t sm_pair = (sw >> ((j & 1) << 4)) & 0xFFFFu;
        uint32_t sm_lo = sm_pair & 0xFFu, sm_hi = sm_pair >> 8;
        float dj = df[j], mj = mf[j];
        float pos = float(dl) * (dj * float(sm_lo & 0xFu)) + float(dh_i) * (dj * float(sm_hi & 0xFu));
        float neg = float(sl) * (mj * float(sm_lo >> 4))   + float(sh_s) * (mj * float(sm_hi >> 4));
        acc[j] = fmaf(pos - neg, da, acc[j]);
    }
}

__device__ __forceinline__ void i8m_m1x2_q3k_step(
    float acc[4], const uint2& qv, uint32_t hmv, const uint2& scv,
    const uint2& dv, const uint8_t* __restrict__ bp, int t
) {
    float da = __ldg(reinterpret_cast<const float*>(bp));
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t qw = (j < 2) ? qv.x : qv.y;
        uint32_t q16 = (qw >> ((j & 1) << 4)) & 0xFFFFu;
        uint32_t hm8 = (hmv >> (j << 3)) & 0xFFu;
        int32_t dl = i8m_dp4a_s8s8(i8m_q3_s8(q16, hm8 & 0xFu), a0, 0);
        int32_t dh_i = i8m_dp4a_s8s8(i8m_q3_s8(q16 >> 8, hm8 >> 4), a2, 0);
        uint32_t dw = (j < 2) ? dv.x : dv.y;
        float2 df2 = __half22float2(*reinterpret_cast<const half2*>(&dw));
        float dfj = (j & 1) ? df2.y : df2.x;
        uint32_t sw = (j < 2) ? scv.x : scv.y;
        uint32_t sh = (j & 1) << 4;
        int32_t sc0 = (int32_t)(sw << (24 - sh)) >> 24;
        int32_t sc1 = (int32_t)(sw << (16 - sh)) >> 24;
        acc[j] = fmaf(float(dl * sc0 + dh_i * sc1), da * dfj, acc[j]);
    }
}

__device__ __forceinline__ void i8m_m1x2_q2_0_step(
    float acc[4], const uint2& qv, const uint2* __restrict__ dp,
    const uint8_t* __restrict__ bp, int t
) {
    float da = __ldg(reinterpret_cast<const float*>(bp));
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    float df[4]; i8m_ld_half4(__ldg(dp), df);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t qw = (j < 2) ? qv.x : qv.y;
        uint32_t q16 = (qw >> ((j & 1) << 4)) & 0xFFFFu;
        uint32_t b0 = __byte_perm(0x020100FFu, 0u, q16 & 0x3333u);
        uint32_t b1 = __byte_perm(0x020100FFu, 0u, (q16 >> 2) & 0x3333u);
        int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
        acc[j] = fmaf(float(d), da * df[j], acc[j]);
    }
}

__device__ __forceinline__ void i8m_m1x2_nvfp4_step(
    float acc[4], const uint4& qv, const uint2* __restrict__ scp,
    const uint8_t* __restrict__ bp, int t
) {
    float da = __ldg(reinterpret_cast<const float*>(bp));
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    uint2 scv = __ldg(scp);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j];
        int32_t dl = i8m_dp4a_s8s8(i8m_nvfp4_p16_to_s8(u), a0, 0);
        int32_t dh_i = i8m_dp4a_s8s8(i8m_nvfp4_p16_to_s8(u >> 16), a2, 0);
        uint32_t sw = (j < 2) ? scv.x : scv.y;
        uint32_t sh = (j & 1) << 4;
        float sl = i8m_ue4m3_half((sw >> sh) & 0xFFu);
        float sf = i8m_ue4m3_half((sw >> (sh + 8)) & 0xFFu);
        acc[j] = fmaf(fmaf(float(dl), sl, float(dh_i) * sf), da, acc[j]);
    }
}

__device__ __forceinline__ void i8m_m1x2_q5_0_step(
    float acc[4], const uint4& qv, uint32_t h4, const uint2* __restrict__ dp,
    const uint8_t* __restrict__ bp, int t
) {
    float da = __ldg(reinterpret_cast<const float*>(bp));
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    float df[4]; i8m_ld_half4(__ldg(dp), df);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j], h8 = (h4 >> (j << 3)) & 0xFFu;
        uint32_t b0 = i8m_q5_to_s8(u & 0x0F0F0F0Fu, h8 & 0xFu);
        uint32_t b1 = i8m_q5_to_s8((u >> 4) & 0x0F0F0F0Fu, h8 >> 4);
        int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
        acc[j] = fmaf(float(d), da * df[j], acc[j]);
    }
}

__device__ __forceinline__ void i8m_m1x2_q1_0_step(
    float acc[4], uint32_t qv, const uint2* __restrict__ dp,
    const uint8_t* __restrict__ bp, int t
) {
    float da = __ldg(reinterpret_cast<const float*>(bp));
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    float df[4]; i8m_ld_half4(__ldg(dp), df);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t q8 = (qv >> (j << 3)) & 0xFFu;
        uint32_t b0 = i8m_q1_to_s8(q8 & 0xFu);
        uint32_t b1 = i8m_q1_to_s8(q8 >> 4);
        int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
        acc[j] = fmaf(float(d), da * df[j], acc[j]);
    }
}

__device__ __forceinline__ void i8m_m1x2_q5k_step(
    float acc[4], const uint4& qv, uint32_t h4, const uint32_t* __restrict__ smp,
    const uint2* __restrict__ ddp, const uint8_t* __restrict__ bp, int t
) {
    float da = __ldg(reinterpret_cast<const float*>(bp));
    int32_t sa = __ldg(reinterpret_cast<const int32_t*>(bp + 4));
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    uint32_t su4 = __ldg(smp), mu4 = __ldg(smp + 2);
    float df[4], mf[4];
    i8m_ld_half4(__ldg(ddp), df);
    i8m_ld_half4(__ldg(ddp + 2), mf);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j], h8 = (h4 >> (j << 3)) & 0xFFu;
        uint32_t b0 = (u & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 & 0xFu);
        uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 >> 4);
        int32_t d = i8m_dp4a_u8s8(b1, a2, i8m_dp4a_u8s8(b0, a0, 0));
        float sw = df[j] * float((su4 >> (j << 3)) & 0xFFu);
        float mn = mf[j] * float((mu4 >> (j << 3)) & 0xFFu);
        float term = float(d) * sw;
        if (t == 0) term = fmaf(-float(sa), mn, term);
        acc[j] = fmaf(term, da, acc[j]);
    }
}

__device__ __forceinline__ void i8m_m1x2_q6k_step(
    float acc[4], const uint4& qv, const uint2& hv, const uint2& scv,
    const uint2& dv, const uint8_t* __restrict__ bp, int t
) {
    float da = __ldg(reinterpret_cast<const float*>(bp));
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    const int32_t sa0_n = -(i8m_dp4a_u8s8(0x01010101u, a0, 0) << 5);
    const int32_t sa2_n = -(i8m_dp4a_u8s8(0x01010101u, a2, 0) << 5);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j];
        uint32_t hw = (j < 2) ? hv.x : hv.y;
        uint32_t h16 = (hw >> ((j & 1) << 4)) & 0xFFFFu;
        uint32_t u6_lo = (u & 0x0F0F0F0Fu) | i8m_q6_hi_u8(h16 & 0xFFu);
        uint32_t u6_hi = ((u >> 4) & 0x0F0F0F0Fu) | i8m_q6_hi_u8(h16 >> 8);
        int32_t dl = i8m_dp4a_u8s8(u6_lo, a0, sa0_n);
        int32_t dh_i = i8m_dp4a_u8s8(u6_hi, a2, sa2_n);
        uint32_t dw = (j < 2) ? dv.x : dv.y;
        float2 df2 = __half22float2(*reinterpret_cast<const half2*>(&dw));
        float dfj = (j & 1) ? df2.y : df2.x;
        uint32_t sw = (j < 2) ? scv.x : scv.y;
        uint32_t sh = (j & 1) << 4;
        int32_t sc0 = (int32_t)(sw << (24 - sh)) >> 24;
        int32_t sc1 = (int32_t)(sw << (16 - sh)) >> 24;
        acc[j] = fmaf(float(dl * sc0 + dh_i * sc1), da * dfj, acc[j]);
    }
}

template <int KIND>
__device__ __forceinline__ void i8m_m1x2_b32_4_step(
    float acc[4], const uint4& qv, const void* __restrict__ sp,
    const uint8_t* __restrict__ bp, int t
) {
    float da = __ldg(reinterpret_cast<const float*>(bp));
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    uint32_t sb4 = 0u; float sf[4];
    if constexpr (KIND == 19) sb4 = __ldg(static_cast<const uint32_t*>(sp));
    else                      i8m_ld_half4(__ldg(static_cast<const uint2*>(sp)), sf);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j], lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu, b0, b1;
        if constexpr (KIND == 17)      { b0 = __vsub4(lo, 0x08080808u); b1 = __vsub4(hi, 0x08080808u); }
        else if constexpr (KIND == 18) { b0 = i8m_iq4nl_nibs_to_s8(lo); b1 = i8m_iq4nl_nibs_to_s8(hi); }
        else                           { b0 = i8m_nvfp4_nibs_to_s8(lo); b1 = i8m_nvfp4_nibs_to_s8(hi); }
        int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
        float dj = (KIND == 19) ? i8m_e8m0_half((sb4 >> (j << 3)) & 0xFFu) : sf[j];
        acc[j] = fmaf(float(d), da * dj, acc[j]);
    }
}

__device__ __forceinline__ void i8m_m1x2_q5_1_step(
    float acc[4], const uint4& qv, uint32_t h4, const uint4& dmv,
    const uint8_t* __restrict__ bp, int t
) {
    uint2 ds = __ldg(reinterpret_cast<const uint2*>(bp));
    float da = __uint_as_float(ds.x);
    float sa_da = (t == 0) ? (float((int32_t)ds.y) * da) : 0.0f;
    uint32_t a0, a2; i8m_ld_act_m1x2(bp, t, a0, a2);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    const uint32_t dmw[4] = {dmv.x, dmv.y, dmv.z, dmv.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = qw[j], h8 = (h4 >> (j << 3)) & 0xFFu;
        uint32_t b0 = (u & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 & 0xFu);
        uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 >> 4);
        int32_t d = i8m_dp4a_u8s8(b1, a2, i8m_dp4a_u8s8(b0, a0, 0));
        float2 dmj = __half22float2(*reinterpret_cast<const half2*>(&dmw[j]));
        acc[j] = fmaf(float(d), da * dmj.x, fmaf(sa_da, dmj.y, acc[j]));
    }
}

/* EPILOGUE: 0 = store f32, 1 = atomicAdd f32, 2 = fused relu(x)^2 + ActQ8 store (32 cols/CTA = 1 exact ActQ8 block!) */
template <int KIND, int EPILOGUE>
__device__ __forceinline__ void i8m_m1x2_impl(
    void* __restrict__ out_v,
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

    const int nh = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (nh << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    /* x_per_pair encoding: 0 -> row 0 (m=1 up), 1 -> row slot (m=1 down), >1 -> row slot/xpp (m>=2 up), <0 -> row slot & out row slot/(-xpp) (m>=2 down). */
    const int act_row = (x_per_pair == 0) ? 0 : ((x_per_pair == 1 || x_per_pair < 0) ? slot : (slot / x_per_pair));
    const uint8_t* bp = act + (size_t)act_row * k_grps * 40 + (size_t)warp * 40;
    float acc[4] = {};
    int kg = warp;

    if constexpr (KIND == 0) {
        const size_t q_step = (size_t)n_blks * 128, q_stride = q_step * 8;
        const size_t s_step = (size_t)n_blks * 16,  s_stride = s_step * 8;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 128 + (nh << 6) + lane + (size_t)kg * q_step;
        const uint2* sp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * s_step;
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, sp += s_stride * 2, bp += 640) {
            uint4 l0 = i8m_ld_cs_u4(qp), h0 = i8m_ld_cs_u4(qp + 32);
            uint4 l1 = i8m_ld_cs_u4(qp + q_stride), h1 = i8m_ld_cs_u4(qp + q_stride + 32);
            i8m_m1x2_q8_0_step(acc, l0, h0, sp, bp, t);
            i8m_m1x2_q8_0_step(acc, l1, h1, sp + s_stride, bp + 320, t);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, sp += s_stride, bp += 320) {
            uint4 l0 = i8m_ld_cs_u4(qp), h0 = i8m_ld_cs_u4(qp + 32);
            i8m_m1x2_q8_0_step(acc, l0, h0, sp, bp, t);
        }
    } else if constexpr (KIND == 1) {
        const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8;
        const size_t sm_step_u32 = (size_t)n_blks * 32, sm_stride = sm_step_u32 * 8;
        const size_t dd_step_u2 = (size_t)n_blks * 32;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 64 + (nh << 5) + lane + (size_t)kg * q_step;
        const uint32_t* smp = reinterpret_cast<const uint32_t*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * sm_step_u32;
        const uint2* ddp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp2) + (size_t)nb * 16 + (grp << 1)) + nh + (size_t)(kg >> 3) * dd_step_u2;
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, smp += sm_stride * 2, ddp += dd_step_u2 * 2, bp += 640) {
            uint4 v0 = i8m_ld_cs_u4(qp);
            uint4 v1 = i8m_ld_cs_u4(qp + q_stride);
            i8m_m1x2_q4k_step(acc, v0, smp, ddp, bp, t);
            i8m_m1x2_q4k_step(acc, v1, smp + sm_stride, ddp + dd_step_u2, bp + 320, t);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, smp += sm_stride, ddp += dd_step_u2, bp += 320) {
            uint4 v0 = i8m_ld_cs_u4(qp);
            i8m_m1x2_q4k_step(acc, v0, smp, ddp, bp, t);
        }
    } else if constexpr (KIND == 2 || KIND == 3 || KIND == 4) {
        const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8;
        const size_t sc_step_u32 = (size_t)n_blks * 16, sc_stride = sc_step_u32 * 8;
        const size_t d_step_u2 = (size_t)n_blks * 16;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 64 + (nh << 5) + lane + (size_t)kg * q_step;
        const uint32_t* scp = reinterpret_cast<const uint32_t*>(static_cast<const uint2*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * sc_step_u32;
        const uint2* dp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp2) + (size_t)nb * 8 + grp) + nh + (size_t)(kg >> 3) * d_step_u2;
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, scp += sc_stride * 2, dp += d_step_u2 * 2, bp += 640) {
            uint4 v0 = i8m_ld_cs_u4(qp);
            uint4 v1 = i8m_ld_cs_u4(qp + q_stride);
            i8m_m1x2_q4c_step<KIND>(acc, v0, scp, dp, bp, t);
            i8m_m1x2_q4c_step<KIND>(acc, v1, scp + sc_stride, dp + d_step_u2, bp + 320, t);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, scp += sc_stride, dp += d_step_u2, bp += 320) {
            uint4 v0 = i8m_ld_cs_u4(qp);
            i8m_m1x2_q4c_step<KIND>(acc, v0, scp, dp, bp, t);
        }
    } else if constexpr (KIND == 5 || KIND == 6 || KIND == 9 || KIND == 10) {
        constexpr uint32_t MAG_LUT = (KIND == 9 || KIND == 10) ? 0x00090701u : 0x002B1908u;
        constexpr bool SPLIT_SC = (KIND == 6 || KIND == 10);
        const size_t m_step_u2 = (size_t)n_blks * 64, m_stride = m_step_u2 * 8;
        const size_t sc_step_u32 = (size_t)n_blks * 16, sc_stride = sc_step_u32 * 8;
        const size_t d_step_u2 = (size_t)n_blks * 16;
        const uint2* magp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)nb * 32 + lane) + nh + (size_t)kg * m_step_u2;
        const uint32_t* sgnp = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 32) + (size_t)nb * 32 + lane
        ) + nh + (size_t)kg * m_step_u2;
        const uint32_t* scp = reinterpret_cast<const uint32_t*>(static_cast<const uint2*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * sc_step_u32;
        const uint2* dp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp2) + (size_t)nb * 8 + grp) + nh + (size_t)(kg >> 3) * d_step_u2;
        #pragma unroll 1
        for (; kg < k_grps; kg += 8, magp += m_stride, sgnp += m_stride, scp += sc_stride, dp += d_step_u2, bp += 320) {
            uint2 m0 = __ldg(magp); uint32_t s0 = __ldg(sgnp);
            i8m_m1x2_iq_p3_step<MAG_LUT, SPLIT_SC>(acc, m0, s0, __ldg(scp), __ldg(dp), bp, t);
        }
    } else if constexpr (KIND == 7) {
        const size_t q_step_u2 = (size_t)n_blks * 64, q_stride = q_step_u2 * 8;
        const size_t sm_step_u2 = (size_t)n_blks * 16, sm_stride = sm_step_u2 * 8;
        const size_t dd_step_u2 = (size_t)n_blks * 32;
        const uint2* qp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)nb * 32 + lane) + nh + (size_t)kg * q_step_u2;
        const uint2* smp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * sm_step_u2;
        const uint2* ddp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp2) + (size_t)nb * 16 + (grp << 1)) + nh + (size_t)(kg >> 3) * dd_step_u2;
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, smp += sm_stride * 2, ddp += dd_step_u2 * 2, bp += 640) {
            uint2 v0 = __ldg(qp), v1 = __ldg(qp + q_stride);
            i8m_m1x2_q2k_step(acc, v0, smp, ddp, bp, t);
            i8m_m1x2_q2k_step(acc, v1, smp + sm_stride, ddp + dd_step_u2, bp + 320, t);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, smp += sm_stride, ddp += dd_step_u2, bp += 320) {
            uint2 v0 = __ldg(qp);
            i8m_m1x2_q2k_step(acc, v0, smp, ddp, bp, t);
        }
    } else if constexpr (KIND == 8) {
        const uint4* SCD = static_cast<const uint4*>(vp2);
        const size_t q_step_u2 = (size_t)n_blks * 64, q_stride = q_step_u2 * 8;
        const size_t sc_step_u2 = (size_t)n_blks * 16, sc_stride = sc_step_u2 * 8;
        const size_t d_step_u2 = (size_t)n_blks * 16;
        const uint2* qp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)nb * 32 + lane) + nh + (size_t)kg * q_step_u2;
        const uint32_t* hmp = reinterpret_cast<const uint32_t*>(static_cast<const uint2*>(vp1) + (size_t)nb * 32 + lane) + nh + (size_t)kg * q_step_u2;
        const uint2* scp = reinterpret_cast<const uint2*>(SCD + (size_t)nb * 8 + grp) + nh + (size_t)kg * sc_step_u2;
        const uint2* dp = reinterpret_cast<const uint2*>(SCD + (size_t)k_grps * n_blks * 8 + (size_t)nb * 8 + grp) + nh + (size_t)(kg >> 3) * d_step_u2;
        #pragma unroll 1
        for (; kg < k_grps; kg += 8, qp += q_stride, hmp += q_stride, scp += sc_stride, dp += d_step_u2, bp += 320) {
            uint2 v0 = __ldg(qp); uint32_t h0 = __ldg(hmp);
            i8m_m1x2_q3k_step(acc, v0, h0, __ldg(scp), __ldg(dp), bp, t);
        }
    } else if constexpr (KIND == 11) {
        const size_t q_step_u2 = (size_t)n_blks * 64, q_stride = q_step_u2 * 8;
        const size_t d_step_u2 = (size_t)n_blks * 16, d_stride = d_step_u2 * 4;
        const uint2* qp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)nb * 32 + lane) + nh + (size_t)kg * q_step_u2;
        const uint2* dp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)(kg >> 1) * d_step_u2;
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, dp += d_stride * 2, bp += 640) {
            uint2 v0 = __ldg(qp), v1 = __ldg(qp + q_stride);
            i8m_m1x2_q2_0_step(acc, v0, dp, bp, t);
            i8m_m1x2_q2_0_step(acc, v1, dp + d_stride, bp + 320, t);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, dp += d_stride, bp += 320) {
            uint2 v0 = __ldg(qp);
            i8m_m1x2_q2_0_step(acc, v0, dp, bp, t);
        }
    } else if constexpr (KIND == 12) {
        const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8;
        const size_t sc_step_u2 = (size_t)n_blks * 16, sc_stride = sc_step_u2 * 8;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 64 + (nh << 5) + lane + (size_t)kg * q_step;
        const uint2* scp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * sc_step_u2;
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, scp += sc_stride * 2, bp += 640) {
            uint4 v0 = i8m_ld_cs_u4(qp);
            uint4 v1 = i8m_ld_cs_u4(qp + q_stride);
            i8m_m1x2_nvfp4_step(acc, v0, scp, bp, t);
            i8m_m1x2_nvfp4_step(acc, v1, scp + sc_stride, bp + 320, t);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, scp += sc_stride, bp += 320) {
            uint4 v0 = i8m_ld_cs_u4(qp);
            i8m_m1x2_nvfp4_step(acc, v0, scp, bp, t);
        }
    } else if constexpr (KIND == 13) {
        const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8;
        const size_t h_step_u32 = (size_t)n_blks * 64, h_stride = h_step_u32 * 8;
        const size_t d_step_u2 = (size_t)n_blks * 16, d_stride = d_step_u2 * 8;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 64 + (nh << 5) + lane + (size_t)kg * q_step;
        const uint32_t* hp = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64) + (size_t)nb * 32 + lane
        ) + nh + (size_t)kg * h_step_u32;
        const uint2* dp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * d_step_u2;
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, hp += h_stride * 2, dp += d_stride * 2, bp += 640) {
            uint4 v0 = i8m_ld_cs_u4(qp), v1 = i8m_ld_cs_u4(qp + q_stride);
            uint32_t h0 = __ldg(hp), h1 = __ldg(hp + h_stride);
            i8m_m1x2_q5_0_step(acc, v0, h0, dp, bp, t);
            i8m_m1x2_q5_0_step(acc, v1, h1, dp + d_stride, bp + 320, t);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, hp += h_stride, dp += d_stride, bp += 320) {
            uint4 v0 = i8m_ld_cs_u4(qp); uint32_t h0 = __ldg(hp);
            i8m_m1x2_q5_0_step(acc, v0, h0, dp, bp, t);
        }
    } else if constexpr (KIND == 14) {
        const size_t q_step_u32 = (size_t)n_blks * 64, q_stride = q_step_u32 * 8;
        const size_t d_step_u2 = (size_t)n_blks * 16, d_stride = d_step_u2 * 2;
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(static_cast<const uint2*>(vp0) + (size_t)nb * 32 + lane) + nh + (size_t)kg * q_step_u32;
        const uint2* dp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)(kg >> 2) * d_step_u2;
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, dp += d_stride * 2, bp += 640) {
            uint32_t v0 = __ldg(qp), v1 = __ldg(qp + q_stride);
            i8m_m1x2_q1_0_step(acc, v0, dp, bp, t);
            i8m_m1x2_q1_0_step(acc, v1, dp + d_stride, bp + 320, t);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, dp += d_stride, bp += 320) {
            uint32_t v0 = __ldg(qp);
            i8m_m1x2_q1_0_step(acc, v0, dp, bp, t);
        }
    } else if constexpr (KIND == 15) {
        const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8;
        const size_t h_step_u32 = (size_t)n_blks * 64, h_stride = h_step_u32 * 8;
        const size_t sm_step_u32 = (size_t)n_blks * 32, sm_stride = sm_step_u32 * 8;
        const size_t dd_step_u2 = (size_t)n_blks * 32;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 64 + (nh << 5) + lane + (size_t)kg * q_step;
        const uint32_t* hp = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64) + (size_t)nb * 32 + lane
        ) + nh + (size_t)kg * h_step_u32;
        const uint32_t* smp = reinterpret_cast<const uint32_t*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * sm_step_u32;
        const uint2* ddp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp2) + (size_t)nb * 16 + (grp << 1)) + nh + (size_t)(kg >> 3) * dd_step_u2;
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, hp += h_stride * 2, smp += sm_stride * 2, ddp += dd_step_u2 * 2, bp += 640) {
            uint4 v0 = i8m_ld_cs_u4(qp), v1 = i8m_ld_cs_u4(qp + q_stride);
            uint32_t h0 = __ldg(hp), h1 = __ldg(hp + h_stride);
            i8m_m1x2_q5k_step(acc, v0, h0, smp, ddp, bp, t);
            i8m_m1x2_q5k_step(acc, v1, h1, smp + sm_stride, ddp + dd_step_u2, bp + 320, t);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, hp += h_stride, smp += sm_stride, ddp += dd_step_u2, bp += 320) {
            uint4 v0 = i8m_ld_cs_u4(qp); uint32_t h0 = __ldg(hp);
            i8m_m1x2_q5k_step(acc, v0, h0, smp, ddp, bp, t);
        }
    } else if constexpr (KIND == 16) {
        const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8;
        const size_t h_step_u2 = (size_t)n_blks * 64, h_stride = h_step_u2 * 8;
        const size_t sc_step_u2 = (size_t)n_blks * 16, sc_stride = sc_step_u2 * 8;
        const size_t d_step_u2 = (size_t)n_blks * 16;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 64 + (nh << 5) + lane + (size_t)kg * q_step;
        const uint2* hp = reinterpret_cast<const uint2*>(
            static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64 + (size_t)nb * 32 + lane
        ) + nh + (size_t)kg * h_step_u2;
        const uint2* scp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * sc_step_u2;
        const uint2* dp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp2) + (size_t)nb * 8 + grp) + nh + (size_t)(kg >> 3) * d_step_u2;
        #pragma unroll 1
        for (; kg < k_grps; kg += 8, qp += q_stride, hp += h_stride, scp += sc_stride, dp += d_step_u2, bp += 320) {
            uint4 v0 = i8m_ld_cs_u4(qp);
            i8m_m1x2_q6k_step(acc, v0, __ldg(hp), __ldg(scp), __ldg(dp), bp, t);
        }
    } else if constexpr (KIND == 17 || KIND == 18 || KIND == 19) {
        const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8;
        const size_t s_step = (size_t)n_blks * 16, s_stride = s_step * 8;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 64 + (nh << 5) + lane + (size_t)kg * q_step;
        if constexpr (KIND == 19) {
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(static_cast<const uint2*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * s_step;
            #pragma unroll 1
            for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, sp += s_stride * 2, bp += 640) {
                uint4 v0 = i8m_ld_cs_u4(qp), v1 = i8m_ld_cs_u4(qp + q_stride);
                i8m_m1x2_b32_4_step<KIND>(acc, v0, sp, bp, t);
                i8m_m1x2_b32_4_step<KIND>(acc, v1, sp + s_stride, bp + 320, t);
            }
            for (; kg < k_grps; kg += 8, qp += q_stride, sp += s_stride, bp += 320) {
                uint4 v0 = i8m_ld_cs_u4(qp);
                i8m_m1x2_b32_4_step<KIND>(acc, v0, sp, bp, t);
            }
        } else {
            const uint2* sp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * s_step;
            #pragma unroll 1
            for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, sp += s_stride * 2, bp += 640) {
                uint4 v0 = i8m_ld_cs_u4(qp), v1 = i8m_ld_cs_u4(qp + q_stride);
                i8m_m1x2_b32_4_step<KIND>(acc, v0, sp, bp, t);
                i8m_m1x2_b32_4_step<KIND>(acc, v1, sp + s_stride, bp + 320, t);
            }
            for (; kg < k_grps; kg += 8, qp += q_stride, sp += s_stride, bp += 320) {
                uint4 v0 = i8m_ld_cs_u4(qp);
                i8m_m1x2_b32_4_step<KIND>(acc, v0, sp, bp, t);
            }
        }
    } else if constexpr (KIND == 20) {
        const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 8;
        const size_t h_step_u32 = (size_t)n_blks * 64, h_stride = h_step_u32 * 8;
        const size_t d_step = (size_t)n_blks * 16, d_stride = d_step * 8;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 64 + (nh << 5) + lane + (size_t)kg * q_step;
        const uint32_t* hp = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64) + (size_t)nb * 32 + lane
        ) + nh + (size_t)kg * h_step_u32;
        const uint4* dp = static_cast<const uint4*>(vp1) + (size_t)nb * 16 + (grp << 1) + nh + (size_t)kg * d_step;
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, hp += h_stride * 2, dp += d_stride * 2, bp += 640) {
            uint4 v0 = i8m_ld_cs_u4(qp), v1 = i8m_ld_cs_u4(qp + q_stride);
            uint32_t h0 = __ldg(hp), h1 = __ldg(hp + h_stride);
            i8m_m1x2_q5_1_step(acc, v0, h0, __ldg(dp), bp, t);
            i8m_m1x2_q5_1_step(acc, v1, h1, __ldg(dp + d_stride), bp + 320, t);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, hp += h_stride, dp += d_stride, bp += 320) {
            uint4 v0 = i8m_ld_cs_u4(qp); uint32_t h0 = __ldg(hp);
            i8m_m1x2_q5_1_step(acc, v0, h0, __ldg(dp), bp, t);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc[j] += __shfl_down_sync(0xFFFFFFFFu, acc[j], 2);
        acc[j] += __shfl_down_sync(0xFFFFFFFFu, acc[j], 1);
    }
    if constexpr (EPILOGUE == 2) {
        if (t == 0) {
            float* wp = i8m_sr + warp * 32 + grp;
            #pragma unroll
            for (int j = 0; j < 4; ++j) wp[j * 8] = acc[j];
        }
        __syncthreads();
        if (warp == 0) {
            int col = n0 + lane;
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += i8m_sr[w * 32 + lane];
            float v = (col < N_real && s > 0.0f) ? (s * s) : 0.0f;
            uint8_t* dst = static_cast<uint8_t*>(out_v) + ((size_t)slot * (N_real >> 5) + (n0 >> 5)) * 40;
            i8m_warp_store_act_q8_nonneg(dst, lane, v);
        }
    } else {
        constexpr bool ACCUM_OUT = (EPILOGUE == 1);
        float* out = static_cast<float*>(out_v);
        if (warp > 0 && t == 0) {
            float* wp = i8m_sr + (warp - 1) * 32 + grp;
            #pragma unroll
            for (int j = 0; j < 4; ++j) wp[j * 8] = acc[j];
        }
        __syncthreads();
        if (warp == 0 && t == 0) {
            float rw = weights ? weights[slot] : 1.0f;
            const int orow = (x_per_pair < 0) ? (slot / (-x_per_pair)) : 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int col = n0 + j * 8 + grp;
                if (col < N_real) {
                    float s = acc[j];
                    #pragma unroll
                    for (int w = 0; w < 7; ++w) s += i8m_sr[w * 32 + j * 8 + grp];
                    if (ACCUM_OUT) atomicAdd(&out[(size_t)orow * N_real + col], s * rw);
                    else out[(size_t)slot * N_real + col] = s * rw;
                }
            }
        }
    }
}

#define DECL_I8_MOE_M1X2(name, K, ACC) \
extern "C" __global__ __launch_bounds__(256, 5) void name( \
    float* o, const uint8_t* a, const uint32_t* e, \
    const uint64_t* p0, const uint64_t* p1, const uint64_t* p2, const float* w, \
    int KK, int N, int xpp \
) { i8m_m1x2_impl<K, (ACC) ? 1 : 0>(o, a, e, p0, p1, p2, w, KK, N, xpp); }

#define DECL_I8_MOE_M1X2_SQRELU_Q8(name, K) \
extern "C" __global__ __launch_bounds__(256, 5) void name( \
    uint8_t* o, const uint8_t* a, const uint32_t* e, \
    const uint64_t* p0, const uint64_t* p1, const uint64_t* p2, const float* w, \
    int KK, int N, int xpp \
) { i8m_m1x2_impl<K, 2>(o, a, e, p0, p1, p2, w, KK, N, xpp); }

DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q8_0,      0, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q8_0_acc,  0, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q4k,       1, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q4k_acc,   1, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq3s,      2, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq3s_acc,  2, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq3xxs,     3, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq3xxs_acc, 3, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq4xs,     4, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq4xs_acc, 4, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq2xxs,     5, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq2xxs_acc, 5, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq2,       6, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq2_acc,   6, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q2k,       7, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q2k_acc,   7, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q3k,       8, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q3k_acc,   8, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq1s,      9, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq1s_acc,  9, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq1m,      10, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq1m_acc,  10, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q2_0,      11, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q2_0_acc,  11, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_nvfp4,     12, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_nvfp4_acc, 12, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q5_0,      13, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q5_0_acc,  13, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q1_0,      14, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q1_0_acc,  14, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q5k,       15, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q5k_acc,   15, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q6k,       16, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q6k_acc,   16, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q4_0,      17, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q4_0_acc,  17, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq4nl,     18, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_iq4nl_acc, 18, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_mxfp4,     19, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_mxfp4_acc, 19, true)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q5_1,      20, false)
DECL_I8_MOE_M1X2(tllm_i8_moe_m1x2_q5_1_acc,  20, true)

DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_q8_0_sqrelu_q8,   0)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_q4k_sqrelu_q8,    1)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_iq3s_sqrelu_q8,   2)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_iq3xxs_sqrelu_q8, 3)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_iq4xs_sqrelu_q8,  4)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_iq2xxs_sqrelu_q8, 5)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_iq2_sqrelu_q8,    6)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_q2k_sqrelu_q8,    7)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_q3k_sqrelu_q8,    8)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_iq1s_sqrelu_q8,   9)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_iq1m_sqrelu_q8,   10)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_q2_0_sqrelu_q8,   11)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_nvfp4_sqrelu_q8,  12)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_q5_0_sqrelu_q8,   13)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_q1_0_sqrelu_q8,   14)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_q5k_sqrelu_q8,    15)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_q6k_sqrelu_q8,    16)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_q4_0_sqrelu_q8,   17)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_iq4nl_sqrelu_q8,  18)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_mxfp4_sqrelu_q8,  19)
DECL_I8_MOE_M1X2_SQRELU_Q8(tllm_i8_moe_m1x2_q5_1_sqrelu_q8,   20)


/* ============================================================================================
 * Wave 12C: 16-Warp `m1x2w16` (`512 threads, 32 cols/CTA = 1 exact ActQ8 block`) fused
 * `sqrelu_q8` for low-CTA `M=1` shapes (e.g. Cascade-3 EP2 `up_sh` 58 CTAs & `up` 174 CTAs),
 * doubling active warps/SM while preserving single-CTA 32-col `ActQ8` quantization.
 * ============================================================================================ */
template <int KIND>
__device__ __forceinline__ void i8m_m1x2w16_sqrelu_q8_impl(
    uint8_t* __restrict__ out_act,
    const uint8_t* __restrict__ act,
    const uint32_t* __restrict__ eids,
    const uint64_t* __restrict__ p0_ptrs,
    const uint64_t* __restrict__ p1_ptrs,
    const uint64_t* __restrict__ p2_ptrs,
    int K, int N_real, int x_per_pair
) {
    const int slot = blockIdx.y;
    const uint32_t eid = eids[slot];
    const void* vp0 = reinterpret_cast<const void*>(p0_ptrs[eid]);
    const void* vp1 = reinterpret_cast<const void*>(p1_ptrs[eid]);
    if (!vp0 || !vp1) return;
    const void* vp2 = p2_ptrs ? reinterpret_cast<const void*>(p2_ptrs[eid]) : nullptr;

    const int nh = blockIdx.x & 1, nb = blockIdx.x >> 1;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (nh << 5);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const uint8_t* bp = act + (x_per_pair ? ((size_t)slot * k_grps * 40) : 0) + (size_t)warp * 40;
    float acc[4] = {};
    int kg = warp;

    if constexpr (KIND == 0) {
        const size_t q_step = (size_t)n_blks * 128, q_stride = q_step * 16;
        const size_t s_step = (size_t)n_blks * 16,  s_stride = s_step * 16;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 128 + (nh << 6) + lane + (size_t)kg * q_step;
        const uint2* sp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * s_step;
        #pragma unroll 1
        for (; kg + 16 < k_grps; kg += 32, qp += q_stride * 2, sp += s_stride * 2, bp += 1280) {
            uint4 l0 = i8m_ld_cs_u4(qp), h0 = i8m_ld_cs_u4(qp + 32);
            uint4 l1 = i8m_ld_cs_u4(qp + q_stride), h1 = i8m_ld_cs_u4(qp + q_stride + 32);
            i8m_m1x2_q8_0_step(acc, l0, h0, sp, bp, t);
            i8m_m1x2_q8_0_step(acc, l1, h1, sp + s_stride, bp + 640, t);
        }
        for (; kg < k_grps; kg += 16, qp += q_stride, sp += s_stride, bp += 640) {
            uint4 l0 = i8m_ld_cs_u4(qp), h0 = i8m_ld_cs_u4(qp + 32);
            i8m_m1x2_q8_0_step(acc, l0, h0, sp, bp, t);
        }
    } else if constexpr (KIND == 1) {
        const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 16;
        const size_t sm_step_u32 = (size_t)n_blks * 32, sm_stride = sm_step_u32 * 16;
        const size_t dd_step_u2 = (size_t)n_blks * 32, dd_stride = dd_step_u2 * 2;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 64 + (nh << 5) + lane + (size_t)kg * q_step;
        const uint32_t* smp = reinterpret_cast<const uint32_t*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * sm_step_u32;
        const uint2* ddp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp2) + (size_t)nb * 16 + (grp << 1)) + nh + (size_t)(kg >> 3) * dd_step_u2;
        #pragma unroll 1
        for (; kg + 16 < k_grps; kg += 32, qp += q_stride * 2, smp += sm_stride * 2, ddp += dd_stride * 2, bp += 1280) {
            uint4 v0 = i8m_ld_cs_u4(qp), v1 = i8m_ld_cs_u4(qp + q_stride);
            i8m_m1x2_q4k_step(acc, v0, smp, ddp, bp, t);
            i8m_m1x2_q4k_step(acc, v1, smp + sm_stride, ddp + dd_stride, bp + 640, t);
        }
        for (; kg < k_grps; kg += 16, qp += q_stride, smp += sm_stride, ddp += dd_stride, bp += 640) {
            uint4 v0 = i8m_ld_cs_u4(qp);
            i8m_m1x2_q4k_step(acc, v0, smp, ddp, bp, t);
        }
    } else if constexpr (KIND == 13) {
        const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 16;
        const size_t h_step_u32 = (size_t)n_blks * 64, h_stride = h_step_u32 * 16;
        const size_t d_step_u2 = (size_t)n_blks * 16, d_stride = d_step_u2 * 16;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 64 + (nh << 5) + lane + (size_t)kg * q_step;
        const uint32_t* hp = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64) + (size_t)nb * 32 + lane
        ) + nh + (size_t)kg * h_step_u32;
        const uint2* dp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp) + nh + (size_t)kg * d_step_u2;
        #pragma unroll 1
        for (; kg + 16 < k_grps; kg += 32, qp += q_stride * 2, hp += h_stride * 2, dp += d_stride * 2, bp += 1280) {
            uint4 v0 = i8m_ld_cs_u4(qp), v1 = i8m_ld_cs_u4(qp + q_stride);
            uint32_t h0 = __ldg(hp), h1 = __ldg(hp + h_stride);
            i8m_m1x2_q5_0_step(acc, v0, h0, dp, bp, t);
            i8m_m1x2_q5_0_step(acc, v1, h1, dp + d_stride, bp + 640, t);
        }
        for (; kg < k_grps; kg += 16, qp += q_stride, hp += h_stride, dp += d_stride, bp += 640) {
            uint4 v0 = i8m_ld_cs_u4(qp); uint32_t h0 = __ldg(hp);
            i8m_m1x2_q5_0_step(acc, v0, h0, dp, bp, t);
        }
    } else if constexpr (KIND == 20) {
        const size_t q_step = (size_t)n_blks * 64, q_stride = q_step * 16;
        const size_t h_step_u32 = (size_t)n_blks * 64, h_stride = h_step_u32 * 16;
        const size_t d_step = (size_t)n_blks * 16, d_stride = d_step * 16;
        const uint4* qp = static_cast<const uint4*>(vp0) + (size_t)nb * 64 + (nh << 5) + lane + (size_t)kg * q_step;
        const uint32_t* hp = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64) + (size_t)nb * 32 + lane
        ) + nh + (size_t)kg * h_step_u32;
        const uint4* dp = static_cast<const uint4*>(vp1) + (size_t)nb * 16 + (grp << 1) + nh + (size_t)kg * d_step;
        #pragma unroll 1
        for (; kg + 16 < k_grps; kg += 32, qp += q_stride * 2, hp += h_stride * 2, dp += d_stride * 2, bp += 1280) {
            uint4 v0 = i8m_ld_cs_u4(qp), v1 = i8m_ld_cs_u4(qp + q_stride);
            uint32_t h0 = __ldg(hp), h1 = __ldg(hp + h_stride);
            i8m_m1x2_q5_1_step(acc, v0, h0, __ldg(dp), bp, t);
            i8m_m1x2_q5_1_step(acc, v1, h1, __ldg(dp + d_stride), bp + 640, t);
        }
        for (; kg < k_grps; kg += 16, qp += q_stride, hp += h_stride, dp += d_stride, bp += 640) {
            uint4 v0 = i8m_ld_cs_u4(qp); uint32_t h0 = __ldg(hp);
            i8m_m1x2_q5_1_step(acc, v0, h0, __ldg(dp), bp, t);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc[j] += __shfl_down_sync(0xFFFFFFFFu, acc[j], 2);
        acc[j] += __shfl_down_sync(0xFFFFFFFFu, acc[j], 1);
    }
    if (t == 0) {
        float* wp = i8m_sr + warp * 32 + grp;
        #pragma unroll
        for (int j = 0; j < 4; ++j) wp[j * 8] = acc[j];
    }
    __syncthreads();
    if (warp == 0) {
        int col = n0 + lane;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) s += i8m_sr[w * 32 + lane];
        float v = (col < N_real && s > 0.0f) ? (s * s) : 0.0f;
        uint8_t* dst = out_act + ((size_t)slot * (N_real >> 5) + (n0 >> 5)) * 40;
        i8m_warp_store_act_q8_nonneg(dst, lane, v);
    }
}

#define DECL_I8_MOE_W16_SQRELU_Q8(name, K) \
extern "C" __global__ __launch_bounds__(512, 2) void name( \
    uint8_t* o, const uint8_t* a, const uint32_t* e, \
    const uint64_t* p0, const uint64_t* p1, const uint64_t* p2, \
    int KK, int N, int xpp \
) { i8m_m1x2w16_sqrelu_q8_impl<K>(o, a, e, p0, p1, p2, KK, N, xpp); }

DECL_I8_MOE_W16_SQRELU_Q8(tllm_i8_moe_m1x2w16_q8_0_sqrelu_q8, 0)
DECL_I8_MOE_W16_SQRELU_Q8(tllm_i8_moe_m1x2w16_q4k_sqrelu_q8,  1)
DECL_I8_MOE_W16_SQRELU_Q8(tllm_i8_moe_m1x2w16_q5_0_sqrelu_q8, 13)
DECL_I8_MOE_W16_SQRELU_Q8(tllm_i8_moe_m1x2w16_q5_1_sqrelu_q8, 20)


/* ============================================================================================
 * Wave 12C: 16-col `m1x4` (`256 threads = 8 warps, 16 cols/CTA`, `__launch_bounds__(256, 6)`)
 * for `Q4_K` / `Q5_0` / `Q5_1` `M=1` MoE `down` & `down_sh` (2x CTAs on small-N projections!).
 * ============================================================================================ */
__device__ __forceinline__ void i8m_ld_half2(uint32_t v, float out_f[2]) {
    float2 f = __half22float2(*reinterpret_cast<const half2*>(&v));
    out_f[0] = f.x; out_f[1] = f.y;
}

template <int KIND, bool ACCUM_OUT>
__device__ __forceinline__ void i8m_m1x4_impl(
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

    const int jp = blockIdx.x & 3, nb = blockIdx.x >> 2;
    const int n_blks = (N_real + 63) >> 6, k_grps = K >> 5;
    const int n0 = (nb << 6) + (jp << 4);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t = lane & 3;
    const uint8_t* bp = act + (x_per_pair ? ((size_t)slot * k_grps * 40) : 0) + (size_t)warp * 40;
    float acc[2] = {};
    int kg = warp;

    if constexpr (KIND == 1) {
        const size_t q_step_u2 = (size_t)n_blks * 128, q_stride = q_step_u2 * 8;
        const size_t sm_step_u16 = (size_t)n_blks * 64, sm_stride = sm_step_u16 * 8;
        const size_t dd_step_u32 = (size_t)n_blks * 64;
        const uint2* qp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)nb * 64)
                        + ((jp & 2) << 5) + (lane << 1) + (jp & 1) + (size_t)kg * q_step_u2;
        const uint16_t* smp = reinterpret_cast<const uint16_t*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp)
                            + jp + (size_t)kg * sm_step_u16;
        const uint32_t* ddp = reinterpret_cast<const uint32_t*>(static_cast<const uint4*>(vp2) + (size_t)nb * 16 + (grp << 1))
                            + jp + (size_t)(kg >> 3) * dd_step_u32;
        auto step_q4k2 = [&](const uint2& qv, const uint16_t* sp, const uint32_t* dp, const uint8_t* abp) {
            uint2 ds = __ldg(reinterpret_cast<const uint2*>(abp));
            float da = __uint_as_float(ds.x);
            float sa_neg_da = (t == 0) ? (-float((int32_t)ds.y) * da) : 0.0f;
            uint32_t a0, a2; i8m_ld_act_m1x2(abp, t, a0, a2);
            uint32_t su2 = __ldg(sp), mu2 = __ldg(sp + 4);
            float df[2], mf[2];
            i8m_ld_half2(__ldg(dp), df);
            i8m_ld_half2(__ldg(dp + 4), mf);
            const uint32_t qw[2] = {qv.x, qv.y};
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t u = qw[j];
                int32_t d = i8m_dp4a_u8s8((u >> 4) & 0x0F0F0F0Fu, a2, i8m_dp4a_u8s8(u & 0x0F0F0F0Fu, a0, 0));
                int32_t su = (int32_t)((su2 >> (j << 3)) & 0xFFu);
                int32_t mu = (int32_t)((mu2 >> (j << 3)) & 0xFFu);
                acc[j] = fmaf(float(d * su), da * df[j], fmaf(float(mu), sa_neg_da * mf[j], acc[j]));
            }
        };
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, smp += sm_stride * 2, ddp += dd_step_u32 * 2, bp += 640) {
            uint2 v0 = __ldg(qp), v1 = __ldg(qp + q_stride);
            step_q4k2(v0, smp, ddp, bp);
            step_q4k2(v1, smp + sm_stride, ddp + dd_step_u32, bp + 320);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, smp += sm_stride, ddp += dd_step_u32, bp += 320) {
            step_q4k2(__ldg(qp), smp, ddp, bp);
        }
    } else if constexpr (KIND == 13) {
        const size_t q_step_u2 = (size_t)n_blks * 128, q_stride = q_step_u2 * 8;
        const size_t h_step_u16 = (size_t)n_blks * 128, h_stride = h_step_u16 * 8;
        const size_t d_step_u32 = (size_t)n_blks * 32, d_stride = d_step_u32 * 8;
        const uint2* qp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)nb * 64)
                        + ((jp & 2) << 5) + (lane << 1) + (jp & 1) + (size_t)kg * q_step_u2;
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(
            static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64
        ) + (size_t)nb * 128 + (lane << 2) + jp + (size_t)kg * h_step_u16;
        const uint32_t* dp = reinterpret_cast<const uint32_t*>(static_cast<const uint4*>(vp1) + (size_t)nb * 8 + grp)
                           + jp + (size_t)kg * d_step_u32;
        auto step_q50_2 = [&](const uint2& qv, uint32_t h2, uint32_t dv, const uint8_t* abp) {
            float da = __ldg(reinterpret_cast<const float*>(abp));
            uint32_t a0, a2; i8m_ld_act_m1x2(abp, t, a0, a2);
            float df[2]; i8m_ld_half2(dv, df);
            const uint32_t qw[2] = {qv.x, qv.y};
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t u = qw[j], h8 = (h2 >> (j << 3)) & 0xFFu;
                uint32_t b0 = i8m_q5_to_s8(u & 0x0F0F0F0Fu, h8 & 0xFu);
                uint32_t b1 = i8m_q5_to_s8((u >> 4) & 0x0F0F0F0Fu, h8 >> 4);
                int32_t d = i8m_dp4a_s8s8(b1, a2, i8m_dp4a_s8s8(b0, a0, 0));
                acc[j] = fmaf(float(d), da * df[j], acc[j]);
            }
        };
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, hp += h_stride * 2, dp += d_stride * 2, bp += 640) {
            uint2 v0 = __ldg(qp), v1 = __ldg(qp + q_stride);
            uint32_t h0 = __ldg(hp), h1 = __ldg(hp + h_stride);
            step_q50_2(v0, h0, __ldg(dp), bp);
            step_q50_2(v1, h1, __ldg(dp + d_stride), bp + 320);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, hp += h_stride, dp += d_stride, bp += 320) {
            step_q50_2(__ldg(qp), __ldg(hp), __ldg(dp), bp);
        }
    } else if constexpr (KIND == 20) {
        const size_t q_step_u2 = (size_t)n_blks * 128, q_stride = q_step_u2 * 8;
        const size_t h_step_u16 = (size_t)n_blks * 128, h_stride = h_step_u16 * 8;
        const size_t d_step_u2 = (size_t)n_blks * 32, d_stride = d_step_u2 * 8;
        const uint2* qp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp0) + (size_t)nb * 64)
                        + ((jp & 2) << 5) + (lane << 1) + (jp & 1) + (size_t)kg * q_step_u2;
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(
            static_cast<const uint4*>(vp0) + (size_t)k_grps * n_blks * 64
        ) + (size_t)nb * 128 + (lane << 2) + jp + (size_t)kg * h_step_u16;
        const uint2* dp = reinterpret_cast<const uint2*>(static_cast<const uint4*>(vp1) + (size_t)nb * 16 + (grp << 1))
                        + jp + (size_t)kg * d_step_u2;
        auto step_q51_2 = [&](const uint2& qv, uint32_t h2, const uint2& dmv, const uint8_t* abp) {
            uint2 ds = __ldg(reinterpret_cast<const uint2*>(abp));
            float da = __uint_as_float(ds.x);
            float sa_da = (t == 0) ? (float((int32_t)ds.y) * da) : 0.0f;
            uint32_t a0, a2; i8m_ld_act_m1x2(abp, t, a0, a2);
            const uint32_t qw[2] = {qv.x, qv.y};
            const uint32_t dmw[2] = {dmv.x, dmv.y};
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t u = qw[j], h8 = (h2 >> (j << 3)) & 0xFFu;
                uint32_t b0 = (u & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 & 0xFu);
                uint32_t b1 = ((u >> 4) & 0x0F0F0F0Fu) | i8m_q5_hi_u8(h8 >> 4);
                int32_t d = i8m_dp4a_u8s8(b1, a2, i8m_dp4a_u8s8(b0, a0, 0));
                float2 dmj = __half22float2(*reinterpret_cast<const half2*>(&dmw[j]));
                acc[j] = fmaf(float(d), da * dmj.x, fmaf(sa_da, dmj.y, acc[j]));
            }
        };
        #pragma unroll 1
        for (; kg + 8 < k_grps; kg += 16, qp += q_stride * 2, hp += h_stride * 2, dp += d_stride * 2, bp += 640) {
            uint2 v0 = __ldg(qp), v1 = __ldg(qp + q_stride);
            step_q51_2(v0, __ldg(hp), __ldg(dp), bp);
            step_q51_2(v1, __ldg(hp + h_stride), __ldg(dp + d_stride), bp + 320);
        }
        for (; kg < k_grps; kg += 8, qp += q_stride, hp += h_stride, dp += d_stride, bp += 320) {
            step_q51_2(__ldg(qp), __ldg(hp), __ldg(dp), bp);
        }
    }

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        acc[j] += __shfl_down_sync(0xFFFFFFFFu, acc[j], 2);
        acc[j] += __shfl_down_sync(0xFFFFFFFFu, acc[j], 1);
    }
    if (warp > 0 && t == 0) {
        float* wp = i8m_sr + (warp - 1) * 16 + grp;
        wp[0] = acc[0];
        wp[8] = acc[1];
    }
    __syncthreads();
    if (warp == 0 && t == 0) {
        float rw = weights ? weights[slot] : 1.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int col = n0 + j * 8 + grp;
            if (col < N_real) {
                float s = acc[j];
                #pragma unroll
                for (int w = 0; w < 7; ++w) s += i8m_sr[w * 16 + j * 8 + grp];
                if (ACCUM_OUT) atomicAdd(&out[col], s * rw);
                else out[(size_t)slot * N_real + col] = s * rw;
            }
        }
    }
}

#define DECL_I8_MOE_M1X4(name, K, ACC, OCC) \
extern "C" __global__ __launch_bounds__(256, OCC) void name( \
    float* o, const uint8_t* a, const uint32_t* e, \
    const uint64_t* p0, const uint64_t* p1, const uint64_t* p2, const float* w, \
    int KK, int N, int xpp \
) { i8m_m1x4_impl<K, ACC>(o, a, e, p0, p1, p2, w, KK, N, xpp); }

DECL_I8_MOE_M1X4(tllm_i8_moe_m1x4_q4k,      1, false, 6)
DECL_I8_MOE_M1X4(tllm_i8_moe_m1x4_q4k_acc,  1, true,  6)
DECL_I8_MOE_M1X4(tllm_i8_moe_m1x4_q5_0,     13, false, 6)
DECL_I8_MOE_M1X4(tllm_i8_moe_m1x4_q5_0_acc, 13, true,  6)
DECL_I8_MOE_M1X4(tllm_i8_moe_m1x4_q5_1,     20, false, 5)
DECL_I8_MOE_M1X4(tllm_i8_moe_m1x4_q5_1_acc, 20, true,  5)
