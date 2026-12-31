/*
 * Direct GPU GGUF -> Canonical `TLLM-W4` Marlin-tile repack kernels.
 *
 * One pass from raw GGUF bytes directly into `(out_q4, out_s, out_mn)` with ZERO
 * intermediate `[N, K]` staging buffer. Single source of truth for IQ grids via
 * auto-generated `../common/iq_grids.h`.
 *
 * Launch for all kernels:
 *   1 warp (32 threads) = 1 `[k_slab=16, n_blk=64]` tile.
 *   blockDim = (128, 1, 1)  (4 warps/CTA)
 *   gridDim  = (ceil((K/16) * (N_pad/64) / 4), 1, 1)
 */

#include <cuda_fp16.h>
#include <stdint.h>
#include "../common/w4_w8_spec.h"
#include "../common/iq_grids.h"

__device__ __forceinline__ uint32_t ksigns_byte_u32(uint32_t x) {
    uint32_t v = x & 0x7Fu;
    uint32_t p = (uint32_t)__popc(v) & 1u;
    return v | (p << 7);
}

__device__ __forceinline__ uint16_t ld_u16_ua(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ uint32_t ld_u32_ua(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ half ld_f16_ua(const uint8_t* p) {
    uint16_t u = ld_u16_ua(p);
    return *reinterpret_cast<const half*>(&u);
}

/* Decode one `(row, k)` 4-bit code for a given GGUF format (only called at load time). */
__device__ __forceinline__ uint32_t dec_code_iq3s(const uint8_t* row_p, int k) {
    int sb = k >> 8;
    int r  = k & 255;
    int ib = r >> 5;
    int j  = r & 31;
    const uint8_t* sp = row_p + sb * 110;
    int l = j >> 2;
    int e = j & 3;
    uint32_t qs = sp[2 + 8 * ib + l];
    uint32_t qh = sp[66 + ib];
    uint32_t idx = qs | ((qh << (8 - l)) & 0x100u);
    uint32_t mag = (IQ3S_GRID[idx] >> (8 * e)) & 0xFFu;
    uint32_t sgn = (sp[74 + 4 * ib + (l >> 1)] >> (4 * (l & 1) + e)) & 1u;
    return sgn ? ((15u - mag) >> 1) : ((15u + mag) >> 1);
}

__device__ __forceinline__ half dec_scale_iq3s(const uint8_t* row_p, int kg) {
    int sb = kg >> 3;
    int ib = kg & 7;
    const uint8_t* sp = row_p + sb * 110;
    float d = __half2float(ld_f16_ua(sp));
    uint32_t sc = (sp[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu;
    return __float2half_rn(d * float(1u + 2u * sc));
}

__device__ __forceinline__ uint32_t dec_code_iq3xxs(const uint8_t* row_p, int k) {
    int sb = k >> 8;
    int r  = k & 255;
    int ib = r >> 5;
    int j  = r & 31;
    const uint8_t* sp = row_p + sb * 98;
    int grp = j >> 3;
    int l   = j >> 2;
    int e   = j & 3;
    uint32_t idx = sp[2 + 8 * ib + l];
    uint32_t mag = (IQ3XXS_GRID[idx] >> (8 * e)) & 0xFFu;
    uint32_t aux = ld_u32_ua(sp + 66 + 4 * ib);
    uint32_t sb8 = ksigns_byte_u32(aux >> (7 * grp));
    uint32_t sgn = (sb8 >> (j & 7)) & 1u;
    uint32_t mi  = (mag == 62u) ? 7u : ((mag - 4u) >> 3);
    return sgn ? (7u - mi) : (8u + mi);
}

__device__ __forceinline__ half dec_scale_iq3xxs(const uint8_t* row_p, int kg) {
    int sb = kg >> 3;
    int ib = kg & 7;
    const uint8_t* sp = row_p + sb * 98;
    float d = __half2float(ld_f16_ua(sp));
    uint32_t aux = ld_u32_ua(sp + 66 + 4 * ib);
    return __float2half_rn(d * float(2u * (aux >> 28) + 1u) * 0.25f);
}

__device__ __forceinline__ uint32_t dec_code_iq4xs(const uint8_t* row_p, int k) {
    int sb = k >> 8;
    int r  = k & 255;
    int ib = r >> 5;
    int j  = r & 31;
    const uint8_t* sp = row_p + sb * 136 + 8 + 16 * ib;
    uint8_t b = sp[j & 15];
    return (j < 16) ? (b & 0xFu) : (b >> 4);
}

__device__ __forceinline__ half dec_scale_iq4xs(const uint8_t* row_p, int kg) {
    int sb = kg >> 3;
    int ib = kg & 7;
    const uint8_t* sp = row_p + sb * 136;
    float d = __half2float(ld_f16_ua(sp));
    uint32_t sh = ld_u16_ua(sp + 2);
    uint32_t ls = ((sp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
    return __float2half_rn(d * float((int)ls - 32));
}

__device__ __forceinline__ uint32_t dec_code_q4_0(const uint8_t* row_p, int k) {
    int g = k >> 5;
    int j = k & 31;
    uint8_t b = row_p[g * 18 + 2 + (j & 15)];
    return (j < 16) ? (b & 0xFu) : (b >> 4);
}

__device__ __forceinline__ half dec_scale_q4_0(const uint8_t* row_p, int kg) {
    return ld_f16_ua(row_p + kg * 18);
}

__device__ __forceinline__ uint32_t dec_code_mxfp4(const uint8_t* row_p, int k) {
    int g = k >> 5;
    int j = k & 31;
    uint8_t b = row_p[g * 17 + 1 + (j & 15)];
    return (j < 16) ? (b & 0xFu) : (b >> 4);
}

__device__ __forceinline__ half dec_scale_mxfp4(const uint8_t* row_p, int kg) {
    uint32_t e = row_p[kg * 17];
    float d = (e == 0u) ? 0.0f : (__uint_as_float(e << 23) * 0.5f);
    return __float2half_rn(d);
}

__device__ __forceinline__ uint32_t dec_code_q4k(const uint8_t* row_p, int k) {
    int sb = k >> 8;
    int r  = k & 255;
    int ib = r >> 5;
    int j  = r & 31;
    const uint8_t* sp = row_p + sb * 144 + 16 + (ib >> 1) * 32;
    uint8_t b = sp[j];
    return ((ib & 1) == 0) ? (b & 0xFu) : (b >> 4);
}

__device__ __forceinline__ void dec_sm_q4k(const uint8_t* row_p, int kg, half& sc_out, half& mn_out) {
    int sb = kg >> 3;
    int ib = kg & 7;
    const uint8_t* sp = row_p + sb * 144;
    float d    = __half2float(ld_f16_ua(sp));
    float dmin = __half2float(ld_f16_ua(sp + 2));
    const uint8_t* sc = sp + 4;
    uint32_t s_i, m_i;
    if (ib < 4) {
        s_i = sc[ib] & 63u;
        m_i = sc[ib + 4] & 63u;
    } else {
        s_i = (sc[ib + 4] & 0xFu) | ((sc[ib - 4] >> 6) << 4);
        m_i = (sc[ib + 4] >> 4)   | ((sc[ib] >> 6) << 4);
    }
    sc_out = __float2half_rn(d * float(s_i));
    mn_out = __float2half_rn(-dmin * float(m_i));
}

template <int GGUF_TY>
__device__ __forceinline__ void repack_gguf_to_w4_impl(
    uint4* __restrict__ out_q4,
    uint4* __restrict__ out_s,
    uint4* __restrict__ out_mn,
    const uint8_t* __restrict__ src,
    int K, int N_real, int N_pad
) {
    const int n_blks  = N_pad >> 6;
    const int k_slabs = K >> 4;
    const int slab_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (slab_id >= k_slabs * n_blks) return;
    const int ks   = slab_id / n_blks;
    const int nb   = slab_id - ks * n_blks;
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int t    = lane & 3;
    const int n0   = nb << 6;
    const int k0   = (ks << 4) + t * 2;

    size_t row_bytes = 0;
    if constexpr (GGUF_TY == TLLM_GGML_IQ3S)   row_bytes = (size_t)(K / 256) * 110;
    if constexpr (GGUF_TY == TLLM_GGML_IQ3XXS) row_bytes = (size_t)(K / 256) * 98;
    if constexpr (GGUF_TY == TLLM_GGML_IQ4XS)  row_bytes = (size_t)(K / 256) * 136;
    if constexpr (GGUF_TY == TLLM_GGML_Q4_0)   row_bytes = (size_t)(K / 32)  * 18;
    if constexpr (GGUF_TY == TLLM_GGML_Q4_K)   row_bytes = (size_t)(K / 256) * 144;
    if constexpr (GGUF_TY == TLLM_GGML_MXFP4)  row_bytes = (size_t)(K / 32)  * 17;

    auto ldq = [&](int row, int col) -> uint32_t {
        if (row >= N_real || col >= K) return 0u;
        const uint8_t* rp = src + (size_t)row * row_bytes;
        if constexpr (GGUF_TY == TLLM_GGML_IQ3S)   return dec_code_iq3s(rp, col);
        if constexpr (GGUF_TY == TLLM_GGML_IQ3XXS) return dec_code_iq3xxs(rp, col);
        if constexpr (GGUF_TY == TLLM_GGML_IQ4XS)  return dec_code_iq4xs(rp, col);
        if constexpr (GGUF_TY == TLLM_GGML_Q4_0)   return dec_code_q4_0(rp, col);
        if constexpr (GGUF_TY == TLLM_GGML_Q4_K)   return dec_code_q4k(rp, col);
        if constexpr (GGUF_TY == TLLM_GGML_MXFP4)  return dec_code_mxfp4(rp, col);
        return 0u;
    };

    uint32_t words[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int re = n0 + (2 * p) * 8 + grp;
        int ro = n0 + (2 * p + 1) * 8 + grp;
        uint32_t e0 = ldq(re, k0),     e1 = ldq(re, k0 + 1);
        uint32_t e2 = ldq(re, k0 + 8), e3 = ldq(re, k0 + 9);
        uint32_t o0 = ldq(ro, k0),     o1 = ldq(ro, k0 + 1);
        uint32_t o2 = ldq(ro, k0 + 8), o3 = ldq(ro, k0 + 9);
        words[p] = e0 | (e2 << 4) | (o0 << 8) | (o2 << 12)
                 | (e1 << 16) | (e3 << 20) | (o1 << 24) | (o3 << 28);
    }
    out_q4[(size_t)slab_id * 32 + lane] = make_uint4(words[0], words[1], words[2], words[3]);

    if ((ks & 1) == 0 && t == 0) {
        int kg = ks >> 1;
        half sh[8], mh[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) {
                sh[j] = __float2half(0.0f);
                mh[j] = __float2half(0.0f);
            } else {
                const uint8_t* rp = src + (size_t)row * row_bytes;
                if constexpr (GGUF_TY == TLLM_GGML_IQ3S)   sh[j] = dec_scale_iq3s(rp, kg);
                if constexpr (GGUF_TY == TLLM_GGML_IQ3XXS) sh[j] = dec_scale_iq3xxs(rp, kg);
                if constexpr (GGUF_TY == TLLM_GGML_IQ4XS)  sh[j] = dec_scale_iq4xs(rp, kg);
                if constexpr (GGUF_TY == TLLM_GGML_Q4_0)   sh[j] = dec_scale_q4_0(rp, kg);
                if constexpr (GGUF_TY == TLLM_GGML_MXFP4)  sh[j] = dec_scale_mxfp4(rp, kg);
                if constexpr (GGUF_TY == TLLM_GGML_Q4_K)   dec_sm_q4k(rp, kg, sh[j], mh[j]);
            }
        }
        out_s[((size_t)kg * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(sh);
        if constexpr (GGUF_TY == TLLM_GGML_Q4_K) {
            if (out_mn) out_mn[((size_t)kg * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(mh);
        }
    }
}

/*
 * Exact IQ2_{XXS,XS,S} -> TLLM-W4 (`g=16` scales: `out_s` has `[K/16, N_pad/64, 8]` uint4).
 * Maps signed magnitudes {-43, -25, -8, +8, +25, +43} -> codes {0, 1, 2, 3, 4, 5}.
 */
__device__ __forceinline__ uint32_t iq2_val_to_code(uint32_t mag, uint32_t sgn) {
    uint32_t mi = (mag == 8u) ? 0u : ((mag == 25u) ? 1u : 2u);
    return sgn ? (2u - mi) : (3u + mi);
}

template <int IQ2_TY>
__device__ __forceinline__ void repack_iq2_to_w4_impl(
    uint4* __restrict__ out_q4,
    uint4* __restrict__ out_s,
    const uint8_t* __restrict__ src,
    int K, int N_real, int N_pad
) {
    const int n_blks  = N_pad >> 6;
    const int k_slabs = K >> 4;
    const int slab_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (slab_id >= k_slabs * n_blks) return;
    const int ks   = slab_id / n_blks;
    const int nb   = slab_id - ks * n_blks;
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int t    = lane & 3;
    const int n0   = nb << 6;
    const int k0   = (ks << 4) + t * 2;
    constexpr size_t BSZ = (IQ2_TY == TLLM_GGML_IQ2XXS) ? 66 : ((IQ2_TY == TLLM_GGML_IQ2XS) ? 74 : 82);
    const size_t row_bytes = (size_t)(K / 256) * BSZ;

    auto ldq = [&](int row, int col) -> uint32_t {
        if (row >= N_real || col >= K) return 0u;
        const uint8_t* sp = src + (size_t)row * row_bytes + (col >> 8) * BSZ;
        int r = col & 255;
        int ib = r >> 5;
        int j  = r & 31;
        int g4 = j >> 3;
        int e  = j & 7;
        uint32_t g0, g1, sb8;
        if constexpr (IQ2_TY == TLLM_GGML_IQ2XXS) {
            uint32_t q2 = ld_u32_ua(sp + 2 + 8 * ib);
            uint32_t aux = ld_u32_ua(sp + 6 + 8 * ib);
            uint32_t gi = (q2 >> (8 * g4)) & 0xFFu;
            g0 = IQ2XXS_GRID[gi * 2];
            g1 = IQ2XXS_GRID[gi * 2 + 1];
            sb8 = ksigns_byte_u32(aux >> (7 * g4));
        } else if constexpr (IQ2_TY == TLLM_GGML_IQ2XS) {
            uint32_t v = ld_u16_ua(sp + 2 + (4 * ib + g4) * 2);
            uint32_t gi = v & 0x1FFu;
            g0 = IQ2XS_GRID[gi * 2];
            g1 = IQ2XS_GRID[gi * 2 + 1];
            sb8 = ksigns_byte_u32(v >> 9);
        } else {
            uint32_t qs = sp[2 + 4 * ib + g4];
            uint32_t qh = sp[66 + ib];
            uint32_t gi = qs | ((qh << (8 - 2 * g4)) & 0x300u);
            g0 = IQ2S_GRID[gi * 2];
            g1 = IQ2S_GRID[gi * 2 + 1];
            sb8 = sp[34 + 4 * ib + g4];
        }
        uint32_t gw = (e < 4) ? g0 : g1;
        uint32_t mag = (gw >> (8 * (e & 3))) & 0xFFu;
        uint32_t sgn = (sb8 >> e) & 1u;
        return iq2_val_to_code(mag, sgn);
    };

    uint32_t words[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int re = n0 + (2 * p) * 8 + grp;
        int ro = n0 + (2 * p + 1) * 8 + grp;
        uint32_t e0 = ldq(re, k0),     e1 = ldq(re, k0 + 1);
        uint32_t e2 = ldq(re, k0 + 8), e3 = ldq(re, k0 + 9);
        uint32_t o0 = ldq(ro, k0),     o1 = ldq(ro, k0 + 1);
        uint32_t o2 = ldq(ro, k0 + 8), o3 = ldq(ro, k0 + 9);
        words[p] = e0 | (e2 << 4) | (o0 << 8) | (o2 << 12)
                 | (e1 << 16) | (e3 << 20) | (o1 << 24) | (o3 << 28);
    }
    out_q4[(size_t)slab_id * 32 + lane] = make_uint4(words[0], words[1], words[2], words[3]);

    if (t == 0) {
        half sh[8];
        int kg = ks >> 1;
        int hi = ks & 1;
        int sb = kg >> 3;
        int ib = kg & 7;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) {
                sh[j] = __float2half(0.0f);
            } else {
                const uint8_t* sp = src + (size_t)row * row_bytes + sb * BSZ;
                float d = __half2float(ld_f16_ua(sp));
                uint32_t sc;
                if constexpr (IQ2_TY == TLLM_GGML_IQ2XXS) {
                    uint32_t aux = ld_u32_ua(sp + 6 + 8 * ib);
                    sc = aux >> 28;
                } else if constexpr (IQ2_TY == TLLM_GGML_IQ2XS) {
                    uint8_t sb_sc = sp[66 + ib];
                    sc = hi ? (sb_sc >> 4) : (sb_sc & 0xFu);
                } else {
                    uint8_t sb_sc = sp[74 + ib];
                    sc = hi ? (sb_sc >> 4) : (sb_sc & 0xFu);
                }
                sh[j] = __float2half_rn(d * float(2u * sc + 1u) * 0.125f);
            }
        }
        out_s[((size_t)ks * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(sh);
    }
}

extern "C" __global__ void tllm_repack_iq2xxs_w4(uint4* q, uint4* s, uint4* m, const uint8_t* src, int K, int nr, int np) {
    (void)m; repack_iq2_to_w4_impl<TLLM_GGML_IQ2XXS>(q, s, src, K, nr, np);
}
extern "C" __global__ void tllm_repack_iq2xs_w4(uint4* q, uint4* s, uint4* m, const uint8_t* src, int K, int nr, int np) {
    (void)m; repack_iq2_to_w4_impl<TLLM_GGML_IQ2XS>(q, s, src, K, nr, np);
}
extern "C" __global__ void tllm_repack_iq2s_w4(uint4* q, uint4* s, uint4* m, const uint8_t* src, int K, int nr, int np) {
    (void)m; repack_iq2_to_w4_impl<TLLM_GGML_IQ2S>(q, s, src, K, nr, np);
}

extern "C" __global__ void tllm_repack_iq3s_w4(uint4* q, uint4* s, uint4* m, const uint8_t* src, int K, int nr, int np) {
    repack_gguf_to_w4_impl<TLLM_GGML_IQ3S>(q, s, m, src, K, nr, np);
}
extern "C" __global__ void tllm_repack_iq3xxs_w4(uint4* q, uint4* s, uint4* m, const uint8_t* src, int K, int nr, int np) {
    repack_gguf_to_w4_impl<TLLM_GGML_IQ3XXS>(q, s, m, src, K, nr, np);
}
extern "C" __global__ void tllm_repack_iq4xs_w4(uint4* q, uint4* s, uint4* m, const uint8_t* src, int K, int nr, int np) {
    repack_gguf_to_w4_impl<TLLM_GGML_IQ4XS>(q, s, m, src, K, nr, np);
}
extern "C" __global__ void tllm_repack_q4_0_w4(uint4* q, uint4* s, uint4* m, const uint8_t* src, int K, int nr, int np) {
    repack_gguf_to_w4_impl<TLLM_GGML_Q4_0>(q, s, m, src, K, nr, np);
}
extern "C" __global__ void tllm_repack_q4_k_w4(uint4* q, uint4* s, uint4* m, const uint8_t* src, int K, int nr, int np) {
    repack_gguf_to_w4_impl<TLLM_GGML_Q4_K>(q, s, m, src, K, nr, np);
}
extern "C" __global__ void tllm_repack_mxfp4_w4(uint4* q, uint4* s, uint4* m, const uint8_t* src, int K, int nr, int np) {
    repack_gguf_to_w4_impl<TLLM_GGML_MXFP4>(q, s, m, src, K, nr, np);
}
