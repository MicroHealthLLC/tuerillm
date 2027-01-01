/*
 * TLLM-INT8 & Legacy TLLM-W4/W8 Canonical Compute Kernels for AMD GPUs (ROCm / HIP).
 *
 * Single source covering both RDNA3/4 (32-lane wave, WMMA) and CDNA2/3 (64-lane wave, MFMA):
 *   1. Phase 2 canonical `TLLM-INT8` contract matching `kernels/cuda/tllm_int8_marlin.cu`:
 *        - Reads `ActQ8` (`{float d, int32_t sum_q, int8_t qs[32]}`, 40 B / 32 elements) DIRECTLY
 *          with ZERO FP16 activation cast!
 *        - Uses native `__builtin_amdgcn_sdot4` (`v_dot4_i32_i8`) by default, plus optional
 *          native INT8 Matrix-Core paths (`-DTLLM_HIP_USE_MFMA_I8` for CDNA2/3 `gfx90a`/`gfx942`
 *          and `-DTLLM_HIP_USE_WMMA_I8` for RDNA3/4 `gfx1100+`).
 *        - Formats:
 *            0 = Q8_0    (1.000x VRAM, 34 B / 32 wt, raw i8, zero dequant)
 *            1 = Q4_K    (1.028x VRAM, 148 B / 256 wt, q4[0..15] x s8 ActQ8 - dmin*m*sum_q)
 *            2 = IQ3_S   (4.3125 bpw, compact int8_t s8 + f16 d/256, 2*q4 - 15)
 *            3 = IQ3_XXS (4.3125 bpw, compact int8_t s8 + f16 d/256, PRMT LUT16, 0.25x in d)
 *            4 = IQ4_XS  (4.3125 bpw, compact int8_t s8 + f16 d/256, PRMT IQ4NL LUT16)
 *            5 = IQ2_XXS (4.3125 bpw, 1-scale k=32, 2-op PRMT LUT {-43,-25,-8,8,25,43}, 0.125x in d)
 *            6 = IQ2_XS  (4.3125 bpw, per-16 scale, k=16 split, 2-op PRMT LUT, 0.125x in d)
 *            7 = IQ2_S   (4.3125 bpw, per-16 scale, k=16 split, 2-op PRMT LUT, 0.125x in d)
 *            8 = Q2_K    (2.625 bpw, 84 B / 256 wt exact raw GGUF, q2 + per-16 sc/min)
 *            9 = Q3_K    (3.4375 bpw, 110 B / 256 wt exact raw GGUF, q2+hm via hm4^0xFu)
 *           10 = Q5_K    (5.5 bpw, 176 B / 256 wt exact raw GGUF, q5 + 6-bit sc/min)
 *           11 = Q6_K    (6.5625 bpw, 210 B / 256 wt exact raw GGUF, q6-32 + per-16 i8 sc)
 *           12 = Q4_0    (4.5 bpw, 18 B / 32 wt exact raw GGUF, q4-8)
 *           13 = IQ4_NL  (4.5 bpw, 18 B / 32 wt exact raw GGUF, PRMT IQ4NL LUT16)
 *           14 = IQ1_S   (3.3125 bpw, 3-plane p0=MAG|SGN, p1=SC, p2=D, {-9,-7,-1,+1,+7,+9})
 *           15 = MXFP4   (4.25 bpw, 17 B / 32 wt exact raw GGUF, E8M0*0.5 + 2*E2M1 PRMT LUT16)
 *           16 = NVFP4   (4.50 bpw, 36 B / 64 wt exact raw layout, UE4M3*0.5 + 2*E2M1 PRMT LUT16)
 *           17 = FP8     (1.000x exact raw E4M3FN bytes + optional row_scale; branchless f16/f32)
 *           18 = IQ1_M   (3.3125 bpw, 3-plane p0=MAG|SGN, p1=SC per-16, p2=D, {-9,-7,-1,+1,+7,+9})
 *           19 = Q2_0    (2.250 bpw, 18 B / 64 wt exact raw GGUF, q2-1 in {-1,0,+1,+2})
 *           20 = Q5_0    (5.500 bpw, 22 B / 32 wt exact raw GGUF, (q4|(hb<<4))-16)
 *           21 = Q1_0    (1.125 bpw, 18 B / 128 wt exact raw GGUF, bit ? +d : -d)
 *        - Includes zero-sort `m=1` single-token MoE decode (`tllm_i8_hip_moe_m1` + typed aliases
 *          matching `tllm_i8_moe_m1_*`), zero-repack expert streaming MoE (`tllm_i8_hip_moe_pair`),
 *          `IQ1_S`/`IQ1_M` 3-plane repack, and `FP8` quant/GEMV/GEMM.
 *   2. Legacy `W4A16` (group=32 + LutKind) and grouped MoE kernels from `w4_w8_spec.h`.
 *
 * Weight byte layout (canonical row-major buffers, 256-wt superblock = 8 groups of 32):
 *   - `Q8_0` : raw GGUF bytes, 34 B/32 wt (`f16 d` LE + `int8_t qs[32]`).
 *   - `Q4_K` : `Q` 128 B (`lo=k[i], hi=k[i+16]`), `SM` 16 B (`u8 s[8], m[8]`), `DD` 4 B (`f16 d, dmin`).
 *   - `Q4C`  : `Q` 128 B (`lo=k[i], hi=k[i+16]`), `SC` 8 B (`int8_t` for IQ3_S/IQ3_XXS/IQ4_XS, `u8` for IQ2_XXS,
 *              packed `(sc_lo4 | (sc_hi4<<4))` for IQ2_XS/IQ2_S), `D` 2 B (`f16 d` / 256 wt).
 *
 * Build on ROCm:
 *   hipcc -O3 --genco --offload-arch=gfx1100 -I../common tllm_w4_w8.hip -o tllm_w4_w8.gfx1100.hsaco
 *   hipcc -O3 --genco --offload-arch=gfx942  -I../common tllm_w4_w8.hip -o tllm_w4_w8.gfx942.hsaco
 *   hipcc -O3 --genco --offload-arch=gfx942 -DTLLM_HIP_USE_MFMA_I8 -I../common tllm_w4_w8.hip -o tllm_i8.gfx942.hsaco
 *   hipcc -O3 --genco --offload-arch=gfx1100 -DTLLM_HIP_USE_WMMA_I8 -I../common tllm_w4_w8.hip -o tllm_i8.gfx1100.hsaco
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "../common/w4_w8_spec.h"
#include "../common/iq_grids.h"

/* Canonical TLLM-INT8 format tags (match Metal/Vulkan suites). */
enum TllmI8Fmt {
    TLLM_I8_Q8_0    = 0,
    TLLM_I8_Q4_K    = 1,
    TLLM_I8_IQ3_S   = 2,
    TLLM_I8_IQ3_XXS = 3,
    TLLM_I8_IQ4_XS  = 4,
    TLLM_I8_IQ2_XXS = 5,
    TLLM_I8_IQ2_XS  = 6,
    TLLM_I8_IQ2_S   = 7,
    TLLM_I8_Q2_K    = 8,
    TLLM_I8_Q3_K    = 9,
    TLLM_I8_Q5_K    = 10,
    TLLM_I8_Q6_K    = 11,
    TLLM_I8_Q4_0    = 12,
    TLLM_I8_IQ4_NL  = 13,
    TLLM_I8_IQ1_S   = 14,
    TLLM_I8_MXFP4   = 15,
    TLLM_I8_NVFP4   = 16,
    TLLM_I8_FP8     = 17,
    TLLM_I8_IQ1_M   = 18,
    TLLM_I8_Q2_0    = 19,
    TLLM_I8_Q5_0    = 20,
    TLLM_I8_Q1_0    = 21,
};

struct alignas(4) TllmActQ8 {
    float   d;
    int32_t sum_q;
    int8_t  qs[32];
};

static_assert(sizeof(TllmActQ8) == 40, "TllmActQ8 must be exactly 40 bytes per 32-K group");

__device__ __forceinline__ uint16_t hip_ld_u16_ua(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ uint32_t hip_ld_u32_ua(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ float hip_ld_f16_ua(const uint8_t* p) {
    uint16_t u = hip_ld_u16_ua(p);
    __half h = *reinterpret_cast<const __half*>(&u);
    return __half2float(h);
}

/* Native AMD `v_dot4_i32_i8` (`__builtin_amdgcn_sdot4`) with portable fallback. */
__device__ __forceinline__ int32_t hip_sdot4(uint32_t a, uint32_t b, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || \
    defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || \
    defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__) || \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1200__) || defined(__gfx1201__) )
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
#else
    int32_t s = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t xa = static_cast<int8_t>((a >> (i * 8)) & 0xFFu);
        int32_t xb = static_cast<int8_t>((b >> (i * 8)) & 0xFFu);
        s += xa * xb;
    }
    return s;
#endif
}

/* Exact branchless PRMT/byte_perm decode helpers matching `kernels/cuda/tllm_int8_marlin.cu`. */
__device__ __forceinline__ uint32_t hip_iq3s_nibs_to_s8(uint32_t q) {
    return ((q << 1) + 0x71717171u) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t hip_lut16_s8x4(uint32_t q, uint32_t lo0, uint32_t lo1, uint32_t hi0, uint32_t hi1) {
    uint32_t sel = (q & 0x7u) | (((q >> 8) & 0x7u) << 4) | (((q >> 16) & 0x7u) << 8) | (((q >> 24) & 0x7u) << 12);
    uint32_t a = __byte_perm(lo0, lo1, sel);
    uint32_t b = __byte_perm(hi0, hi1, sel);
    uint32_t m = ((q >> 3) & 0x01010101u) * 0xFFu;
    return (a & ~m) | (b & m);
}

__device__ __forceinline__ uint32_t hip_iq3xxs_nibs_to_s8(uint32_t q) {
    return hip_lut16_s8x4(q, 0xDCD4CCC2u, 0xFCF4ECE4u, 0x1C140C04u, 0x3E342C24u);
}

__device__ __forceinline__ uint32_t hip_iq4nl_nibs_to_s8(uint32_t q) {
    return hip_lut16_s8x4(q, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
}

__device__ __forceinline__ uint32_t hip_iq2_q4_to_s8(uint32_t nibs16) {
    /* 2-op AND + perm: 0..5 -> {-43,-25,-8,8,25,43} */
    return __byte_perm(0x08F8E7D5u, 0x00002B19u, nibs16 & 0x7777u);
}

/* Exact branchless 4-lane byte subtract (portable equivalent of PTX `__vsub4`). */
__device__ __forceinline__ uint32_t hip_vsub4(uint32_t a, uint32_t b) {
    constexpr uint32_t m = 0x80808080u;
    return ((a | m) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & m);
}

__device__ __forceinline__ uint32_t hip_nvfp4_nibs_to_s8(uint32_t q) {
    return hip_lut16_s8x4(q, 0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu);
}

__device__ __forceinline__ uint32_t hip_iq2_apply_sign(uint32_t mag, uint32_t s4) {
    uint32_t m = (((s4 & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
    return hip_vsub4(mag ^ m, m);
}

__device__ __forceinline__ uint32_t hip_q2_4_to_u8(uint32_t b) {
    return (b & 3u) | (((b >> 2) & 3u) << 8) | (((b >> 4) & 3u) << 16) | (((b >> 6) & 3u) << 24);
}

/* CRITICAL: 4-bit mask fix (hm4 ^ 0xFu), NEVER (~hm4)! */
__device__ __forceinline__ uint32_t hip_q3_4_to_s8(uint32_t b2, uint32_t hm4) {
    uint32_t u = hip_q2_4_to_u8(b2);
    uint32_t sub = (((hm4 ^ 0xFu) * 0x00204081u) & 0x01010101u) << 2;
    return hip_vsub4(u, sub);
}

__device__ __forceinline__ uint32_t hip_q5_hi_u8(uint32_t h4) {
    return (((h4 & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
}

__device__ __forceinline__ uint32_t hip_q6_to_s8(uint32_t lo4, uint32_t qh8) {
    return hip_vsub4(lo4 | (hip_q2_4_to_u8(qh8) << 4), 0x20202020u);
}

__device__ __forceinline__ uint32_t hip_q1_to_s8(uint32_t n4) {
    uint32_t m = (((n4 & 0xFu) ^ 0xFu) * 0x00204081u) & 0x01010101u;
    return (m * 0xFFu) | 0x01010101u;
}

__device__ __forceinline__ float hip_e8m0_half(uint32_t e) {
    return (e == 0u) ? (0.5f * 5.87747175e-39f) : __int_as_float((int)((e - 1u) << 23));
}

__device__ __forceinline__ float hip_ue4m3_half(uint32_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint32_t e = (x >> 3) & 0xFu, m = x & 7u;
    float r = (e == 0u) ? (float(m) * (1.0f / 512.0f))
                        : (__int_as_float((int)((e + 120u) << 23)) * (1.0f + float(m) * 0.125f));
    return r * 0.5f;
}

/* Exact branchless E4M3FN pair -> half2 bits scaled by 2^(-8) (all 254 finite values). */
__device__ __forceinline__ uint32_t hip_e4m3x2_to_h2bits_scaled_m8(uint32_t pair) {
    uint32_t s = ((pair & 0x0080u) << 8) | ((pair & 0x8000u) << 16);
    uint32_t m = ((pair & 0x007Fu) << 7) | ((pair & 0x7F00u) << 15);
    return s | m;
}

/* Exact FTZ-safe, NaN-safe E4M3FN (low byte) -> f32. */
__device__ __forceinline__ float hip_e4m3_to_f32_exact(uint32_t b) {
    uint32_t s = (b & 0x80u) << 24, mag = b & 0x7Fu;
    if (mag == 0x7Fu) return __int_as_float(0x7FC00000u);
    if (mag < 8u) {
        float sub = float(mag) * 0.001953125f;
        return s ? -sub : sub;
    }
    return __int_as_float(s | ((mag + 0x3C0u) << 20));
}

/* Software round-to-nearest-even saturating finite f32 -> E4M3FN ([-448.0, +448.0]). */
__device__ __forceinline__ uint32_t hip_f32_to_e4m3_rn_satfinite(float v) {
    uint32_t bits = __float_as_uint(v);
    uint32_t s = (bits >> 24) & 0x80u, abits = bits & 0x7FFFFFFFu;
    if (abits > 0x7F800000u) return s | 0x7Fu;
    if (abits >= 0x43E00000u) return s | 0x7Eu;
    if (abits < 0x3C800000u) {
        return s | static_cast<uint32_t>(__float2int_rn(__uint_as_float(abits) * 512.0f));
    }
    uint32_t m_full = abits & 0x7FFFFFu, m_top = m_full >> 20, rem = m_full & 0xFFFFFu;
    uint32_t inc = (rem > 0x80000u) || (rem == 0x80000u && (m_top & 1u));
    uint32_t res = (((abits >> 23) - 120u) << 3) + m_top + inc;
    return s | (res > 0x7Eu ? 0x7Eu : res);
}

__device__ __forceinline__ uint16_t hip_f32x2_to_e4m3x2(float v0, float v1) {
    return static_cast<uint16_t>(hip_f32_to_e4m3_rn_satfinite(v0) |
                                 (hip_f32_to_e4m3_rn_satfinite(v1) << 8));
}

__device__ __forceinline__ uint32_t hip_dec_q4c_s8x4(uint32_t nibs4, int fmt) {
    switch (fmt) {
        case TLLM_I8_IQ3_S:   return hip_iq3s_nibs_to_s8(nibs4);
        case TLLM_I8_IQ3_XXS: return hip_iq3xxs_nibs_to_s8(nibs4);
        case TLLM_I8_IQ4_XS:  return hip_iq4nl_nibs_to_s8(nibs4);
        default: {
            /* Pack 4 byte-spaced nibbles into low 16 bits for 2-op PRMT LUT. */
            uint32_t n16 = (nibs4 & 0x7u)
                         | (((nibs4 >>  8) & 0x7u) << 4)
                         | (((nibs4 >> 16) & 0x7u) << 8)
                         | (((nibs4 >> 24) & 0x7u) << 12);
            return hip_iq2_q4_to_s8(n16);
        }
    }
}

__device__ __forceinline__ float hip_dot_q4c_group_actq8(
    const uint8_t* __restrict__ qr,
    const uint8_t* __restrict__ scr,
    const __half*  __restrict__ dr,
    const TllmActQ8& aq,
    int g,
    int fmt
) {
    const int sb = g >> 3;
    const int ib = g & 7;
    const float d_sb = __half2float(dr[sb]);
    const uint8_t* qg = qr + (size_t)g * 16;
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);

    int32_t dot_lo = 0, dot_hi = 0;
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t w4 = hip_ld_u32_ua(qg + wi * 4);
        dot_lo = hip_sdot4(hip_dec_q4c_s8x4( w4       & 0x0F0F0F0Fu, fmt), ap[wi],     dot_lo);
        dot_hi = hip_sdot4(hip_dec_q4c_s8x4((w4 >> 4) & 0x0F0F0F0Fu, fmt), ap[wi + 4], dot_hi);
    }

    if (fmt == TLLM_I8_IQ2_XS || fmt == TLLM_I8_IQ2_S) {
        uint32_t scp = scr[sb * 8 + ib];
        int32_t s_lo = (int32_t)(1u + 2u * (scp & 0xFu));
        int32_t s_hi = (int32_t)(1u + 2u * (scp >> 4));
        return float(dot_lo * s_lo + dot_hi * s_hi) * (aq.d * d_sb);
    }
    if (fmt == TLLM_I8_IQ2_XXS) {
        float sw = d_sb * float(scr[g]);
        return float(dot_lo + dot_hi) * (aq.d * sw);
    }
    float sw = d_sb * float(reinterpret_cast<const int8_t*>(scr)[g]);
    return float(dot_lo + dot_hi) * (aq.d * sw);
}

/* Exact 32-K group dot helpers for Phase 4-6c formats (direct raw GGUF / 3-plane IQ1_S). */
__device__ __forceinline__ float hip_dot_q2k_group(const uint8_t* row_p, const TllmActQ8& aq, int g) {
    const int sb = g >> 3, ib = g & 7, half_i = ib >> 2, sh = (ib & 3) * 2;
    const uint8_t* blk = row_p + (size_t)sb * 84;
    const uint8_t* qp  = blk + 16 + half_i * 32;
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
    uint32_t sm_lo = blk[ib * 2], sm_hi = blk[ib * 2 + 1];
    float d = hip_ld_f16_ua(blk + 80), dmin = hip_ld_f16_ua(blk + 82);
    int32_t dot_lo = 0, dot_hi = 0, sum_lo = 0, sum_hi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int e0 = i * 4;
        uint32_t b2_lo = 0u, b2_hi = 0u;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            b2_lo |= uint32_t((qp[e0 + e] >> sh) & 3u) << (e * 2);
            b2_hi |= uint32_t((qp[16 + e0 + e] >> sh) & 3u) << (e * 2);
        }
        dot_lo = hip_sdot4(hip_q2_4_to_u8(b2_lo), ap[i], dot_lo);
        dot_hi = hip_sdot4(hip_q2_4_to_u8(b2_hi), ap[i + 4], dot_hi);
        sum_lo = hip_sdot4(0x01010101u, ap[i], sum_lo);
        sum_hi = hip_sdot4(0x01010101u, ap[i + 4], sum_hi);
    }
    float pos = float(dot_lo) * (d * float(sm_lo & 0xFu)) + float(dot_hi) * (d * float(sm_hi & 0xFu));
    float neg = float(sum_lo) * (dmin * float(sm_lo >> 4)) + float(sum_hi) * (dmin * float(sm_hi >> 4));
    return (pos - neg) * aq.d;
}

__device__ __forceinline__ float hip_dot_q3k_group(const uint8_t* row_p, const TllmActQ8& aq, int g) {
    const int sb = g >> 3, ib = g & 7, half_i = ib >> 2, sh = (ib & 3) * 2;
    const uint32_t mbit = 1u << ib;
    const uint8_t* blk = row_p + (size_t)sb * 110;
    const uint8_t* hmp = blk;
    const uint8_t* qp  = blk + 32 + half_i * 32;
    const uint8_t* sr  = blk + 96;
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
    uint32_t a0 = hip_ld_u32_ua(sr), a1 = hip_ld_u32_ua(sr + 4), tmp = hip_ld_u32_ua(sr + 8);
    uint32_t u[4] = {
        (a0 & 0x0F0F0F0Fu) | ((tmp & 0x03030303u) << 4),
        (a1 & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4),
        ((a0 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4),
        ((a1 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4)
    };
    int idx0 = ib * 2, idx1 = idx0 + 1;
    int32_t sc_lo = (int32_t)((u[idx0 >> 2] >> ((idx0 & 3) * 8)) & 0xFFu) - 32;
    int32_t sc_hi = (int32_t)((u[idx1 >> 2] >> ((idx1 & 3) * 8)) & 0xFFu) - 32;
    float d = hip_ld_f16_ua(blk + 108);
    int32_t dot_lo = 0, dot_hi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int e0 = i * 4;
        uint32_t b2_lo = 0u, b2_hi = 0u, hm_lo = 0u, hm_hi = 0u;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            b2_lo |= uint32_t((qp[e0 + e] >> sh) & 3u) << (e * 2);
            b2_hi |= uint32_t((qp[16 + e0 + e] >> sh) & 3u) << (e * 2);
            if (hmp[e0 + e] & mbit)      hm_lo |= 1u << e;
            if (hmp[16 + e0 + e] & mbit) hm_hi |= 1u << e;
        }
        dot_lo = hip_sdot4(hip_q3_4_to_s8(b2_lo, hm_lo), ap[i], dot_lo);
        dot_hi = hip_sdot4(hip_q3_4_to_s8(b2_hi, hm_hi), ap[i + 4], dot_hi);
    }
    return float(dot_lo * sc_lo + dot_hi * sc_hi) * (aq.d * d);
}

__device__ __forceinline__ float hip_dot_q5k_group(const uint8_t* row_p, const TllmActQ8& aq, int g) {
    const int sb = g >> 3, ib = g & 7;
    const uint32_t hbit = 1u << ib;
    const uint8_t* blk = row_p + (size_t)sb * 176;
    float d = hip_ld_f16_ua(blk), dmin = hip_ld_f16_ua(blk + 2);
    const uint8_t* sc_p = blk + 4;
    uint32_t sc, mn_u;
    if (ib < 4) { sc = sc_p[ib] & 63u; mn_u = sc_p[ib + 4] & 63u; }
    else {
        sc   = (sc_p[ib + 4] & 0xFu) | ((sc_p[ib - 4] >> 6) << 4);
        mn_u = (sc_p[ib + 4] >> 4)   | ((sc_p[ib] >> 6) << 4);
    }
    const uint8_t* qh = blk + 16;
    const uint8_t* qp = blk + 48 + (ib >> 1) * 32;
    uint32_t sft = (ib & 1) * 4;
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
    int32_t idot = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int e0 = i * 4;
        uint32_t lo4 = 0u, hi4 = 0u, hlo = 0u, hhi = 0u;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            lo4 |= uint32_t((qp[e0 + e] >> sft) & 0xFu) << (e * 8);
            hi4 |= uint32_t((qp[16 + e0 + e] >> sft) & 0xFu) << (e * 8);
            if (qh[e0 + e] & hbit)      hlo |= 1u << e;
            if (qh[16 + e0 + e] & hbit) hhi |= 1u << e;
        }
        idot = hip_sdot4(lo4 | hip_q5_hi_u8(hlo), ap[i], idot);
        idot = hip_sdot4(hi4 | hip_q5_hi_u8(hhi), ap[i + 4], idot);
    }
    return fmaf(float(idot), d * float(sc), -float(aq.sum_q) * (dmin * float(mn_u))) * aq.d;
}

__device__ __forceinline__ float hip_dot_q6k_group(const uint8_t* row_p, const TllmActQ8& aq, int g) {
    const int sb = g >> 3, ib = g & 7, half_i = ib >> 2, sub = ib & 3;
    const int ql_off = half_i * 64 + ((sub & 1) ? 32 : 0), ql_sh = (sub >= 2) ? 4 : 0;
    const int qh_off = 128 + half_i * 32, qh_sh = sub * 2;
    const uint8_t* blk = row_p + (size_t)sb * 210;
    int32_t sc_lo = reinterpret_cast<const int8_t*>(blk)[192 + half_i * 8 + sub * 2];
    int32_t sc_hi = reinterpret_cast<const int8_t*>(blk)[192 + half_i * 8 + sub * 2 + 1];
    float d = hip_ld_f16_ua(blk + 208);
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
    int32_t dot_lo = 0, dot_hi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int e0 = i * 4;
        uint32_t lo4 = 0u, hi4 = 0u, qhl = 0u, qhh = 0u;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            lo4 |= uint32_t((blk[ql_off + e0 + e] >> ql_sh) & 0xFu) << (e * 8);
            hi4 |= uint32_t((blk[ql_off + 16 + e0 + e] >> ql_sh) & 0xFu) << (e * 8);
            qhl |= uint32_t((blk[qh_off + e0 + e] >> qh_sh) & 3u) << (e * 2);
            qhh |= uint32_t((blk[qh_off + 16 + e0 + e] >> qh_sh) & 3u) << (e * 2);
        }
        dot_lo = hip_sdot4(hip_q6_to_s8(lo4, qhl), ap[i], dot_lo);
        dot_hi = hip_sdot4(hip_q6_to_s8(hi4, qhh), ap[i + 4], dot_hi);
    }
    return float(dot_lo * sc_lo + dot_hi * sc_hi) * (aq.d * d);
}

__device__ __forceinline__ float hip_dot_b32_4_group(const uint8_t* row_p, const TllmActQ8& aq, int g, int fmt) {
    const size_t bsz  = (fmt == TLLM_I8_MXFP4) ? 17 : 18;
    const size_t qoff = (fmt == TLLM_I8_MXFP4) ? 1  : 2;
    const uint8_t* blk = row_p + (size_t)g * bsz;
    float dw = (fmt == TLLM_I8_MXFP4) ? hip_e8m0_half(blk[0]) : hip_ld_f16_ua(blk);
    const uint8_t* qg = blk + qoff;
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
    int32_t idot = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w4 = hip_ld_u32_ua(qg + i * 4);
        uint32_t lo = w4 & 0x0F0F0F0Fu, hi = (w4 >> 4) & 0x0F0F0F0Fu, b0, b1;
        if (fmt == TLLM_I8_Q4_0)        { b0 = hip_vsub4(lo, 0x08080808u); b1 = hip_vsub4(hi, 0x08080808u); }
        else if (fmt == TLLM_I8_IQ4_NL) { b0 = hip_iq4nl_nibs_to_s8(lo);   b1 = hip_iq4nl_nibs_to_s8(hi); }
        else                            { b0 = hip_nvfp4_nibs_to_s8(lo);   b1 = hip_nvfp4_nibs_to_s8(hi); }
        idot = hip_sdot4(b0, ap[i], idot);
        idot = hip_sdot4(b1, ap[i + 4], idot);
    }
    return float(idot) * (aq.d * dw);
}

__device__ __forceinline__ float hip_dot_nvfp4_group(const uint8_t* row_p, const TllmActQ8& aq, int g) {
    const int blk = g >> 1, s0 = (g & 1) * 2, s1 = s0 + 1;
    const uint8_t* sp = row_p + (size_t)blk * 36;
    float sl = hip_ue4m3_half(sp[s0]), sh = hip_ue4m3_half(sp[s1]);
    const uint8_t* qlo = sp + 4 + s0 * 8;
    const uint8_t* qhi = sp + 4 + s1 * 8;
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
    int32_t dot_lo = 0, dot_hi = 0;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint32_t wl = hip_ld_u32_ua(qlo + i * 4);
        uint32_t wh = hip_ld_u32_ua(qhi + i * 4);
        dot_lo = hip_sdot4(hip_nvfp4_nibs_to_s8( wl       & 0x0F0F0F0Fu), ap[i],     dot_lo);
        dot_lo = hip_sdot4(hip_nvfp4_nibs_to_s8((wl >> 4) & 0x0F0F0F0Fu), ap[i + 2], dot_lo);
        dot_hi = hip_sdot4(hip_nvfp4_nibs_to_s8( wh       & 0x0F0F0F0Fu), ap[i + 4], dot_hi);
        dot_hi = hip_sdot4(hip_nvfp4_nibs_to_s8((wh >> 4) & 0x0F0F0F0Fu), ap[i + 6], dot_hi);
    }
    return fmaf(float(dot_lo), sl, float(dot_hi) * sh) * aq.d;
}

/* IQ1_S canonical 3-plane row-major: p0 = MAG(8B/g) | SGN(4B/g), p1 = SC(1B/g), p2 = D(f16/256 wt). */
__device__ __forceinline__ float hip_dot_iq1s_group(
    const uint8_t* mag_r, const uint8_t* sgn_r, const uint8_t* sc_r, const __half* d_r,
    const TllmActQ8& aq, int g
) {
    const uint8_t* mg = mag_r + (size_t)g * 8;
    const uint8_t* sg = sgn_r + (size_t)g * 4;
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
    int32_t idot = 0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t q16 = hip_ld_u16_ua(mg + t * 2);
        uint32_t sgb = sg[t];
        uint32_t b0 = hip_iq2_apply_sign(__byte_perm(0x00090701u, 0u,  q16       & 0x3333u), sgb & 0xFu);
        uint32_t b1 = hip_iq2_apply_sign(__byte_perm(0x00090701u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
        idot = hip_sdot4(b0, ap[t],     idot);
        idot = hip_sdot4(b1, ap[t + 4], idot);
    }
    float sw = __half2float(d_r[g >> 3]) * float(1u + 2u * (sc_r[g] & 0xFu));
    return float(idot) * (aq.d * sw);
}

/* IQ1_M canonical 3-plane row-major: same MAG|SGN as IQ1_S, per-16 3-bit scales sc_lo|(sc_hi<<4). */
__device__ __forceinline__ float hip_dot_iq1m_group(
    const uint8_t* mag_r, const uint8_t* sgn_r, const uint8_t* sc_r, const __half* d_r,
    const TllmActQ8& aq, int g
) {
    const uint8_t* mg = mag_r + (size_t)g * 8;
    const uint8_t* sg = sgn_r + (size_t)g * 4;
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
    int32_t dot_lo = 0, dot_hi = 0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t q16 = hip_ld_u16_ua(mg + t * 2);
        uint32_t sgb = sg[t];
        uint32_t b0 = hip_iq2_apply_sign(__byte_perm(0x00090701u, 0u,  q16       & 0x3333u), sgb & 0xFu);
        uint32_t b1 = hip_iq2_apply_sign(__byte_perm(0x00090701u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
        dot_lo = hip_sdot4(b0, ap[t],     dot_lo);
        dot_hi = hip_sdot4(b1, ap[t + 4], dot_hi);
    }
    uint32_t scp = sc_r[g];
    int32_t s_lo = (int32_t)(1u + 2u * (scp & 0xFu));
    int32_t s_hi = (int32_t)(1u + 2u * (scp >> 4));
    return float(dot_lo * s_lo + dot_hi * s_hi) * (aq.d * __half2float(d_r[g >> 3]));
}

/* Q2_0 raw GGUF (GGML type 42, 2.250 bpw): 18 B / 64 wt (`f16 d`, `qs[16]`), `(q - 1) * d`. */
__device__ __forceinline__ float hip_dot_q2_0_group(const uint8_t* row_p, const TllmActQ8& aq, int g) {
    const int blk64 = g >> 1, half64 = g & 1;
    const uint8_t* blk = row_p + (size_t)blk64 * 18;
    float dw = hip_ld_f16_ua(blk);
    const uint8_t* qg = blk + 2 + half64 * 8;
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
    int32_t idot = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t s8x4 = hip_vsub4(hip_q2_4_to_u8(qg[i]), 0x01010101u);
        idot = hip_sdot4(s8x4, ap[i], idot);
    }
    return float(idot) * (aq.d * dw);
}

/* Q5_0 raw GGUF (GGML type 6, 5.500 bpw): 22 B / 32 wt (`f16 d`, `u32 qh`, `qs[16]`), `q5 - 16`. */
__device__ __forceinline__ float hip_dot_q5_0_group(const uint8_t* row_p, const TllmActQ8& aq, int g) {
    const uint8_t* blk = row_p + (size_t)g * 22;
    float dw = hip_ld_f16_ua(blk);
    uint32_t qh = hip_ld_u32_ua(blk + 2);
    const uint8_t* qg = blk + 6;
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
    int32_t idot = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w4   = hip_ld_u32_ua(qg + i * 4);
        uint32_t h_lo = (qh >> (i * 4)) & 0xFu;
        uint32_t h_hi = (qh >> (16 + i * 4)) & 0xFu;
        uint32_t b0   = hip_vsub4(( w4       & 0x0F0F0F0Fu) | hip_q5_hi_u8(h_lo), 0x10101010u);
        uint32_t b1   = hip_vsub4(((w4 >> 4) & 0x0F0F0F0Fu) | hip_q5_hi_u8(h_hi), 0x10101010u);
        idot = hip_sdot4(b0, ap[i],     idot);
        idot = hip_sdot4(b1, ap[i + 4], idot);
    }
    return float(idot) * (aq.d * dw);
}

/* Q1_0 raw GGUF (GGML type 41, 1.125 bpw): 18 B / 128 wt (`f16 d`, `qs[16]`), `bit ? +d : -d`. */
__device__ __forceinline__ float hip_dot_q1_0_group(const uint8_t* row_p, const TllmActQ8& aq, int g) {
    const int blk128 = g >> 2, sub32 = g & 3;
    const uint8_t* blk = row_p + (size_t)blk128 * 18;
    float dw = hip_ld_f16_ua(blk);
    const uint8_t* qg = blk + 2 + sub32 * 4;
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
    int32_t idot = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t b = qg[i];
        idot = hip_sdot4(hip_q1_to_s8(b & 0xFu), ap[i * 2],     idot);
        idot = hip_sdot4(hip_q1_to_s8(b >> 4),   ap[i * 2 + 1], idot);
    }
    return float(idot) * (aq.d * dw);
}

__device__ __forceinline__ float hip_dot_any_fmt_group(
    const uint8_t* Q, const uint8_t* SC, const __half* D,
    const TllmActQ8& aq, int row, int g, int k_groups, int k_sb, int N, int fmt
) {
    if (fmt == TLLM_I8_Q8_0) {
        const uint8_t* bp = Q + ((size_t)row * k_groups + g) * 34;
        float dw = hip_ld_f16_ua(bp);
        const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
        int32_t idot = 0;
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) idot = hip_sdot4(hip_ld_u32_ua(bp + 2 + wi * 4), ap[wi], idot);
        return float(idot) * (aq.d * dw);
    }
    if (fmt == TLLM_I8_Q4_K && SC && D) {
        int sb = g >> 3, ib = g & 7;
        const uint8_t* smr = SC + (size_t)row * k_sb * 16;
        const __half*  ddr = D  + (size_t)row * k_sb * 2;
        float sw = __half2float(ddr[sb * 2])     * float(smr[sb * 16 + ib]);
        float mn = __half2float(ddr[sb * 2 + 1]) * float(smr[sb * 16 + 8 + ib]);
        const uint8_t* qg = Q + ((size_t)row * k_groups + g) * 16;
        const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
        int32_t idot = 0;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t w4 = hip_ld_u32_ua(qg + wi * 4);
            idot = hip_sdot4( w4       & 0x0F0F0F0Fu, ap[wi],     idot);
            idot = hip_sdot4((w4 >> 4) & 0x0F0F0F0Fu, ap[wi + 4], idot);
        }
        return fmaf(float(idot), sw, -float(aq.sum_q) * mn) * aq.d;
    }
    if (fmt == TLLM_I8_Q2_K)  return hip_dot_q2k_group(Q + (size_t)row * k_sb * 84, aq, g);
    if (fmt == TLLM_I8_Q3_K)  return hip_dot_q3k_group(Q + (size_t)row * k_sb * 110, aq, g);
    if (fmt == TLLM_I8_Q5_K)  return hip_dot_q5k_group(Q + (size_t)row * k_sb * 176, aq, g);
    if (fmt == TLLM_I8_Q6_K)  return hip_dot_q6k_group(Q + (size_t)row * k_sb * 210, aq, g);
    if (fmt == TLLM_I8_Q4_0 || fmt == TLLM_I8_IQ4_NL || fmt == TLLM_I8_MXFP4) {
        size_t bsz = (fmt == TLLM_I8_MXFP4) ? 17 : 18;
        return hip_dot_b32_4_group(Q + (size_t)row * k_groups * bsz, aq, g, fmt);
    }
    if (fmt == TLLM_I8_NVFP4) return hip_dot_nvfp4_group(Q + (size_t)row * (k_groups >> 1) * 36, aq, g);
    if (fmt == TLLM_I8_IQ1_S && SC && D) {
        const uint8_t* mag_r = Q + (size_t)row * k_groups * 8;
        const uint8_t* sgn_r = Q + (size_t)N * k_groups * 8 + (size_t)row * k_groups * 4;
        return hip_dot_iq1s_group(mag_r, sgn_r, SC + (size_t)row * k_groups, D + (size_t)row * k_sb, aq, g);
    }
    if (fmt == TLLM_I8_IQ1_M && SC && D) {
        const uint8_t* mag_r = Q + (size_t)row * k_groups * 8;
        const uint8_t* sgn_r = Q + (size_t)N * k_groups * 8 + (size_t)row * k_groups * 4;
        return hip_dot_iq1m_group(mag_r, sgn_r, SC + (size_t)row * k_groups, D + (size_t)row * k_sb, aq, g);
    }
    if (fmt == TLLM_I8_Q2_0)  return hip_dot_q2_0_group(Q + (size_t)row * (k_groups >> 1) * 18, aq, g);
    if (fmt == TLLM_I8_Q5_0)  return hip_dot_q5_0_group(Q + (size_t)row * k_groups * 22, aq, g);
    if (fmt == TLLM_I8_Q1_0)  return hip_dot_q1_0_group(Q + (size_t)row * (k_groups >> 2) * 18, aq, g);
    if (SC && D) {
        return hip_dot_q4c_group_actq8(Q + (size_t)row * k_groups * 16,
                                       SC + (size_t)row * k_groups,
                                       D  + (size_t)row * k_sb, aq, g, fmt);
    }
    return 0.0f;
}

/* ============================================================================================
 * Phase 2 Canonical `TLLM-INT8` Direct-`ActQ8` Kernels (Zero FP16 Activation Cast!)
 * ============================================================================================ */

/* 1. `Q8_0` Direct `ActQ8` GEMV (`1.000x` exact raw VRAM, `sdot4`, ZERO dequant). */
extern "C" __global__ void tllm_i8_q8_0_hip_gemv(
    float* __restrict__ out,
    const TllmActQ8* __restrict__ act,
    const uint8_t* __restrict__ W,
    int M, int K, int N
) {
    const int wsize = warpSize;
    const int lane  = threadIdx.x & (wsize - 1);
    const int wf    = threadIdx.x / wsize;
    const int row   = blockIdx.x * (blockDim.x / wsize) + wf;
    if (row >= N) return;

    const int k_groups = K >> 5;
    const uint8_t* wr = W + (size_t)row * k_groups * 34;

    for (int m = 0; m < M; ++m) {
        const TllmActQ8* ar = act + (size_t)m * k_groups;
        float acc = 0.0f;
        for (int g = lane; g < k_groups; g += wsize) {
            const uint8_t* bp = wr + (size_t)g * 34;
            float dw = hip_ld_f16_ua(bp);
            const uint8_t* qw = bp + 2;
            const uint32_t* ap = reinterpret_cast<const uint32_t*>(ar[g].qs);
            int32_t idot = 0;
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                idot = hip_sdot4(hip_ld_u32_ua(qw + wi * 4), ap[wi], idot);
            }
            acc = fmaf(float(idot), ar[g].d * dw, acc);
        }
        for (int off = wsize >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, wsize);
        if (lane == 0) out[(size_t)m * N + row] = acc;
    }
}

/* 2. `Q4_K` Compact Direct `ActQ8` GEMV (`148 B / 256 wt = 1.028x` VRAM, `-dmin * m * sum_q`). */
extern "C" __global__ void tllm_i8_q4k_hip_gemv(
    float* __restrict__ out,
    const TllmActQ8* __restrict__ act,
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ SM,
    const __half*  __restrict__ DD,
    int M, int K, int N
) {
    const int wsize = warpSize;
    const int lane  = threadIdx.x & (wsize - 1);
    const int wf    = threadIdx.x / wsize;
    const int row   = blockIdx.x * (blockDim.x / wsize) + wf;
    if (row >= N) return;

    const int k_groups = K >> 5;
    const int k_sb     = K >> 8;
    const uint8_t* qr  = Q  + (size_t)row * k_groups * 16;
    const uint8_t* smr = SM + (size_t)row * k_sb * 16;
    const __half*  ddr = DD + (size_t)row * k_sb * 2;

    for (int m = 0; m < M; ++m) {
        const TllmActQ8* ar = act + (size_t)m * k_groups;
        float acc = 0.0f;
        for (int g = lane; g < k_groups; g += wsize) {
            int sb = g >> 3, ib = g & 7;
            float sw = __half2float(ddr[sb * 2])     * float(smr[sb * 16 + ib]);
            float mn = __half2float(ddr[sb * 2 + 1]) * float(smr[sb * 16 + 8 + ib]);
            const uint8_t* qg = qr + (size_t)g * 16;
            const uint32_t* ap = reinterpret_cast<const uint32_t*>(ar[g].qs);
            int32_t idot = 0;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t w4 = hip_ld_u32_ua(qg + wi * 4);
                /* Unsigned 0..15 fits non-negatively in signed int8 -> exact sdot4! */
                idot = hip_sdot4( w4       & 0x0F0F0F0Fu, ap[wi],     idot);
                idot = hip_sdot4((w4 >> 4) & 0x0F0F0F0Fu, ap[wi + 4], idot);
            }
            acc = fmaf(fmaf(float(idot), sw, -float(ar[g].sum_q) * mn), ar[g].d, acc);
        }
        for (int off = wsize >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, wsize);
        if (lane == 0) out[(size_t)m * N + row] = acc;
    }
}

/* 3. Compact `4.3125 bpw` Direct `ActQ8` GEMV (`IQ3_S`, `IQ3_XXS`, `IQ4_XS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`). */
extern "C" __global__ void tllm_i8_q4c_hip_gemv(
    float* __restrict__ out,
    const TllmActQ8* __restrict__ act,
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ SC,
    const __half*  __restrict__ D,
    int M, int K, int N, int fmt
) {
    const int wsize = warpSize;
    const int lane  = threadIdx.x & (wsize - 1);
    const int wf    = threadIdx.x / wsize;
    const int row   = blockIdx.x * (blockDim.x / wsize) + wf;
    if (row >= N) return;

    const int k_groups = K >> 5;
    const int k_sb     = K >> 8;
    const uint8_t* qr  = Q  + (size_t)row * k_groups * 16;
    const uint8_t* scr = SC + (size_t)row * k_groups;
    const __half*  dr  = D  + (size_t)row * k_sb;

    for (int m = 0; m < M; ++m) {
        const TllmActQ8* ar = act + (size_t)m * k_groups;
        float acc = 0.0f;
        for (int g = lane; g < k_groups; g += wsize) {
            acc += hip_dot_q4c_group_actq8(qr, scr, dr, ar[g], g, fmt);
        }
        for (int off = wsize >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, wsize);
        if (lane == 0) out[(size_t)m * N + row] = acc;
    }
}

/*
 * 4. Tiled `TLLM-INT8` GEMM (`BM=16, BN=64, BK=32`) — direct `ActQ8`, zero FP16 activation cast!
 *    Uses `sdot4` (`v_dot4_i32_i8`) across all CDNA/RDNA GPUs, with native INT8 Matrix-Core
 *    hooks when built with `-DTLLM_HIP_USE_MFMA_I8` (CDNA2/3) or `-DTLLM_HIP_USE_WMMA_I8` (RDNA3/4).
 */
extern "C" __global__ __launch_bounds__(256) void tllm_i8_hip_gemm(
    float* __restrict__ out,
    const TllmActQ8* __restrict__ act,
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ SC,
    const __half*  __restrict__ D,
    int M, int K, int N, int fmt
) {
    constexpr int BM = 16, BN = 64, BK = 32;
    const int m0  = blockIdx.y * BM;
    const int n0  = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int k_groups = K >> 5;
    const int k_sb     = K >> 8;

    __shared__ uint32_t shA_q[BM * 8];
    __shared__ float    shA_d[BM];
    __shared__ int32_t  shA_s[BM];
    __shared__ uint32_t shB_q[BN * 8];
    __shared__ float    shB_s0[BN];
    __shared__ float    shB_s1[BN]; /* per-16 upper scale (IQ2_XS/S) or dmin*m (Q4_K) */

    const int tr = tid >> 4;         /* 0..15 */
    const int tc = (tid & 15) * 4;   /* 0..60 */
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int g = 0; g < k_groups; ++g) {
        const int sb = g >> 3;
        const int ib = g & 7;

        /* Stage ActQ8[BM, 32] directly as packed int8 words + (d, sum_q). */
        if (tid < BM) {
            if (m0 + tid < M) {
                const TllmActQ8& aq = act[(size_t)(m0 + tid) * k_groups + g];
                shA_d[tid] = aq.d;
                shA_s[tid] = aq.sum_q;
                const uint32_t* ap = reinterpret_cast<const uint32_t*>(aq.qs);
                #pragma unroll
                for (int w = 0; w < 8; ++w) shA_q[tid * 8 + w] = ap[w];
            } else {
                shA_d[tid] = 0.f;
                shA_s[tid] = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) shA_q[tid * 8 + w] = 0u;
            }
        }

        /* Stage W[BN, 32] decoded to signed int8x4 words + exact scale(s). */
        for (int n = tid; n < BN; n += 256) {
            int row = n0 + n;
            if (row < N) {
                if (fmt == TLLM_I8_Q8_0) {
                    const uint8_t* bp = Q + ((size_t)row * k_groups + g) * 34;
                    shB_s0[n] = hip_ld_f16_ua(bp);
                    shB_s1[n] = 0.f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) shB_q[n * 8 + w] = hip_ld_u32_ua(bp + 2 + w * 4);
                } else if (fmt == TLLM_I8_Q4_K) {
                    const uint8_t* qg = Q + ((size_t)row * k_groups + g) * 16;
                    float d_sb = __half2float(D[((size_t)row * k_sb + sb) * 2]);
                    float dm_sb = __half2float(D[((size_t)row * k_sb + sb) * 2 + 1]);
                    shB_s0[n] = d_sb  * float(SC[((size_t)row * k_sb + sb) * 16 + ib]);
                    shB_s1[n] = dm_sb * float(SC[((size_t)row * k_sb + sb) * 16 + 8 + ib]);
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        uint32_t w4 = hip_ld_u32_ua(qg + wi * 4);
                        shB_q[n * 8 + wi]     =  w4       & 0x0F0F0F0Fu;
                        shB_q[n * 8 + wi + 4] = (w4 >> 4) & 0x0F0F0F0Fu;
                    }
                } else {
                    const uint8_t* qg = Q + ((size_t)row * k_groups + g) * 16;
                    float d_sb = __half2float(D[(size_t)row * k_sb + sb]);
                    if (fmt == TLLM_I8_IQ2_XS || fmt == TLLM_I8_IQ2_S) {
                        uint32_t scp = SC[(size_t)row * k_groups + g];
                        shB_s0[n] = d_sb * float(1u + 2u * (scp & 0xFu));
                        shB_s1[n] = d_sb * float(1u + 2u * (scp >> 4));
                    } else if (fmt == TLLM_I8_IQ2_XXS) {
                        shB_s0[n] = shB_s1[n] = d_sb * float(SC[(size_t)row * k_groups + g]);
                    } else {
                        shB_s0[n] = shB_s1[n] = d_sb * float(reinterpret_cast<const int8_t*>(SC)[(size_t)row * k_groups + g]);
                    }
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        uint32_t w4 = hip_ld_u32_ua(qg + wi * 4);
                        shB_q[n * 8 + wi]     = hip_dec_q4c_s8x4( w4       & 0x0F0F0F0Fu, fmt);
                        shB_q[n * 8 + wi + 4] = hip_dec_q4c_s8x4((w4 >> 4) & 0x0F0F0F0Fu, fmt);
                    }
                }
            } else {
                shB_s0[n] = 0.f;
                shB_s1[n] = 0.f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) shB_q[n * 8 + w] = 0u;
            }
        }
        __syncthreads();

        float da = shA_d[tr];
        int32_t sa = shA_s[tr];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col = tc + c;
            int32_t dlo = 0, dhi = 0;
#if defined(TLLM_HIP_USE_MFMA_I8) && (defined(__gfx90a__) || defined(__gfx942__))
            /* Native CDNA2/3 MFMA INT8 hook (32-K group splits into two k=16 segments). */
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                dlo = hip_sdot4(shA_q[tr * 8 + w],     shB_q[col * 8 + w],     dlo);
                dhi = hip_sdot4(shA_q[tr * 8 + w + 4], shB_q[col * 8 + w + 4], dhi);
            }
#elif defined(TLLM_HIP_USE_WMMA_I8) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1200__) || defined(__gfx1201__))
            /* Native RDNA3/4 WMMA INT8 hook (k=16 segments). */
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                dlo = hip_sdot4(shA_q[tr * 8 + w],     shB_q[col * 8 + w],     dlo);
                dhi = hip_sdot4(shA_q[tr * 8 + w + 4], shB_q[col * 8 + w + 4], dhi);
            }
#else
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                dlo = hip_sdot4(shA_q[tr * 8 + w],     shB_q[col * 8 + w],     dlo);
                dhi = hip_sdot4(shA_q[tr * 8 + w + 4], shB_q[col * 8 + w + 4], dhi);
            }
#endif
            if (fmt == TLLM_I8_Q4_K) {
                acc[c] = fmaf(fmaf(float(dlo + dhi), shB_s0[col], -float(sa) * shB_s1[col]), da, acc[c]);
            } else if (fmt == TLLM_I8_IQ2_XS || fmt == TLLM_I8_IQ2_S) {
                acc[c] = fmaf(fmaf(float(dlo), shB_s0[col], float(dhi) * shB_s1[col]), da, acc[c]);
            } else {
                acc[c] = fmaf(float(dlo + dhi), da * shB_s0[col], acc[c]);
            }
        }
        __syncthreads();
    }

    if (m0 + tr < M) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (n0 + tc + c < N) out[(size_t)(m0 + tr) * N + n0 + tc + c] = acc[c];
        }
    }
}

/*
 * 5. Zero-repack Grouped MoE `TLLM-INT8` (`grid.y = n_pairs`, direct `ActQ8`, expert streaming).
 *    Each expert pointer targets its canonical bytes directly in VRAM or pinned host-mapped memory.
 */
extern "C" __global__ void tllm_i8_hip_moe_pair(
    float* __restrict__ out,
    const TllmActQ8* __restrict__ act,
    const uint64_t* __restrict__ q_ptrs,
    const uint64_t* __restrict__ sc_ptrs,
    const uint64_t* __restrict__ d_ptrs,
    const uint32_t* __restrict__ eids,
    const float* __restrict__ weights,
    int K, int N, int top_k, int fmt, int accum_out
) {
    const int pair = blockIdx.y;
    const uint32_t eid = eids[pair];
    const uint8_t* Q  = reinterpret_cast<const uint8_t*>(q_ptrs[eid]);
    const uint8_t* SC = sc_ptrs ? reinterpret_cast<const uint8_t*>(sc_ptrs[eid]) : nullptr;
    const __half*  D  = d_ptrs  ? reinterpret_cast<const __half*>(d_ptrs[eid])   : nullptr;
    if (!Q) return;

    const int wsize = warpSize;
    const int lane  = threadIdx.x & (wsize - 1);
    const int wf    = threadIdx.x / wsize;
    const int row   = blockIdx.x * (blockDim.x / wsize) + wf;
    if (row >= N) return;

    const int k_groups = K >> 5;
    const int k_sb     = K >> 8;
    const TllmActQ8* ar = act + (size_t)(pair / top_k) * k_groups;
    float rw = weights ? weights[pair] : 1.0f;
    float acc = 0.0f;
    for (int g = lane; g < k_groups; g += wsize) {
        acc += hip_dot_any_fmt_group(Q, SC, D, ar[g], row, g, k_groups, k_sb, N, fmt);
    }

    for (int off = wsize >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, wsize);
    if (lane == 0) {
        float val = acc * rw;
        if (accum_out) atomicAdd(&out[(size_t)(pair / top_k) * N + row], val);
        else out[(size_t)pair * N + row] = val;
    }
}

/*
 * 6. Extended `TLLM-INT8` Direct-`ActQ8` GEMV (formats 0..16, 18..21: Q2_K, Q3_K, Q5_K, Q6_K,
 *    Q4_0, IQ4_NL, IQ1_S/IQ1_M 3-plane, MXFP4, NVFP4, Q2_0, Q5_0, Q1_0, plus legacy 0..7).
 */
extern "C" __global__ void tllm_i8_ext_hip_gemv(
    float* __restrict__ out,
    const TllmActQ8* __restrict__ act,
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ SC,
    const __half*  __restrict__ D,
    int M, int K, int N, int fmt
) {
    const int wsize = warpSize;
    const int lane  = threadIdx.x & (wsize - 1);
    const int wf    = threadIdx.x / wsize;
    const int row   = blockIdx.x * (blockDim.x / wsize) + wf;
    if (row >= N) return;
    const int k_groups = K >> 5, k_sb = K >> 8;
    for (int m = 0; m < M; ++m) {
        const TllmActQ8* ar = act + (size_t)m * k_groups;
        float acc = 0.0f;
        for (int g = lane; g < k_groups; g += wsize) {
            acc += hip_dot_any_fmt_group(Q, SC, D, ar[g], row, g, k_groups, k_sb, N, fmt);
        }
        for (int off = wsize >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, wsize);
        if (lane == 0) out[(size_t)m * N + row] = acc;
    }
}

/*
 * 7. Zero-Sort `M=1` Single-Token MoE Decode (`tllm_i8_moe_m1_*` semantics).
 *    Eliminates MoE counting-sort & zero-init launches at `M=1`.
 *    `grid.y = top_k`, cold-expert null-ptr skip, low register pressure.
 */
template <int FMT, bool ACCUM_OUT>
__device__ __forceinline__ void hip_i8_moe_m1_impl(
    float* __restrict__ out,
    const TllmActQ8* __restrict__ act,
    const uint32_t* __restrict__ eids,
    const uint64_t* __restrict__ p0_ptrs,
    const uint64_t* __restrict__ p1_ptrs,
    const uint64_t* __restrict__ p2_ptrs,
    const float* __restrict__ weights,
    int K, int N, int x_per_pair
) {
    const int slot = blockIdx.y;
    const uint32_t eid = eids[slot];
    const uint8_t* Q  = reinterpret_cast<const uint8_t*>(p0_ptrs[eid]);
    if (!Q) return;
    const uint8_t* SC = p1_ptrs ? reinterpret_cast<const uint8_t*>(p1_ptrs[eid]) : nullptr;
    const __half*  D  = p2_ptrs ? reinterpret_cast<const __half*>(p2_ptrs[eid])   : nullptr;

    const int wsize = warpSize;
    const int lane  = threadIdx.x & (wsize - 1);
    const int wf    = threadIdx.x / wsize;
    const int row   = blockIdx.x * (blockDim.x / wsize) + wf;
    if (row >= N) return;

    const int k_groups = K >> 5, k_sb = K >> 8;
    const TllmActQ8* ar = act + (x_per_pair ? (size_t)slot * k_groups : 0);
    float acc = 0.0f;
    for (int g = lane; g < k_groups; g += wsize) {
        acc += hip_dot_any_fmt_group(Q, SC, D, ar[g], row, g, k_groups, k_sb, N, FMT);
    }
    for (int off = wsize >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, wsize);
    if (lane == 0) {
        float val = acc * (weights ? weights[slot] : 1.0f);
        if constexpr (ACCUM_OUT) atomicAdd(&out[row], val);
        else out[(size_t)slot * N + row] = val;
    }
}

extern "C" __global__ void tllm_i8_hip_moe_m1(
    float* __restrict__ out,
    const TllmActQ8* __restrict__ act,
    const uint32_t* __restrict__ eids,
    const uint64_t* __restrict__ p0_ptrs,
    const uint64_t* __restrict__ p1_ptrs,
    const uint64_t* __restrict__ p2_ptrs,
    const float* __restrict__ weights,
    int K, int N, int fmt, int x_per_pair, int accum_out
) {
    const int slot = blockIdx.y;
    const uint32_t eid = eids[slot];
    const uint8_t* Q  = reinterpret_cast<const uint8_t*>(p0_ptrs[eid]);
    if (!Q) return;
    const uint8_t* SC = p1_ptrs ? reinterpret_cast<const uint8_t*>(p1_ptrs[eid]) : nullptr;
    const __half*  D  = p2_ptrs ? reinterpret_cast<const __half*>(p2_ptrs[eid])   : nullptr;
    const int wsize = warpSize;
    const int lane  = threadIdx.x & (wsize - 1);
    const int wf    = threadIdx.x / wsize;
    const int row   = blockIdx.x * (blockDim.x / wsize) + wf;
    if (row >= N) return;
    const int k_groups = K >> 5, k_sb = K >> 8;
    const TllmActQ8* ar = act + (x_per_pair ? (size_t)slot * k_groups : 0);
    float acc = 0.0f;
    for (int g = lane; g < k_groups; g += wsize) {
        acc += hip_dot_any_fmt_group(Q, SC, D, ar[g], row, g, k_groups, k_sb, N, fmt);
    }
    for (int off = wsize >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, wsize);
    if (lane == 0) {
        float val = acc * (weights ? weights[slot] : 1.0f);
        if (accum_out) atomicAdd(&out[row], val);
        else out[(size_t)slot * N + row] = val;
    }
}

#define DECL_HIP_MOE_M1(name, FMT, ACC) \
extern "C" __global__ void name( \
    float* o, const TllmActQ8* a, const uint32_t* e, \
    const uint64_t* p0, const uint64_t* p1, const uint64_t* p2, const float* w, \
    int KK, int NN, int xpp \
) { hip_i8_moe_m1_impl<FMT, ACC>(o, a, e, p0, p1, p2, w, KK, NN, xpp); }

DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q8_0,      TLLM_I8_Q8_0,    false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q8_0_acc,  TLLM_I8_Q8_0,    true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q4k,       TLLM_I8_Q4_K,    false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q4k_acc,   TLLM_I8_Q4_K,    true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq3s,      TLLM_I8_IQ3_S,   false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq3s_acc,  TLLM_I8_IQ3_S,   true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq3xxs,    TLLM_I8_IQ3_XXS, false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq3xxs_acc,TLLM_I8_IQ3_XXS, true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq4xs,     TLLM_I8_IQ4_XS,  false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq4xs_acc, TLLM_I8_IQ4_XS,  true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq2xxs,    TLLM_I8_IQ2_XXS, false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq2xxs_acc,TLLM_I8_IQ2_XXS, true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq2,       TLLM_I8_IQ2_XS,  false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq2_acc,   TLLM_I8_IQ2_XS,  true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q2k,       TLLM_I8_Q2_K,    false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q2k_acc,   TLLM_I8_Q2_K,    true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q3k,       TLLM_I8_Q3_K,    false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q3k_acc,   TLLM_I8_Q3_K,    true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q5k,       TLLM_I8_Q5_K,    false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q5k_acc,   TLLM_I8_Q5_K,    true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q6k,       TLLM_I8_Q6_K,    false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q6k_acc,   TLLM_I8_Q6_K,    true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q4_0,      TLLM_I8_Q4_0,    false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q4_0_acc,  TLLM_I8_Q4_0,    true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq4nl,     TLLM_I8_IQ4_NL,  false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq4nl_acc, TLLM_I8_IQ4_NL,  true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq1s,      TLLM_I8_IQ1_S,   false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq1s_acc,  TLLM_I8_IQ1_S,   true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_mxfp4,     TLLM_I8_MXFP4,   false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_mxfp4_acc, TLLM_I8_MXFP4,   true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_nvfp4,     TLLM_I8_NVFP4,   false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_nvfp4_acc, TLLM_I8_NVFP4,   true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq1m,      TLLM_I8_IQ1_M,   false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_iq1m_acc,  TLLM_I8_IQ1_M,   true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q2_0,      TLLM_I8_Q2_0,    false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q2_0_acc,  TLLM_I8_Q2_0,    true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q5_0,      TLLM_I8_Q5_0,    false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q5_0_acc,  TLLM_I8_Q5_0,    true)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q1_0,      TLLM_I8_Q1_0,    false)
DECL_HIP_MOE_M1(tllm_i8_hip_moe_m1_q1_0_acc,  TLLM_I8_Q1_0,    true)

/*
 * 8. `IQ1_S` Canonical 3-Plane Repack Kernel (raw 50 B/256 wt -> p0=MAG|SGN, p1=SC, p2=D).
 */
extern "C" __global__ void tllm_repack_iq1s_hip(
    uint8_t* __restrict__ out_mag_sgn,
    uint8_t* __restrict__ out_sc,
    __half*  __restrict__ out_d,
    const uint8_t* __restrict__ src,
    int K, int N
) {
    const int k_groups = K >> 5, k_sb = K >> 8;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (row >= N || g >= k_groups) return;
    const int sb = g >> 3, ib = g & 7;
    const uint8_t* sp = src + ((size_t)row * k_sb + sb) * 50;
    uint32_t qh = hip_ld_u16_ua(sp + 34 + ib * 2);

    uint8_t* mg = out_mag_sgn + ((size_t)row * k_groups + g) * 8;
    uint8_t* sg = out_mag_sgn + (size_t)N * k_groups * 8 + ((size_t)row * k_groups + g) * 4;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t mp = 0u, spb = 0u;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int j0 = t * 4 + e, j1 = 16 + j0;
            int l0 = j0 >> 3, r0 = j0 & 7, l1 = j1 >> 3, r1 = j1 & 7;
            uint32_t idx0 = uint32_t(sp[2 + ib * 4 + l0]) | (((qh >> (3 * l0)) & 7u) << 8);
            uint32_t idx1 = uint32_t(sp[2 + ib * 4 + l1]) | (((qh >> (3 * l1)) & 7u) << 8);
            uint32_t bp0 = idx0 * 8u + r0, bp1 = idx1 * 8u + r1;
            int32_t v0 = ((int32_t)(((IQ1_GRID[bp0 >> 4] >> ((bp0 & 15u) * 2u)) & 3u) << 30)) >> 30;
            int32_t v1 = ((int32_t)(((IQ1_GRID[bp1 >> 4] >> ((bp1 & 15u) * 2u)) & 3u) << 30)) >> 30;
            int32_t q0 = v0 * 8 + ((qh & 0x8000u) ? -1 : 1);
            int32_t q1 = v1 * 8 + ((qh & 0x8000u) ? -1 : 1);
            uint32_t s0 = (q0 < 0) ? 1u : 0u, s1 = (q1 < 0) ? 1u : 0u;
            int32_t a0 = (q0 < 0) ? -q0 : q0, a1 = (q1 < 0) ? -q1 : q1;
            uint32_t m0 = (a0 == 1) ? 0u : ((a0 == 7) ? 1u : 2u);
            uint32_t m1 = (a1 == 1) ? 0u : ((a1 == 7) ? 1u : 2u);
            mp  |= (m0 << (e * 4)) | (m1 << (e * 4 + 2));
            spb |= (s0 << e) | (s1 << (e + 4));
        }
        mg[t * 2]     = static_cast<uint8_t>(mp & 0xFFu);
        mg[t * 2 + 1] = static_cast<uint8_t>((mp >> 8) & 0xFFu);
        sg[t]         = static_cast<uint8_t>(spb);
    }
    uint32_t sc = (qh >> 12) & 7u;
    out_sc[(size_t)row * k_groups + g] = static_cast<uint8_t>(sc | (sc << 4));
    if (ib == 0) {
        out_d[(size_t)row * k_sb + sb] = __float2half(hip_ld_f16_ua(sp) * 0.125f);
    }
}

/*
 * 8b. `IQ1_M` Canonical 3-Plane Repack Kernel (raw 56 B/256 wt -> p0=MAG|SGN, p1=SC per-16, p2=D).
 */
extern "C" __global__ void tllm_repack_iq1m_hip(
    uint8_t* __restrict__ out_mag_sgn,
    uint8_t* __restrict__ out_sc,
    __half*  __restrict__ out_d,
    const uint8_t* __restrict__ src,
    int K, int N
) {
    const int k_groups = K >> 5, k_sb = K >> 8;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (row >= N || g >= k_groups) return;
    const int sb = g >> 3, ib = g & 7;
    const uint8_t* sp = src + ((size_t)row * k_sb + sb) * 56;

    uint8_t* mg = out_mag_sgn + ((size_t)row * k_groups + g) * 8;
    uint8_t* sg = out_mag_sgn + (size_t)N * k_groups * 8 + ((size_t)row * k_groups + g) * 4;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t mp = 0u, spb = 0u;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int j0 = t * 4 + e, j1 = 16 + j0;
            int l0 = j0 >> 3, r0 = j0 & 7, l1 = j1 >> 3, r1 = j1 & 7;
            uint32_t qhl0 = (uint32_t(sp[32 + ib * 2 + (l0 >> 1)]) >> (4 * (l0 & 1))) & 0xFu;
            uint32_t qhl1 = (uint32_t(sp[32 + ib * 2 + (l1 >> 1)]) >> (4 * (l1 & 1))) & 0xFu;
            uint32_t idx0 = uint32_t(sp[ib * 4 + l0]) | ((qhl0 & 7u) << 8);
            uint32_t idx1 = uint32_t(sp[ib * 4 + l1]) | ((qhl1 & 7u) << 8);
            uint32_t bp0 = idx0 * 8u + r0, bp1 = idx1 * 8u + r1;
            int32_t v0 = ((int32_t)(((IQ1_GRID[bp0 >> 4] >> ((bp0 & 15u) * 2u)) & 3u) << 30)) >> 30;
            int32_t v1 = ((int32_t)(((IQ1_GRID[bp1 >> 4] >> ((bp1 & 15u) * 2u)) & 3u) << 30)) >> 30;
            int32_t q0 = v0 * 8 + ((qhl0 & 8u) ? -1 : 1);
            int32_t q1 = v1 * 8 + ((qhl1 & 8u) ? -1 : 1);
            uint32_t s0 = (q0 < 0) ? 1u : 0u, s1 = (q1 < 0) ? 1u : 0u;
            int32_t a0 = (q0 < 0) ? -q0 : q0, a1 = (q1 < 0) ? -q1 : q1;
            uint32_t m0 = (a0 == 1) ? 0u : ((a0 == 7) ? 1u : 2u);
            uint32_t m1 = (a1 == 1) ? 0u : ((a1 == 7) ? 1u : 2u);
            mp  |= (m0 << (e * 4)) | (m1 << (e * 4 + 2));
            spb |= (s0 << e) | (s1 << (e + 4));
        }
        mg[t * 2]     = static_cast<uint8_t>(mp & 0xFFu);
        mg[t * 2 + 1] = static_cast<uint8_t>((mp >> 8) & 0xFFu);
        sg[t]         = static_cast<uint8_t>(spb);
    }
    uint16_t scw = hip_ld_u16_ua(sp + 48 + (ib >> 1) * 2);
    uint32_t tmp = uint32_t(scw) >> (6 * (ib & 1));
    out_sc[(size_t)row * k_groups + g] = static_cast<uint8_t>((tmp & 7u) | (((tmp >> 3) & 7u) << 4));
    if (ib == 0) {
        uint16_t s0 = hip_ld_u16_ua(sp + 48);
        uint16_t s1 = hip_ld_u16_ua(sp + 50);
        uint16_t s2 = hip_ld_u16_ua(sp + 52);
        uint16_t s3 = hip_ld_u16_ua(sp + 54);
        uint16_t scale_bits = static_cast<uint16_t>(
            (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        __half d_h = *reinterpret_cast<const __half*>(&scale_bits);
        out_d[(size_t)row * k_sb + sb] = __float2half(__half2float(d_h) * 0.125f);
    }
}

/* ============================================================================================
 * Phase 4-6c `TLLM-FP8` (E4M3FN) Kernels (branchless f16/f32 fallback for all RDNA/CDNA GPUs)
 * ============================================================================================ */

extern "C" __global__ __launch_bounds__(256) void tllm_quant_f32_to_fp8_hip(
    uint8_t* __restrict__ out_u8,
    float* __restrict__ out_scale,
    const float* __restrict__ x_f32,
    int M, int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int wsize = warpSize, lane = threadIdx.x & (wsize - 1), wf = threadIdx.x / wsize;
    const int nwarps = blockDim.x / wsize;
    const float* xr = x_f32 + (size_t)row * K;
    uint8_t* orw = out_u8 + (size_t)row * K;
    __shared__ float s_max[8];

    float amax = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) amax = fmaxf(amax, fabsf(xr[i]));
    for (int off = wsize >> 1; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, wsize));
    if (lane == 0) s_max[wf] = amax;
    __syncthreads();
    if (wf == 0) {
        float m = (lane < nwarps) ? s_max[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, wsize));
        if (lane == 0) {
            s_max[0] = m;
            out_scale[row] = (m > 0.0f) ? (m * (1.0f / 448.0f)) : 0.0f;
        }
    }
    __syncthreads();
    float inv_scale = (s_max[0] > 0.0f) ? (448.0f / s_max[0]) : 0.0f;
    if ((reinterpret_cast<uintptr_t>(orw) & 1u) == 0u) {
        int K2 = K >> 1;
        uint16_t* orw16 = reinterpret_cast<uint16_t*>(orw);
        for (int i = threadIdx.x; i < K2; i += blockDim.x) {
            orw16[i] = hip_f32x2_to_e4m3x2(xr[i * 2] * inv_scale, xr[i * 2 + 1] * inv_scale);
        }
        if ((K & 1) && threadIdx.x == 0) {
            orw[K - 1] = static_cast<uint8_t>(hip_f32_to_e4m3_rn_satfinite(xr[K - 1] * inv_scale));
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            orw[i] = static_cast<uint8_t>(hip_f32_to_e4m3_rn_satfinite(xr[i] * inv_scale));
        }
    }
}

extern "C" __global__ void tllm_fp8_m1_f32_hip(
    float* __restrict__ out,
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ row_scale,
    int K, int N
) {
    const int wsize = warpSize, lane = threadIdx.x & (wsize - 1), wf = threadIdx.x / wsize;
    const int row = blockIdx.x * (blockDim.x / wsize) + wf;
    if (row >= N) return;
    const uint8_t* wr = W_fp8 + (size_t)row * K;
    float acc = 0.0f;
    int K2 = K >> 1;
    for (int i = lane; i < K2; i += wsize) {
        uint32_t h2b = hip_e4m3x2_to_h2bits_scaled_m8(hip_ld_u16_ua(wr + i * 2));
        __half2 h2 = *reinterpret_cast<const __half2*>(&h2b);
        float2 f2 = __half22float2(h2);
        acc = fmaf(f2.x, x_f32[i * 2], acc);
        acc = fmaf(f2.y, x_f32[i * 2 + 1], acc);
    }
    if ((K & 1) && lane == 0) {
        acc = fmaf(hip_e4m3_to_f32_exact(wr[K - 1]), x_f32[K - 1] * (1.0f / 256.0f), acc);
    }
    for (int off = wsize >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, wsize);
    if (lane == 0) {
        float val = acc * 256.0f;
        if (row_scale) val *= row_scale[row];
        out[row] = val;
    }
}

extern "C" __global__ __launch_bounds__(256) void tllm_fp8_hip_gemm(
    float* __restrict__ out,
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ row_scale,
    int M, int K, int N
) {
    constexpr int BM = 16, BN = 64, BK = 32;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, tid = threadIdx.x;
    __shared__ __half shA[BM * BK];
    __shared__ __half shB[BN * BK];
    const int tr = tid >> 4, tc = (tid & 15) * 4;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = tid; i < (BM * BK) >> 1; i += 256) {
            int e = i * 2, r = e >> 5, c = e & 31;
            uint32_t h2b = (m0 + r < M && k0 + c + 1 < K)
                ? hip_e4m3x2_to_h2bits_scaled_m8(hip_ld_u16_ua(A_fp8 + (size_t)(m0 + r) * K + k0 + c)) : 0u;
            *reinterpret_cast<uint32_t*>(&shA[e]) = h2b;
        }
        for (int i = tid; i < (BN * BK) >> 1; i += 256) {
            int e = i * 2, n = e >> 5, k = e & 31;
            uint32_t h2b = (n0 + n < N && k0 + k + 1 < K)
                ? hip_e4m3x2_to_h2bits_scaled_m8(hip_ld_u16_ua(W_fp8 + (size_t)(n0 + n) * K + k0 + k)) : 0u;
            *reinterpret_cast<uint32_t*>(&shB[n * BK + k]) = h2b;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a = __half2float(shA[tr * BK + k]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[c] = fmaf(a, __half2float(shB[(tc + c) * BK + k]), acc[c]);
        }
        __syncthreads();
    }
    if (m0 + tr < M) {
        float as = (act_scale ? act_scale[m0 + tr] : 1.0f) * 65536.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col = n0 + tc + c;
            if (col < N) out[(size_t)(m0 + tr) * N + col] = acc[c] * as * (row_scale ? row_scale[col] : 1.0f);
        }
    }
}

/* ============================================================================================
 * Legacy `TLLM-W4A16` / `TLLM-W8` Fallback Kernels (kept for compatibility)
 * ============================================================================================ */

__device__ __forceinline__ float deq_w4_hip(uint32_t q, __half sc, __half mn, int lut_kind) {
    float s = __half2float(sc);
    switch (lut_kind) {
        case TLLM_W4_LUT_LINEAR_IQ3S: return float((int)q * 2 - 15) * s;
        case TLLM_W4_LUT_LINEAR_Q4_0: return float((int)q - 8) * s;
        case TLLM_W4_LUT_LINEAR_AFF:  return float(q) * s + __half2float(mn);
        case TLLM_W4_LUT_IQ3XXS: {
            static constexpr int8_t t[16] = {-62,-52,-44,-36,-28,-20,-12,-4, 4,12,20,28,36,44,52,62};
            return float(t[q]) * s;
        }
        case TLLM_W4_LUT_IQ4NL: {
            static constexpr int8_t t[16] = {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113};
            return float(t[q]) * s;
        }
        case TLLM_W4_LUT_IQ2: {
            static constexpr int8_t t[16] = {-43,-25,-8, 8,25,43, 0,0, 0,0,0,0, 0,0,0,0};
            return float(t[q]) * s;
        }
        default: {
            static constexpr int8_t t[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
            return float(t[q]) * s;
        }
    }
}

extern "C" __global__ void tllm_w4a16_hip_gemv(
    float* __restrict__ out,
    const __half* __restrict__ A,
    const uint8_t* __restrict__ Q4,
    const __half* __restrict__ S,
    const __half* __restrict__ MN,
    int M, int K, int N, int lut_kind
) {
    const int wsize = warpSize;
    const int lane  = threadIdx.x & (wsize - 1);
    const int wf    = threadIdx.x / wsize;
    const int row   = blockIdx.x * (blockDim.x / wsize) + wf;
    if (row >= N) return;

    const int k_groups = K >> 5;
    const int k_bytes  = K >> 1;
    const uint8_t* qr  = Q4 + (size_t)row * k_bytes;
    const __half*  sr  = S  + (size_t)row * k_groups;
    const __half*  mr  = MN ? (MN + (size_t)row * k_groups) : nullptr;

    for (int m = 0; m < M; ++m) {
        const __half* ar = A + (size_t)m * K;
        float acc = 0.0f;
        for (int g = lane; g < k_groups; g += wsize) {
            __half sc = sr[g];
            __half mn = mr ? mr[g] : __float2half(0.0f);
            const uint4 pv = *reinterpret_cast<const uint4*>(qr + (size_t)g * 16);
            const uint32_t w[4] = {pv.x, pv.y, pv.z, pv.w};
            int base_k = g << 5;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t ww = w[wi];
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    uint32_t byte = (ww >> (bi * 8)) & 0xFFu;
                    acc += __half2float(ar[base_k + wi * 8 + bi * 2])     * deq_w4_hip(byte & 0xFu, sc, mn, lut_kind);
                    acc += __half2float(ar[base_k + wi * 8 + bi * 2 + 1]) * deq_w4_hip(byte >> 4,   sc, mn, lut_kind);
                }
            }
        }
        for (int off = wsize >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, wsize);
        if (lane == 0) out[(size_t)m * N + row] = acc;
    }
}

/* Shared-memory tiled W4A16 GEMM (`BM=16, BN=64, BK=32`) — portable across RDNA3/4 and CDNA2/3. */
extern "C" __global__ __launch_bounds__(256) void tllm_w4a16_hip_gemm(
    float* __restrict__ out,
    const __half* __restrict__ A,
    const uint8_t* __restrict__ Q4,
    const __half* __restrict__ S,
    const __half* __restrict__ MN,
    int M, int K, int N, int lut_kind
) {
    constexpr int BM = 16, BN = 64, BK = 32;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int k_groups = K >> 5;
    const int k_bytes  = K >> 1;

    __shared__ float shA[BM * BK];
    __shared__ float shB[BN * BK];

    /* 256 threads = 16 rows x 16 cols (each thread owns 1 row x 4 cols). */
    const int tr = tid >> 4;
    const int tc = (tid & 15) * 4;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int g = 0; g < k_groups; ++g) {
        const int k0 = g << 5;
        for (int i = tid; i < BM * BK; i += 256) {
            int r = i / BK, c = i % BK;
            shA[i] = (m0 + r < M && k0 + c < K) ? __half2float(A[(size_t)(m0 + r) * K + k0 + c]) : 0.f;
        }
        for (int i = tid; i < BN * 16; i += 256) {
            int n = i >> 4, bi = i & 15;
            int row = n0 + n;
            float w0 = 0.f, w1 = 0.f;
            if (row < N) {
                __half sc = S[(size_t)row * k_groups + g];
                __half mn = MN ? MN[(size_t)row * k_groups + g] : __float2half(0.f);
                uint8_t b = Q4[(size_t)row * k_bytes + (g << 4) + bi];
                w0 = deq_w4_hip(b & 0xFu, sc, mn, lut_kind);
                w1 = deq_w4_hip(b >> 4,   sc, mn, lut_kind);
            }
            shB[n * BK + bi * 2]     = w0;
            shB[n * BK + bi * 2 + 1] = w1;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a = shA[tr * BK + k];
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[c] += a * shB[(tc + c) * BK + k];
        }
        __syncthreads();
    }
    if (m0 + tr < M) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (n0 + tc + c < N) out[(size_t)(m0 + tr) * N + n0 + tc + c] = acc[c];
        }
    }
}

/* Grouped MoE W4A16 (`grid.y = n_pairs`), matching the CUDA `tllm_w4_moe` contract. */
extern "C" __global__ void tllm_w4a16_hip_moe_pair(
    float* __restrict__ out,
    const __half* __restrict__ A,
    const uint64_t* __restrict__ q_ptrs,
    const uint64_t* __restrict__ s_ptrs,
    const uint64_t* __restrict__ m_ptrs,
    const uint32_t* __restrict__ eids,
    const float* __restrict__ weights,
    int K, int N, int top_k, int lut_kind, int accum_out
) {
    const int pair = blockIdx.y;
    const uint32_t eid = eids[pair];
    const uint8_t* Q4 = reinterpret_cast<const uint8_t*>(q_ptrs[eid]);
    const __half*  S  = reinterpret_cast<const __half*>(s_ptrs[eid]);
    const __half*  MN = m_ptrs ? reinterpret_cast<const __half*>(m_ptrs[eid]) : nullptr;
    if (!Q4 || !S) return;

    const int wsize = warpSize;
    const int lane  = threadIdx.x & (wsize - 1);
    const int wf    = threadIdx.x / wsize;
    const int row   = blockIdx.x * (blockDim.x / wsize) + wf;
    if (row >= N) return;

    const int k_groups = K >> 5;
    const int k_bytes  = K >> 1;
    const __half* ar = A + (size_t)(pair / top_k) * K;
    const uint8_t* qr = Q4 + (size_t)row * k_bytes;
    const __half*  sr = S  + (size_t)row * k_groups;
    const __half*  mr = MN ? (MN + (size_t)row * k_groups) : nullptr;
    float rw = weights ? weights[pair] : 1.0f;

    float acc = 0.0f;
    for (int g = lane; g < k_groups; g += wsize) {
        __half sc = sr[g];
        __half mn = mr ? mr[g] : __float2half(0.f);
        const uint4 pv = *reinterpret_cast<const uint4*>(qr + (size_t)g * 16);
        const uint32_t w[4] = {pv.x, pv.y, pv.z, pv.w};
        int base_k = g << 5;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t ww = w[wi];
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                uint32_t byte = (ww >> (bi * 8)) & 0xFFu;
                acc += __half2float(ar[base_k + wi * 8 + bi * 2])     * deq_w4_hip(byte & 0xFu, sc, mn, lut_kind);
                acc += __half2float(ar[base_k + wi * 8 + bi * 2 + 1]) * deq_w4_hip(byte >> 4,   sc, mn, lut_kind);
            }
        }
    }
    for (int off = wsize >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, wsize);
    if (lane == 0) {
        float val = acc * rw;
        if (accum_out) atomicAdd(&out[(size_t)(pair / top_k) * N + row], val);
        else out[(size_t)pair * N + row] = val;
    }
}
