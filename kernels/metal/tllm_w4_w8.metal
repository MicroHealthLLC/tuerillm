/*
 * TLLM-INT8 & Legacy TLLM-W4/W8 Canonical Compute Kernels for Apple Silicon (Metal MSL / M1-M5).
 *
 * Implements:
 *   1. Phase 2 canonical `TLLM-INT8` contract matching `kernels/cuda/tllm_int8_marlin.cu`:
 *        - Reads `ActQ8` (`{float d, int sum_q, char qs[32]}`, 40 B / 32 elements) DIRECTLY
 *          with ZERO FP16 activation cast!
 *        - Post-dot `f32` scaling (`da * dw`), zero FP16 bias, zero `1024.0f`, zero `HSUB2`.
 *        - Formats:
 *            0 = Q8_0    (1.000x VRAM, 34 B / 32 wt, raw i8, zero dequant)
 *            1 = Q4_K    (1.028x VRAM, 148 B / 256 wt, q4[0..15] x s8 ActQ8 - dmin*m*sum_q)
 *            2 = IQ3_S   (4.3125 bpw, compact s8 + f16 d/256, 2*q4 - 15)
 *            3 = IQ3_XXS (4.3125 bpw, compact s8 + f16 d/256, LUT16, 0.25x folded into d)
 *            4 = IQ4_XS  (4.3125 bpw, compact s8 + f16 d/256, IQ4NL LUT16)
 *            5 = IQ2_XXS (4.3125 bpw, 1-scale k=32, signed LUT {-43,-25,-8,8,25,43}, 0.125x in d)
 *            6 = IQ2_XS  (4.3125 bpw, per-16 scale, k=16 split, signed LUT, 0.125x in d)
 *            7 = IQ2_S   (4.3125 bpw, per-16 scale, k=16 split, signed LUT, 0.125x in d)
 *            8 = Q2_K    (2.625 bpw, 84 B / 256 wt exact raw GGUF, q2 + per-16 sc/min)
 *            9 = Q3_K    (3.4375 bpw, 110 B / 256 wt exact raw GGUF, q2+hm via hm4^0xFu)
 *           10 = Q5_K    (5.5 bpw, 176 B / 256 wt exact raw GGUF, q5 + 6-bit sc/min)
 *           11 = Q6_K    (6.5625 bpw, 210 B / 256 wt exact raw GGUF, q6-32 + per-16 i8 sc)
 *           12 = Q4_0    (4.5 bpw, 18 B / 32 wt exact raw GGUF, q4-8)
 *           13 = IQ4_NL  (4.5 bpw, 18 B / 32 wt exact raw GGUF, IQ4NL LUT16)
 *           14 = IQ1_S   (3.3125 bpw, 3-plane p0=MAG|SGN, p1=SC, p2=D, {-9,-7,-1,+1,+7,+9})
 *           15 = MXFP4   (4.25 bpw, 17 B / 32 wt exact raw GGUF, E8M0*0.5 + 2*E2M1 LUT16)
 *           16 = NVFP4   (4.50 bpw, 36 B / 64 wt exact raw layout, UE4M3*0.5 + 2*E2M1 LUT16)
 *           17 = FP8     (1.000x exact raw E4M3FN bytes + optional row_scale; branchless f16/f32)
 *           18 = IQ1_M   (3.3125 bpw, 3-plane p0=MAG|SGN, p1=SC per-16, p2=D, {-9,-7,-1,+1,+7,+9})
 *           19 = Q2_0    (2.250 bpw, 18 B / 64 wt exact raw GGUF, q2-1 in {-1,0,+1,+2})
 *           20 = Q5_0    (5.500 bpw, 22 B / 32 wt exact raw GGUF, (q4|(hb<<4))-16)
 *           21 = Q1_0    (1.125 bpw, 18 B / 128 wt exact raw GGUF, bit ? +d : -d)
 *        - Zero-sort `m=1` single-token MoE decode (`tllm_i8_metal_moe_m1`) matching CUDA
 *          `tllm_i8_moe_m1_*` semantics across all formats `0..16, 18..21`.
 *        - Unified-memory zero-copy & zero-repack expert streaming (`tllm_i8_metal_moe_stream`)
 *          for low-memory desktop / overflow MoE.
 *        - Apple Silicon `simdgroup_matrix` (`simdgroup_float8x8` / `simdgroup_half8x8`) tiled
 *          GEMM (`M >= 8`) + `char4` `i8` dot `simd_sum` GEMV (`M < 8`).
 *          Note: Metal `simdgroup_matrix` hardware units take `half`/`bfloat`/`float` operands
 *          (not `int8_t`), so `tllm_i8_metal_sgmm` reads `ActQ8` directly with zero external
 *          activation-cast pass and feeds decoded tiles into `simdgroup_half8x8` -> `float8x8`.
 *   2. Legacy `W4A16` (group=32 + LutKind) and `W8` (`Q8_0`) kernels from `w4_w8_spec.h`.
 *
 * Weight byte layout (canonical row-major desktop/UMA buffers, 256-wt superblock = 8 groups of 32):
 *   - `Q8_0` : raw GGUF bytes, 34 B/32 wt (`half d` LE + `char qs[32]`).
 *   - `Q4_K` : `Q` 128 B (`lo=k[i], hi=k[i+16]`), `SM` 16 B (`uchar s[8], m[8]`), `DD` 4 B (`half d, dmin`).
 *   - `Q4C`  : `Q` 128 B (`lo=k[i], hi=k[i+16]`), `SC` 8 B (`char` for IQ3_S/IQ3_XXS/IQ4_XS, `uchar` for IQ2_XXS,
 *              packed `(sc_lo4 | (sc_hi4<<4))` for IQ2_XS/IQ2_S), `D` 2 B (`half d` / 256 wt).
 *
 * Build on macOS:
 *   xcrun -sdk macosx metal -O3 -c tllm_w4_w8.metal -o tllm_w4_w8.air
 *   xcrun -sdk macosx metallib tllm_w4_w8.air -o tllm_w4_w8.metallib
 */

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint TLLM_I8_Q8_0    = 0u;
constant uint TLLM_I8_Q4_K    = 1u;
constant uint TLLM_I8_IQ3_S   = 2u;
constant uint TLLM_I8_IQ3_XXS = 3u;
constant uint TLLM_I8_IQ4_XS  = 4u;
constant uint TLLM_I8_IQ2_XXS = 5u;
constant uint TLLM_I8_IQ2_XS  = 6u;
constant uint TLLM_I8_IQ2_S   = 7u;
constant uint TLLM_I8_Q2_K    = 8u;
constant uint TLLM_I8_Q3_K    = 9u;
constant uint TLLM_I8_Q5_K    = 10u;
constant uint TLLM_I8_Q6_K    = 11u;
constant uint TLLM_I8_Q4_0    = 12u;
constant uint TLLM_I8_IQ4_NL  = 13u;
constant uint TLLM_I8_IQ1_S   = 14u;
constant uint TLLM_I8_MXFP4   = 15u;
constant uint TLLM_I8_NVFP4   = 16u;
constant uint TLLM_I8_FP8     = 17u;
constant uint TLLM_I8_IQ1_M   = 18u;
constant uint TLLM_I8_Q2_0    = 19u;
constant uint TLLM_I8_Q5_0    = 20u;
constant uint TLLM_I8_Q1_0    = 21u;

struct ActQ8 {
    float d;
    int   sum_q;
    char  qs[32];
};

constant char TLLM_LUT_IQ3XXS_S8[16] = { -62,-52,-44,-36,-28,-20,-12,-4, 4,12,20,28,36,44,52,62 };
constant char TLLM_LUT_IQ4NL_S8[16]  = { -127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113 };
constant char TLLM_LUT_IQ2_S8[8]     = { -43,-25,-8, 8,25,43, 0,0 };

constant half TLLM_LUT_IQ3XXS_M[16] = { -62,-52,-44,-36,-28,-20,-12,-4, 4,12,20,28,36,44,52,62 };
constant half TLLM_LUT_IQ4NL_M[16]  = { -127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113 };
constant half TLLM_LUT_IQ2_M[16]    = { -43,-25,-8, 8,25,43, 0,0, 0,0,0,0, 0,0,0,0 };
constant half TLLM_LUT_MXFP4_M[16]  = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };

/* Signed 4-way int8 dot product (`char4` x `char4` -> `int32`), zero FP16 cast. */
inline int dot4_s8(char4 a, char4 b) {
    return int(a.x) * int(b.x)
         + int(a.y) * int(b.y)
         + int(a.z) * int(b.z)
         + int(a.w) * int(b.w);
}

inline half ld_f16_le(device const uchar* p) {
    return as_type<half>(ushort(p[0]) | (ushort(p[1]) << 8));
}

inline ushort ld_u16_le(device const uchar* p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

inline uint ld_u32_le(device const uchar* p) {
    return uint(p[0])
         | (uint(p[1]) << 8)
         | (uint(p[2]) << 16)
         | (uint(p[3]) << 24);
}

inline int dot4_u32_s8(uint w, uint a) {
    return dot4_s8(as_type<char4>(w), as_type<char4>(a));
}

/* Exact branchless 4-lane byte subtract (no cross-lane borrow). */
inline uint vsub4_u8(uint a, uint b) {
    constexpr uint m = 0x80808080u;
    return ((a | m) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & m);
}

inline uint byte_perm_sw(uint lo, uint hi, uint sel16) {
    uint r = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        uint s = (sel16 >> (i * 4u)) & 7u;
        uint src = (s < 4u) ? lo : hi;
        r |= ((src >> ((s & 3u) * 8u)) & 0xFFu) << (i * 8u);
    }
    return r;
}

inline uint lut16_s8x4(uint q, uint lo0, uint lo1, uint hi0, uint hi1) {
    uint sel = (q & 0x7u)
             | (((q >>  8) & 0x7u) << 4)
             | (((q >> 16) & 0x7u) << 8)
             | (((q >> 24) & 0x7u) << 12);
    uint a = byte_perm_sw(lo0, lo1, sel);
    uint b = byte_perm_sw(hi0, hi1, sel);
    uint m = ((q >> 3) & 0x01010101u) * 0xFFu;
    return (a & ~m) | (b & m);
}

inline uint nvfp4_nibs_to_s8(uint q) {
    return lut16_s8x4(q, 0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu);
}

inline uint iq4nl_nibs_to_s8(uint q) {
    return lut16_s8x4(q, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
}

inline uint iq2_apply_sign(uint mag, uint s4) {
    uint m = (((s4 & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
    return vsub4_u8(mag ^ m, m);
}

inline uint q2_4_to_u8(uint b) {
    return (b & 3u)
         | (((b >> 2) & 3u) << 8)
         | (((b >> 4) & 3u) << 16)
         | (((b >> 6) & 3u) << 24);
}

/* CRITICAL: 4-bit mask fix (hm4 ^ 0xFu), NEVER (~hm4)! */
inline uint q3_4_to_s8(uint b2, uint hm4) {
    uint u = q2_4_to_u8(b2);
    uint sub = (((hm4 ^ 0xFu) * 0x00204081u) & 0x01010101u) << 2;
    return vsub4_u8(u, sub);
}

inline uint q5_hi_u8(uint h4) {
    return (((h4 & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
}

inline uint q6_to_s8(uint lo4, uint qh8) {
    return vsub4_u8(lo4 | (q2_4_to_u8(qh8) << 4), 0x20202020u);
}

inline uint q1_to_s8(uint n4) {
    uint m = (((n4 & 0xFu) ^ 0xFu) * 0x00204081u) & 0x01010101u;
    return (m * 0xFFu) | 0x01010101u;
}

inline float e8m0_half_f32(uint e) {
    return (e == 0u) ? (0.5f * 5.87747175e-39f) : as_type<float>((e - 1u) << 23);
}

inline float ue4m3_half_f32(uint x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint e = (x >> 3) & 0xFu;
    uint m = x & 7u;
    float r = (e == 0u)
        ? (float(m) * (1.0f / 512.0f))
        : (as_type<float>((e + 120u) << 23) * (1.0f + float(m) * 0.125f));
    return r * 0.5f;
}

/* Exact branchless E4M3FN pair -> half2 bits scaled by 2^(-8) (all 254 finite values). */
inline uint e4m3x2_to_h2bits_scaled_m8(uint pair) {
    uint s = ((pair & 0x0080u) << 8) | ((pair & 0x8000u) << 16);
    uint m = ((pair & 0x007Fu) << 7) | ((pair & 0x7F00u) << 15);
    return s | m;
}

/* Exact FTZ-safe, NaN-safe E4M3FN (low byte) -> float. */
inline float e4m3_to_f32_exact(uint b) {
    uint s   = (b & 0x80u) << 24;
    uint mag = b & 0x7Fu;
    if (mag == 0x7Fu) return as_type<float>(0x7FC00000u);
    if (mag < 8u) {
        float sub = float(mag) * 0.001953125f;
        return (s != 0u) ? -sub : sub;
    }
    return as_type<float>(s | ((mag + 0x3C0u) << 20));
}

/* Software round-to-nearest-even saturating finite f32 -> E4M3FN ([-448.0, +448.0]). */
inline uint f32_to_e4m3_rn_satfinite(float v) {
    uint bits  = as_type<uint>(v);
    uint s     = (bits >> 24) & 0x80u;
    uint abits = bits & 0x7FFFFFFFu;
    if (abits > 0x7F800000u) return s | 0x7Fu;
    if (abits >= 0x43E00000u) return s | 0x7Eu;
    if (abits < 0x3C800000u) {
        uint man = uint(rint(as_type<float>(abits) * 512.0f));
        return s | man;
    }
    uint m_full = abits & 0x7FFFFFu;
    uint m_top  = m_full >> 20;
    uint rem    = m_full & 0xFFFFFu;
    uint inc    = (rem > 0x80000u || (rem == 0x80000u && (m_top & 1u) != 0u)) ? 1u : 0u;
    uint e4     = (abits >> 23) - 120u;
    uint res    = (e4 << 3) + m_top + inc;
    if (res > 0x7Eu) res = 0x7Eu;
    return s | res;
}

/* Decode 4-bit code -> signed int8 (`char`) matching `tllm_int8_marlin.cu`. */
inline char dec_i8_code(uint q, uint fmt) {
    if (fmt == TLLM_I8_Q4_K)    return char(q); /* 0..15 fits non-negatively in signed int8! */
    if (fmt == TLLM_I8_IQ3_S)   return char(int(q) * 2 - 15);
    if (fmt == TLLM_I8_IQ3_XXS) return TLLM_LUT_IQ3XXS_S8[q];
    if (fmt == TLLM_I8_IQ4_XS)  return TLLM_LUT_IQ4NL_S8[q];
    return TLLM_LUT_IQ2_S8[q & 7u]; /* IQ2_{XXS,XS,S}: 0..5 -> {-43,-25,-8,8,25,43} */
}

inline char4 dec_i8_nib4(uint packed4, uint fmt) {
    return char4(
        dec_i8_code( packed4        & 0xFu, fmt),
        dec_i8_code((packed4 >>  8) & 0xFu, fmt),
        dec_i8_code((packed4 >> 16) & 0xFu, fmt),
        dec_i8_code((packed4 >> 24) & 0xFu, fmt)
    );
}

/* Exact 32-K group dot product for any `Q4C` / `IQ2*` format (handles per-16 scale for IQ2_XS/S). */
inline float dot_q4c_group_actq8(
    device const uchar* qr,
    device const uchar* scr,
    device const half*  dr,
    device const ActQ8& aq,
    uint g,
    uint fmt
) {
    const uint sb = g >> 3;
    const uint ib = g & 7u;
    const float d_sb = float(dr[sb]);
    device const uchar* qg = qr + size_t(g) * 16u;
    device const uchar* ag = reinterpret_cast<device const uchar*>(aq.qs);

    int dot_lo = 0;
    int dot_hi = 0;
    for (uint i = 0u; i < 16u; i += 4u) {
        uint w4 = uint(qg[i])
                | (uint(qg[i + 1u]) << 8)
                | (uint(qg[i + 2u]) << 16)
                | (uint(qg[i + 3u]) << 24);
        char4 a_lo = char4(char(ag[i]),      char(ag[i + 1u]),  char(ag[i + 2u]),  char(ag[i + 3u]));
        char4 a_hi = char4(char(ag[i + 16u]), char(ag[i + 17u]), char(ag[i + 18u]), char(ag[i + 19u]));
        dot_lo += dot4_s8(dec_i8_nib4(w4 & 0x0F0F0F0Fu, fmt), a_lo);
        dot_hi += dot4_s8(dec_i8_nib4((w4 >> 4) & 0x0F0F0F0Fu, fmt), a_hi);
    }

    if (fmt == TLLM_I8_IQ2_XS || fmt == TLLM_I8_IQ2_S) {
        /* Per-16 scale split (matches `m16n8k16.s8` in `tllm_int8_marlin.cu`). */
        uint scp = uint(scr[sb * 8u + ib]);
        int s_lo = int(1u + 2u * (scp & 0xFu));
        int s_hi = int(1u + 2u * (scp >> 4));
        return float(dot_lo * s_lo + dot_hi * s_hi) * (aq.d * d_sb);
    }
    if (fmt == TLLM_I8_IQ2_XXS) {
        /* Single scale per 32-K group (`1 + 2*sc`). */
        float sw = d_sb * float(scr[g]);
        return float(dot_lo + dot_hi) * (aq.d * sw);
    }
    /* IQ3_S, IQ3_XXS, IQ4_XS: signed int8 scale per 32-K group. */
    float sw = d_sb * float(as_type<char>(scr[g]));
    return float(dot_lo + dot_hi) * (aq.d * sw);
}

/* Exact 32-K group dot helpers for Phase 4-6c formats (direct raw GGUF / 3-plane IQ1_S). */
inline float dot_q2k_group_actq8(device const uchar* row_p, device const ActQ8& aq, uint g) {
    const uint sb = g >> 3, ib = g & 7u, half_i = ib >> 2, sh = (ib & 3u) * 2u;
    device const uchar* blk = row_p + size_t(sb) * 84u;
    device const uchar* qp  = blk + 16u + half_i * 32u;
    device const uint*  ap  = reinterpret_cast<device const uint*>(aq.qs);
    uint sm_lo = uint(blk[ib * 2u]);
    uint sm_hi = uint(blk[ib * 2u + 1u]);
    float d    = float(ld_f16_le(blk + 80u));
    float dmin = float(ld_f16_le(blk + 82u));
    int dot_lo = 0, dot_hi = 0, sum_lo = 0, sum_hi = 0;
    for (uint i = 0u; i < 4u; ++i) {
        uint e0 = i * 4u;
        uint b2_lo = 0u, b2_hi = 0u;
        for (uint e = 0u; e < 4u; ++e) {
            b2_lo |= uint((qp[e0 + e] >> sh) & 3u) << (e * 2u);
            b2_hi |= uint((qp[16u + e0 + e] >> sh) & 3u) << (e * 2u);
        }
        uint alo = ap[i], ahi = ap[i + 4u];
        dot_lo += dot4_u32_s8(q2_4_to_u8(b2_lo), alo);
        dot_hi += dot4_u32_s8(q2_4_to_u8(b2_hi), ahi);
        sum_lo += dot4_u32_s8(0x01010101u, alo);
        sum_hi += dot4_u32_s8(0x01010101u, ahi);
    }
    float pos = float(dot_lo) * (d * float(sm_lo & 0xFu)) + float(dot_hi) * (d * float(sm_hi & 0xFu));
    float neg = float(sum_lo) * (dmin * float(sm_lo >> 4)) + float(sum_hi) * (dmin * float(sm_hi >> 4));
    return (pos - neg) * aq.d;
}

inline float dot_q3k_group_actq8(device const uchar* row_p, device const ActQ8& aq, uint g) {
    const uint sb = g >> 3, ib = g & 7u, half_i = ib >> 2, sh = (ib & 3u) * 2u;
    const uint mbit = 1u << ib;
    device const uchar* blk = row_p + size_t(sb) * 110u;
    device const uchar* hmp = blk;
    device const uchar* qp  = blk + 32u + half_i * 32u;
    device const uchar* sr  = blk + 96u;
    device const uint*  ap  = reinterpret_cast<device const uint*>(aq.qs);
    uint a0 = ld_u32_le(sr), a1 = ld_u32_le(sr + 4u), tmp = ld_u32_le(sr + 8u);
    uint u[4] = {
        (a0 & 0x0F0F0F0Fu) | ((tmp & 0x03030303u) << 4),
        (a1 & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4),
        ((a0 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4),
        ((a1 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4)
    };
    uint idx0 = ib * 2u, idx1 = idx0 + 1u;
    int sc_lo = int((u[idx0 >> 2] >> ((idx0 & 3u) * 8u)) & 0xFFu) - 32;
    int sc_hi = int((u[idx1 >> 2] >> ((idx1 & 3u) * 8u)) & 0xFFu) - 32;
    float d = float(ld_f16_le(blk + 108u));
    int dot_lo = 0, dot_hi = 0;
    for (uint i = 0u; i < 4u; ++i) {
        uint e0 = i * 4u;
        uint b2_lo = 0u, b2_hi = 0u, hm_lo = 0u, hm_hi = 0u;
        for (uint e = 0u; e < 4u; ++e) {
            b2_lo |= uint((qp[e0 + e] >> sh) & 3u) << (e * 2u);
            b2_hi |= uint((qp[16u + e0 + e] >> sh) & 3u) << (e * 2u);
            if ((uint(hmp[e0 + e]) & mbit) != 0u)       hm_lo |= 1u << e;
            if ((uint(hmp[16u + e0 + e]) & mbit) != 0u) hm_hi |= 1u << e;
        }
        dot_lo += dot4_u32_s8(q3_4_to_s8(b2_lo, hm_lo), ap[i]);
        dot_hi += dot4_u32_s8(q3_4_to_s8(b2_hi, hm_hi), ap[i + 4u]);
    }
    return float(dot_lo * sc_lo + dot_hi * sc_hi) * (aq.d * d);
}

inline float dot_q5k_group_actq8(device const uchar* row_p, device const ActQ8& aq, uint g) {
    const uint sb = g >> 3, ib = g & 7u, hbit = 1u << ib;
    device const uchar* blk = row_p + size_t(sb) * 176u;
    float d    = float(ld_f16_le(blk));
    float dmin = float(ld_f16_le(blk + 2u));
    device const uchar* sc_p = blk + 4u;
    uint sc, mn_u;
    if (ib < 4u) {
        sc   = uint(sc_p[ib]) & 63u;
        mn_u = uint(sc_p[ib + 4u]) & 63u;
    } else {
        sc   = (uint(sc_p[ib + 4u]) & 0xFu) | ((uint(sc_p[ib - 4u]) >> 6) << 4);
        mn_u = (uint(sc_p[ib + 4u]) >> 4)   | ((uint(sc_p[ib]) >> 6) << 4);
    }
    device const uchar* qh = blk + 16u;
    device const uchar* qp = blk + 48u + (ib >> 1) * 32u;
    uint sft = (ib & 1u) * 4u;
    device const uint* ap = reinterpret_cast<device const uint*>(aq.qs);
    int idot = 0;
    for (uint i = 0u; i < 4u; ++i) {
        uint e0 = i * 4u;
        uint lo4 = 0u, hi4 = 0u, hlo = 0u, hhi = 0u;
        for (uint e = 0u; e < 4u; ++e) {
            lo4 |= uint((qp[e0 + e] >> sft) & 0xFu) << (e * 8u);
            hi4 |= uint((qp[16u + e0 + e] >> sft) & 0xFu) << (e * 8u);
            if ((uint(qh[e0 + e]) & hbit) != 0u)       hlo |= 1u << e;
            if ((uint(qh[16u + e0 + e]) & hbit) != 0u) hhi |= 1u << e;
        }
        idot += dot4_u32_s8(lo4 | q5_hi_u8(hlo), ap[i]);
        idot += dot4_u32_s8(hi4 | q5_hi_u8(hhi), ap[i + 4u]);
    }
    return fma(float(idot), d * float(sc), -float(aq.sum_q) * (dmin * float(mn_u))) * aq.d;
}

inline float dot_q6k_group_actq8(device const uchar* row_p, device const ActQ8& aq, uint g) {
    const uint sb = g >> 3, ib = g & 7u, half_i = ib >> 2, sub = ib & 3u;
    const uint ql_off = half_i * 64u + ((sub & 1u) != 0u ? 32u : 0u);
    const uint ql_sh  = (sub >= 2u) ? 4u : 0u;
    const uint qh_off = 128u + half_i * 32u;
    const uint qh_sh  = sub * 2u;
    device const uchar* blk = row_p + size_t(sb) * 210u;
    int sc_lo = int(as_type<char>(blk[192u + half_i * 8u + sub * 2u]));
    int sc_hi = int(as_type<char>(blk[192u + half_i * 8u + sub * 2u + 1u]));
    float d = float(ld_f16_le(blk + 208u));
    device const uint* ap = reinterpret_cast<device const uint*>(aq.qs);
    int dot_lo = 0, dot_hi = 0;
    for (uint i = 0u; i < 4u; ++i) {
        uint e0 = i * 4u;
        uint lo4 = 0u, hi4 = 0u, qhl = 0u, qhh = 0u;
        for (uint e = 0u; e < 4u; ++e) {
            lo4 |= uint((blk[ql_off + e0 + e] >> ql_sh) & 0xFu) << (e * 8u);
            hi4 |= uint((blk[ql_off + 16u + e0 + e] >> ql_sh) & 0xFu) << (e * 8u);
            qhl |= uint((blk[qh_off + e0 + e] >> qh_sh) & 3u) << (e * 2u);
            qhh |= uint((blk[qh_off + 16u + e0 + e] >> qh_sh) & 3u) << (e * 2u);
        }
        dot_lo += dot4_u32_s8(q6_to_s8(lo4, qhl), ap[i]);
        dot_hi += dot4_u32_s8(q6_to_s8(hi4, qhh), ap[i + 4u]);
    }
    return float(dot_lo * sc_lo + dot_hi * sc_hi) * (aq.d * d);
}

inline float dot_b32_4_group_actq8(device const uchar* row_p, device const ActQ8& aq, uint g, uint fmt) {
    const uint bsz  = (fmt == TLLM_I8_MXFP4) ? 17u : 18u;
    const uint qoff = (fmt == TLLM_I8_MXFP4) ? 1u  : 2u;
    device const uchar* blk = row_p + size_t(g) * bsz;
    float dw = (fmt == TLLM_I8_MXFP4) ? e8m0_half_f32(uint(blk[0])) : float(ld_f16_le(blk));
    device const uchar* qg = blk + qoff;
    device const uint*  ap = reinterpret_cast<device const uint*>(aq.qs);
    int idot = 0;
    for (uint i = 0u; i < 4u; ++i) {
        uint w4 = ld_u32_le(qg + i * 4u);
        uint lo = w4 & 0x0F0F0F0Fu, hi = (w4 >> 4) & 0x0F0F0F0Fu;
        uint b0, b1;
        if (fmt == TLLM_I8_Q4_0) {
            b0 = vsub4_u8(lo, 0x08080808u);
            b1 = vsub4_u8(hi, 0x08080808u);
        } else if (fmt == TLLM_I8_IQ4_NL) {
            b0 = iq4nl_nibs_to_s8(lo);
            b1 = iq4nl_nibs_to_s8(hi);
        } else {
            b0 = nvfp4_nibs_to_s8(lo);
            b1 = nvfp4_nibs_to_s8(hi);
        }
        idot += dot4_u32_s8(b0, ap[i]) + dot4_u32_s8(b1, ap[i + 4u]);
    }
    return float(idot) * (aq.d * dw);
}

inline float dot_nvfp4_group_actq8(device const uchar* row_p, device const ActQ8& aq, uint g) {
    const uint blk = g >> 1, s0 = (g & 1u) * 2u, s1 = s0 + 1u;
    device const uchar* sp = row_p + size_t(blk) * 36u;
    float sl = ue4m3_half_f32(uint(sp[s0]));
    float sh = ue4m3_half_f32(uint(sp[s1]));
    device const uchar* qlo = sp + 4u + s0 * 8u;
    device const uchar* qhi = sp + 4u + s1 * 8u;
    device const uint*  ap  = reinterpret_cast<device const uint*>(aq.qs);
    int dot_lo = 0, dot_hi = 0;
    for (uint i = 0u; i < 2u; ++i) {
        uint wl = ld_u32_le(qlo + i * 4u);
        uint wh = ld_u32_le(qhi + i * 4u);
        dot_lo += dot4_u32_s8(nvfp4_nibs_to_s8( wl       & 0x0F0F0F0Fu), ap[i]);
        dot_lo += dot4_u32_s8(nvfp4_nibs_to_s8((wl >> 4) & 0x0F0F0F0Fu), ap[i + 2u]);
        dot_hi += dot4_u32_s8(nvfp4_nibs_to_s8( wh       & 0x0F0F0F0Fu), ap[i + 4u]);
        dot_hi += dot4_u32_s8(nvfp4_nibs_to_s8((wh >> 4) & 0x0F0F0F0Fu), ap[i + 6u]);
    }
    return fma(float(dot_lo), sl, float(dot_hi) * sh) * aq.d;
}

/* IQ1_S canonical 3-plane row-major: p0 = MAG(8B/g) | SGN(4B/g), p1 = SC(1B/g), p2 = D(f16/256 wt). */
inline float dot_iq1s_group_actq8(
    device const uchar* mag_r,
    device const uchar* sgn_r,
    device const uchar* sc_r,
    device const half*  d_r,
    device const ActQ8& aq,
    uint g
) {
    device const uchar* mg = mag_r + size_t(g) * 8u;
    device const uchar* sg = sgn_r + size_t(g) * 4u;
    device const uint*  ap = reinterpret_cast<device const uint*>(aq.qs);
    int idot = 0;
    for (uint t = 0u; t < 4u; ++t) {
        uint q16 = uint(ld_u16_le(mg + t * 2u));
        uint sgb = uint(sg[t]);
        uint b0  = iq2_apply_sign(byte_perm_sw(0x00090701u, 0u,  q16       & 0x3333u), sgb & 0xFu);
        uint b1  = iq2_apply_sign(byte_perm_sw(0x00090701u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
        idot += dot4_u32_s8(b0, ap[t]) + dot4_u32_s8(b1, ap[t + 4u]);
    }
    float d_sb = float(d_r[g >> 3]);
    float sw   = d_sb * float(1u + 2u * (uint(sc_r[g]) & 0xFu));
    return float(idot) * (aq.d * sw);
}

/* IQ1_M canonical 3-plane row-major: same MAG|SGN as IQ1_S, per-16 3-bit scales sc_lo|(sc_hi<<4). */
inline float dot_iq1m_group_actq8(
    device const uchar* mag_r,
    device const uchar* sgn_r,
    device const uchar* sc_r,
    device const half*  d_r,
    device const ActQ8& aq,
    uint g
) {
    device const uchar* mg = mag_r + size_t(g) * 8u;
    device const uchar* sg = sgn_r + size_t(g) * 4u;
    device const uint*  ap = reinterpret_cast<device const uint*>(aq.qs);
    int dot_lo = 0, dot_hi = 0;
    for (uint t = 0u; t < 4u; ++t) {
        uint q16 = uint(ld_u16_le(mg + t * 2u));
        uint sgb = uint(sg[t]);
        uint b0  = iq2_apply_sign(byte_perm_sw(0x00090701u, 0u,  q16       & 0x3333u), sgb & 0xFu);
        uint b1  = iq2_apply_sign(byte_perm_sw(0x00090701u, 0u, (q16 >> 2) & 0x3333u), sgb >> 4);
        dot_lo += dot4_u32_s8(b0, ap[t]);
        dot_hi += dot4_u32_s8(b1, ap[t + 4u]);
    }
    uint scp   = uint(sc_r[g]);
    int s_lo   = int(1u + 2u * (scp & 0xFu));
    int s_hi   = int(1u + 2u * (scp >> 4));
    float d_sb = float(d_r[g >> 3]);
    return float(dot_lo * s_lo + dot_hi * s_hi) * (aq.d * d_sb);
}

/* Q2_0 raw GGUF (GGML type 42, 2.250 bpw): 18 B / 64 wt (`f16 d`, `qs[16]`), `(q - 1) * d`. */
inline float dot_q2_0_group_actq8(device const uchar* row_p, device const ActQ8& aq, uint g) {
    const uint blk64 = g >> 1, half64 = g & 1u;
    device const uchar* blk = row_p + size_t(blk64) * 18u;
    float dw = float(ld_f16_le(blk));
    device const uchar* qg = blk + 2u + half64 * 8u;
    device const uint*  ap = reinterpret_cast<device const uint*>(aq.qs);
    int idot = 0;
    for (uint i = 0u; i < 8u; ++i) {
        uint s8x4 = vsub4_u8(q2_4_to_u8(uint(qg[i])), 0x01010101u);
        idot += dot4_u32_s8(s8x4, ap[i]);
    }
    return float(idot) * (aq.d * dw);
}

/* Q5_0 raw GGUF (GGML type 6, 5.500 bpw): 22 B / 32 wt (`f16 d`, `u32 qh`, `qs[16]`), `q5 - 16`. */
inline float dot_q5_0_group_actq8(device const uchar* row_p, device const ActQ8& aq, uint g) {
    device const uchar* blk = row_p + size_t(g) * 22u;
    float dw = float(ld_f16_le(blk));
    uint qh  = ld_u32_le(blk + 2u);
    device const uchar* qg = blk + 6u;
    device const uint*  ap = reinterpret_cast<device const uint*>(aq.qs);
    int idot = 0;
    for (uint i = 0u; i < 4u; ++i) {
        uint w4   = ld_u32_le(qg + i * 4u);
        uint h_lo = (qh >> (i * 4u)) & 0xFu;
        uint h_hi = (qh >> (16u + i * 4u)) & 0xFu;
        uint b0   = vsub4_u8(( w4       & 0x0F0F0F0Fu) | q5_hi_u8(h_lo), 0x10101010u);
        uint b1   = vsub4_u8(((w4 >> 4) & 0x0F0F0F0Fu) | q5_hi_u8(h_hi), 0x10101010u);
        idot += dot4_u32_s8(b0, ap[i]) + dot4_u32_s8(b1, ap[i + 4u]);
    }
    return float(idot) * (aq.d * dw);
}

/* Q1_0 raw GGUF (GGML type 41, 1.125 bpw): 18 B / 128 wt (`f16 d`, `qs[16]`), `bit ? +d : -d`. */
inline float dot_q1_0_group_actq8(device const uchar* row_p, device const ActQ8& aq, uint g) {
    const uint blk128 = g >> 2, sub32 = g & 3u;
    device const uchar* blk = row_p + size_t(blk128) * 18u;
    float dw = float(ld_f16_le(blk));
    device const uchar* qg = blk + 2u + sub32 * 4u;
    device const uint*  ap = reinterpret_cast<device const uint*>(aq.qs);
    int idot = 0;
    for (uint i = 0u; i < 4u; ++i) {
        uint b = uint(qg[i]);
        idot += dot4_u32_s8(q1_to_s8(b & 0xFu), ap[i * 2u]);
        idot += dot4_u32_s8(q1_to_s8(b >> 4),   ap[i * 2u + 1u]);
    }
    return float(idot) * (aq.d * dw);
}

inline void metal_atomic_add_f32(device float* addr, float val) {
    device atomic_uint* a = reinterpret_cast<device atomic_uint*>(addr);
    uint expected = atomic_load_explicit(a, memory_order_relaxed);
    while (true) {
        uint desired = as_type<uint>(as_type<float>(expected) + val);
        if (atomic_compare_exchange_weak_explicit(
                a, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

/* Unified dispatcher across all TLLM-INT8 formats 0..16, 18..21 for one row & 32-K group. */
inline float dot_any_fmt_group_actq8(
    device const uchar* q_base,
    device const uchar* sc_base,
    device const half*  d_base,
    device const ActQ8& aq,
    uint row, uint g, uint k_groups, uint k_sb, uint N, uint fmt
) {
    if (fmt == TLLM_I8_Q8_0) {
        device const uchar* bp = q_base + (size_t(row) * k_groups + g) * 34u;
        float dw = float(ld_f16_le(bp));
        device const uint* ap = reinterpret_cast<device const uint*>(aq.qs);
        int idot = 0;
        for (uint wi = 0u; wi < 8u; ++wi) {
            idot += dot4_u32_s8(ld_u32_le(bp + 2u + wi * 4u), ap[wi]);
        }
        return float(idot) * (aq.d * dw);
    }
    if (fmt == TLLM_I8_Q4_K) {
        uint sb = g >> 3, ib = g & 7u;
        device const uchar* smr = sc_base + size_t(row) * k_sb * 16u;
        device const half*  ddr = d_base  + size_t(row) * k_sb * 2u;
        float sw = float(ddr[sb * 2u])      * float(smr[sb * 16u + ib]);
        float mn = float(ddr[sb * 2u + 1u]) * float(smr[sb * 16u + 8u + ib]);
        device const uchar* qg = q_base + (size_t(row) * k_groups + g) * 16u;
        device const uint*  ap = reinterpret_cast<device const uint*>(aq.qs);
        int idot = 0;
        for (uint wi = 0u; wi < 4u; ++wi) {
            uint w4 = ld_u32_le(qg + wi * 4u);
            idot += dot4_u32_s8( w4       & 0x0F0F0F0Fu, ap[wi]);
            idot += dot4_u32_s8((w4 >> 4) & 0x0F0F0F0Fu, ap[wi + 4u]);
        }
        return fma(float(idot), sw, -float(aq.sum_q) * mn) * aq.d;
    }
    if (fmt == TLLM_I8_Q2_K)   return dot_q2k_group_actq8(q_base + size_t(row) * k_sb * 84u, aq, g);
    if (fmt == TLLM_I8_Q3_K)   return dot_q3k_group_actq8(q_base + size_t(row) * k_sb * 110u, aq, g);
    if (fmt == TLLM_I8_Q5_K)   return dot_q5k_group_actq8(q_base + size_t(row) * k_sb * 176u, aq, g);
    if (fmt == TLLM_I8_Q6_K)   return dot_q6k_group_actq8(q_base + size_t(row) * k_sb * 210u, aq, g);
    if (fmt == TLLM_I8_Q4_0 || fmt == TLLM_I8_IQ4_NL || fmt == TLLM_I8_MXFP4) {
        uint bsz = (fmt == TLLM_I8_MXFP4) ? 17u : 18u;
        return dot_b32_4_group_actq8(q_base + size_t(row) * k_groups * bsz, aq, g, fmt);
    }
    if (fmt == TLLM_I8_NVFP4)  return dot_nvfp4_group_actq8(q_base + size_t(row) * (k_groups >> 1) * 36u, aq, g);
    if (fmt == TLLM_I8_IQ1_S) {
        device const uchar* mag_r = q_base + size_t(row) * k_groups * 8u;
        device const uchar* sgn_r = q_base + size_t(N) * k_groups * 8u + size_t(row) * k_groups * 4u;
        device const uchar* sc_r  = sc_base + size_t(row) * k_groups;
        device const half*  d_r   = d_base  + size_t(row) * k_sb;
        return dot_iq1s_group_actq8(mag_r, sgn_r, sc_r, d_r, aq, g);
    }
    if (fmt == TLLM_I8_IQ1_M) {
        device const uchar* mag_r = q_base + size_t(row) * k_groups * 8u;
        device const uchar* sgn_r = q_base + size_t(N) * k_groups * 8u + size_t(row) * k_groups * 4u;
        device const uchar* sc_r  = sc_base + size_t(row) * k_groups;
        device const half*  d_r   = d_base  + size_t(row) * k_sb;
        return dot_iq1m_group_actq8(mag_r, sgn_r, sc_r, d_r, aq, g);
    }
    if (fmt == TLLM_I8_Q2_0)   return dot_q2_0_group_actq8(q_base + size_t(row) * (k_groups >> 1) * 18u, aq, g);
    if (fmt == TLLM_I8_Q5_0)   return dot_q5_0_group_actq8(q_base + size_t(row) * k_groups * 22u, aq, g);
    if (fmt == TLLM_I8_Q1_0)   return dot_q1_0_group_actq8(q_base + size_t(row) * (k_groups >> 2) * 18u, aq, g);
    device const uchar* qr  = q_base  + size_t(row) * k_groups * 16u;
    device const uchar* scr = sc_base + size_t(row) * k_groups;
    device const half*  dr  = d_base  + size_t(row) * k_sb;
    return dot_q4c_group_actq8(qr, scr, dr, aq, g, fmt);
}

/* ============================================================================================
 * Phase 2 Canonical `TLLM-INT8` Direct-`ActQ8` Kernels (Zero FP16 Activation Cast!)
 * ============================================================================================ */

/*
 * 1. `Q8_0` Direct `ActQ8` GEMV (`1.000x` exact raw GGUF bytes, ZERO dequant, `char4` dot).
 *    Dispatch: `threadgroups = (ceil(N/4), 1, 1)`, `threadsPerTG = (128, 1, 1)`.
 */
kernel void tllm_i8_q8_0_metal_gemv(
    device float* out            [[buffer(0)]],
    device const ActQ8* act      [[buffer(1)]],
    device const uchar* W        [[buffer(2)]],
    constant uint& M             [[buffer(3)]],
    constant uint& K             [[buffer(4)]],
    constant uint& N             [[buffer(5)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    const uint row = gid.x * 4u + sg;
    if (row >= N) return;
    const uint k_groups = K >> 5;
    device const uchar* wr = W + size_t(row) * k_groups * 34u;

    for (uint m = 0u; m < M; ++m) {
        device const ActQ8* ar = act + size_t(m) * k_groups;
        float acc = 0.0f;
        for (uint g = lane; g < k_groups; g += 32u) {
            device const uchar* bp = wr + size_t(g) * 34u;
            float dw = float(ld_f16_le(bp));
            device const char* qw = reinterpret_cast<device const char*>(bp + 2u);
            device const char* qa = ar[g].qs;
            int idot = 0;
            for (uint i = 0u; i < 32u; i += 4u) {
                idot += dot4_s8(
                    char4(qw[i], qw[i + 1u], qw[i + 2u], qw[i + 3u]),
                    char4(qa[i], qa[i + 1u], qa[i + 2u], qa[i + 3u])
                );
            }
            acc = fma(float(idot), ar[g].d * dw, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) out[size_t(m) * N + row] = acc;
    }
}

/*
 * 2. `Q4_K` Compact Direct `ActQ8` GEMV (`148 B / 256 wt = 1.028x` VRAM).
 *    Unsigned `q4` (`0..15`) x signed `s8` `ActQ8` + `-dmin * m_i * sum_q` once per 32-K group!
 */
kernel void tllm_i8_q4k_metal_gemv(
    device float* out            [[buffer(0)]],
    device const ActQ8* act      [[buffer(1)]],
    device const uchar* Q        [[buffer(2)]],
    device const uchar* SM       [[buffer(3)]],
    device const half*  DD       [[buffer(4)]],
    constant uint& M             [[buffer(5)]],
    constant uint& K             [[buffer(6)]],
    constant uint& N             [[buffer(7)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    const uint row = gid.x * 4u + sg;
    if (row >= N) return;
    const uint k_groups = K >> 5;
    const uint k_sb     = K >> 8;
    device const uchar* qr  = Q  + size_t(row) * k_groups * 16u;
    device const uchar* smr = SM + size_t(row) * k_sb * 16u;
    device const half*  ddr = DD + size_t(row) * k_sb * 2u;

    for (uint m = 0u; m < M; ++m) {
        device const ActQ8* ar = act + size_t(m) * k_groups;
        float acc = 0.0f;
        for (uint g = lane; g < k_groups; g += 32u) {
            const uint sb = g >> 3;
            const uint ib = g & 7u;
            const float d_sb    = float(ddr[sb * 2u]);
            const float dmin_sb = float(ddr[sb * 2u + 1u]);
            const float sw = d_sb    * float(smr[sb * 16u + ib]);
            const float mn = dmin_sb * float(smr[sb * 16u + 8u + ib]);
            device const uchar* qg = qr + size_t(g) * 16u;
            device const char*  qa = ar[g].qs;
            int idot = 0;
            for (uint i = 0u; i < 16u; i += 4u) {
                uint w4 = uint(qg[i])
                        | (uint(qg[i + 1u]) << 8)
                        | (uint(qg[i + 2u]) << 16)
                        | (uint(qg[i + 3u]) << 24);
                char4 q_lo = char4(char( w4        & 0xFu), char((w4 >>  8) & 0xFu),
                                   char((w4 >> 16) & 0xFu), char((w4 >> 24) & 0xFu));
                char4 q_hi = char4(char((w4 >>  4) & 0xFu), char((w4 >> 12) & 0xFu),
                                   char((w4 >> 20) & 0xFu), char((w4 >> 28) & 0xFu));
                idot += dot4_s8(q_lo, char4(qa[i],       qa[i + 1u],  qa[i + 2u],  qa[i + 3u]));
                idot += dot4_s8(q_hi, char4(qa[i + 16u], qa[i + 17u], qa[i + 18u], qa[i + 19u]));
            }
            acc = fma(fma(float(idot), sw, -float(ar[g].sum_q) * mn), ar[g].d, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) out[size_t(m) * N + row] = acc;
    }
}

/*
 * 3. Compact `4.3125 bpw` Direct `ActQ8` GEMV (`IQ3_S`, `IQ3_XXS`, `IQ4_XS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`).
 */
kernel void tllm_i8_q4c_metal_gemv(
    device float* out            [[buffer(0)]],
    device const ActQ8* act      [[buffer(1)]],
    device const uchar* Q        [[buffer(2)]],
    device const uchar* SC       [[buffer(3)]],
    device const half*  D        [[buffer(4)]],
    constant uint& M             [[buffer(5)]],
    constant uint& K             [[buffer(6)]],
    constant uint& N             [[buffer(7)]],
    constant uint& fmt           [[buffer(8)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    const uint row = gid.x * 4u + sg;
    if (row >= N) return;
    const uint k_groups = K >> 5;
    const uint k_sb     = K >> 8;
    device const uchar* qr  = Q  + size_t(row) * k_groups * 16u;
    device const uchar* scr = SC + size_t(row) * k_groups;
    device const half*  dr  = D  + size_t(row) * k_sb;

    for (uint m = 0u; m < M; ++m) {
        device const ActQ8* ar = act + size_t(m) * k_groups;
        float acc = 0.0f;
        for (uint g = lane; g < k_groups; g += 32u) {
            acc += dot_q4c_group_actq8(qr, scr, dr, ar[g], g, fmt);
        }
        acc = simd_sum(acc);
        if (lane == 0u) out[size_t(m) * N + row] = acc;
    }
}

/*
 * 4. Unified `TLLM-INT8` `simdgroup_matrix` Tiled GEMM (`M >= 8` / prefill / verify).
 *    Reads `ActQ8` DIRECTLY (zero external `cast_actq8_to_f16` kernel launch!) and applies
 *    exact per-32 (or per-16 for `IQ2_XS`/`IQ2_S`) scales inside the tiled loop with
 *    `simdgroup_float8x8` accumulators.
 *    Tile: `BM = 16`, `BN = 32`, `BK = 32` (or `BK = 16` half-groups for `IQ2_XS`/`IQ2_S`).
 *    Dispatch: `threadgroups = (ceil(N/32), ceil(M/16), 1)`, `threadsPerTG = (128, 1, 1)`.
 */
kernel void tllm_i8_metal_sgmm(
    device float* out            [[buffer(0)]],
    device const ActQ8* act      [[buffer(1)]],
    device const uchar* Q        [[buffer(2)]], /* raw Q8_0 bytes when fmt==0, else packed Q4 */
    device const uchar* SC       [[buffer(3)]], /* SM (Q4_K) or SC (Q4C/IQ2*), unused for Q8_0 */
    device const half*  D        [[buffer(4)]], /* DD (Q4_K) or D (Q4C/IQ2*), unused for Q8_0 */
    constant uint& M             [[buffer(5)]],
    constant uint& K             [[buffer(6)]],
    constant uint& N             [[buffer(7)]],
    constant uint& fmt           [[buffer(8)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u, BN = 32u, BK = 32u;
    const uint m0 = gid.y * BM;
    const uint n0 = gid.x * BN;
    const uint k_groups = K >> 5;
    const uint k_sb     = K >> 8;

    threadgroup half shA[BM * BK];
    threadgroup half shB[BK * BN];

    const uint sg_m = (sg >> 1) * 8u;
    const uint sg_n = (sg & 1u) * 16u;
    simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);

    /* Per-row ActQ8 `sum_q * d` correction accumulated cleanly for `Q4_K` (-dmin * m * sum_q * da). */
    threadgroup float shQ4kBias[BM * BN];
    if (fmt == TLLM_I8_Q4_K) {
        for (uint i = tid; i < BM * BN; i += 128u) shQ4kBias[i] = 0.0f;
    }

    for (uint g = 0u; g < k_groups; ++g) {
        const uint sb = g >> 3;
        const uint ib = g & 7u;

        /* Cooperatively decode ActQ8[BM, 32] -> shA (d_a * qs[k], zero external cast kernel). */
        for (uint i = tid; i < BM * BK; i += 128u) {
            uint r = i >> 5, c = i & 31u;
            half v = half(0.0h);
            if (m0 + r < M) {
                device const ActQ8& aq = act[size_t(m0 + r) * k_groups + g];
                v = half(float(aq.qs[c]) * aq.d);
            }
            shA[i] = v;
        }

        /* Cooperatively decode W[BN, 32] -> transposed shB[BK, BN] with exact per-32 / per-16 scales. */
        if (fmt == TLLM_I8_Q8_0) {
            for (uint i = tid; i < BN * 32u; i += 128u) {
                uint n = i >> 5, k = i & 31u;
                uint row = n0 + n;
                half v = half(0.0h);
                if (row < N) {
                    device const uchar* bp = Q + (size_t(row) * k_groups + g) * 34u;
                    float dw = float(ld_f16_le(bp));
                    v = half(float(as_type<char>(bp[2u + k])) * dw);
                }
                shB[k * BN + n] = v;
            }
        } else if (fmt == TLLM_I8_Q4_K) {
            for (uint i = tid; i < BN * 16u; i += 128u) {
                uint n = i >> 4, bi = i & 15u;
                uint row = n0 + n;
                half w0 = half(0.0h), w1 = half(0.0h);
                if (row < N) {
                    float d_sb = float(D[(size_t(row) * k_sb + sb) * 2u]);
                    float sw = d_sb * float(SC[(size_t(row) * k_sb + sb) * 16u + ib]);
                    uchar b = Q[(size_t(row) * k_groups + g) * 16u + bi];
                    w0 = half(float(b & 0xFu) * sw);
                    w1 = half(float(b >> 4)   * sw);
                }
                shB[bi * BN + n]         = w0;
                shB[(bi + 16u) * BN + n] = w1;
            }
            for (uint i = tid; i < BM * BN; i += 128u) {
                uint r = i / BN, n = i % BN;
                uint row = n0 + n;
                if (m0 + r < M && row < N) {
                    device const ActQ8& aq = act[size_t(m0 + r) * k_groups + g];
                    float dmin_sb = float(D[(size_t(row) * k_sb + sb) * 2u + 1u]);
                    float mn = dmin_sb * float(SC[(size_t(row) * k_sb + sb) * 16u + 8u + ib]);
                    shQ4kBias[i] = fma(-float(aq.sum_q) * mn, aq.d, shQ4kBias[i]);
                }
            }
        } else {
            for (uint i = tid; i < BN * 16u; i += 128u) {
                uint n = i >> 4, bi = i & 15u;
                uint row = n0 + n;
                half w0 = half(0.0h), w1 = half(0.0h);
                if (row < N) {
                    float d_sb = float(D[size_t(row) * k_sb + sb]);
                    float sw_lo, sw_hi;
                    if (fmt == TLLM_I8_IQ2_XS || fmt == TLLM_I8_IQ2_S) {
                        uint scp = uint(SC[size_t(row) * k_groups + g]);
                        sw_lo = d_sb * float(1u + 2u * (scp & 0xFu));
                        sw_hi = d_sb * float(1u + 2u * (scp >> 4));
                    } else if (fmt == TLLM_I8_IQ2_XXS) {
                        sw_lo = sw_hi = d_sb * float(SC[size_t(row) * k_groups + g]);
                    } else {
                        sw_lo = sw_hi = d_sb * float(as_type<char>(SC[size_t(row) * k_groups + g]));
                    }
                    uchar b = Q[(size_t(row) * k_groups + g) * 16u + bi];
                    w0 = half(float(dec_i8_code(b & 0xFu, fmt)) * sw_lo);
                    w1 = half(float(dec_i8_code(b >> 4,   fmt)) * sw_hi);
                }
                shB[bi * BN + n]         = w0;
                shB[(bi + 16u) * BN + n] = w1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a_mat, b0, b1;
            simdgroup_load(a_mat, shA + sg_m * BK + kk, BK);
            simdgroup_load(b0,    shB + kk * BN + sg_n,      BN);
            simdgroup_load(b1,    shB + kk * BN + sg_n + 8u, BN);
            simdgroup_multiply_accumulate(c0, a_mat, b0, c0);
            simdgroup_multiply_accumulate(c1, a_mat, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float shC[BM * BN];
    simdgroup_store(c0, shC + sg_m * BN + sg_n,      BN);
    simdgroup_store(c1, shC + sg_m * BN + sg_n + 8u, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < BM * BN; i += 128u) {
        uint r = i / BN, c = i % BN;
        if (m0 + r < M && n0 + c < N) {
            float v = shC[i];
            if (fmt == TLLM_I8_Q4_K) v += shQ4kBias[i];
            out[size_t(m0 + r) * N + n0 + c] = v;
        }
    }
}

/*
 * 5. Zero-repack Unified-Memory / Low-Memory Streaming Grouped MoE (`grid.y = n_pairs`).
 *    Reads `ActQ8` directly from mapped/unified expert arena bytes using fixed per-expert
 *    strides (`q_stride`, `sc_stride`, `d_stride`) — ZERO repack on slot swap!
 */
kernel void tllm_i8_metal_moe_stream(
    device float* out            [[buffer(0)]],
    device const ActQ8* act      [[buffer(1)]],
    device const uchar* Q_arena  [[buffer(2)]],
    device const uchar* SC_arena [[buffer(3)]],
    device const half*  D_arena  [[buffer(4)]],
    device const uint*  eids     [[buffer(5)]],
    device const float* weights  [[buffer(6)]],
    constant ulong& q_stride     [[buffer(7)]],
    constant ulong& sc_stride    [[buffer(8)]],
    constant ulong& d_stride     [[buffer(9)]],
    constant uint& K             [[buffer(10)]],
    constant uint& N             [[buffer(11)]],
    constant uint& top_k         [[buffer(12)]],
    constant uint& fmt           [[buffer(13)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    const uint pair = gid.y;
    const uint row  = gid.x * 4u + sg;
    if (row >= N) return;
    const uint eid      = eids[pair];
    const uint k_groups = K >> 5;
    const uint k_sb     = K >> 8;
    const uint tok      = pair / top_k;
    const float rw      = weights[pair];

    device const ActQ8* ar = act + size_t(tok) * k_groups;
    device const uchar* q_base  = Q_arena  + size_t(eid) * size_t(q_stride);
    device const uchar* sc_base = SC_arena + size_t(eid) * size_t(sc_stride);
    device const half*  d_base  = D_arena  + size_t(eid) * size_t(d_stride);

    float acc = 0.0f;
    for (uint g = lane; g < k_groups; g += 32u) {
        acc += dot_any_fmt_group_actq8(q_base, sc_base, d_base, ar[g], row, g, k_groups, k_sb, N, fmt);
    }
    acc = simd_sum(acc);
    if (lane == 0u) out[size_t(pair) * N + row] = acc * rw;
}

/*
 * 6. Extended `TLLM-INT8` Direct-`ActQ8` GEMV (formats 0..16, 18..21: Q2_K, Q3_K, Q5_K, Q6_K,
 *    Q4_0, IQ4_NL, IQ1_S/IQ1_M 3-plane, MXFP4, NVFP4, Q2_0, Q5_0, Q1_0, plus legacy 0..7).
 *    Dispatch: `threadgroups = (ceil(N/4), 1, 1)`, `threadsPerTG = (128, 1, 1)`.
 */
kernel void tllm_i8_ext_metal_gemv(
    device float* out            [[buffer(0)]],
    device const ActQ8* act      [[buffer(1)]],
    device const uchar* Q        [[buffer(2)]], /* raw GGUF/NVFP4 or IQ1_S p0=MAG|SGN */
    device const uchar* SC       [[buffer(3)]], /* SM (Q4_K), SC (Q4C, IQ2, IQ1_S), else unused */
    device const half*  D        [[buffer(4)]], /* DD (Q4_K), D (Q4C, IQ2, IQ1_S), else unused */
    constant uint& M             [[buffer(5)]],
    constant uint& K             [[buffer(6)]],
    constant uint& N             [[buffer(7)]],
    constant uint& fmt           [[buffer(8)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    const uint row = gid.x * 4u + sg;
    if (row >= N) return;
    const uint k_groups = K >> 5;
    const uint k_sb     = K >> 8;
    for (uint m = 0u; m < M; ++m) {
        device const ActQ8* ar = act + size_t(m) * k_groups;
        float acc = 0.0f;
        for (uint g = lane; g < k_groups; g += 32u) {
            acc += dot_any_fmt_group_actq8(Q, SC, D, ar[g], row, g, k_groups, k_sb, N, fmt);
        }
        acc = simd_sum(acc);
        if (lane == 0u) out[size_t(m) * N + row] = acc;
    }
}

/*
 * 7. Zero-Sort `M=1` Single-Token MoE Decode (`tllm_i8_moe_m1_*` semantics).
 *    Eliminates MoE counting-sort & zero-init launches at `M=1`.
 *    Dispatch: `threadgroups = (ceil(N/4), top_k, 1)`, `threadsPerTG = (128, 1, 1)`.
 */
kernel void tllm_i8_metal_moe_m1(
    device float* out            [[buffer(0)]],
    device const ActQ8* act      [[buffer(1)]],
    device const uchar* Q_arena  [[buffer(2)]],
    device const uchar* SC_arena [[buffer(3)]],
    device const half*  D_arena  [[buffer(4)]],
    device const uint*  eids     [[buffer(5)]],
    device const float* weights  [[buffer(6)]],
    constant ulong& q_stride     [[buffer(7)]],
    constant ulong& sc_stride    [[buffer(8)]],
    constant ulong& d_stride     [[buffer(9)]],
    constant uint& K             [[buffer(10)]],
    constant uint& N             [[buffer(11)]],
    constant uint& n_experts     [[buffer(12)]],
    constant uint& fmt           [[buffer(13)]],
    constant uint& x_per_pair    [[buffer(14)]],
    constant uint& accum_out     [[buffer(15)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    const uint slot = gid.y;
    const uint eid  = eids[slot];
    if (eid >= n_experts) return;
    const uint row  = gid.x * 4u + sg;
    if (row >= N) return;
    const uint k_groups = K >> 5;
    const uint k_sb     = K >> 8;

    device const ActQ8* ar = act + (x_per_pair ? size_t(slot) * k_groups : 0u);
    device const uchar* q_base  = Q_arena  + size_t(eid) * size_t(q_stride);
    device const uchar* sc_base = SC_arena + size_t(eid) * size_t(sc_stride);
    device const half*  d_base  = D_arena  + size_t(eid) * size_t(d_stride);

    float acc = 0.0f;
    for (uint g = lane; g < k_groups; g += 32u) {
        acc += dot_any_fmt_group_actq8(q_base, sc_base, d_base, ar[g], row, g, k_groups, k_sb, N, fmt);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        float val = acc * (weights ? weights[slot] : 1.0f);
        if (accum_out) metal_atomic_add_f32(&out[row], val);
        else out[size_t(slot) * N + row] = val;
    }
}

/*
 * 8. `IQ1_S` Canonical 3-Plane Repack Kernel (raw 50 B/256 wt -> p0=MAG|SGN, p1=SC, p2=D).
 *    Codebook: `{-9, -7, -1, +1, +7, +9}` (magnitudes 0->1, 1->7, 2->9 + sign plane).
 */
kernel void tllm_repack_iq1s_metal(
    device uchar* out_mag_sgn    [[buffer(0)]], /* [N, K/32, 8] MAG then [N, K/32, 4] SGN */
    device uchar* out_sc         [[buffer(1)]], /* [N, K/32] u8: sc | (sc << 4) */
    device half*  out_d          [[buffer(2)]], /* [N, K/256] f16: d * 0.125 */
    device const uchar* src      [[buffer(3)]], /* raw GGUF IQ1_S [N, K/256 * 50] */
    device const uint*  iq1_grid [[buffer(4)]], /* IQ1_GRID[1024] */
    constant uint& K             [[buffer(5)]],
    constant uint& N             [[buffer(6)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    const uint g   = gid.x;
    const uint row = gid.y;
    const uint k_groups = K >> 5;
    const uint k_sb     = K >> 8;
    if (row >= N || g >= k_groups) return;
    const uint sb = g >> 3, ib = g & 7u;
    device const uchar* sp = src + (size_t(row) * k_sb + sb) * 50u;
    uint qh = uint(ld_u16_le(sp + 34u + ib * 2u));

    device uchar* mg = out_mag_sgn + (size_t(row) * k_groups + g) * 8u;
    device uchar* sg = out_mag_sgn + size_t(N) * k_groups * 8u + (size_t(row) * k_groups + g) * 4u;
    for (uint t = 0u; t < 4u; ++t) {
        uint mp = 0u, spb = 0u;
        for (uint e = 0u; e < 4u; ++e) {
            uint j0 = t * 4u + e, j1 = 16u + j0;
            uint l0 = j0 >> 3, r0 = j0 & 7u;
            uint l1 = j1 >> 3, r1 = j1 & 7u;
            uint idx0 = uint(sp[2u + ib * 4u + l0]) | (((qh >> (3u * l0)) & 7u) << 8);
            uint idx1 = uint(sp[2u + ib * 4u + l1]) | (((qh >> (3u * l1)) & 7u) << 8);
            uint bp0 = idx0 * 8u + r0, bp1 = idx1 * 8u + r1;
            int v0 = (int((iq1_grid[bp0 >> 4] >> ((bp0 & 15u) * 2u)) & 3u) << 30) >> 30;
            int v1 = (int((iq1_grid[bp1 >> 4] >> ((bp1 & 15u) * 2u)) & 3u) << 30) >> 30;
            int q0 = v0 * 8 + ((qh & 0x8000u) != 0u ? -1 : 1);
            int q1 = v1 * 8 + ((qh & 0x8000u) != 0u ? -1 : 1);
            uint s0 = (q0 < 0) ? 1u : 0u, s1 = (q1 < 0) ? 1u : 0u;
            int a0 = (q0 < 0) ? -q0 : q0, a1 = (q1 < 0) ? -q1 : q1;
            uint m0 = (a0 == 1) ? 0u : ((a0 == 7) ? 1u : 2u);
            uint m1 = (a1 == 1) ? 0u : ((a1 == 7) ? 1u : 2u);
            mp  |= (m0 << (e * 4u)) | (m1 << (e * 4u + 2u));
            spb |= (s0 << e) | (s1 << (e + 4u));
        }
        mg[t * 2u]      = uchar(mp & 0xFFu);
        mg[t * 2u + 1u] = uchar((mp >> 8) & 0xFFu);
        sg[t]           = uchar(spb);
    }
    uint sc = (qh >> 12) & 7u;
    out_sc[size_t(row) * k_groups + g] = uchar(sc | (sc << 4));
    if (ib == 0u) {
        out_d[size_t(row) * k_sb + sb] = half(float(ld_f16_le(sp)) * 0.125f);
    }
}

/*
 * 8b. `IQ1_M` Canonical 3-Plane Repack Kernel (raw 56 B/256 wt -> p0=MAG|SGN, p1=SC per-16, p2=D).
 *     Codebook: `{-9, -7, -1, +1, +7, +9}` (magnitudes 0->1, 1->7, 2->9 + sign plane).
 */
kernel void tllm_repack_iq1m_metal(
    device uchar* out_mag_sgn    [[buffer(0)]], /* [N, K/32, 8] MAG then [N, K/32, 4] SGN */
    device uchar* out_sc         [[buffer(1)]], /* [N, K/32] u8: sc_lo | (sc_hi << 4) */
    device half*  out_d          [[buffer(2)]], /* [N, K/256] f16: d * 0.125 */
    device const uchar* src      [[buffer(3)]], /* raw GGUF IQ1_M [N, K/256 * 56] */
    device const uint*  iq1_grid [[buffer(4)]], /* IQ1_GRID[1024] */
    constant uint& K             [[buffer(5)]],
    constant uint& N             [[buffer(6)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    const uint g   = gid.x;
    const uint row = gid.y;
    const uint k_groups = K >> 5;
    const uint k_sb     = K >> 8;
    if (row >= N || g >= k_groups) return;
    const uint sb = g >> 3, ib = g & 7u;
    device const uchar* sp = src + (size_t(row) * k_sb + sb) * 56u;

    device uchar* mg = out_mag_sgn + (size_t(row) * k_groups + g) * 8u;
    device uchar* sg = out_mag_sgn + size_t(N) * k_groups * 8u + (size_t(row) * k_groups + g) * 4u;
    for (uint t = 0u; t < 4u; ++t) {
        uint mp = 0u, spb = 0u;
        for (uint e = 0u; e < 4u; ++e) {
            uint j0 = t * 4u + e, j1 = 16u + j0;
            uint l0 = j0 >> 3, r0 = j0 & 7u;
            uint l1 = j1 >> 3, r1 = j1 & 7u;
            uint qhl0 = (uint(sp[32u + ib * 2u + (l0 >> 1)]) >> (4u * (l0 & 1u))) & 0xFu;
            uint qhl1 = (uint(sp[32u + ib * 2u + (l1 >> 1)]) >> (4u * (l1 & 1u))) & 0xFu;
            uint idx0 = uint(sp[ib * 4u + l0]) | ((qhl0 & 7u) << 8);
            uint idx1 = uint(sp[ib * 4u + l1]) | ((qhl1 & 7u) << 8);
            uint bp0 = idx0 * 8u + r0, bp1 = idx1 * 8u + r1;
            int v0 = (int((iq1_grid[bp0 >> 4] >> ((bp0 & 15u) * 2u)) & 3u) << 30) >> 30;
            int v1 = (int((iq1_grid[bp1 >> 4] >> ((bp1 & 15u) * 2u)) & 3u) << 30) >> 30;
            int q0 = v0 * 8 + ((qhl0 & 8u) != 0u ? -1 : 1);
            int q1 = v1 * 8 + ((qhl1 & 8u) != 0u ? -1 : 1);
            uint s0 = (q0 < 0) ? 1u : 0u, s1 = (q1 < 0) ? 1u : 0u;
            int a0 = (q0 < 0) ? -q0 : q0, a1 = (q1 < 0) ? -q1 : q1;
            uint m0 = (a0 == 1) ? 0u : ((a0 == 7) ? 1u : 2u);
            uint m1 = (a1 == 1) ? 0u : ((a1 == 7) ? 1u : 2u);
            mp  |= (m0 << (e * 4u)) | (m1 << (e * 4u + 2u));
            spb |= (s0 << e) | (s1 << (e + 4u));
        }
        mg[t * 2u]      = uchar(mp & 0xFFu);
        mg[t * 2u + 1u] = uchar((mp >> 8) & 0xFFu);
        sg[t]           = uchar(spb);
    }
    ushort scw = ld_u16_le(sp + 48u + (ib >> 1) * 2u);
    uint tmp = uint(scw) >> (6u * (ib & 1u));
    out_sc[size_t(row) * k_groups + g] = uchar((tmp & 7u) | (((tmp >> 3) & 7u) << 4));
    if (ib == 0u) {
        uint s0 = uint(ld_u16_le(sp + 48u));
        uint s1 = uint(ld_u16_le(sp + 50u));
        uint s2 = uint(ld_u16_le(sp + 52u));
        uint s3 = uint(ld_u16_le(sp + 54u));
        ushort scale_bits = ushort((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        out_d[size_t(row) * k_sb + sb] = half(float(as_type<half>(scale_bits)) * 0.125f);
    }
}

/* ============================================================================================
 * Phase 4-6c `TLLM-FP8` (E4M3FN) Kernels (exact branchless f16/f32 fallback on Apple Silicon)
 * ============================================================================================ */

/* Per-row amax FP32 -> E4M3FN activation quantizer (dispatch: M threadgroups of 128 threads). */
kernel void tllm_quant_f32_to_fp8_metal(
    device uchar* out_u8         [[buffer(0)]],
    device float* out_scale      [[buffer(1)]],
    device const float* x_f32    [[buffer(2)]],
    constant uint& M             [[buffer(3)]],
    constant uint& K             [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    if (row >= M) return;
    device const float* xr = x_f32 + size_t(row) * K;
    device uchar* orw      = out_u8 + size_t(row) * K;
    threadgroup float s_max[4];

    float amax = 0.0f;
    for (uint i = tid; i < K; i += 128u) amax = max(amax, fabs(xr[i]));
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 4u) ? s_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) {
            s_max[0] = m;
            out_scale[row] = (m > 0.0f) ? (m * (1.0f / 448.0f)) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_scale = (s_max[0] > 0.0f) ? (448.0f / s_max[0]) : 0.0f;
    for (uint i = tid; i < K; i += 128u) {
        orw[i] = uchar(f32_to_e4m3_rn_satfinite(xr[i] * inv_scale));
    }
}

/* Zero-atomic `m=1` FP8 (E4M3FN) GEMV: `out[N] = (W_fp8 * x_f32) * optional row_scale`. */
kernel void tllm_fp8_m1_f32_metal(
    device float* out            [[buffer(0)]],
    device const float* x_f32    [[buffer(1)]],
    device const uchar* W_fp8    [[buffer(2)]], /* raw row-major [N, K] E4M3FN */
    device const float* row_sc   [[buffer(3)]],
    constant uint& K             [[buffer(4)]],
    constant uint& N             [[buffer(5)]],
    constant uint& has_row_scale [[buffer(6)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    const uint row = gid.x * 4u + sg;
    if (row >= N) return;
    device const uchar* wr = W_fp8 + size_t(row) * K;
    float acc = 0.0f;
    uint k2 = K >> 1;
    for (uint i = lane; i < k2; i += 32u) {
        uint pair = uint(ld_u16_le(wr + i * 2u));
        half2 h2  = as_type<half2>(e4m3x2_to_h2bits_scaled_m8(pair));
        acc = fma(float(h2.x), x_f32[i * 2u], acc);
        acc = fma(float(h2.y), x_f32[i * 2u + 1u], acc);
    }
    if ((K & 1u) != 0u && lane == 0u) {
        acc = fma(e4m3_to_f32_exact(uint(wr[K - 1u])), x_f32[K - 1u] * (1.0f / 256.0f), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        /* Undo exact 2^(-8) scaling from `e4m3x2_to_h2bits_scaled_m8` once in epilogue. */
        float val = acc * 256.0f;
        if (has_row_scale) val *= row_sc[row];
        out[row] = val;
    }
}

/*
 * Tiled `TLLM-FP8` (E4M3FN) `simdgroup_matrix` GEMM (`BM=16, BN=32, BK=32`).
 * Uses exact branchless `E4M3FN -> f16` (`2^-8` scaled) and folds `2^16 = 65536.0f` once in epilogue.
 */
kernel void tllm_fp8_metal_sgmm(
    device float* out            [[buffer(0)]],
    device const uchar* A_fp8    [[buffer(1)]],
    device const float* act_sc   [[buffer(2)]],
    device const uchar* W_fp8    [[buffer(3)]],
    device const float* row_sc   [[buffer(4)]],
    constant uint& M             [[buffer(5)]],
    constant uint& K             [[buffer(6)]],
    constant uint& N             [[buffer(7)]],
    constant uint& has_act_scale [[buffer(8)]],
    constant uint& has_row_scale [[buffer(9)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u, BN = 32u, BK = 32u;
    const uint m0 = gid.y * BM, n0 = gid.x * BN;
    threadgroup half shA[BM * BK];
    threadgroup half shB[BK * BN];
    const uint sg_m = (sg >> 1) * 8u, sg_n = (sg & 1u) * 16u;
    simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        for (uint i = tid; i < (BM * BK) >> 1; i += 128u) {
            uint e = i * 2u, r = e >> 5, c = e & 31u;
            half2 h2 = half2(0.0h);
            if (m0 + r < M && k0 + c + 1u < K) {
                h2 = as_type<half2>(e4m3x2_to_h2bits_scaled_m8(uint(ld_u16_le(A_fp8 + size_t(m0 + r) * K + k0 + c))));
            }
            shA[e]      = h2.x;
            shA[e + 1u] = h2.y;
        }
        for (uint i = tid; i < (BN * BK) >> 1; i += 128u) {
            uint e = i * 2u, n = e >> 5, k = e & 31u;
            half2 h2 = half2(0.0h);
            if (n0 + n < N && k0 + k + 1u < K) {
                h2 = as_type<half2>(e4m3x2_to_h2bits_scaled_m8(uint(ld_u16_le(W_fp8 + size_t(n0 + n) * K + k0 + k))));
            }
            shB[k * BN + n]        = h2.x;
            shB[(k + 1u) * BN + n] = h2.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a_mat, b0, b1;
            simdgroup_load(a_mat, shA + sg_m * BK + kk, BK);
            simdgroup_load(b0,    shB + kk * BN + sg_n,      BN);
            simdgroup_load(b1,    shB + kk * BN + sg_n + 8u, BN);
            simdgroup_multiply_accumulate(c0, a_mat, b0, c0);
            simdgroup_multiply_accumulate(c1, a_mat, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float shC[BM * BN];
    simdgroup_store(c0, shC + sg_m * BN + sg_n,      BN);
    simdgroup_store(c1, shC + sg_m * BN + sg_n + 8u, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < BM * BN; i += 128u) {
        uint r = i / BN, c = i % BN;
        if (m0 + r < M && n0 + c < N) {
            float sc = 65536.0f;
            if (has_act_scale) sc *= act_sc[m0 + r];
            if (has_row_scale) sc *= row_sc[n0 + c];
            out[size_t(m0 + r) * N + n0 + c] = shC[i] * sc;
        }
    }
}

/* ============================================================================================
 * Legacy `TLLM-W4A16` / `TLLM-W8` Fallback Kernels (kept for compatibility)
 * ============================================================================================ */

inline half deq_w4_metal(uint q, half sc, half mn, uint lut_kind) {
    switch (lut_kind) {
        case 0:  return half(int(q) * 2 - 15) * sc;
        case 1:  return half(int(q) - 8) * sc;
        case 2:  return half(q) * sc + mn;
        case 3:  return TLLM_LUT_IQ3XXS_M[q] * sc;
        case 4:  return TLLM_LUT_IQ4NL_M[q] * sc;
        case 5:  return TLLM_LUT_IQ2_M[q] * sc;
        default: return TLLM_LUT_MXFP4_M[q] * sc;
    }
}

/*
 * Fast UMA W4A16 GEMV (`M <= 4`, 1 simdgroup per output row, 4 rows/threadgroup).
 * Packed `Q4`: `[N, K/2]`, `S`: `[N, K/32]` half, optional `MN`: `[N, K/32]` half.
 */
kernel void tllm_w4a16_metal_gemv(
    device float* out            [[buffer(0)]],
    device const half* A         [[buffer(1)]],
    device const uchar* Q4       [[buffer(2)]],
    device const half* S         [[buffer(3)]],
    device const half* MN        [[buffer(4)]],
    constant uint& M             [[buffer(5)]],
    constant uint& K             [[buffer(6)]],
    constant uint& N             [[buffer(7)]],
    constant uint& lut_kind      [[buffer(8)]],
    constant uint& has_min       [[buffer(9)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    const uint row = gid.x * 4u + sg;
    if (row >= N) return;
    const uint k_groups = K >> 5;
    const uint k_bytes  = K >> 1;
    device const uchar* qr = Q4 + size_t(row) * k_bytes;
    device const half*  sr = S  + size_t(row) * k_groups;
    device const half*  mr = has_min ? (MN + size_t(row) * k_groups) : nullptr;

    for (uint m = 0; m < M; ++m) {
        device const half* ar = A + size_t(m) * K;
        float acc = 0.0f;
        for (uint g = lane; g < k_groups; g += 32u) {
            half sc = sr[g];
            half mn = has_min ? mr[g] : half(0.0h);
            uint base_b = g << 4;
            uint base_k = g << 5;
            float s = 0.0f;
            for (uint i = 0; i < 16u; ++i) {
                uchar b = qr[base_b + i];
                half w0 = deq_w4_metal(b & 0xFu, sc, mn, lut_kind);
                half w1 = deq_w4_metal(b >> 4,   sc, mn, lut_kind);
                s += float(ar[base_k + 2u * i]) * float(w0)
                   + float(ar[base_k + 2u * i + 1u]) * float(w1);
            }
            acc += s;
        }
        acc = simd_sum(acc);
        if (lane == 0) out[size_t(m) * N + row] = acc;
    }
}

/*
 * Native Apple Silicon `simdgroup_half8x8` tiled W4A16 GEMM (`M >= 8` / prefill / verify).
 * Tile: `BM = 16`, `BN = 32`, `BK = 32` per threadgroup (4 simdgroups share dequantized B in TG mem).
 * Dispatch: `threadgroups = (ceil(N/32), ceil(M/16), 1)`, `threadsPerTG = (128, 1, 1)`.
 */
kernel void tllm_w4a16_metal_sgmm(
    device float* out            [[buffer(0)]],
    device const half* A         [[buffer(1)]],
    device const uchar* Q4       [[buffer(2)]],
    device const half* S         [[buffer(3)]],
    device const half* MN        [[buffer(4)]],
    constant uint& M             [[buffer(5)]],
    constant uint& K             [[buffer(6)]],
    constant uint& N             [[buffer(7)]],
    constant uint& lut_kind      [[buffer(8)]],
    constant uint& has_min       [[buffer(9)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u, BN = 32u, BK = 32u;
    const uint m0 = gid.y * BM;
    const uint n0 = gid.x * BN;
    const uint k_groups = K >> 5;
    const uint k_bytes  = K >> 1;

    threadgroup half shA[BM * BK];
    threadgroup half shB[BK * BN]; /* transposed [k, n] for coalesced simdgroup_load */

    /* 4 simdgroups cover 2 x 4 tiles of 8x8 -> sg_m in 0..1, sg_n in 0..3? Use 2 m-rows x 2 n-pairs. */
    const uint sg_m = (sg >> 1) * 8u;
    const uint sg_n = (sg & 1u) * 16u;
    simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);

    for (uint g = 0; g < k_groups; ++g) {
        const uint k0 = g << 5;
        /* Cooperatively load A[BM, BK] */
        for (uint i = tid; i < BM * BK; i += 128u) {
            uint r = i / BK, c = i % BK;
            shA[i] = (m0 + r < M && k0 + c < K) ? A[size_t(m0 + r) * K + k0 + c] : half(0.0h);
        }
        /* Cooperatively dequant W[BN, BK] into shB[BK, BN] (1 thread = 8 weights) */
        for (uint i = tid; i < BN * 16u; i += 128u) {
            uint n = i >> 4;
            uint bi = i & 15u;
            uint row = n0 + n;
            half w0 = half(0.0h), w1 = half(0.0h);
            if (row < N) {
                half sc = S[size_t(row) * k_groups + g];
                half mn = has_min ? MN[size_t(row) * k_groups + g] : half(0.0h);
                uchar b = Q4[size_t(row) * k_bytes + (g << 4) + bi];
                w0 = deq_w4_metal(b & 0xFu, sc, mn, lut_kind);
                w1 = deq_w4_metal(b >> 4,   sc, mn, lut_kind);
            }
            shB[(bi * 2u) * BN + n]      = w0;
            shB[(bi * 2u + 1u) * BN + n] = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 a_mat, b0, b1;
            simdgroup_load(a_mat, shA + sg_m * BK + kk, BK);
            simdgroup_load(b0,    shB + kk * BN + sg_n,      BN);
            simdgroup_load(b1,    shB + kk * BN + sg_n + 8u, BN);
            simdgroup_multiply_accumulate(c0, a_mat, b0, c0);
            simdgroup_multiply_accumulate(c1, a_mat, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float shC[BM * BN];
    simdgroup_store(c0, shC + sg_m * BN + sg_n,      BN);
    simdgroup_store(c1, shC + sg_m * BN + sg_n + 8u, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < BM * BN; i += 128u) {
        uint r = i / BN, c = i % BN;
        if (m0 + r < M && n0 + c < N) {
            out[size_t(m0 + r) * N + n0 + c] = shC[i];
        }
    }
}

/* Native W8 (`Q8_0`: 34 B / 32 weights) UMA GEMV. Zero expansion, 1.00x memory. */
kernel void tllm_w8_metal_gemv(
    device float* out            [[buffer(0)]],
    device const half* A         [[buffer(1)]],
    device const uchar* W        [[buffer(2)]],
    constant uint& M             [[buffer(3)]],
    constant uint& K             [[buffer(4)]],
    constant uint& N             [[buffer(5)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {
    const uint row = gid.x * 4u + sg;
    if (row >= N) return;
    const uint nb = K >> 5;
    device const uchar* wr = W + size_t(row) * nb * 34u;
    for (uint m = 0; m < M; ++m) {
        device const half* ar = A + size_t(m) * K;
        float acc = 0.0f;
        for (uint b = lane; b < nb; b += 32u) {
            device const uchar* bp = wr + size_t(b) * 34u;
            half d = as_type<half>(ushort(bp[0]) | (ushort(bp[1]) << 8));
            device const char* qs = (device const char*)(bp + 2u);
            uint k0 = b << 5;
            float s = 0.0f;
            for (uint i = 0; i < 32u; ++i) s += float(qs[i]) * float(ar[k0 + i]);
            acc += float(d) * s;
        }
        acc = simd_sum(acc);
        if (lane == 0) out[size_t(m) * N + row] = acc;
    }
}
