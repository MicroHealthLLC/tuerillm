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
 *   - `Q4C`  : `Q` 128 B (`lo=k[i], hi=k[i+16]`), `SC` 8 B (`char` for IQ3*/IQ4_XS, `uchar` for IQ2_XXS,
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
    if (fmt == TLLM_I8_Q8_0) {
        device const uchar* wr = q_base + size_t(row) * k_groups * 34u;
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
    } else if (fmt == TLLM_I8_Q4_K) {
        device const uchar* qr  = q_base  + size_t(row) * k_groups * 16u;
        device const uchar* smr = sc_base + size_t(row) * k_sb * 16u;
        device const half*  ddr = d_base  + size_t(row) * k_sb * 2u;
        for (uint g = lane; g < k_groups; g += 32u) {
            uint sb = g >> 3, ib = g & 7u;
            float sw = float(ddr[sb * 2u])      * float(smr[sb * 16u + ib]);
            float mn = float(ddr[sb * 2u + 1u]) * float(smr[sb * 16u + 8u + ib]);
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
    } else {
        device const uchar* qr  = q_base  + size_t(row) * k_groups * 16u;
        device const uchar* scr = sc_base + size_t(row) * k_groups;
        device const half*  dr  = d_base  + size_t(row) * k_sb;
        for (uint g = lane; g < k_groups; g += 32u) {
            acc += dot_q4c_group_actq8(qr, scr, dr, ar[g], g, fmt);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) out[size_t(pair) * N + row] = acc * rw;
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
