/*
 * TLLM-FP8 (E4M3FN) Tensor-Core GEMM & GEMV Kernel Suite.
 *
 * Dual-architecture single-source suite:
 *   1. Ada `sm_89` / Hopper `sm_90+` (`__CUDA_ARCH__ >= 890`):
 *        - Native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
 *          (2x Tensor-Core throughput over FP16 on RTX 4090 / 4090 D / H100).
 *        - Native `cvt.rn.satfinite.e4m3x2.f32` activation quantizer.
 *        - Native `cvt.rn.f16x2.e4m3x2` decode for `m=1` GEMV.
 *   2. Ampere `sm_80/86` fallback (`__CUDA_ARCH__ < 890`):
 *        - Exact bitfield E4M3FN -> `f16` / `f32` decode +
 *          `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
 *        - Uses the exact same k-axis bijection (`k = {t*4..t*4+3}` in place)
 *          so zero shuffles and zero extra loads are needed over the same tile.
 *        - Software round-to-nearest-even `f32 -> e4m3fn` (saturating finite).
 *
 * Canonical packed weight tile layout (1.000x exact raw FP8 bytes, matches `tllm_repack_q8_0_i8tc`):
 *   Q         : `[K/32, N_pad/64, 128] uint4` (1 B/wt, zero padding inside K=32 slab)
 *   row_scale : `[N_real] float`              (per-output-row scale; optional nullable)
 *
 * Tile layout for `lane = 0..31` (`grp = lane >> 2`, `t = lane & 3`):
 *   A (act_fp8): row `grp` / `grp+8`, k = `[t*4..+4)` (`a0`/`a1`) and `[t*4+16..+20)` (`a2`/`a3`).
 *   B (Q)      : col `grp` of each `n8` tile `j=0..7`, k = `[t*4..+4)` (`b0`) and `[t*4+16..+20)` (`b1`).
 *   D (out)    : row `grp` / `grp+8`, col `j*8 + t*2` / `+1`.
 *
 * Kernels (all `blockDim = (128, 1, 1)` except quantizer `256`):
 *   - `tllm_repack_fp8_e4m3_tc` : row-major `[N_real, K]` u8 -> `[K/32, N_pad/64, 128]` uint4
 *   - `tllm_quant_f32_to_fp8`   : per-row amax FP32 -> E4M3FN activation quantizer
 *   - `tllm_fp8_m16`            : M=16, N=64 tile, single split (zero-atomic write)
 *   - `tllm_fp8_m16_at`         : M=16, N=64 tile, split-K atomicAdd
 *   - `tllm_fp8_m32`            : M=32, N=64 tile, single split (zero-atomic write)
 *   - `tllm_fp8_m32_at`         : M=32, N=64 tile, split-K atomicAdd
 *   - `tllm_fp8_m1_f32`         : zero-atomic `m=1` GEMV (FP32 activation x packed E4M3FN weight)
 *
 * Dynamic shared memory requirements:
 *   - GEMM (`m16`, `m16_at`, `m32`, `m32_at`): `3 * 1024 * sizeof(float)` = 12,288 B
 *   - GEMV (`m1_f32`)                        : `7 * 16 * sizeof(float)`   =    448 B
 */

#include <cuda_fp16.h>
#include <stdint.h>

extern __shared__ float fp8_sr[];

/* ---------------- cache-hinted loads ---------------- */
__device__ __forceinline__ uint4 fp8_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t fp8_ld_u32_ua(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ half2 fp8_bits_h2(uint32_t u) {
    return *reinterpret_cast<const half2*>(&u);
}

/* ---------------- E4M3FN <-> f16 / f32 conversion helpers ---------------- */

/*
 * Exact branchless bitfield conversion for two packed E4M3FN bytes (`pair` bits 15..0)
 * to `half2` scaled by `2^(-8)`.
 *
 * Why exact for ALL 254 finite E4M3FN encodings (including every subnormal & +/-0):
 *   - E4M3FN has bias 7, `f16` has bias 15 (difference = 8).
 *   - Normal: `e4m3_exp = 1..15` -> `f16_exp = 1..15`, value = `true * 2^(-8)`.
 *   - Subnormal: `e4m3_exp = 0, man = 1..7` -> `f16_exp = 0, man = man << 7`
 *     = `man * 2^(-17)` = `(man * 2^(-9)) * 2^(-8)` = `true * 2^(-8)`.
 *   - Zero: `+/-0.0` -> `+/-0.0`.
 *
 * In the `sm_80/86` MMA path we fold `2^16 = 65536.0f` once in the epilogue (zero loop ops!).
 * In the `m=1` GEMV path we fold `2^8 = 256.0f` once in the epilogue (zero loop ops!).
 */
__device__ __forceinline__ uint32_t e4m3x2_to_h2bits_scaled_m8(uint32_t pair) {
    uint32_t s = ((pair & 0x0080u) << 8) | ((pair & 0x8000u) << 16);
    uint32_t m = ((pair & 0x007Fu) << 7) | ((pair & 0x7F00u) << 15);
    return s | m;
}

/* Exact E4M3FN (lower byte of `b`) -> `f32`, FTZ-safe and NaN-safe (all arches). */
__device__ __forceinline__ float e4m3_to_f32_exact(uint32_t b) {
    uint32_t s   = (b & 0x80u) << 24;
    uint32_t mag = b & 0x7Fu;
    if (mag == 0x7Fu) {
        return __int_as_float(0x7FC00000u);
    }
    if (mag < 8u) {
        /* 2^(-9) = 0.001953125f is an exact normal FP32 value (safe under -ftz=true). */
        float sub = float(mag) * 0.001953125f;
        return s ? -sub : sub;
    }
    /* Bias shift: 127 - 7 = 120 -> (120 << 3) = 0x3C0 in E4M3FN exp position. */
    return __int_as_float(s | ((mag + 0x3C0u) << 20));
}

/* Convert 2 packed E4M3FN bytes (bits 15..0) -> `float2`. */
__device__ __forceinline__ float2 e4m3x2_to_f2(uint32_t pair) {
#if __CUDA_ARCH__ >= 890
    uint32_t h2b;
    uint16_t p16 = static_cast<uint16_t>(pair);
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2b) : "h"(p16));
    return __half22float2(fp8_bits_h2(h2b));
#else
    return make_float2(e4m3_to_f32_exact(pair & 0xFFu),
                       e4m3_to_f32_exact((pair >> 8) & 0xFFu));
#endif
}

/*
 * Convert two `f32` values (`v0` -> low byte, `v1` -> high byte) to packed E4M3FN (`e4m3x2`).
 * Saturating finite (`[-448.0, +448.0]`), round-to-nearest-even, NaN -> `0x7F`.
 */
__device__ __forceinline__ uint32_t f32_to_e4m3_rn_satfinite_sw(float v) {
    uint32_t bits  = __float_as_uint(v);
    uint32_t s     = (bits >> 24) & 0x80u;
    uint32_t abits = bits & 0x7FFFFFFFu;
    if (abits > 0x7F800000u) return s | 0x7Fu;        /* NaN */
    if (abits >= 0x43E00000u) return s | 0x7Eu;       /* clamp to +/-448.0 */
    if (abits < 0x3C800000u) {
        /* Subnormal / zero: |v| < 2^(-6). Exact RN-even via |v| * 2^9. */
        float av = __uint_as_float(abits);
        uint32_t man = static_cast<uint32_t>(__float2int_rn(av * 512.0f));
        return s | man; /* man == 8 naturally encodes smallest normal 0x08! */
    }
    uint32_t m_full = abits & 0x7FFFFFu;
    uint32_t m_top  = m_full >> 20;
    uint32_t rem    = m_full & 0xFFFFFu;
    uint32_t inc    = (rem > 0x80000u) || (rem == 0x80000u && (m_top & 1u));
    uint32_t e4     = (abits >> 23) - 120u;
    uint32_t res    = (e4 << 3) + m_top + inc;
    if (res > 0x7Eu) res = 0x7Eu;
    return s | res;
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float v0, float v1) {
#if __CUDA_ARCH__ >= 890
    /* PTX spec: operand 1 (`v1`) -> upper byte (bits 15..8), operand 2 (`v0`) -> lower byte (bits 7..0). */
    uint16_t d;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(v1), "f"(v0));
    return d;
#else
    return static_cast<uint16_t>(f32_to_e4m3_rn_satfinite_sw(v0) |
                                 (f32_to_e4m3_rn_satfinite_sw(v1) << 8));
#endif
}

/* ---------------- Tensor-Core MMA primitives ---------------- */
#if __CUDA_ARCH__ >= 890
__device__ __forceinline__ void fp8_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
#else
__device__ __forceinline__ void fp8_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
#endif

/*
 * Accumulate one `[16 x 32]` A tile x `[32 x 8]` B tile into `d[0..3]`.
 *
 * On `sm_89+`: single native `mma.m16n8k32.f32.e4m3.e4m3.f32`.
 * On `sm_80/86`: two `mma.m16n8k16.f32.f16.f16.f32` using exact `2^(-8)` scaled
 *   `f16` bitfield decode (`65536.0f` folded once in epilogue) with matching
 *   in-place k-axis permutation:
 *     - pass 0: `(a0, a1)` lo/hi bytes x `b0` lo/hi bytes -> covers `k = 0..15`
 *     - pass 1: `(a2, a3)` lo/hi bytes x `b1` lo/hi bytes -> covers `k = 16..31`
 */
__device__ __forceinline__ void fp8_mma_k32_step(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if __CUDA_ARCH__ >= 890
    fp8_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
    fp8_mma_m16n8k16_f16(
        d0, d1, d2, d3,
        e4m3x2_to_h2bits_scaled_m8(a0),
        e4m3x2_to_h2bits_scaled_m8(a1),
        e4m3x2_to_h2bits_scaled_m8(a0 >> 16),
        e4m3x2_to_h2bits_scaled_m8(a1 >> 16),
        e4m3x2_to_h2bits_scaled_m8(b0),
        e4m3x2_to_h2bits_scaled_m8(b0 >> 16)
    );
    fp8_mma_m16n8k16_f16(
        d0, d1, d2, d3,
        e4m3x2_to_h2bits_scaled_m8(a2),
        e4m3x2_to_h2bits_scaled_m8(a3),
        e4m3x2_to_h2bits_scaled_m8(a2 >> 16),
        e4m3x2_to_h2bits_scaled_m8(a3 >> 16),
        e4m3x2_to_h2bits_scaled_m8(b1),
        e4m3x2_to_h2bits_scaled_m8(b1 >> 16)
    );
#endif
}

/* ---------------- activation tile loader ---------------- */
__device__ __forceinline__ void ld_act_fp8_tile(
    const uint8_t* __restrict__ act, int M_loc, int K, int m0, int kg, int grp, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const int k_off = (kg << 5) + (t << 2);
    if (grp < M_loc) {
        const uint8_t* rp = act + (size_t)(m0 + grp) * K + k_off;
        a0 = *reinterpret_cast<const uint32_t*>(rp);
        a2 = *reinterpret_cast<const uint32_t*>(rp + 16);
    } else {
        a0 = 0u;
        a2 = 0u;
    }
    if (grp + 8 < M_loc) {
        const uint8_t* rp = act + (size_t)(m0 + grp + 8) * K + k_off;
        a1 = *reinterpret_cast<const uint32_t*>(rp);
        a3 = *reinterpret_cast<const uint32_t*>(rp + 16);
    } else {
        a1 = 0u;
        a3 = 0u;
    }
}

/* ---------------- epilogues ---------------- */
template <bool ATOMIC_SK>
__device__ __forceinline__ void fp8_epilogue_m16(
    float* __restrict__ out, float* sr, float acc[8][4],
    const float* __restrict__ act_scale, const float* __restrict__ row_scale,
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
        int rm0 = m0 + grp;
        int rm1 = rm0 + 8;
        bool vr0 = (rm0 < M);
        bool vr1 = (rm1 < M);
        float as0 = vr0 ? (act_scale ? act_scale[rm0] : 1.0f) : 0.0f;
        float as1 = vr1 ? (act_scale ? act_scale[rm1] : 1.0f) : 0.0f;
#if __CUDA_ARCH__ < 890
        /* Undo exact 2^(-8) * 2^(-8) = 2^(-16) bitfield shift from `e4m3x2_to_h2bits_scaled_m8`. */
        as0 *= 65536.0f;
        as1 *= 65536.0f;
#endif
        float* out_r0 = out + (size_t)rm0 * N_real + n0;
        float* out_r1 = out + (size_t)rm1 * N_real + n0;
        const float* rs_p = row_scale ? (row_scale + n0) : nullptr;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c0   = j * 8 + t * 2;
            int col0 = n0 + c0;
            bool vc0 = (col0 < N_real);
            bool vc1 = (col0 + 1 < N_real);
            float s0 = acc[j][0], s1 = acc[j][1], s2 = acc[j][2], s3 = acc[j][3];
            #pragma unroll
            for (int w = 0; w < 3; ++w) {
                float* wp = sr + w * 1024;
                s0 += wp[grp * 64 + c0];
                s1 += wp[grp * 64 + c0 + 1];
                s2 += wp[(grp + 8) * 64 + c0];
                s3 += wp[(grp + 8) * 64 + c0 + 1];
            }
            float rs0 = vc0 ? (rs_p ? rs_p[c0]     : 1.0f) : 0.0f;
            float rs1 = vc1 ? (rs_p ? rs_p[c0 + 1] : 1.0f) : 0.0f;
            s0 *= as0 * rs0;
            s1 *= as0 * rs1;
            s2 *= as1 * rs0;
            s3 *= as1 * rs1;
            if constexpr (ATOMIC_SK) {
                if (vr0 && vc0) atomicAdd(&out_r0[c0],     s0);
                if (vr0 && vc1) atomicAdd(&out_r0[c0 + 1], s1);
                if (vr1 && vc0) atomicAdd(&out_r1[c0],     s2);
                if (vr1 && vc1) atomicAdd(&out_r1[c0 + 1], s3);
            } else {
                if (vr0 && vc0) out_r0[c0]     = s0;
                if (vr0 && vc1) out_r0[c0 + 1] = s1;
                if (vr1 && vc0) out_r1[c0]     = s2;
                if (vr1 && vc1) out_r1[c0 + 1] = s3;
            }
        }
    }
}

/* ============================================================================================
 * 1. Repack row-major E4M3FN `[N_real, K]` u8 -> canonical `[K/32, N_pad/64, 128] uint4`
 *    (1.000x exact raw FP8 bytes, zero overhead!)
 * ============================================================================================ */
extern "C" __global__ __launch_bounds__(128) void tllm_repack_fp8_e4m3_tc(
    uint4* __restrict__ out_q,
    const uint8_t* __restrict__ src_u8,
    int K, int N_real, int N_pad
) {
    const int n_blks = N_pad >> 6;
    const int k_grps = K >> 5;
    const int gid    = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= k_grps * n_blks) return;

    const int kg   = gid / n_blks;
    const int nb   = gid - kg * n_blks;
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int t    = lane & 3;
    const int n0   = nb << 6;
    const int k0   = (kg << 5) + (t << 2);

    uint32_t b0[8], b1[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = n0 + j * 8 + grp;
        if (row >= N_real) {
            b0[j] = 0u;
            b1[j] = 0u;
        } else {
            const uint8_t* bp = src_u8 + (size_t)row * K + k0;
            b0[j] = fp8_ld_u32_ua(bp);
            b1[j] = fp8_ld_u32_ua(bp + 16);
        }
    }

    uint4* dst = out_q + (size_t)gid * 128;
    dst[lane]      = make_uint4(b0[0], b1[0], b0[1], b1[1]);
    dst[lane + 32] = make_uint4(b0[2], b1[2], b0[3], b1[3]);
    dst[lane + 64] = make_uint4(b0[4], b1[4], b0[5], b1[5]);
    dst[lane + 96] = make_uint4(b0[6], b1[6], b0[7], b1[7]);
}

/* ============================================================================================
 * 2. Fast per-row activation quantizer: `x_f32 [M, K]` -> `out_u8 [M, K]` + `out_scale [M]`
 *    Launch: `gridDim = (M, 1, 1)`, `blockDim = (256, 1, 1)`.
 * ============================================================================================ */
extern "C" __global__ __launch_bounds__(256) void tllm_quant_f32_to_fp8(
    uint8_t* __restrict__ out_u8,
    float* __restrict__ out_scale,
    const float* __restrict__ x_f32,
    int M, int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* xr  = x_f32  + (size_t)row * K;
    uint8_t*     orw = out_u8 + (size_t)row * K;

    __shared__ float s_max[8];

    float amax = 0.0f;
    for (int i = tid; i < K; i += 256) {
        amax = fmaxf(amax, fabsf(xr[i]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float m = (lane < 8) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        }
        if (lane == 0) {
            s_max[0] = m;
            out_scale[row] = (m > 0.0f) ? (m * (1.0f / 448.0f)) : 0.0f;
        }
    }
    __syncthreads();

    const float row_amax  = s_max[0];
    const float inv_scale = (row_amax > 0.0f) ? (448.0f / row_amax) : 0.0f;

    /* Vectorized 2-element path for packed `e4m3x2` conversion (zero overhead on `sm_89+`). */
    const int K2 = K >> 1;
    uint16_t* orw16 = reinterpret_cast<uint16_t*>(orw);
    const bool aligned = ((reinterpret_cast<uintptr_t>(orw) & 1u) == 0u);
    if (aligned) {
        for (int i = tid; i < K2; i += 256) {
            float v0 = xr[i * 2]     * inv_scale;
            float v1 = xr[i * 2 + 1] * inv_scale;
            orw16[i] = f32x2_to_e4m3x2(v0, v1);
        }
        if ((K & 1) && tid == 0) {
            uint16_t p = f32x2_to_e4m3x2(xr[K - 1] * inv_scale, 0.0f);
            orw[K - 1] = static_cast<uint8_t>(p & 0xFFu);
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            uint16_t p = f32x2_to_e4m3x2(xr[i] * inv_scale, 0.0f);
            orw[i] = static_cast<uint8_t>(p & 0xFFu);
        }
    }
}

/* ============================================================================================
 * 3. TLLM-FP8 Tensor-Core GEMM (`m16`, `m32`, non-atomic & split-K atomicAdd)
 *    - Ada `sm_89+`   : native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
 *    - Ampere `sm_80/86`: exact bitfield E4M3FN->f16 + `mma.sync.aligned.m16n8k16.f32.f16.f16.f32`
 * ============================================================================================ */
template <bool ATOMIC_SK>
__device__ __forceinline__ void fp8_m16_impl(
    float* __restrict__ out,
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ act_scale,
    const uint4* __restrict__ Q,
    const float* __restrict__ row_scale,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = ATOMIC_SK ? blockIdx.y : 0, m0 = blockIdx.z * 16;
    if (m0 >= M) return;
    const int M_loc  = min(M - m0, 16);
    const int n_blks = (N_real + 63) >> 6;
    const int k_grps = K >> 5;
    const int g_beg  = ATOMIC_SK ? (sp * kg_ps) : 0;
    const int g_end  = ATOMIC_SK ? min(g_beg + kg_ps, k_grps) : k_grps;
    if (g_beg >= g_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int t    = lane & 3;

    float acc[8][4] = {};
    const size_t q_step   = (size_t)n_blks * 128;
    const size_t q_stride = q_step * 4;
    int kg = g_beg + warp;
    const uint4* qp = Q + (size_t)nb * 128 + lane + (size_t)kg * q_step;
    const uint8_t* ap_row0 = act_fp8 + (size_t)(m0 + grp) * K + (size_t)(kg << 5) + (t << 2);
    const uint8_t* ap_row1 = ap_row0 + (size_t)8 * K;
    const bool valid_r0 = (grp < M_loc);
    const bool valid_r1 = (grp + 8 < M_loc);

    #pragma unroll 1
    for (; kg < g_end; kg += 4, qp += q_stride, ap_row0 += 128, ap_row1 += 128) {
        uint32_t a0 = valid_r0 ? *reinterpret_cast<const uint32_t*>(ap_row0)      : 0u;
        uint32_t a2 = valid_r0 ? *reinterpret_cast<const uint32_t*>(ap_row0 + 16) : 0u;
        uint32_t a1 = valid_r1 ? *reinterpret_cast<const uint32_t*>(ap_row1)      : 0u;
        uint32_t a3 = valid_r1 ? *reinterpret_cast<const uint32_t*>(ap_row1 + 16) : 0u;

        uint4 q0 = fp8_ld_cs_u4(qp);
        uint4 q1 = fp8_ld_cs_u4(qp + 32);
        fp8_mma_k32_step(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, q0.x, q0.y);
        fp8_mma_k32_step(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, q0.z, q0.w);
        fp8_mma_k32_step(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, q1.x, q1.y);
        fp8_mma_k32_step(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, q1.z, q1.w);

        uint4 q2 = fp8_ld_cs_u4(qp + 64);
        uint4 q3 = fp8_ld_cs_u4(qp + 96);
        fp8_mma_k32_step(acc[4][0], acc[4][1], acc[4][2], acc[4][3], a0, a1, a2, a3, q2.x, q2.y);
        fp8_mma_k32_step(acc[5][0], acc[5][1], acc[5][2], acc[5][3], a0, a1, a2, a3, q2.z, q2.w);
        fp8_mma_k32_step(acc[6][0], acc[6][1], acc[6][2], acc[6][3], a0, a1, a2, a3, q3.x, q3.y);
        fp8_mma_k32_step(acc[7][0], acc[7][1], acc[7][2], acc[7][3], a0, a1, a2, a3, q3.z, q3.w);
    }

    const int n0 = nb << 6;
    fp8_epilogue_m16<ATOMIC_SK>(out, fp8_sr, acc, act_scale, row_scale, warp, grp, t, m0, M, n0, N_real);
}

template <bool ATOMIC_SK>
__device__ __forceinline__ void fp8_m32_impl(
    float* __restrict__ out,
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ act_scale,
    const uint4* __restrict__ Q,
    const float* __restrict__ row_scale,
    int M, int K, int N_real, int kg_ps
) {
    const int nb = blockIdx.x, sp = ATOMIC_SK ? blockIdx.y : 0, m0 = blockIdx.z * 32;
    if (m0 >= M) return;
    const int M_l0   = min(M - m0, 16);
    const int M_l1   = max(0, min(M - (m0 + 16), 16));
    const int n_blks = (N_real + 63) >> 6;
    const int k_grps = K >> 5;
    const int n0     = nb << 6;
    const int g_beg  = ATOMIC_SK ? (sp * kg_ps) : 0;
    const int g_end  = ATOMIC_SK ? min(g_beg + kg_ps, k_grps) : k_grps;
    if (g_beg >= g_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int t    = lane & 3;

    float acc0[8][4] = {};
    float acc1[8][4] = {};
    const size_t q_step = (size_t)n_blks * 128;
    const uint4* q_base = Q + nb * 128 + lane;

    for (int kg = g_beg + warp; kg < g_end; kg += 4) {
        const uint4* qp = q_base + (size_t)kg * q_step;
        uint4 q0 = fp8_ld_cs_u4(qp);
        uint4 q1 = fp8_ld_cs_u4(qp + 32);
        uint4 q2 = fp8_ld_cs_u4(qp + 64);
        uint4 q3 = fp8_ld_cs_u4(qp + 96);

        uint32_t a0, a1, a2, a3;
        ld_act_fp8_tile(act_fp8, M_l0, K, m0, kg, grp, t, a0, a1, a2, a3);

        uint32_t c0, c1, c2, c3;
        ld_act_fp8_tile(act_fp8, M_l1, K, m0 + 16, kg, grp, t, c0, c1, c2, c3);

        const uint32_t b[8][2] = {
            {q0.x, q0.y}, {q0.z, q0.w}, {q1.x, q1.y}, {q1.z, q1.w},
            {q2.x, q2.y}, {q2.z, q2.w}, {q3.x, q3.y}, {q3.z, q3.w}
        };
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            fp8_mma_k32_step(acc0[j][0], acc0[j][1], acc0[j][2], acc0[j][3], a0, a1, a2, a3, b[j][0], b[j][1]);
            fp8_mma_k32_step(acc1[j][0], acc1[j][1], acc1[j][2], acc1[j][3], c0, c1, c2, c3, b[j][0], b[j][1]);
        }
    }

    /* Reuse 12 KB smem twice (rows 0..15, then rows 16..31) to keep occupancy high. */
    fp8_epilogue_m16<ATOMIC_SK>(out, fp8_sr, acc0, act_scale, row_scale, warp, grp, t, m0, M, n0, N_real);
    __syncthreads();
    fp8_epilogue_m16<ATOMIC_SK>(out, fp8_sr, acc1, act_scale, row_scale, warp, grp, t, m0 + 16, M, n0, N_real);
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_fp8_m16(
    float* __restrict__ out,
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ act_scale,
    const uint4* __restrict__ Q,
    const float* __restrict__ row_scale,
    int M, int K, int N_real, int kg_ps
) {
    fp8_m16_impl<false>(out, act_fp8, act_scale, Q, row_scale, M, K, N_real, kg_ps);
}

extern "C" __global__ __launch_bounds__(128, 6) void tllm_fp8_m16_at(
    float* __restrict__ out,
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ act_scale,
    const uint4* __restrict__ Q,
    const float* __restrict__ row_scale,
    int M, int K, int N_real, int kg_ps
) {
    fp8_m16_impl<true>(out, act_fp8, act_scale, Q, row_scale, M, K, N_real, kg_ps);
}

extern "C" __global__ __launch_bounds__(128, 4) void tllm_fp8_m32(
    float* __restrict__ out,
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ act_scale,
    const uint4* __restrict__ Q,
    const float* __restrict__ row_scale,
    int M, int K, int N_real, int kg_ps
) {
    fp8_m32_impl<false>(out, act_fp8, act_scale, Q, row_scale, M, K, N_real, kg_ps);
}

extern "C" __global__ __launch_bounds__(128, 4) void tllm_fp8_m32_at(
    float* __restrict__ out,
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ act_scale,
    const uint4* __restrict__ Q,
    const float* __restrict__ row_scale,
    int M, int K, int N_real, int kg_ps
) {
    fp8_m32_impl<true>(out, act_fp8, act_scale, Q, row_scale, M, K, N_real, kg_ps);
}

/* ============================================================================================
 * 4. Zero-atomic `m=1` GEMV: `out[N_real] = (W_fp8 * x_f32) * row_scale`
 *    Reads the exact same packed `[K/32, N_pad/64, 128] uint4` tile (1.000x VRAM).
 *
 *    Each `nb` tile (`128 uint4 = 2048 B`) splits cleanly into 4 independent 512 B `j`-pairs
 *    (16 contiguous output columns, 4 full 128 B cache lines, zero split cache lines!).
 *    Launching 1 CTA per `j`-pair with 8 warps (256 threads) gives:
 *      - 4x more CTAs (4096x4096: 256 CTAs = 4/SM; 4096x1536: 96 CTAs = all 64 SMs active)
 *      - 2x more warps/CTA + 4x K-unrolled `ld.global.cs.v4.u32` (64 B/thread in flight)
 *      - Zero atomics, zero memset, only 2 accumulators/thread and 448 B shared memory.
 *      - On `sm_80/86`: branchless bitfield `e4m3x2 -> f16 * 2^(-8)` + explicit `cvt.f32.f16`
 *        (no `.ftz` subnormal flush), folding `256.0f` once in the epilogue.
 *      - On `sm_89+`: native `cvt.rn.f16x2.e4m3x2` hardware decode.
 *
 *    Launch: `gridDim = (ceil(N_real / 16), 1, 1)`, `blockDim = (256, 1, 1)`,
 *            shared mem = `7 * 16 * sizeof(float)` = 448 B.
 * ============================================================================================ */
__device__ __forceinline__ float fp8_dot4_f32_scaled(uint32_t w4, float4 x4) {
    float p0x, p0y, p1x, p1y;
#if __CUDA_ARCH__ >= 890
    uint32_t h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(w4)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<uint16_t>(w4 >> 16)));
    float2 f0 = __half22float2(fp8_bits_h2(h0));
    float2 f1 = __half22float2(fp8_bits_h2(h1));
    p0x = f0.x; p0y = f0.y; p1x = f1.x; p1y = f1.y;
#else
    /* Exact branchless E4M3FN -> f16 * 2^(-8) -> f32 (no `.ftz` so subnormals are exact). */
    uint32_t h0 = e4m3x2_to_h2bits_scaled_m8(w4);
    uint32_t h1 = e4m3x2_to_h2bits_scaled_m8(w4 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(p0x) : "h"(static_cast<uint16_t>(h0)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(p0y) : "h"(static_cast<uint16_t>(h0 >> 16)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(p1x) : "h"(static_cast<uint16_t>(h1)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(p1y) : "h"(static_cast<uint16_t>(h1 >> 16)));
#endif
    float s = p0x * x4.x;
    s = fmaf(p0y, x4.y, s);
    s = fmaf(p1x, x4.z, s);
    s = fmaf(p1y, x4.w, s);
    return s;
}

extern "C" __global__ __launch_bounds__(256, 6) void tllm_fp8_m1_f32(
    float* __restrict__ out,
    const float* __restrict__ x_f32,
    const uint4* __restrict__ Q,
    const float* __restrict__ row_scale,
    int K, int N_real
) {
    const int jp     = blockIdx.x & 3;
    const int nb     = blockIdx.x >> 2;
    const int n_blks = (N_real + 63) >> 6;
    const int k_grps = K >> 5;
    const int n0     = (nb << 6) + (jp << 4);
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int grp    = lane >> 2;
    const int t      = lane & 3;

    const size_t q_step    = (size_t)n_blks * 128;
    const size_t q_stride  = q_step * 8;
    const size_t q_stride2 = q_stride * 2;
    const size_t q_stride3 = q_stride * 3;
    const size_t q_stride4 = q_stride * 4;

    int kg = warp;
    const uint4* qp = Q + (size_t)nb * 128 + (jp << 5) + lane + (size_t)kg * q_step;
    const float* xp = x_f32 + (kg << 5) + (t << 2);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    /* 4x K-unrolled loop: keep 4x uint4 (64 B/thread) streaming loads in flight. */
    #pragma unroll 1
    for (; kg + 24 < k_grps; kg += 32, qp += q_stride4, xp += 1024) {
        uint4 v0 = fp8_ld_cs_u4(qp);
        uint4 v1 = fp8_ld_cs_u4(qp + q_stride);
        uint4 v2 = fp8_ld_cs_u4(qp + q_stride2);
        uint4 v3 = fp8_ld_cs_u4(qp + q_stride3);

        float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
        float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 16));
        acc0 += fp8_dot4_f32_scaled(v0.x, x0) + fp8_dot4_f32_scaled(v0.y, x1);
        acc1 += fp8_dot4_f32_scaled(v0.z, x0) + fp8_dot4_f32_scaled(v0.w, x1);

        x0 = __ldg(reinterpret_cast<const float4*>(xp + 256));
        x1 = __ldg(reinterpret_cast<const float4*>(xp + 272));
        acc0 += fp8_dot4_f32_scaled(v1.x, x0) + fp8_dot4_f32_scaled(v1.y, x1);
        acc1 += fp8_dot4_f32_scaled(v1.z, x0) + fp8_dot4_f32_scaled(v1.w, x1);

        x0 = __ldg(reinterpret_cast<const float4*>(xp + 512));
        x1 = __ldg(reinterpret_cast<const float4*>(xp + 528));
        acc0 += fp8_dot4_f32_scaled(v2.x, x0) + fp8_dot4_f32_scaled(v2.y, x1);
        acc1 += fp8_dot4_f32_scaled(v2.z, x0) + fp8_dot4_f32_scaled(v2.w, x1);

        x0 = __ldg(reinterpret_cast<const float4*>(xp + 768));
        x1 = __ldg(reinterpret_cast<const float4*>(xp + 784));
        acc0 += fp8_dot4_f32_scaled(v3.x, x0) + fp8_dot4_f32_scaled(v3.y, x1);
        acc1 += fp8_dot4_f32_scaled(v3.z, x0) + fp8_dot4_f32_scaled(v3.w, x1);
    }

    for (; kg < k_grps; kg += 8, qp += q_stride, xp += 256) {
        uint4 v = fp8_ld_cs_u4(qp);
        float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
        float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 16));
        acc0 += fp8_dot4_f32_scaled(v.x, x0) + fp8_dot4_f32_scaled(v.y, x1);
        acc1 += fp8_dot4_f32_scaled(v.z, x0) + fp8_dot4_f32_scaled(v.w, x1);
    }

    /* Reduce across t = 0..3 within each row group (grp = 0..7). */
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 2);
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 1);
    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 2);
    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 1);

    if (t == 0 && warp > 0) {
        fp8_sr[(warp - 1) * 16 + grp]     = acc0;
        fp8_sr[(warp - 1) * 16 + grp + 8] = acc1;
    }
    __syncthreads();

    if (warp == 0 && t == 0) {
        float s0 = acc0;
        float s1 = acc1;
        #pragma unroll
        for (int w = 0; w < 7; ++w) {
            s0 += fp8_sr[w * 16 + grp];
            s1 += fp8_sr[w * 16 + grp + 8];
        }
#if __CUDA_ARCH__ < 890
        /* Undo exact 2^(-8) bitfield shift from `e4m3x2_to_h2bits_scaled_m8`. */
        s0 *= 256.0f;
        s1 *= 256.0f;
#endif
        int col0 = n0 + grp;
        int col1 = col0 + 8;
        if (col0 < N_real) out[col0] = row_scale ? (s0 * row_scale[col0]) : s0;
        if (col1 < N_real) out[col1] = row_scale ? (s1 * row_scale[col1]) : s1;
    }
}
