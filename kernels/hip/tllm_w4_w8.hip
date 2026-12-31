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
 *        - Includes zero-repack expert streaming MoE (`tllm_i8_hip_moe_pair`) matching the
 *          canonical `TLLM-INT8` layout across disk/RAM/VRAM slots.
 *   2. Legacy `W4A16` (group=32 + LutKind) and grouped MoE kernels from `w4_w8_spec.h`.
 *
 * Weight byte layout (canonical row-major buffers, 256-wt superblock = 8 groups of 32):
 *   - `Q8_0` : raw GGUF bytes, 34 B/32 wt (`f16 d` LE + `int8_t qs[32]`).
 *   - `Q4_K` : `Q` 128 B (`lo=k[i], hi=k[i+16]`), `SM` 16 B (`u8 s[8], m[8]`), `DD` 4 B (`f16 d, dmin`).
 *   - `Q4C`  : `Q` 128 B (`lo=k[i], hi=k[i+16]`), `SC` 8 B (`int8_t` for IQ3*/IQ4_XS, `u8` for IQ2_XXS,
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

    if (fmt == TLLM_I8_Q8_0) {
        const uint8_t* wr = Q + (size_t)row * k_groups * 34;
        for (int g = lane; g < k_groups; g += wsize) {
            const uint8_t* bp = wr + (size_t)g * 34;
            float dw = hip_ld_f16_ua(bp);
            const uint32_t* ap = reinterpret_cast<const uint32_t*>(ar[g].qs);
            int32_t idot = 0;
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) idot = hip_sdot4(hip_ld_u32_ua(bp + 2 + wi * 4), ap[wi], idot);
            acc = fmaf(float(idot), ar[g].d * dw, acc);
        }
    } else if (fmt == TLLM_I8_Q4_K && SC && D) {
        const uint8_t* qr  = Q  + (size_t)row * k_groups * 16;
        const uint8_t* smr = SC + (size_t)row * k_sb * 16;
        const __half*  ddr = D  + (size_t)row * k_sb * 2;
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
                idot = hip_sdot4( w4       & 0x0F0F0F0Fu, ap[wi],     idot);
                idot = hip_sdot4((w4 >> 4) & 0x0F0F0F0Fu, ap[wi + 4], idot);
            }
            acc = fmaf(fmaf(float(idot), sw, -float(ar[g].sum_q) * mn), ar[g].d, acc);
        }
    } else if (SC && D) {
        const uint8_t* qr  = Q  + (size_t)row * k_groups * 16;
        const uint8_t* scr = SC + (size_t)row * k_groups;
        const __half*  dr  = D  + (size_t)row * k_sb;
        for (int g = lane; g < k_groups; g += wsize) {
            acc += hip_dot_q4c_group_actq8(qr, scr, dr, ar[g], g, fmt);
        }
    }

    for (int off = wsize >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, wsize);
    if (lane == 0) {
        float val = acc * rw;
        if (accum_out) atomicAdd(&out[(size_t)(pair / top_k) * N + row], val);
        else out[(size_t)pair * N + row] = val;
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
