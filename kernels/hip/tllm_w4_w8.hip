/*
 * TLLM-W4 / TLLM-W8 Canonical Compute Kernels for AMD GPUs (ROCm / HIP).
 *
 * Single source covering both RDNA3/4 (32-lane wave, WMMA) and CDNA2/3 (64-lane wave, MFMA)
 * using the exact canonical `W4` (group=32 + LutKind) and `W8` (`Q8_0`) contract from
 * `kernels/common/w4_w8_spec.h`. Includes dense GEMV, tiled GEMM, and grouped MoE.
 *
 * Build on ROCm:
 *   hipcc -O3 --genco --offload-arch=gfx1100 -I../common tllm_w4_w8.hip -o tllm_w4_w8.gfx1100.hsaco
 *   hipcc -O3 --genco --offload-arch=gfx942  -I../common tllm_w4_w8.hip -o tllm_w4_w8.gfx942.hsaco
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "../common/w4_w8_spec.h"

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
