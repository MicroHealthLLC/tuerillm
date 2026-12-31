/*
 * TLLM-W4 / TLLM-W8 Canonical Compute Kernels for Apple Silicon (Metal MSL / M1-M5).
 *
 * Implements the shared `W4` (group=32 + LutKind) and `W8` (`Q8_0` native) contract from
 * `kernels/common/w4_w8_spec.h` with zero-copy unified memory and native Apple Silicon
 * `simdgroup_half8x8` matrix multiply-accumulate (`M >= 8`) plus simdgroup GEMV (`M < 8`).
 *
 * Build on macOS:
 *   xcrun -sdk macosx metal -O3 -c tllm_w4_w8.metal -o tllm_w4_w8.air
 *   xcrun -sdk macosx metallib tllm_w4_w8.air -o tllm_w4_w8.metallib
 */

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant half TLLM_LUT_IQ3XXS_M[16] = { -62,-52,-44,-36,-28,-20,-12,-4, 4,12,20,28,36,44,52,62 };
constant half TLLM_LUT_IQ4NL_M[16]  = { -127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113 };
constant half TLLM_LUT_IQ2_M[16]    = { -43,-25,-8, 8,25,43, 0,0, 0,0,0,0, 0,0,0,0 };
constant half TLLM_LUT_MXFP4_M[16]  = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };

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
