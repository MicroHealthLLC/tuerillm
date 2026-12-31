/*
 * TLLM-W4 Canonical Marlin-style W4A16 CUDA Kernel Suite (v1).
 *
 * v1 optimizations (driven by v0 A5000 roofline: 437 GB/s avg, 553 GB/s IQ3S, 269-379 GB/s LUT):
 *   1. 8 warps/CTA (256 threads) splitting K (8 k_slabs = 128 K per iter) -> 2x MLP, 2x fewer syncs.
 *   2. Register-pipelined prefetch of next iteration's (Q4, S, MN) BEFORE mma -> hides DRAM latency.
 *   3. 1-instruction warp-shuffle LUT (`__shfl_sync`) for IQ3_XXS/IQ4_NL/IQ2/MXFP4 -> ~4x fewer ALU ops.
 *   4. `m > 32` uses `grid.z = ceil(M / 32)` with `MT=2` (caps regs/thread, eliminates 128-reg cliff at m=64!).
 *   5. Zero-smem-weight direct `ld.global.nc.v4.u32` streaming + double-buffered cp.async for A only.
 */

#include <cuda_fp16.h>
#include <stdint.h>
#include "../common/w4_w8_spec.h"

__device__ __forceinline__ uint4 ld_nc_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t h2_bits(half2 h) {
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ half2 bits_h2(uint32_t u) {
    return *reinterpret_cast<const half2*>(&u);
}

__device__ __forceinline__ void mma_m16n8k16_f32(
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

__device__ __forceinline__ void cp_async_16(uint32_t smem_ptr, const void* gmem_ptr, bool pred) {
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_ptr), "l"(gmem_ptr));
    } else {
        asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};\n" :: "r"(smem_ptr));
    }
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

/* Exact 16-entry LUT held in 1 half register per thread (indexed by lane & 15 via __shfl_sync). */
__device__ __forceinline__ uint32_t load_lut_shfl_lane(int lut_kind, int lane) {
    static constexpr float IQ3XXS_T[16] = {-62,-52,-44,-36,-28,-20,-12,-4, 4,12,20,28,36,44,52,62};
    static constexpr float IQ4NL_T[16]  = {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113};
    static constexpr float IQ2_T[16]    = {-43,-25,-8, 8,25,43, 0,0, 0,0,0,0, 0,0,0,0};
    static constexpr float MXFP4_T[16]  = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
    int idx = lane & 15;
    float v = 0.0f;
    switch (lut_kind) {
        case TLLM_W4_LUT_IQ3XXS: v = IQ3XXS_T[idx]; break;
        case TLLM_W4_LUT_IQ4NL:  v = IQ4NL_T[idx];  break;
        case TLLM_W4_LUT_IQ2:    v = IQ2_T[idx];    break;
        case TLLM_W4_LUT_MXFP4:  v = MXFP4_T[idx];  break;
        default: v = 0.0f; break;
    }
    half h = __float2half_rn(v);
    return (uint32_t)(*reinterpret_cast<uint16_t*>(&h));
}

/* Fast 1-instruction-per-weight warp-shuffle LUT -> half2(v0, v1). */
__device__ __forceinline__ half2 shfl_lut_h2(uint32_t u, uint32_t lut_lane) {
    uint32_t h0 = __shfl_sync(0xFFFFFFFFu, lut_lane, (int)(u & 0xFu));
    uint32_t h1 = __shfl_sync(0xFFFFFFFFu, lut_lane, (int)((u >> 16) & 0xFu));
    return bits_h2(h0 | (h1 << 16));
}

template <int LUT_KIND>
__device__ __forceinline__ void deq_w4_pair(
    uint32_t u, half sc, half mn, uint32_t lut_lane, half2& b0, half2& b1
) {
    half2 s2 = __half2half2(sc);
    if constexpr (LUT_KIND == TLLM_W4_LUT_LINEAR_IQ3S) {
        const half2 off = __float2half2_rn(1039.0f); /* 1024 + 15 exact integer in f16 */
        uint32_t x0 = ((u & 0x000F000Fu) << 1) | 0x64006400u;
        uint32_t x1 = (((u >> 4) & 0x000F000Fu) << 1) | 0x64006400u;
        b0 = __hmul2(__hsub2(bits_h2(x0), off), s2);
        b1 = __hmul2(__hsub2(bits_h2(x1), off), s2);
    } else if constexpr (LUT_KIND == TLLM_W4_LUT_LINEAR_Q4_0) {
        const half2 off = __float2half2_rn(1032.0f);
        uint32_t x0 = (u & 0x000F000Fu) | 0x64006400u;
        uint32_t x1 = ((u >> 4) & 0x000F000Fu) | 0x64006400u;
        b0 = __hmul2(__hsub2(bits_h2(x0), off), s2);
        b1 = __hmul2(__hsub2(bits_h2(x1), off), s2);
    } else if constexpr (LUT_KIND == TLLM_W4_LUT_LINEAR_AFF) {
        const half2 off = __float2half2_rn(1024.0f);
        half2 m2 = __half2half2(mn);
        uint32_t x0 = (u & 0x000F000Fu) | 0x64006400u;
        uint32_t x1 = ((u >> 4) & 0x000F000Fu) | 0x64006400u;
        b0 = __hfma2(__hsub2(bits_h2(x0), off), s2, m2);
        b1 = __hfma2(__hsub2(bits_h2(x1), off), s2, m2);
    } else {
        b0 = __hmul2(shfl_lut_h2(u, lut_lane), s2);
        b1 = __hmul2(shfl_lut_h2(u >> 4, lut_lane), s2);
    }
}

/*
 * Fast 8-warp (256-thread) Marlin W4A16 kernel (v2):
 *   Each warp owns ONE 32-element scale group (2 consecutive k_slabs: ks0, ks0+1) per iter!
 *   - 2x fewer scale loads (shared across ks0 and ks0+1)
 *   - 2 back-to-back ld.global.nc.v4.u32 weight loads in flight per warp per iter (1 KB/warp = 8 KB/CTA!)
 *   - 2x fewer __syncthreads() (256 K per loop iter!)
 *   - Prefetched next group's (q0, q1, s, mn) hidden behind current group's mma!
 */
template <int LUT_KIND, int MT, bool USE_SPLIT_K>
__device__ __forceinline__ void tllm_w4a16_marlin_v2(
    float* __restrict__ out,
    const half* __restrict__ A,
    const uint4* __restrict__ Q4,
    const uint4* __restrict__ S,
    const uint4* __restrict__ MN,
    int M, int K, int N, int k_groups_per_split /* units of K/32 */
) {
    const int nb = blockIdx.x;
    const int sp = USE_SPLIT_K ? blockIdx.y : 0;
    const int m0 = blockIdx.z * (MT * 16);
    if (m0 >= M) return;
    const int M_loc = min(M - m0, MT * 16);

    const int n_blks = N >> 6;
    const int k_grps = K >> 5;
    const int n0     = nb << 6;

    const int g_beg = sp * k_groups_per_split;
    const int g_end = min(g_beg + k_groups_per_split, k_grps);
    if (g_beg >= g_end) return;

    const int tid_x = threadIdx.x;
    const int warp  = tid_x >> 5;
    const int lane  = tid_x & 31;
    const int grp   = lane >> 2;
    const int t     = lane & 3;

    constexpr int WARPS      = 4; /* 128 threads/CTA: higher occupancy, 128 K per iter! */
    constexpr int A_ROWS     = MT * 16;
    constexpr int A_STRIDE_H = 32; /* 2 k_slabs = 32 halfs = 64 B/row */
    constexpr int A_WARP_H   = A_ROWS * A_STRIDE_H;
    constexpr int A_STAGE_U4 = WARPS * A_WARP_H / 8;

    extern __shared__ half smem[];
    half* sa_base = smem;

    float acc[MT][8][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[mt][j][0] = acc[mt][j][1] = acc[mt][j][2] = acc[mt][j][3] = 0.0f;

    uint32_t lut_lane = 0;
    if constexpr (LUT_KIND >= TLLM_W4_LUT_IQ3XXS) {
        lut_lane = load_lut_shfl_lane(LUT_KIND, lane);
    }

    const size_t q_step = (size_t)n_blks * 32;
    const size_t s_step = (size_t)n_blks * 8;
    const uint4* q_base = Q4 + nb * 32 + lane;
    const uint4* s_base = S  + nb * 8  + grp;
    const uint4* m_base = (LUT_KIND == TLLM_W4_LUT_LINEAR_AFF) ? (MN + nb * 8 + grp) : nullptr;
    const half*  A_base = A  + (size_t)m0 * K;

    auto issue_a = [&](int g_iter, int stage) {
        uint32_t dst_base = static_cast<uint32_t>(__cvta_generic_to_shared(sa_base + stage * WARPS * A_WARP_H));
        for (int idx = tid_x; idx < A_STAGE_U4; idx += 128) {
            int w_idx = idx / (A_ROWS * 4);
            int rem   = idx - w_idx * (A_ROWS * 4);
            int r     = rem >> 2;
            int c8    = (rem & 3) << 3;
            int kg    = g_iter + w_idx;
            bool valid = (r < M_loc) && (kg < g_end);
            cp_async_16(dst_base + idx * 16u, A_base + (size_t)r * K + (kg << 5) + c8, valid);
        }
        cp_async_commit();
    };

    auto issue_w = [&](int kg, uint4& q0, uint4& q1, uint4& sv, uint4& mv) {
        if (kg < g_end) {
            size_t qoff = (size_t)(kg << 1) * q_step;
            q0 = ld_nc_u4(q_base + qoff);
            q1 = ld_nc_u4(q_base + qoff + q_step);
            sv = ld_nc_u4(s_base + (size_t)kg * s_step);
            if constexpr (LUT_KIND == TLLM_W4_LUT_LINEAR_AFF) {
                mv = ld_nc_u4(m_base + (size_t)kg * s_step);
            }
        }
    };

    int g_iter = g_beg;
    int stage = 0;
    issue_a(g_iter, 0);
    uint4 q0_c = {0,0,0,0}, q1_c = {0,0,0,0}, s_c = {0,0,0,0}, m_c = {0,0,0,0};
    issue_w(g_iter + warp, q0_c, q1_c, s_c, m_c);

    for (; g_iter < g_end; g_iter += WARPS) {
        int next_g = g_iter + WARPS;
        uint4 q0_n = {0,0,0,0}, q1_n = {0,0,0,0}, s_n = {0,0,0,0}, m_n = {0,0,0,0};
        if (next_g < g_end) {
            issue_a(next_g, stage ^ 1);
            issue_w(next_g + warp, q0_n, q1_n, s_n, m_n);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (g_iter + warp < g_end) {
            const half* sh_a = sa_base + stage * WARPS * A_WARP_H + warp * A_WARP_H;
            const half* sc_h = reinterpret_cast<const half*>(&s_c);
            const half* mn_h = reinterpret_cast<const half*>(&m_c);

            #pragma unroll
            for (int half_k = 0; half_k < 2; ++half_k) {
                const uint4& qv = (half_k == 0) ? q0_c : q1_c;
                const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
                const int k_off = half_k * 16;
                uint32_t af[MT][4];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int r0 = mt * 16 + grp;
                    int r1 = r0 + 8;
                    int c0 = k_off + t * 2;
                    int c1 = c0 + 8;
                    af[mt][0] = *reinterpret_cast<const uint32_t*>(sh_a + r0 * A_STRIDE_H + c0);
                    af[mt][1] = *reinterpret_cast<const uint32_t*>(sh_a + r1 * A_STRIDE_H + c0);
                    af[mt][2] = *reinterpret_cast<const uint32_t*>(sh_a + r0 * A_STRIDE_H + c1);
                    af[mt][3] = *reinterpret_cast<const uint32_t*>(sh_a + r1 * A_STRIDE_H + c1);
                }
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    half2 b0e, b1e, b0o, b1o;
                    deq_w4_pair<LUT_KIND>(qw[p],      sc_h[2*p],   mn_h[2*p],   lut_lane, b0e, b1e);
                    deq_w4_pair<LUT_KIND>(qw[p] >> 8, sc_h[2*p+1], mn_h[2*p+1], lut_lane, b0o, b1o);
                    uint32_t be0 = h2_bits(b0e), be1 = h2_bits(b1e);
                    uint32_t bo0 = h2_bits(b0o), bo1 = h2_bits(b1o);
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        mma_m16n8k16_f32(acc[mt][2*p][0], acc[mt][2*p][1], acc[mt][2*p][2], acc[mt][2*p][3],
                                         af[mt][0], af[mt][1], af[mt][2], af[mt][3], be0, be1);
                        mma_m16n8k16_f32(acc[mt][2*p+1][0], acc[mt][2*p+1][1], acc[mt][2*p+1][2], acc[mt][2*p+1][3],
                                         af[mt][0], af[mt][1], af[mt][2], af[mt][3], bo0, bo1);
                    }
                }
            }
        }
        q0_c = q0_n; q1_c = q1_n; s_c = s_n; m_c = m_n;
        stage ^= 1;
        __syncthreads();
    }

    /* Reduce 4 warps in smem (only 12 KB: 3 warps * 1024 floats). */
    float* sr = reinterpret_cast<float*>(smem);
    float* dst_base = USE_SPLIT_K ? (out + ((size_t)sp * M * N)) : out;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt * 16 >= M_loc) break;
        if (warp > 0) {
            float* wp = sr + (warp - 1) * 1024;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = j * 8 + t * 2;
                wp[grp * 64 + c0]           = acc[mt][j][0];
                wp[grp * 64 + c0 + 1]       = acc[mt][j][1];
                wp[(grp + 8) * 64 + c0]     = acc[mt][j][2];
                wp[(grp + 8) * 64 + c0 + 1] = acc[mt][j][3];
            }
        }
        __syncthreads();
        if (warp == 0) {
            int rm0 = m0 + mt * 16 + grp;
            int rm1 = rm0 + 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = j * 8 + t * 2;
                int col0 = n0 + c0;
                float s0 = acc[mt][j][0], s1 = acc[mt][j][1], s2 = acc[mt][j][2], s3 = acc[mt][j][3];
                #pragma unroll
                for (int w = 0; w < 3; ++w) {
                    float* wp = sr + w * 1024;
                    s0 += wp[grp * 64 + c0];
                    s1 += wp[grp * 64 + c0 + 1];
                    s2 += wp[(grp + 8) * 64 + c0];
                    s3 += wp[(grp + 8) * 64 + c0 + 1];
                }
                if (rm0 < M && col0 < N)     dst_base[(size_t)rm0 * N + col0]     = s0;
                if (rm0 < M && col0 + 1 < N) dst_base[(size_t)rm0 * N + col0 + 1] = s1;
                if (rm1 < M && col0 < N)     dst_base[(size_t)rm1 * N + col0]     = s2;
                if (rm1 < M && col0 + 1 < N) dst_base[(size_t)rm1 * N + col0 + 1] = s3;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void tllm_splitk_reduce_f32(
    float* __restrict__ y, const float* __restrict__ part, int MN, int split_k
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN) return;
    float s = 0.0f;
    for (int k = 0; k < split_k; ++k) s += part[(size_t)k * MN + i];
    y[i] = s;
}

extern "C" __global__ void tllm_pack_codes_to_w4(
    uint4* __restrict__ out_q4,
    uint4* __restrict__ out_s,
    uint4* __restrict__ out_mn,
    const uint8_t* __restrict__ q_row,
    const half* __restrict__ s_row,
    const half* __restrict__ mn_row,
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

    auto ldq = [&](int row, int col) -> uint32_t {
        if (row >= N_real || col >= K) return 0u;
        return (uint32_t)(q_row[(size_t)row * K + col] & 0xFu);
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
        int kg  = ks >> 1;
        int K32 = K >> 5;
        half sh[8], mh[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            sh[j] = (row < N_real) ? s_row[(size_t)row * K32 + kg] : __float2half(0.0f);
            if (mn_row) mh[j] = (row < N_real) ? mn_row[(size_t)row * K32 + kg] : __float2half(0.0f);
        }
        out_s[((size_t)kg * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(sh);
        if (out_mn && mn_row) out_mn[((size_t)kg * n_blks + nb) * 8 + grp] = *reinterpret_cast<uint4*>(mh);
    }
}

/*
 * Fast f32 -> f16 cast (`n` elements, 100% coalesced).
 */
extern "C" __global__ void tllm_f32_to_f16(half* __restrict__ out, const float* __restrict__ in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(in[i]);
}

/*
 * Fast ActQ8 (40 B per 32 elems: `d: f32`, `sum: i32`, `qs: i8[32]`) -> f16 `[m, K]`.
 * Zero-churn bridge so existing fused `rms_norm_quantize_q8` kernels feed `TLLM-W4` directly!
 */
extern "C" __global__ void tllm_actq8_to_f16(half* __restrict__ out, const uint8_t* __restrict__ act, int n_blocks) {
    int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    int lane = threadIdx.x & 31;
    const uint8_t* bp = act + (size_t)b * 40;
    float d = *reinterpret_cast<const float*>(bp);
    int8_t q = reinterpret_cast<const int8_t*>(bp + 8)[lane];
    out[(size_t)b * 32 + lane] = __float2half_rn(d * float(q));
}

/*
 * v3: Zero-barrier K-loop Marlin W4A16.
 *   G16_SCALES = false: group size 32 (`S`: `[K/32, N_pad/64, 8]` uint4) — exact for IQ3S/IQ3XXS/IQ4XS/Q4_0/Q4K/MXFP4.
 *   G16_SCALES = true:  group size 16 (`S`: `[K/16, N_pad/64, 8]` uint4) — exact for IQ2_S/IQ2_XS/IQ2_XXS.
 *   Writes directly to row-major `out[M, N_real]` (zero padding scratch!).
 */
template <int LUT_KIND, int MT, bool USE_SPLIT_K, bool ATOMIC_SK = false, bool G16_SCALES = false>
__device__ __forceinline__ void tllm_w4a16_marlin_v3(
    float* __restrict__ out,
    const half* __restrict__ A,
    const uint4* __restrict__ Q4,
    const uint4* __restrict__ S,
    const uint4* __restrict__ MN,
    int M, int K, int N_real, int k_groups_per_split
) {
    const int nb = blockIdx.x;
    const int sp = USE_SPLIT_K ? blockIdx.y : 0;
    const int m0 = blockIdx.z * (MT * 16);
    if (m0 >= M) return;
    const int M_loc = min(M - m0, MT * 16);

    const int n_blks = (N_real + 63) >> 6;
    const int k_grps = K >> 5;
    const int n0     = nb << 6;

    const int g_beg = sp * k_groups_per_split;
    const int g_end = min(g_beg + k_groups_per_split, k_grps);
    if (g_beg >= g_end) return;

    const int tid_x = threadIdx.x;
    const int warp  = tid_x >> 5;
    const int lane  = tid_x & 31;
    const int grp   = lane >> 2;
    const int t     = lane & 3;

    constexpr int WARPS = 4;

    float acc[MT][8][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[mt][j][0] = acc[mt][j][1] = acc[mt][j][2] = acc[mt][j][3] = 0.0f;

    uint32_t lut_lane = 0;
    if constexpr (LUT_KIND >= TLLM_W4_LUT_IQ3XXS) {
        lut_lane = load_lut_shfl_lane(LUT_KIND, lane);
    }

    const size_t q_step = (size_t)n_blks * 32;
    const size_t s_step = (size_t)n_blks * 8;
    const uint4* q_base = Q4 + nb * 32 + lane;
    const uint4* s_base = S  + nb * 8  + grp;
    const uint4* m_base = (LUT_KIND == TLLM_W4_LUT_LINEAR_AFF) ? (MN + nb * 8 + grp) : nullptr;
    const half*  A_base = A  + (size_t)m0 * K;

    auto issue_w = [&](int kg, uint4& q0, uint4& q1, uint4& s0, uint4& s1, uint4& mv) {
        if (kg < g_end) {
            size_t qoff = (size_t)(kg << 1) * q_step;
            q0 = ld_nc_u4(q_base + qoff);
            q1 = ld_nc_u4(q_base + qoff + q_step);
            if constexpr (G16_SCALES) {
                s0 = ld_nc_u4(s_base + (size_t)(kg << 1) * s_step);
                s1 = ld_nc_u4(s_base + (size_t)((kg << 1) + 1) * s_step);
            } else {
                s0 = ld_nc_u4(s_base + (size_t)kg * s_step);
            }
            if constexpr (LUT_KIND == TLLM_W4_LUT_LINEAR_AFF) {
                mv = ld_nc_u4(m_base + (size_t)kg * s_step);
            }
        }
    };

    auto ld_a2 = [&](int r, int c) -> uint32_t {
        if (r >= M_loc) return 0u;
        uint32_t v;
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(A_base + (size_t)r * K + c));
        return v;
    };

    int kg = g_beg + warp;
    uint4 q0_c = {0,0,0,0}, q1_c = {0,0,0,0}, s0_c = {0,0,0,0}, s1_c = {0,0,0,0}, m_c = {0,0,0,0};
    issue_w(kg, q0_c, q1_c, s0_c, s1_c, m_c);

    for (; kg < g_end; kg += WARPS) {
        uint4 q0_n = {0,0,0,0}, q1_n = {0,0,0,0}, s0_n = {0,0,0,0}, s1_n = {0,0,0,0}, m_n = {0,0,0,0};
        issue_w(kg + WARPS, q0_n, q1_n, s0_n, s1_n, m_n);

        const half* mn_h = reinterpret_cast<const half*>(&m_c);
        const int k_base = kg << 5;

        #pragma unroll
        for (int half_k = 0; half_k < 2; ++half_k) {
            const uint4& qv = (half_k == 0) ? q0_c : q1_c;
            const uint4& sv = (G16_SCALES && half_k == 1) ? s1_c : s0_c;
            const half* sc_h = reinterpret_cast<const half*>(&sv);
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            const int c0 = k_base + half_k * 16 + t * 2;
            uint32_t af[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r0 = mt * 16 + grp;
                int r1 = r0 + 8;
                af[mt][0] = ld_a2(r0, c0);
                af[mt][1] = ld_a2(r1, c0);
                af[mt][2] = ld_a2(r0, c0 + 8);
                af[mt][3] = ld_a2(r1, c0 + 8);
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                half2 b0e, b1e, b0o, b1o;
                deq_w4_pair<LUT_KIND>(qw[p],      sc_h[2*p],   mn_h[2*p],   lut_lane, b0e, b1e);
                deq_w4_pair<LUT_KIND>(qw[p] >> 8, sc_h[2*p+1], mn_h[2*p+1], lut_lane, b0o, b1o);
                uint32_t be0 = h2_bits(b0e), be1 = h2_bits(b1e);
                uint32_t bo0 = h2_bits(b0o), bo1 = h2_bits(b1o);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_m16n8k16_f32(acc[mt][2*p][0], acc[mt][2*p][1], acc[mt][2*p][2], acc[mt][2*p][3],
                                     af[mt][0], af[mt][1], af[mt][2], af[mt][3], be0, be1);
                    mma_m16n8k16_f32(acc[mt][2*p+1][0], acc[mt][2*p+1][1], acc[mt][2*p+1][2], acc[mt][2*p+1][3],
                                     af[mt][0], af[mt][1], af[mt][2], af[mt][3], bo0, bo1);
                }
            }
        }
        q0_c = q0_n; q1_c = q1_n; s0_c = s0_n; s1_c = s1_n; m_c = m_n;
    }

    extern __shared__ float sr[];
    float* dst_base = (USE_SPLIT_K && !ATOMIC_SK) ? (out + ((size_t)sp * M * N_real)) : out;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt * 16 >= M_loc) break;
        if (warp > 0) {
            float* wp = sr + (warp - 1) * 1024;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = j * 8 + t * 2;
                wp[grp * 64 + c0]           = acc[mt][j][0];
                wp[grp * 64 + c0 + 1]       = acc[mt][j][1];
                wp[(grp + 8) * 64 + c0]     = acc[mt][j][2];
                wp[(grp + 8) * 64 + c0 + 1] = acc[mt][j][3];
            }
        }
        __syncthreads();
        if (warp == 0) {
            int rm0 = m0 + mt * 16 + grp;
            int rm1 = rm0 + 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = j * 8 + t * 2;
                int col0 = n0 + c0;
                float s0 = acc[mt][j][0], s1 = acc[mt][j][1], s2 = acc[mt][j][2], s3 = acc[mt][j][3];
                #pragma unroll
                for (int w = 0; w < 3; ++w) {
                    float* wp = sr + w * 1024;
                    s0 += wp[grp * 64 + c0];
                    s1 += wp[grp * 64 + c0 + 1];
                    s2 += wp[(grp + 8) * 64 + c0];
                    s3 += wp[(grp + 8) * 64 + c0 + 1];
                }
                if constexpr (ATOMIC_SK) {
                    if (rm0 < M && col0 < N_real)     atomicAdd(&dst_base[(size_t)rm0 * N_real + col0],     s0);
                    if (rm0 < M && col0 + 1 < N_real) atomicAdd(&dst_base[(size_t)rm0 * N_real + col0 + 1], s1);
                    if (rm1 < M && col0 < N_real)     atomicAdd(&dst_base[(size_t)rm1 * N_real + col0],     s2);
                    if (rm1 < M && col0 + 1 < N_real) atomicAdd(&dst_base[(size_t)rm1 * N_real + col0 + 1], s3);
                } else {
                    if (rm0 < M && col0 < N_real)     dst_base[(size_t)rm0 * N_real + col0]     = s0;
                    if (rm0 < M && col0 + 1 < N_real) dst_base[(size_t)rm0 * N_real + col0 + 1] = s1;
                    if (rm1 < M && col0 < N_real)     dst_base[(size_t)rm1 * N_real + col0]     = s2;
                    if (rm1 < M && col0 + 1 < N_real) dst_base[(size_t)rm1 * N_real + col0 + 1] = s3;
                }
            }
        }
        __syncthreads();
    }
}

/* Streaming DRAM read ceiling probe (16B coalesced uint4 loads). */
extern "C" __global__ void tllm_bw_probe(uint32_t* out, const uint4* p, size_t n_u4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t x = 0;
    for (; i < n_u4; i += stride) {
        uint4 v = ld_nc_u4(p + i);
        x ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (x == 0xdeadbeefu) *out = x;
}

/*
 * Fast 4-warp (128-thread) Marlin W4A16 wrapper exports (replaces v1 entry points).
 */
#define DEF_W4_FAMILY(NAME, LUT, OCC) \
    extern "C" __global__ __launch_bounds__(128, OCC) void NAME##_m16(float* o, const half* a, const uint4* q, const uint4* s, const uint4* mn, int M, int K, int N, int kt) { \
        tllm_w4a16_marlin_v3<LUT, 1, false, false>(o, a, q, s, mn, M, K, N, kt >> 1); \
    } \
    extern "C" __global__ __launch_bounds__(128, OCC) void NAME##_m16_sk(float* o, const half* a, const uint4* q, const uint4* s, const uint4* mn, int M, int K, int N, int kt) { \
        tllm_w4a16_marlin_v3<LUT, 1, true, false>(o, a, q, s, mn, M, K, N, kt >> 1); \
    } \
    extern "C" __global__ __launch_bounds__(128, OCC) void NAME##_m16_at(float* o, const half* a, const uint4* q, const uint4* s, const uint4* mn, int M, int K, int N, int kt) { \
        tllm_w4a16_marlin_v3<LUT, 1, true, true>(o, a, q, s, mn, M, K, N, kt >> 1); \
    } \
    extern "C" __global__ __launch_bounds__(128) void NAME##_m32(float* o, const half* a, const uint4* q, const uint4* s, const uint4* mn, int M, int K, int N, int kt) { \
        tllm_w4a16_marlin_v3<LUT, 2, false, false>(o, a, q, s, mn, M, K, N, kt >> 1); \
    } \
    extern "C" __global__ __launch_bounds__(128) void NAME##_m32_sk(float* o, const half* a, const uint4* q, const uint4* s, const uint4* mn, int M, int K, int N, int kt) { \
        tllm_w4a16_marlin_v3<LUT, 2, true, false>(o, a, q, s, mn, M, K, N, kt >> 1); \
    } \
    extern "C" __global__ __launch_bounds__(128) void NAME##_m32_at(float* o, const half* a, const uint4* q, const uint4* s, const uint4* mn, int M, int K, int N, int kt) { \
        tllm_w4a16_marlin_v3<LUT, 2, true, true>(o, a, q, s, mn, M, K, N, kt >> 1); \
    }

DEF_W4_FAMILY(tllm_w4_iq3s,   TLLM_W4_LUT_LINEAR_IQ3S, 6)
DEF_W4_FAMILY(tllm_w4_q4_0,   TLLM_W4_LUT_LINEAR_Q4_0, 6)
DEF_W4_FAMILY(tllm_w4_aff,    TLLM_W4_LUT_LINEAR_AFF,  5)
DEF_W4_FAMILY(tllm_w4_iq3xxs, TLLM_W4_LUT_IQ3XXS,      6)
DEF_W4_FAMILY(tllm_w4_iq4nl,  TLLM_W4_LUT_IQ4NL,       6)
DEF_W4_FAMILY(tllm_w4_iq2,    TLLM_W4_LUT_IQ2,         6)
DEF_W4_FAMILY(tllm_w4_mxfp4,  TLLM_W4_LUT_MXFP4,       6)

/* Exact g=16 scale variant for IQ2_S / IQ2_XS / IQ2_XXS (handles independent 16-elem half scales). */
extern "C" __global__ __launch_bounds__(128) void tllm_w4_iq2_g16_m16(float* o, const half* a, const uint4* q, const uint4* s, const uint4* mn, int M, int K, int N, int kt) {
    tllm_w4a16_marlin_v3<TLLM_W4_LUT_IQ2, 1, false, false, true>(o, a, q, s, mn, M, K, N, kt >> 1);
}
extern "C" __global__ __launch_bounds__(128) void tllm_w4_iq2_g16_m16_at(float* o, const half* a, const uint4* q, const uint4* s, const uint4* mn, int M, int K, int N, int kt) {
    tllm_w4a16_marlin_v3<TLLM_W4_LUT_IQ2, 1, true, true, true>(o, a, q, s, mn, M, K, N, kt >> 1);
}
extern "C" __global__ __launch_bounds__(128) void tllm_w4_iq2_g16_m32(float* o, const half* a, const uint4* q, const uint4* s, const uint4* mn, int M, int K, int N, int kt) {
    tllm_w4a16_marlin_v3<TLLM_W4_LUT_IQ2, 2, false, false, true>(o, a, q, s, mn, M, K, N, kt >> 1);
}
extern "C" __global__ __launch_bounds__(128) void tllm_w4_iq2_g16_m32_at(float* o, const half* a, const uint4* q, const uint4* s, const uint4* mn, int M, int K, int N, int kt) {
    tllm_w4a16_marlin_v3<TLLM_W4_LUT_IQ2, 2, true, true, true>(o, a, q, s, mn, M, K, N, kt >> 1);
}
