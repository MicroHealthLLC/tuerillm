/*
 * Canonical `TLLM-W4` Grouped MoE W4A16 CUDA Kernel.
 *
 * Covers 10 of the 14 priority models (`Qwen4-35B`, `Inkling2-Small/Mini`, `NemoChonk-95B/422B`,
 * `Nemotron-Cascade`, `GLM-5.3-Flash`, `Ling-3.3-Flash`, `DeepSeek-V4.1-Flash`, `Hy4.1-Flash`)
 * using the EXACT SAME `TLLM-W4` `(q4, scales, mins)` bytes as dense layers — enabling zero-repack
 * desktop VRAM/RAM/NVMe expert streaming!
 *
 * Launch (`m = 1` fast path or grouped `(tok, slot)` pairs):
 *   blockDim = (128, 1, 1)  (4 warps split K)
 *   gridDim  = (ceil(N / 64), n_pairs, 1)
 * Each CTA computes one `(token, expert_slot)` pair directly from `expert_q4_ptrs[eid]`,
 * multiplying output by `topk_w[pair]` (or accumulating directly via `atomicAdd` when `accum=1`).
 */

#include <cuda_fp16.h>
#include <stdint.h>
#include "../common/w4_w8_spec.h"

__device__ __forceinline__ uint4 moe_ld_nc_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t moe_h2_bits(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ half2 moe_bits_h2(uint32_t u) { return *reinterpret_cast<const half2*>(&u); }

__device__ __forceinline__ void moe_mma_m16n8k16(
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

__device__ __forceinline__ uint32_t moe_load_lut(int lut_kind, int lane) {
    static constexpr float IQ3XXS_T[16] = {-62,-52,-44,-36,-28,-20,-12,-4, 4,12,20,28,36,44,52,62};
    static constexpr float IQ4NL_T[16]  = {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113};
    static constexpr float IQ2_T[16]    = {-43,-25,-8, 8,25,43, 0,0, 0,0,0,0, 0,0,0,0};
    static constexpr float MXFP4_T[16]  = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
    int idx = lane & 15;
    float v = 0.0f;
    if (lut_kind == TLLM_W4_LUT_IQ3XXS) v = IQ3XXS_T[idx];
    else if (lut_kind == TLLM_W4_LUT_IQ4NL) v = IQ4NL_T[idx];
    else if (lut_kind == TLLM_W4_LUT_IQ2) v = IQ2_T[idx];
    else if (lut_kind == TLLM_W4_LUT_MXFP4) v = MXFP4_T[idx];
    half h = __float2half_rn(v);
    return (uint32_t)(*reinterpret_cast<uint16_t*>(&h));
}

template <int LUT_KIND>
__device__ __forceinline__ void moe_deq_pair(uint32_t u, half sc, half mn, uint32_t lut_lane, half2& b0, half2& b1) {
    half2 s2 = __half2half2(sc);
    if constexpr (LUT_KIND == TLLM_W4_LUT_LINEAR_IQ3S) {
        const half2 off = __float2half2_rn(1039.0f);
        b0 = __hmul2(__hsub2(moe_bits_h2(((u & 0x000F000Fu) << 1) | 0x64006400u), off), s2);
        b1 = __hmul2(__hsub2(moe_bits_h2((((u >> 4) & 0x000F000Fu) << 1) | 0x64006400u), off), s2);
    } else if constexpr (LUT_KIND == TLLM_W4_LUT_LINEAR_Q4_0) {
        const half2 off = __float2half2_rn(1032.0f);
        b0 = __hmul2(__hsub2(moe_bits_h2((u & 0x000F000Fu) | 0x64006400u), off), s2);
        b1 = __hmul2(__hsub2(moe_bits_h2(((u >> 4) & 0x000F000Fu) | 0x64006400u), off), s2);
    } else if constexpr (LUT_KIND == TLLM_W4_LUT_LINEAR_AFF) {
        const half2 off = __float2half2_rn(1024.0f);
        half2 m2 = __half2half2(mn);
        b0 = __hfma2(__hsub2(moe_bits_h2((u & 0x000F000Fu) | 0x64006400u), off), s2, m2);
        b1 = __hfma2(__hsub2(moe_bits_h2(((u >> 4) & 0x000F000Fu) | 0x64006400u), off), s2, m2);
    } else {
        uint32_t h0 = __shfl_sync(0xFFFFFFFFu, lut_lane, (int)(u & 0xFu));
        uint32_t h1 = __shfl_sync(0xFFFFFFFFu, lut_lane, (int)((u >> 16) & 0xFu));
        b0 = __hmul2(moe_bits_h2(h0 | (h1 << 16)), s2);
        uint32_t h2 = __shfl_sync(0xFFFFFFFFu, lut_lane, (int)((u >> 4) & 0xFu));
        uint32_t h3 = __shfl_sync(0xFFFFFFFFu, lut_lane, (int)((u >> 20) & 0xFu));
        b1 = __hmul2(moe_bits_h2(h2 | (h3 << 16)), s2);
    }
}

/*
 * Fast 1-pair-per-CTA-row MoE `W4A16` (supports arbitrary `n_pairs = M * top_k`, `top_k` routing,
 * `a_row = pair / top_k` or `pair` when `x_per_pair != 0`, optional `atomicAdd` weighted sum into `y[tok, N]`).
 */
template <int LUT_KIND, bool ACCUM_OUT>
__device__ __forceinline__ void tllm_w4_moe_pair_impl(
    float* __restrict__ out,
    const half* __restrict__ A,          /* [M_in, K] fp16 */
    const uint64_t* __restrict__ q_ptrs, /* [n_experts] device ptrs to q4 */
    const uint64_t* __restrict__ s_ptrs, /* [n_experts] device ptrs to scales */
    const uint64_t* __restrict__ m_ptrs, /* optional [n_experts] device ptrs to mins */
    const uint32_t* __restrict__ eids,   /* [n_pairs] active expert id */
    const float* __restrict__ weights,   /* optional [n_pairs] router weight (or null for 1.0) */
    int K, int N_real, int top_k, int x_per_pair
) {
    const int nb   = blockIdx.x;
    const int pair = blockIdx.y;
    const uint32_t eid = eids[pair];
    const uint4* Q4 = reinterpret_cast<const uint4*>(q_ptrs[eid]);
    const uint4* S  = reinterpret_cast<const uint4*>(s_ptrs[eid]);
    const uint4* MN = (LUT_KIND == TLLM_W4_LUT_LINEAR_AFF && m_ptrs)
        ? reinterpret_cast<const uint4*>(m_ptrs[eid])
        : nullptr;
    if (!Q4 || !S) return; /* Cold expert not resident in VRAM — caller handles overflow via arena! */

    const int n_blks = (N_real + 63) >> 6;
    const int k_grps = K >> 5;
    const int n0     = nb << 6;
    const int a_row  = x_per_pair ? pair : (pair / top_k);
    const int o_row  = ACCUM_OUT ? (pair / top_k) : pair;
    const float rw   = weights ? weights[pair] : 1.0f;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int t    = lane & 3;

    float acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    uint32_t lut_lane = 0;
    if constexpr (LUT_KIND >= TLLM_W4_LUT_IQ3XXS) lut_lane = moe_load_lut(LUT_KIND, lane);

    const size_t q_step = (size_t)n_blks * 32;
    const size_t s_step = (size_t)n_blks * 8;
    const uint4* q_base = Q4 + nb * 32 + lane;
    const uint4* s_base = S  + nb * 8  + grp;
    const uint4* m_base = MN ? (MN + nb * 8 + grp) : nullptr;
    const half*  A_row  = A  + (size_t)a_row * K;

    for (int kg = warp; kg < k_grps; kg += 4) {
        size_t qoff = (size_t)(kg << 1) * q_step;
        uint4 q0 = moe_ld_nc_u4(q_base + qoff);
        uint4 q1 = moe_ld_nc_u4(q_base + qoff + q_step);
        uint4 sv = moe_ld_nc_u4(s_base + (size_t)kg * s_step);
        uint4 mv = {0,0,0,0};
        if constexpr (LUT_KIND == TLLM_W4_LUT_LINEAR_AFF) {
            if (m_base) mv = moe_ld_nc_u4(m_base + (size_t)kg * s_step);
        }
        const half* sc_h = reinterpret_cast<const half*>(&sv);
        const half* mn_h = reinterpret_cast<const half*>(&mv);
        #pragma unroll
        for (int half_k = 0; half_k < 2; ++half_k) {
            const uint4& qv = (half_k == 0) ? q0 : q1;
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            int c0 = (kg << 5) + half_k * 16 + t * 2;
            uint32_t a0 = 0, a2 = 0;
            if (grp == 0) {
                asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(a0) : "l"(A_row + c0));
                asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(a2) : "l"(A_row + c0 + 8));
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                half2 b0e, b1e, b0o, b1o;
                moe_deq_pair<LUT_KIND>(qw[p],      sc_h[2*p],   mn_h[2*p],   lut_lane, b0e, b1e);
                moe_deq_pair<LUT_KIND>(qw[p] >> 8, sc_h[2*p+1], mn_h[2*p+1], lut_lane, b0o, b1o);
                moe_mma_m16n8k16(acc[2*p][0], acc[2*p][1], acc[2*p][2], acc[2*p][3],
                                 a0, 0u, a2, 0u, moe_h2_bits(b0e), moe_h2_bits(b1e));
                moe_mma_m16n8k16(acc[2*p+1][0], acc[2*p+1][1], acc[2*p+1][2], acc[2*p+1][3],
                                 a0, 0u, a2, 0u, moe_h2_bits(b0o), moe_h2_bits(b1o));
            }
        }
    }

    __shared__ float sr[3 * 64]; /* Only row 0 needed! */
    if (warp > 0 && grp == 0) {
        float* wp = sr + (warp - 1) * 64;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c0 = j * 8 + t * 2;
            wp[c0]     = acc[j][0];
            wp[c0 + 1] = acc[j][1];
        }
    }
    __syncthreads();
    if (warp == 0 && grp == 0) {
        float* dst = out + (size_t)o_row * N_real;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c0 = j * 8 + t * 2;
            int col0 = n0 + c0;
            float s0 = acc[j][0] + sr[c0] + sr[64 + c0] + sr[128 + c0];
            float s1 = acc[j][1] + sr[c0 + 1] + sr[64 + c0 + 1] + sr[128 + c0 + 1];
            s0 *= rw;
            s1 *= rw;
            if constexpr (ACCUM_OUT) {
                if (col0 < N_real)     atomicAdd(&dst[col0],     s0);
                if (col0 + 1 < N_real) atomicAdd(&dst[col0 + 1], s1);
            } else {
                if (col0 < N_real)     dst[col0]     = s0;
                if (col0 + 1 < N_real) dst[col0 + 1] = s1;
            }
        }
    }
}

#define DEF_MOE_W4(NAME, LUT) \
    extern "C" __global__ __launch_bounds__(128) void NAME(float* o, const half* a, const uint64_t* q, const uint64_t* s, const uint64_t* m, const uint32_t* e, const float* w, int K, int N, int tk, int xpp) { \
        tllm_w4_moe_pair_impl<LUT, false>(o, a, q, s, m, e, w, K, N, tk, xpp); \
    } \
    extern "C" __global__ __launch_bounds__(128) void NAME##_acc(float* o, const half* a, const uint64_t* q, const uint64_t* s, const uint64_t* m, const uint32_t* e, const float* w, int K, int N, int tk, int xpp) { \
        tllm_w4_moe_pair_impl<LUT, true>(o, a, q, s, m, e, w, K, N, tk, xpp); \
    }

DEF_MOE_W4(tllm_w4_moe_aff,    TLLM_W4_LUT_LINEAR_AFF)
DEF_MOE_W4(tllm_w4_moe_q4_0,   TLLM_W4_LUT_LINEAR_Q4_0)
DEF_MOE_W4(tllm_w4_moe_mxfp4,  TLLM_W4_LUT_MXFP4)
DEF_MOE_W4(tllm_w4_moe_iq3s,   TLLM_W4_LUT_LINEAR_IQ3S)
DEF_MOE_W4(tllm_w4_moe_iq3xxs, TLLM_W4_LUT_IQ3XXS)
DEF_MOE_W4(tllm_w4_moe_iq4nl,  TLLM_W4_LUT_IQ4NL)

/*
 * Fast single-CTA counting-sort router for grouped `TLLM-W4` MoE (`n_experts <= 512`, `tile_m = 16`).
 * Emits `tiles[t] = (eid, beg, cnt, 0)` and `perm[beg..beg+cnt] = pair_idx`, plus `tmeta[0] = n_tiles`.
 * Launch: `grid = (1, 1, 1)`, `block = (256, 1, 1)`.
 */
extern "C" __global__ __launch_bounds__(256) void tllm_w4_moe_sort(
    uint32_t* __restrict__ perm,
    uint4* __restrict__ tiles,
    uint32_t* __restrict__ tmeta,
    const uint32_t* __restrict__ eids,
    int n_experts,
    int n_pairs,
    int tile_m
) {
    __shared__ uint32_t cnt[512];
    __shared__ uint32_t off[512];
    __shared__ uint32_t cur[512];
    __shared__ uint32_t t_off[512];

    const int tid = threadIdx.x;
    for (int e = tid; e < n_experts; e += 256) {
        cnt[e] = 0;
        cur[e] = 0;
    }
    __syncthreads();
    for (int p = tid; p < n_pairs; p += 256) {
        uint32_t e = eids[p];
        if ((int)e < n_experts) atomicAdd(&cnt[e], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t psum = 0, tsum = 0;
        for (int e = 0; e < n_experts; ++e) {
            uint32_t c = cnt[e];
            off[e] = psum;
            psum += c;
            t_off[e] = tsum;
            tsum += (c + (uint32_t)tile_m - 1u) / (uint32_t)tile_m;
        }
        tmeta[0] = tsum;
    }
    __syncthreads();
    for (int p = tid; p < n_pairs; p += 256) {
        uint32_t e = eids[p];
        if ((int)e < n_experts) {
            uint32_t pos = atomicAdd(&cur[e], 1u);
            perm[off[e] + pos] = (uint32_t)p;
        }
    }
    for (int e = tid; e < n_experts; e += 256) {
        uint32_t c = cnt[e];
        uint32_t beg = off[e];
        uint32_t tb = t_off[e];
        for (uint32_t i = 0; i < c; i += (uint32_t)tile_m) {
            uint32_t tc = min((uint32_t)tile_m, c - i);
            tiles[tb++] = make_uint4((uint32_t)e, beg + i, tc, 0u);
        }
    }
}

/*
 * Grouped-by-expert `BM=16, BN=64` Tensor-Core MoE `W4A16` kernel (zero-barrier K loop!).
 * Reads each active expert's `TLLM-W4` bytes ONCE per up-to-16 routed tokens!
 * Launch: `grid = (ceil(N/64), max_tiles, 1)`, `block = (128, 1, 1)`.
 */
template <int LUT_KIND, bool ACCUM_OUT>
__device__ __forceinline__ void tllm_w4_moe_grp_impl(
    float* __restrict__ out,
    const half* __restrict__ A,
    const uint4* __restrict__ tiles,
    const uint32_t* __restrict__ tmeta,
    const uint32_t* __restrict__ perm,
    const uint64_t* __restrict__ q_ptrs,
    const uint64_t* __restrict__ s_ptrs,
    const uint64_t* __restrict__ m_ptrs,
    const float* __restrict__ weights,
    int K, int N_real, int top_k, int x_per_pair
) {
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= tmeta[0]) return;
    const uint4 tile = tiles[tile_id];
    const uint32_t eid = tile.x;
    const uint32_t beg = tile.y;
    const int M_loc    = (int)tile.z;

    const uint4* Q4 = reinterpret_cast<const uint4*>(q_ptrs[eid]);
    const uint4* S  = reinterpret_cast<const uint4*>(s_ptrs[eid]);
    const uint4* MN = (LUT_KIND == TLLM_W4_LUT_LINEAR_AFF && m_ptrs)
        ? reinterpret_cast<const uint4*>(m_ptrs[eid])
        : nullptr;
    if (!Q4 || !S) return;

    const int nb     = blockIdx.x;
    const int n_blks = (N_real + 63) >> 6;
    const int k_grps = K >> 5;
    const int n0     = nb << 6;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int grp    = lane >> 2;
    const int t      = lane & 3;

    /* Pre-resolve the up-to-16 `(pair_id, a_row)` pointers into shared memory once per CTA. */
    __shared__ uint32_t sh_pair[16];
    __shared__ uint32_t sh_arow[16];
    if (threadIdx.x < 16) {
        int r = threadIdx.x;
        if (r < M_loc) {
            uint32_t pair = perm[beg + r];
            sh_pair[r] = pair;
            sh_arow[r] = x_per_pair ? pair : (pair / (uint32_t)top_k);
        } else {
            sh_pair[r] = 0u;
            sh_arow[r] = 0u;
        }
    }
    __syncthreads();

    float acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    uint32_t lut_lane = 0;
    if constexpr (LUT_KIND >= TLLM_W4_LUT_IQ3XXS) lut_lane = moe_load_lut(LUT_KIND, lane);

    const size_t q_step = (size_t)n_blks * 32;
    const size_t s_step = (size_t)n_blks * 8;
    const uint4* q_base = Q4 + nb * 32 + lane;
    const uint4* s_base = S  + nb * 8  + grp;
    const uint4* m_base = MN ? (MN + nb * 8 + grp) : nullptr;

    const half* a_r0 = (grp < M_loc)     ? (A + (size_t)sh_arow[grp] * K)     : nullptr;
    const half* a_r1 = (grp + 8 < M_loc) ? (A + (size_t)sh_arow[grp + 8] * K) : nullptr;

    auto issue_w = [&](int kg, uint4& q0, uint4& q1, uint4& sv, uint4& mv) {
        if (kg < k_grps) {
            size_t qoff = (size_t)(kg << 1) * q_step;
            q0 = moe_ld_nc_u4(q_base + qoff);
            q1 = moe_ld_nc_u4(q_base + qoff + q_step);
            sv = moe_ld_nc_u4(s_base + (size_t)kg * s_step);
            if constexpr (LUT_KIND == TLLM_W4_LUT_LINEAR_AFF) {
                if (m_base) mv = moe_ld_nc_u4(m_base + (size_t)kg * s_step);
            }
        }
    };

    int kg = warp;
    uint4 q0_c = {0,0,0,0}, q1_c = {0,0,0,0}, s_c = {0,0,0,0}, m_c = {0,0,0,0};
    issue_w(kg, q0_c, q1_c, s_c, m_c);

    for (; kg < k_grps; kg += 4) {
        uint4 q0_n = {0,0,0,0}, q1_n = {0,0,0,0}, s_n = {0,0,0,0}, m_n = {0,0,0,0};
        issue_w(kg + 4, q0_n, q1_n, s_n, m_n);
        const half* sc_h = reinterpret_cast<const half*>(&s_c);
        const half* mn_h = reinterpret_cast<const half*>(&m_c);
        const int k_base = kg << 5;

        #pragma unroll
        for (int half_k = 0; half_k < 2; ++half_k) {
            const uint4& qv = (half_k == 0) ? q0_c : q1_c;
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            int c0 = k_base + half_k * 16 + t * 2;
            uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (a_r0) {
                asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(a0) : "l"(a_r0 + c0));
                asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(a2) : "l"(a_r0 + c0 + 8));
            }
            if (a_r1) {
                asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(a1) : "l"(a_r1 + c0));
                asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(a3) : "l"(a_r1 + c0 + 8));
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                half2 b0e, b1e, b0o, b1o;
                moe_deq_pair<LUT_KIND>(qw[p],      sc_h[2*p],   mn_h[2*p],   lut_lane, b0e, b1e);
                moe_deq_pair<LUT_KIND>(qw[p] >> 8, sc_h[2*p+1], mn_h[2*p+1], lut_lane, b0o, b1o);
                moe_mma_m16n8k16(acc[2*p][0], acc[2*p][1], acc[2*p][2], acc[2*p][3],
                                 a0, a1, a2, a3, moe_h2_bits(b0e), moe_h2_bits(b1e));
                moe_mma_m16n8k16(acc[2*p+1][0], acc[2*p+1][1], acc[2*p+1][2], acc[2*p+1][3],
                                 a0, a1, a2, a3, moe_h2_bits(b0o), moe_h2_bits(b1o));
            }
        }
        q0_c = q0_n; q1_c = q1_n; s_c = s_n; m_c = m_n;
    }

    __shared__ float sr[3 * 1024];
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
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c0 = j * 8 + t * 2;
            int col0 = n0 + c0;
            float s0 = acc[j][0], s1 = acc[j][1], s2 = acc[j][2], s3 = acc[j][3];
            #pragma unroll
            for (int w = 0; w < 3; ++w) {
                float* wp = sr + w * 1024;
                s0 += wp[grp * 64 + c0];
                s1 += wp[grp * 64 + c0 + 1];
                s2 += wp[(grp + 8) * 64 + c0];
                s3 += wp[(grp + 8) * 64 + c0 + 1];
            }
            if (grp < M_loc) {
                uint32_t pair = sh_pair[grp];
                float rw = weights ? weights[pair] : 1.0f;
                size_t o_row = ACCUM_OUT ? (size_t)(pair / (uint32_t)top_k) : (size_t)pair;
                float* dst = out + o_row * N_real;
                if constexpr (ACCUM_OUT) {
                    if (col0 < N_real)     atomicAdd(&dst[col0],     s0 * rw);
                    if (col0 + 1 < N_real) atomicAdd(&dst[col0 + 1], s1 * rw);
                } else {
                    if (col0 < N_real)     dst[col0]     = s0 * rw;
                    if (col0 + 1 < N_real) dst[col0 + 1] = s1 * rw;
                }
            }
            if (grp + 8 < M_loc) {
                uint32_t pair = sh_pair[grp + 8];
                float rw = weights ? weights[pair] : 1.0f;
                size_t o_row = ACCUM_OUT ? (size_t)(pair / (uint32_t)top_k) : (size_t)pair;
                float* dst = out + o_row * N_real;
                if constexpr (ACCUM_OUT) {
                    if (col0 < N_real)     atomicAdd(&dst[col0],     s2 * rw);
                    if (col0 + 1 < N_real) atomicAdd(&dst[col0 + 1], s3 * rw);
                } else {
                    if (col0 < N_real)     dst[col0]     = s2 * rw;
                    if (col0 + 1 < N_real) dst[col0 + 1] = s3 * rw;
                }
            }
        }
    }
}

#define DEF_MOE_GRP_W4(NAME, LUT) \
    extern "C" __global__ __launch_bounds__(128) void NAME(float* o, const half* a, const uint4* ti, const uint32_t* tm, const uint32_t* pm, const uint64_t* q, const uint64_t* s, const uint64_t* m, const float* w, int K, int N, int tk, int xpp) { \
        tllm_w4_moe_grp_impl<LUT, false>(o, a, ti, tm, pm, q, s, m, w, K, N, tk, xpp); \
    } \
    extern "C" __global__ __launch_bounds__(128) void NAME##_acc(float* o, const half* a, const uint4* ti, const uint32_t* tm, const uint32_t* pm, const uint64_t* q, const uint64_t* s, const uint64_t* m, const float* w, int K, int N, int tk, int xpp) { \
        tllm_w4_moe_grp_impl<LUT, true>(o, a, ti, tm, pm, q, s, m, w, K, N, tk, xpp); \
    }

DEF_MOE_GRP_W4(tllm_w4_moe_grp_aff,    TLLM_W4_LUT_LINEAR_AFF)
DEF_MOE_GRP_W4(tllm_w4_moe_grp_q4_0,   TLLM_W4_LUT_LINEAR_Q4_0)
DEF_MOE_GRP_W4(tllm_w4_moe_grp_mxfp4,  TLLM_W4_LUT_MXFP4)
DEF_MOE_GRP_W4(tllm_w4_moe_grp_iq3s,   TLLM_W4_LUT_LINEAR_IQ3S)
DEF_MOE_GRP_W4(tllm_w4_moe_grp_iq3xxs, TLLM_W4_LUT_IQ3XXS)
DEF_MOE_GRP_W4(tllm_w4_moe_grp_iq4nl,  TLLM_W4_LUT_IQ4NL)
