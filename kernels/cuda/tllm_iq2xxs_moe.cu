/*
 * Native 66 B / 256 IQ2_XXS MoE kernels (`m1`, `m1x2`, `grp`, plus `_acc` variants).
 *
 * Reads raw GGUF IQ2_XXS expert blobs directly in VRAM (no repack to 106 B / 256 Iq2XxsQ4):
 *   - 1.606x less DRAM traffic and 37.7% less expert VRAM for Hy4.1-Flash & Ling-3.2-air.
 *   - Uses `IQ2XXS_GRID[512]` (2048 B) staged once into shared memory (never read `__constant__`
 *     inside the inner loop).
 *   - Early-exits on foreign/cold EP experts (`if (!blob) return;`).
 *   - Reads `ActQ8` (`{f32 d, i32 sum_q, i8 qs[32]}`, 40 B/blk) directly.
 *   - `grp` reuses `tllm_i8_moe_sort` (`tiles`, `tmeta`, `perm`) with double-buffered
 *     `cp.async.cg.16` (16 B rounded down by `mis = addr & 15`, `SLOT = 80 B`).
 */

#include <cuda_fp16.h>
#include <stdint.h>
#include "../common/iq_grids.h"

extern __shared__ __align__(16) uint8_t iq2_smem[];

__device__ __forceinline__ uint32_t ld_u32_2a(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)h[0] | ((uint32_t)h[1] << 16);
}

__device__ __forceinline__ uint32_t lds32_2a(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)h[0] | ((uint32_t)h[1] << 16);
}

__device__ __forceinline__ uint32_t ksign_nib(uint32_t x) {
    uint32_t v = x & 0x7Fu;
    return v | (((uint32_t)__popc(v) & 1u) << 7);
}

__device__ __forceinline__ uint32_t signed4(uint32_t g, uint32_t s4) {
    uint32_t m = ((s4 * 0x00204081u) & 0x01010101u) * 0xFFu;
    return __vsub4(g ^ m, m);
}

__device__ __forceinline__ int32_t dp4a_s8s8(uint32_t ws, uint32_t as, int32_t c) {
    int32_t d;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(ws), "r"(as), "r"(c));
    return d;
}

__device__ __forceinline__ void mma_k32_s8s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void shfl_pair(float v, int t, float& v0, float& v1) {
    v0 = __shfl_sync(0xFFFFFFFFu, v, ((t * 2) << 2) | t);
    v1 = __shfl_sync(0xFFFFFFFFu, v, ((t * 2 + 1) << 2) | t);
}

__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

template <int THREADS>
__device__ __forceinline__ void load_sgrid(uint32_t* s_grid) {
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += THREADS) {
        s_grid[i] = IQ2XXS_GRID[i];
    }
}

/* ============================================================================================
 * Native IQ2_XXS Zero-Sort M=1 dp4a kernels:
 *   - `m1`:   WARPS=8, COLS_CTA=32, block=256, smem=2048 B
 *   - `m1x2`: WARPS=4, COLS_CTA=16, block=128, smem=2048 B
 * 8 lanes/row (`ib = lane & 7`), 4 rows/warp (`r_in_w = lane >> 3`).
 * Coalesced 64 B transaction across bytes 2..65 of each 66 B block.
 * ============================================================================================ */
template <int WARPS, bool ACCUM_OUT>
__device__ __forceinline__ void iq2xxs_m1_impl(
    float* __restrict__ out,
    const uint8_t* __restrict__ act,
    const uint32_t* __restrict__ eids,
    const uint64_t* __restrict__ ptrs,
    const float* __restrict__ weights,
    int K, int N_real, int x_per_pair
) {
    constexpr int THREADS = WARPS * 32;
    constexpr int COLS_CTA = WARPS * 4;

    const int slot = blockIdx.y;
    const uint32_t eid = eids[slot];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(ptrs[eid]);
    if (!blob) return;

    uint32_t* s_grid = reinterpret_cast<uint32_t*>(iq2_smem);
    load_sgrid<THREADS>(s_grid);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ib = lane & 7;
    const int r_in_w = lane >> 3;
    const int row = (int)blockIdx.x * COLS_CTA + warp * 4 + r_in_w;
    const bool valid = (row < N_real);

    const int n_sb = K >> 8;
    const size_t row_bytes = (size_t)n_sb * 66;
    const int k_blks = K >> 5;
    const uint8_t* act_row = act + (x_per_pair ? ((size_t)slot * (size_t)k_blks * 40) : 0);
    const uint8_t* rp = valid ? (blob + (size_t)row * row_bytes) : nullptr;

    float acc = 0.0f;
    if (valid) {
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = rp + (size_t)sb * 66;
            const uint16_t d_u16 = *reinterpret_cast<const uint16_t*>(blk);
            const float d_sb = __half2float(*reinterpret_cast<const half*>(&d_u16)) * 0.125f;
            const uint8_t* bp = blk + 2 + (ib << 3);
            const uint32_t q2 = ld_u32_2a(bp);
            const uint32_t aux = ld_u32_2a(bp + 4);
            const uint8_t* abp = act_row + (size_t)((sb << 3) + ib) * 40;
            const float da = __ldg(reinterpret_cast<const float*>(abp));
            const uint32_t* ap = reinterpret_cast<const uint32_t*>(abp + 8);
            int32_t isum = 0;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gi = (q2 >> (l << 3)) & 0xFFu;
                const uint32_t s8 = ksign_nib(aux >> (l * 7));
                const uint32_t g0 = s_grid[gi * 2];
                const uint32_t g1 = s_grid[gi * 2 + 1];
                const uint32_t w0 = signed4(g0, s8 & 0xFu);
                const uint32_t w1 = signed4(g1, s8 >> 4);
                isum = dp4a_s8s8(w0, __ldg(ap + l * 2), isum);
                isum = dp4a_s8s8(w1, __ldg(ap + l * 2 + 1), isum);
            }
            const float sc_f = float(1u + 2u * (aux >> 28));
            acc = fmaf(float(isum), d_sb * da * sc_f, acc);
        }
    }

    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);

    if (valid && ib == 0) {
        const float rw = weights ? weights[slot] : 1.0f;
        const float val = acc * rw;
        if constexpr (ACCUM_OUT) {
            atomicAdd(&out[row], val);
        } else {
            out[(size_t)slot * N_real + row] = val;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void tllm_iq2xxs_moe_m1(
    float* out, const uint8_t* act, const uint32_t* eids,
    const uint64_t* ptrs, const float* weights, int K, int N_real, int xpp
) {
    iq2xxs_m1_impl<8, false>(out, act, eids, ptrs, weights, K, N_real, xpp);
}

extern "C" __global__ __launch_bounds__(256) void tllm_iq2xxs_moe_m1_acc(
    float* out, const uint8_t* act, const uint32_t* eids,
    const uint64_t* ptrs, const float* weights, int K, int N_real, int xpp
) {
    iq2xxs_m1_impl<8, true>(out, act, eids, ptrs, weights, K, N_real, xpp);
}

extern "C" __global__ __launch_bounds__(128) void tllm_iq2xxs_moe_m1x2(
    float* out, const uint8_t* act, const uint32_t* eids,
    const uint64_t* ptrs, const float* weights, int K, int N_real, int xpp
) {
    iq2xxs_m1_impl<4, false>(out, act, eids, ptrs, weights, K, N_real, xpp);
}

extern "C" __global__ __launch_bounds__(128) void tllm_iq2xxs_moe_m1x2_acc(
    float* out, const uint8_t* act, const uint32_t* eids,
    const uint64_t* ptrs, const float* weights, int K, int N_real, int xpp
) {
    iq2xxs_m1_impl<4, true>(out, act, eids, ptrs, weights, K, N_real, xpp);
}

/* ============================================================================================
 * Native IQ2_XXS Grouped-by-Expert Tensor-Core MoE kernel:
 *   - BM=16, BN=64, block=128 (4 warps), smem=12288 B:
 *       [0..2048)     s_grid[512]
 *       [2048..7168)  double-buffer stage 0 (64 rows x 80 B slot)
 *       [7168..12288) double-buffer stage 1 (64 rows x 80 B slot)
 *     Epilogue reuses all 12288 B as `float sr[3][16][64]`.
 *   - Reuses `tllm_i8_moe_sort` (`tiles`, `tmeta`, `perm`).
 *   - Double-buffered `cp.async.cg.16` (5 x 16 B per row, rounded down by `mis = addr & 15`).
 * ============================================================================================ */
__device__ __forceinline__ void ld_act_rows_iq2(
    const uint8_t* __restrict__ act, const uint32_t* __restrict__ perm,
    int tile_off, int tile_cnt, int k_blks, int kg, int grp, int t, int top_k, int x_per_pair,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, float& da0, float& da1
) {
    if (grp < tile_cnt) {
        int pair = (int)perm[tile_off + grp];
        int ar = x_per_pair ? pair : (pair / top_k);
        const uint8_t* bp = act + ((size_t)ar * k_blks + kg) * 40;
        da0 = *reinterpret_cast<const float*>(bp);
        a0  = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        a2  = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
    } else {
        da0 = 0.0f; a0 = 0u; a2 = 0u;
    }
    if (grp + 8 < tile_cnt) {
        int pair = (int)perm[tile_off + grp + 8];
        int ar = x_per_pair ? pair : (pair / top_k);
        const uint8_t* bp = act + ((size_t)ar * k_blks + kg) * 40;
        da1 = *reinterpret_cast<const float*>(bp);
        a1  = *reinterpret_cast<const uint32_t*>(bp + 8 + t * 4);
        a3  = *reinterpret_cast<const uint32_t*>(bp + 24 + t * 4);
    } else {
        da1 = 0.0f; a1 = 0u; a3 = 0u;
    }
}

__device__ __forceinline__ void prefetch_sb_iq2(
    uint8_t* s_buf, const uint8_t* __restrict__ blob, size_t row_bytes,
    int n0, int N_real, int sb, int tid
) {
    const size_t sb_off = (size_t)sb * 66;
    const int c4 = tid & 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = (p << 5) + (tid >> 2);
        const int col = n0 + r;
        if (col < N_real) {
            const uint8_t* ra = blob + (size_t)col * row_bytes + sb_off;
            const uintptr_t mis = (uintptr_t)ra & 15u;
            cp_async_16(s_buf + r * 80 + (c4 << 4), (ra - mis) + (c4 << 4));
        }
    }
    if (tid < 64) {
        const int col = n0 + tid;
        if (col < N_real) {
            const uint8_t* ra = blob + (size_t)col * row_bytes + sb_off;
            const uintptr_t mis = (uintptr_t)ra & 15u;
            cp_async_16(s_buf + tid * 80 + 64, (ra - mis) + 64);
        }
    }
}

template <bool ACCUM_OUT>
__device__ __forceinline__ void iq2xxs_grp_impl(
    float* __restrict__ out,
    const uint8_t* __restrict__ act,
    const uint4* __restrict__ tiles,
    const uint32_t* __restrict__ tmeta,
    const uint32_t* __restrict__ perm,
    const uint64_t* __restrict__ ptrs,
    const float* __restrict__ weights,
    int K, int N_real, int top_k, int x_per_pair
) {
    const int tid_tile = blockIdx.y;
    if (tid_tile >= (int)tmeta[0]) return;
    const uint4 tinfo = tiles[tid_tile];
    const uint32_t eid = tinfo.x;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(ptrs[eid]);
    if (!blob) return;

    const int n_sb = K >> 8;
    if (n_sb <= 0) return;

    const int t_off = (int)tinfo.y;
    const int t_cnt = (int)tinfo.z;
    const int n0 = (int)blockIdx.x << 6;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;
    const int k_blks = K >> 5;
    const size_t row_bytes = (size_t)n_sb * 66;

    uint32_t* s_grid = reinterpret_cast<uint32_t*>(iq2_smem);
    uint8_t* s_buf0 = iq2_smem + 2048;
    uint8_t* s_buf1 = iq2_smem + 2048 + 64 * 80;

    load_sgrid<128>(s_grid);

    int buf = 0;
    prefetch_sb_iq2(s_buf0, blob, row_bytes, n0, N_real, 0, tid);
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    float acc[8][4] = {};

    const int l0 = t >> 1;
    const int l1 = l0 + 2;
    const int hi = t & 1;

    for (int sb = 0; sb < n_sb; ++sb) {
        const int nxt = buf ^ 1;
        if (sb + 1 < n_sb) {
            prefetch_sb_iq2(nxt ? s_buf1 : s_buf0, blob, row_bytes, n0, N_real, sb + 1, tid);
            cp_async_commit();
        }
        const uint8_t* cur = buf ? s_buf1 : s_buf0;
        const size_t sb_off = (size_t)sb * 66;

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int ib = warp + (it << 2);
            const int kg = (sb << 3) + ib;
            uint32_t a0, a1, a2, a3;
            float da0, da1;
            ld_act_rows_iq2(act, perm, t_off, t_cnt, k_blks, kg, grp, t, top_k, x_per_pair, a0, a1, a2, a3, da0, da1);

            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = (j << 3) + grp;
                const int col = n0 + r;
                float wsc = 0.0f;
                uint32_t b0 = 0u, b1 = 0u;
                if (col < N_real) {
                    const uintptr_t mis = (uintptr_t)(blob + (size_t)col * row_bytes + sb_off) & 15u;
                    const uint8_t* blk = cur + r * 80 + mis;
                    const uint16_t d_u16 = *reinterpret_cast<const uint16_t*>(blk);
                    const float d_sb = __half2float(*reinterpret_cast<const half*>(&d_u16)) * 0.125f;
                    const uint8_t* bp = blk + 2 + (ib << 3);
                    const uint32_t q2 = lds32_2a(bp);
                    const uint32_t aux = lds32_2a(bp + 4);
                    const uint32_t gi0 = (q2 >> (l0 << 3)) & 0xFFu;
                    const uint32_t gi1 = (q2 >> (l1 << 3)) & 0xFFu;
                    const uint32_t s4_0 = (ksign_nib(aux >> (l0 * 7)) >> (hi << 2)) & 0xFu;
                    const uint32_t s4_1 = (ksign_nib(aux >> (l1 * 7)) >> (hi << 2)) & 0xFu;
                    b0 = signed4(s_grid[gi0 * 2 + hi], s4_0);
                    b1 = signed4(s_grid[gi1 * 2 + hi], s4_1);
                    wsc = d_sb * float(1u + 2u * (aux >> 28));
                }
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_k32_s8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                float sw0, sw1;
                shfl_pair(wsc, t, sw0, sw1);
                acc[j][0] = fmaf(float(d0), da0 * sw0, acc[j][0]);
                acc[j][1] = fmaf(float(d1), da0 * sw1, acc[j][1]);
                acc[j][2] = fmaf(float(d2), da1 * sw0, acc[j][2]);
                acc[j][3] = fmaf(float(d3), da1 * sw1, acc[j][3]);
            }
        }
        if (sb + 1 < n_sb) {
            cp_async_wait_all();
        }
        __syncthreads();
        buf = nxt;
    }

    /* Reuse entire 12288 B smem (2048 + 2*64*80) as float sr[3][16][64]. */
    float* sr = reinterpret_cast<float*>(iq2_smem);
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
        auto emit = [&](int r_loc, int c0, float v0, float v1) {
            if (r_loc >= t_cnt) return;
            int pair = (int)perm[t_off + r_loc];
            int orow = ACCUM_OUT ? (pair / top_k) : pair;
            float rw = weights ? weights[pair] : 1.0f;
            int col0 = n0 + c0;
            if constexpr (ACCUM_OUT) {
                if (col0 < N_real)     atomicAdd(&out[(size_t)orow * N_real + col0],     v0 * rw);
                if (col0 + 1 < N_real) atomicAdd(&out[(size_t)orow * N_real + col0 + 1], v1 * rw);
            } else {
                if (col0 < N_real)     out[(size_t)orow * N_real + col0]     = v0 * rw;
                if (col0 + 1 < N_real) out[(size_t)orow * N_real + col0 + 1] = v1 * rw;
            }
        };
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c0 = j * 8 + t * 2;
            float s0 = acc[j][0], s1 = acc[j][1], s2 = acc[j][2], s3 = acc[j][3];
            #pragma unroll
            for (int w = 0; w < 3; ++w) {
                float* wp = sr + w * 1024;
                s0 += wp[grp * 64 + c0];
                s1 += wp[grp * 64 + c0 + 1];
                s2 += wp[(grp + 8) * 64 + c0];
                s3 += wp[(grp + 8) * 64 + c0 + 1];
            }
            emit(grp,     c0, s0, s1);
            emit(grp + 8, c0, s2, s3);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void tllm_iq2xxs_moe_grp(
    float* out, const uint8_t* act, const uint4* tiles, const uint32_t* tmeta,
    const uint32_t* perm, const uint64_t* ptrs, const float* weights,
    int K, int N_real, int top_k, int xpp
) {
    iq2xxs_grp_impl<false>(out, act, tiles, tmeta, perm, ptrs, weights, K, N_real, top_k, xpp);
}

extern "C" __global__ __launch_bounds__(128) void tllm_iq2xxs_moe_grp_acc(
    float* out, const uint8_t* act, const uint4* tiles, const uint32_t* tmeta,
    const uint32_t* perm, const uint64_t* ptrs, const float* weights,
    int K, int N_real, int top_k, int xpp
) {
    iq2xxs_grp_impl<true>(out, act, tiles, tmeta, perm, ptrs, weights, K, N_real, top_k, xpp);
}
