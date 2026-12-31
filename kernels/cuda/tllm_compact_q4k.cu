/*
 * TLLM-Compact-U8 Q4_K (v3): 1.028x VRAM (148 B / 256 wt), 3.25 LDG.128s, occ=6 (50% occ)!
 *
 * Layout:
 *   `q4`  : `[K/16,  N_pad/64, 32]` uint4  (exact Marlin nibble layout, 128 B / 256 wt)
 *   `sm8` : `[K/32,  N_pad/64,  8]` uint4  (low 8B = s_u8[8], high 8B = m_u8[8] for 8 n8 rows;
 *                                            ONE LDG.128 loads BOTH scales AND mins! 16 B / 256 wt)
 *   `ddm` : `[K/256, N_pad/64, 16]` uint4  ([0..7] = d_f16[8], [8..15] = dmin_f16[8] per grp;
 *                                            amortized 8x across the 8 32-K groups! 4 B / 256 wt)
 * Total = `148 B / 256 wt` (`1.028x` raw GGUF `Q4_K`, saving `1.25 GB` on 30B vs TLLM-W4!).
 */

#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ uint4 cu_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 cu_ld_ca_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t cu_h2_bits(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ half2 cu_bits_h2(uint32_t u) { return *reinterpret_cast<const half2*>(&u); }

__device__ __forceinline__ void cu_mma_m16n8k16(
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

__device__ __forceinline__ half cu_u8_to_h(uint32_t x) {
    return __hsub(__ushort_as_half((uint16_t)((x & 0x3Fu) | 0x6400u)), __float2half_rn(1024.0f));
}

/* Repack raw GGUF Q4_K -> TLLM-Compact-U8 (`q4`, `sm8`, `ddm`). */
extern "C" __global__ void tllm_repack_q4_k_cu8(
    uint4* __restrict__ out_q4,
    uint4* __restrict__ out_sm8,
    uint4* __restrict__ out_ddm,
    const uint8_t* __restrict__ src,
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
    const size_t row_bytes = (size_t)(K >> 8) * 144;

    auto ldq = [&](int row, int col) -> uint32_t {
        if (row >= N_real || col >= K) return 0u;
        int sb = col >> 8;
        int r  = col & 255;
        int ib = r >> 5;
        int j  = r & 31;
        const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 144 + 16 + (ib >> 1) * 32;
        uint8_t b = sp[j];
        return ((ib & 1) == 0) ? (b & 0xFu) : (b >> 4);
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
        int kg = ks >> 1;
        int sb = kg >> 3;
        int ib = kg & 7;
        uint8_t sb_arr[8], mb_arr[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = n0 + j * 8 + grp;
            if (row >= N_real) {
                sb_arr[j] = 0;
                mb_arr[j] = 0;
            } else {
                const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 144 + 4;
                if (ib < 4) {
                    sb_arr[j] = sp[ib] & 63u;
                    mb_arr[j] = sp[ib + 4] & 63u;
                } else {
                    sb_arr[j] = (sp[ib + 4] & 0xFu) | ((sp[ib - 4] >> 6) << 4);
                    mb_arr[j] = (sp[ib + 4] >> 4)   | ((sp[ib] >> 6) << 4);
                }
            }
        }
        out_sm8[((size_t)kg * n_blks + nb) * 8 + grp] = make_uint4(
            *reinterpret_cast<uint32_t*>(&sb_arr[0]),
            *reinterpret_cast<uint32_t*>(&sb_arr[4]),
            *reinterpret_cast<uint32_t*>(&mb_arr[0]),
            *reinterpret_cast<uint32_t*>(&mb_arr[4])
        );
        if (ib == 0) {
            half dh[8], dmh[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = n0 + j * 8 + grp;
                if (row >= N_real) {
                    dh[j]  = __float2half(0.0f);
                    dmh[j] = __float2half(0.0f);
                } else {
                    const uint8_t* sp = src + (size_t)row * row_bytes + (size_t)sb * 144;
                    uint16_t d0 = (uint16_t)sp[0] | ((uint16_t)sp[1] << 8);
                    uint16_t m0 = (uint16_t)sp[2] | ((uint16_t)sp[3] << 8);
                    dh[j]  = *reinterpret_cast<const half*>(&d0);
                    dmh[j] = __hneg(*reinterpret_cast<const half*>(&m0));
                }
            }
            uint4* dst = out_ddm + ((size_t)sb * n_blks + nb) * 16;
            dst[grp]     = *reinterpret_cast<uint4*>(dh);
            dst[grp + 8] = *reinterpret_cast<uint4*>(dmh);
        }
    }
}

template <int MT, bool ATOMIC_SK>
__device__ __forceinline__ void tllm_cu8_q4k_impl(
    float* __restrict__ out,
    const half* __restrict__ A,
    const uint4* __restrict__ Q4,
    const uint4* __restrict__ SM8,
    const uint4* __restrict__ DDM,
    int M, int K, int N_real, int k_groups_per_split
) {
    const int nb = blockIdx.x;
    const int sp = blockIdx.y;
    const int m0 = blockIdx.z * (MT * 16);
    if (m0 >= M) return;
    const int M_loc  = min(M - m0, MT * 16);
    const int n_blks = (N_real + 63) >> 6;
    const int k_grps = K >> 5;
    const int n0     = nb << 6;

    const int g_beg = sp * k_groups_per_split;
    const int g_end = min(g_beg + k_groups_per_split, k_grps);
    if (g_beg >= g_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int t    = lane & 3;

    float acc[MT][8][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[mt][j][0] = acc[mt][j][1] = acc[mt][j][2] = acc[mt][j][3] = 0.0f;

    const size_t q_step = (size_t)n_blks * 32;
    const size_t s_step = (size_t)n_blks * 8;
    const size_t d_step = (size_t)n_blks * 16;
    const uint4* q_base = Q4  + nb * 32 + lane;
    const uint4* s_base = SM8 + nb * 8  + grp;
    const uint4* d_base = DDM + nb * 16 + grp;
    const half*  A_base = A   + (size_t)m0 * K;
    const half2  off = __float2half2_rn(1024.0f);

    auto ld_a2 = [&](int r, int c) -> uint32_t {
        if (r >= M_loc) return 0u;
        uint32_t v;
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(A_base + (size_t)r * K + c));
        return v;
    };

    auto issue_w = [&](int kg, uint4& q0, uint4& q1, uint4& smv) {
        if (kg < g_end) {
            size_t qoff = (size_t)(kg << 1) * q_step;
            q0  = cu_ld_cs_u4(q_base + qoff);
            q1  = cu_ld_cs_u4(q_base + qoff + q_step);
            smv = cu_ld_cs_u4(s_base + (size_t)kg * s_step);
        }
    };

    int kg = g_beg + warp;
    uint4 q0_c = {0,0,0,0}, q1_c = {0,0,0,0}, sm_c = {0,0,0,0};
    issue_w(kg, q0_c, q1_c, sm_c);

    for (; kg < g_end; kg += 4) {
        uint4 q0_n = {0,0,0,0}, q1_n = {0,0,0,0}, sm_n = {0,0,0,0};
        issue_w(kg + 4, q0_n, q1_n, sm_n);

        const uint4* dp = d_base + (size_t)(kg >> 3) * d_step;
        uint4 dv = cu_ld_ca_u4(dp);
        uint4 mv = cu_ld_ca_u4(dp + 8);
        const half* dh  = reinterpret_cast<const half*>(&dv);
        const half* dmh = reinterpret_cast<const half*>(&mv);
        const uint32_t sw[4] = {sm_c.x, sm_c.y, sm_c.z, sm_c.w};
        half sc_h[8], mn_h[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            sc_h[p]     = __hmul(dh[p],     cu_u8_to_h(sw[0] >> (8 * p)));
            sc_h[p + 4] = __hmul(dh[p + 4], cu_u8_to_h(sw[1] >> (8 * p)));
            mn_h[p]     = __hmul(dmh[p],     cu_u8_to_h(sw[2] >> (8 * p)));
            mn_h[p + 4] = __hmul(dmh[p + 4], cu_u8_to_h(sw[3] >> (8 * p)));
        }

        const int k_base = kg << 5;
        #pragma unroll
        for (int half_k = 0; half_k < 2; ++half_k) {
            const uint4& qv = (half_k == 0) ? q0_c : q1_c;
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            const int c0 = k_base + half_k * 16 + t * 2;
            uint32_t af[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r0 = mt * 16 + grp;
                af[mt][0] = ld_a2(r0, c0);
                af[mt][1] = ld_a2(r0 + 8, c0);
                af[mt][2] = ld_a2(r0, c0 + 8);
                af[mt][3] = ld_a2(r0 + 8, c0 + 8);
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t ue = qw[p];
                uint32_t uo = ue >> 8;
                half2 se = __half2half2(sc_h[2 * p]);
                half2 me = __half2half2(mn_h[2 * p]);
                half2 so = __half2half2(sc_h[2 * p + 1]);
                half2 mo = __half2half2(mn_h[2 * p + 1]);
                uint32_t be0 = cu_h2_bits(__hfma2(__hsub2(cu_bits_h2((ue & 0x000F000Fu) | 0x64006400u), off), se, me));
                uint32_t be1 = cu_h2_bits(__hfma2(__hsub2(cu_bits_h2(((ue >> 4) & 0x000F000Fu) | 0x64006400u), off), se, me));
                uint32_t bo0 = cu_h2_bits(__hfma2(__hsub2(cu_bits_h2((uo & 0x000F000Fu) | 0x64006400u), off), so, mo));
                uint32_t bo1 = cu_h2_bits(__hfma2(__hsub2(cu_bits_h2(((uo >> 4) & 0x000F000Fu) | 0x64006400u), off), so, mo));
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    cu_mma_m16n8k16(acc[mt][2 * p][0], acc[mt][2 * p][1], acc[mt][2 * p][2], acc[mt][2 * p][3],
                                    af[mt][0], af[mt][1], af[mt][2], af[mt][3], be0, be1);
                    cu_mma_m16n8k16(acc[mt][2 * p + 1][0], acc[mt][2 * p + 1][1], acc[mt][2 * p + 1][2], acc[mt][2 * p + 1][3],
                                    af[mt][0], af[mt][1], af[mt][2], af[mt][3], bo0, bo1);
                }
            }
        }
        q0_c = q0_n; q1_c = q1_n; sm_c = sm_n;
    }

    extern __shared__ float sr[];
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
                    if (rm0 < M && col0 < N_real)     atomicAdd(&out[(size_t)rm0 * N_real + col0],     s0);
                    if (rm0 < M && col0 + 1 < N_real) atomicAdd(&out[(size_t)rm0 * N_real + col0 + 1], s1);
                    if (rm1 < M && col0 < N_real)     atomicAdd(&out[(size_t)rm1 * N_real + col0],     s2);
                    if (rm1 < M && col0 + 1 < N_real) atomicAdd(&out[(size_t)rm1 * N_real + col0 + 1], s3);
                } else {
                    if (rm0 < M && col0 < N_real)     out[(size_t)rm0 * N_real + col0]     = s0;
                    if (rm0 < M && col0 + 1 < N_real) out[(size_t)rm0 * N_real + col0 + 1] = s1;
                    if (rm1 < M && col0 < N_real)     out[(size_t)rm1 * N_real + col0]     = s2;
                    if (rm1 < M && col0 + 1 < N_real) out[(size_t)rm1 * N_real + col0 + 1] = s3;
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128, 5) void tllm_cu8_q4k_m16(float* o, const half* a, const uint4* q, const uint4* sm, const uint4* dd, int M, int K, int N, int kg) {
    tllm_cu8_q4k_impl<1, false>(o, a, q, sm, dd, M, K, N, kg);
}
extern "C" __global__ __launch_bounds__(128, 5) void tllm_cu8_q4k_m16_at(float* o, const half* a, const uint4* q, const uint4* sm, const uint4* dd, int M, int K, int N, int kg) {
    tllm_cu8_q4k_impl<1, true>(o, a, q, sm, dd, M, K, N, kg);
}
extern "C" __global__ __launch_bounds__(128) void tllm_cu8_q4k_m32(float* o, const half* a, const uint4* q, const uint4* sm, const uint4* dd, int M, int K, int N, int kg) {
    tllm_cu8_q4k_impl<2, false>(o, a, q, sm, dd, M, K, N, kg);
}
extern "C" __global__ __launch_bounds__(128) void tllm_cu8_q4k_m32_at(float* o, const half* a, const uint4* q, const uint4* sm, const uint4* dd, int M, int K, int N, int kg) {
    tllm_cu8_q4k_impl<2, true>(o, a, q, sm, dd, M, K, N, kg);
}
