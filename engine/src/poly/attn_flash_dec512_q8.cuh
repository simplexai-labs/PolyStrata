#pragma once
// src/poly/attn_flash_dec512_q8.cuh - CUDA SM80+ Split-K alternating-pipeline cp.async
// raw int8+scale Q8_0 Flash-Decode for head_dim == 512, G == 8 (Gemma 4 global layers).
//
// Included ONLY inside src/poly/kernels.cu on CUDA builds.
// Architecture:
//   - rows <= 2 (MTP draft / T=1): 8 warps (256 thr), 64 dims/warp, 43.5 KiB static SMEM,
//     ~128 regs (2 CTAs/SM) -> ~190-201 GB/s on RTX 4070 Laptop.
//   - rows 3..4 (QGROUPS=2) and rows 5..6 (QGROUPS=3, MTP-4 verify): QGROUPS x 4 D-slices
//     (8 or 12 warps = 256 or 384 thr). ALL query tokens run IN PARALLEL across warps with
//     ZERO QTILES loop, only 4-way s_red reduction (1 barrier per 16 keys), shared kv_h[4][16][136]
//     (17 KiB), total static SMEM <= 47.0 KiB (fits default 48 KiB without opt-in!), zero spills!
//   - Full FP32 MMA accumulation (mma.m16n8k16.f32.f16.f16.f32) — 8x higher accuracy than Q8-query dp4a.

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "attn_flash_dec512_q8.hpp"
#include "poly_env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::poly::attn_flash_dec512_q8 {
namespace detail {

constexpr int kWarp = 32;
constexpr int kDim = 512;
constexpr int kKeys = 16;
constexpr int kPartStride = kDim + 2;  // 512 outputs + m + l
constexpr int kMaxSplits = 256;
constexpr int kMaxDevices = 64;
constexpr float kLog2E = 1.44269504f;

std::atomic<int> g_override{-1};
std::atomic<int> g_dev_state[kMaxDevices];
std::atomic<int> g_dev_sms[kMaxDevices];


#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ long long dmax_ll(long long a, long long b) { return a > b ? a : b; }
__device__ __forceinline__ long long dmin_ll(long long a, long long b) { return a < b ? a : b; }

__device__ __forceinline__ uint16_t kv_q8_finite_hbits(uint16_t h) {
    return (h & 0x7c00u) == 0x7c00u ? 0u : h;
}

__device__ __forceinline__ __half kv_q8_finite_half(uint16_t h) {
    return __ushort_as_half(kv_q8_finite_hbits(h));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_max_256(float v, float* sm) {
    v = warp_max(v);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) sm[w] = v;
    __syncthreads();
    if (w == 0) {
        float x = (lane < 8) ? sm[lane] : -INFINITY;
        x = warp_max(x);
        if (lane == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

__device__ __forceinline__ float block_sum_256(float v, float* sm) {
    v = warp_sum(v);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) sm[w] = v;
    __syncthreads();
    if (w == 0) {
        float x = (lane < 8) ? sm[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const half* p, bool trans) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    if (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                     : "r"(a));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                     : "r"(a));
    }
}

__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void flash_copy_ca16(void* dst, const void* src, bool whole) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                    "l"(src), "r"(whole ? 16 : 0));
}

__device__ __forceinline__ void flash_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int ahead>
__device__ __forceinline__ void flash_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ahead));
}

__device__ __forceinline__ uint4 dequant_i8x8_to_h2x4_fast(uint2 packed, uint16_t scale_bits) {
    const __half2 sc = __half2half2(kv_q8_finite_half(scale_bits));
    const __half2 off = __float2half2_rn(1152.0f);
    auto dec4 = [&](uint32_t v, uint32_t& out0, uint32_t& out1) {
        const uint32_t biased = v ^ 0x80808080u;
        const uint32_t lo = __byte_perm(biased, 0x64646464u, 0x4140);
        const uint32_t hi = __byte_perm(biased, 0x64646464u, 0x4342);
        const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&lo), off), sc);
        const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&hi), off), sc);
        out0 = *reinterpret_cast<const uint32_t*>(&h0);
        out1 = *reinterpret_cast<const uint32_t*>(&h1);
    };
    uint4 r;
    dec4(packed.x, r.x, r.y);
    dec4(packed.y, r.z, r.w);
    return r;
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// 8-warp (256-thread, 64 dims/warp) kernel for rows <= 2 (MTP draft / T=1): 43.5 KiB static SMEM, ~126 regs, 2 CTAs/SM.
__global__ void __launch_bounds__(8 * kWarp, 2)
flash_dec512_q8_8w_kernel(
    const float* __restrict__ q, float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    int window, int ring, const long long* __restrict__ at, int n_splits,
    const int8_t* __restrict__ kcodes, const uint16_t* __restrict__ kscales, size_t krs, size_t kss,
    const int8_t* __restrict__ vcodes, const uint16_t* __restrict__ vscales, size_t vrs, size_t vss) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void) kv_heads;
    constexpr int G = 8;
    constexpr int DIM = kDim;
    constexpr int KEYS = kKeys;
    constexpr int WD = 64;
    constexpr int WDP = 72;

    __shared__ __align__(16) int8_t   raw_k[KEYS][DIM];
    __shared__ __align__(16) int8_t   raw_v[KEYS][DIM];
    __shared__ __align__(16) uint16_t raw_ks[KEYS][16];
    __shared__ __align__(16) uint16_t raw_vs[KEYS][16];
    __shared__ __align__(16) half     kv_h[8][KEYS][WDP];
    __shared__ __align__(16) float    s_red[8][16][KEYS + 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int split_idx = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int tok_off = static_cast<int>(blockIdx.z) * 2;
    const int head = g * G + gid;
    const int d_base = w * WD;

    const long long p0 = at ? at[0] : pos;
    const long long hi = p0 + rows;
    const long long lo = (window > 0) ? dmax_ll(0LL, p0 - window + 1) : 0LL;
    const long long first_blk = lo / KEYS;
    const long long end_blk = (hi + KEYS - 1) / KEYS;
    const long long total_blks = dmax_ll(0LL, end_blk - first_blk);
    const long long blk_lo = first_blk + (total_blks * split_idx) / n_splits;
    const long long blk_hi = first_blk + (total_blks * (split_idx + 1)) / n_splits;

    if (blk_lo >= blk_hi && n_splits > 1) {
        if (w == 0 && tig == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int tok = tok_off + i;
                if (tok < rows) {
                    float* pb = part + ((static_cast<size_t>(tok) * n_head + head) *
                                            static_cast<size_t>(n_splits) +
                                        static_cast<size_t>(split_idx)) * kPartStride;
                    pb[DIM] = -INFINITY;
                    pb[DIM + 1] = 0.0f;
                }
            }
        }
        return;
    }

    uint32_t qa[4][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int tok = tok_off + i;
#pragma unroll
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok < rows) {
                    x = *reinterpret_cast<const float2*>(
                        q + (static_cast<size_t>(tok) * n_head + head) * DIM +
                        d_base + 16 * k + 8 * hi2 + 2 * tig);
                }
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }
        }
    }

    float o[8][4];
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long k_lo = blk_lo * KEYS;
    const long long k_hi = dmin_ll(hi, blk_hi * KEYS);

    const int fetch_r = tid >> 4;
    const int fetch_c0 = (tid & 15) << 4;
    const int fetch_c1 = fetch_c0 + 256;
    const size_t g_col_off = static_cast<size_t>(g) * DIM;
    const size_t g_sc_off = static_cast<size_t>(g) * 16u;
    const int sc_r = tid >> 1;
    const int sc_c = (tid & 1) << 3;

    const auto fetch_k = [&](long long k0) {
        const long long key = k0 + fetch_r;
        const bool ok = (key >= lo && key < k_hi);
        const size_t row_idx = ok ? static_cast<size_t>(ring > 0 ? key % ring : key) : 0u;
        const size_t base = ok ? row_idx * krs + g_col_off : 0u;
        flash_copy_ca16(&raw_k[fetch_r][fetch_c0], kcodes + (ok ? base + fetch_c0 : 0u), ok);
        flash_copy_ca16(&raw_k[fetch_r][fetch_c1], kcodes + (ok ? base + fetch_c1 : 0u), ok);
        if (tid < 32) {
            const long long skey = k0 + sc_r;
            const bool sok = (skey >= lo && skey < k_hi);
            const size_t srow = sok ? static_cast<size_t>(ring > 0 ? skey % ring : skey) : 0u;
            flash_copy_ca16(&raw_ks[sc_r][sc_c], kscales + (sok ? srow * kss + g_sc_off + sc_c : 0u), sok);
        }
        flash_commit();
    };

    const auto fetch_v = [&](long long k0) {
        const long long key = k0 + fetch_r;
        const bool ok = (key >= lo && key < k_hi);
        const size_t row_idx = ok ? static_cast<size_t>(ring > 0 ? key % ring : key) : 0u;
        const size_t base = ok ? row_idx * vrs + g_col_off : 0u;
        flash_copy_ca16(&raw_v[fetch_r][fetch_c0], vcodes + (ok ? base + fetch_c0 : 0u), ok);
        flash_copy_ca16(&raw_v[fetch_r][fetch_c1], vcodes + (ok ? base + fetch_c1 : 0u), ok);
        if (tid < 32) {
            const long long skey = k0 + sc_r;
            const bool sok = (skey >= lo && skey < k_hi);
            const size_t srow = sok ? static_cast<size_t>(ring > 0 ? skey % ring : skey) : 0u;
            flash_copy_ca16(&raw_vs[sc_r][sc_c], vscales + (sok ? srow * vss + g_sc_off + sc_c : 0u), sok);
        }
        flash_commit();
    };

    const auto dequant_slice = [&](const int8_t raw[KEYS][DIM], const uint16_t raw_s[KEYS][16]) {
#pragma unroll
        for (int idx = 0; idx < 4; ++idx) {
            const int ch = lane + 32 * idx;
            const int r = ch >> 3;
            const int c_loc = (ch & 7) << 3;
            const int c_glob = d_base + c_loc;
            const uint2 p = *reinterpret_cast<const uint2*>(&raw[r][c_glob]);
            *reinterpret_cast<uint4*>(&kv_h[w][r][c_loc]) = dequant_i8x8_to_h2x4_fast(p, raw_s[r][c_glob >> 5]);
        }
    };

    if (k_lo < k_hi) {
        fetch_k(k_lo);
        flash_wait<0>();
        __syncthreads();

        for (long long k0 = k_lo; k0 < k_hi; k0 += KEYS) {
            fetch_v(k0);
            dequant_slice(raw_k, raw_ks);
            __syncwarp();

            float s[2][4];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; k += 2) {
                    uint32_t b[4];
                    ldmatrix_x4(b, &kv_h[w][8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                    mma16816(s[n], qa[k], b);
                    mma16816(s[n], qa[k + 1], b + 2);
                }
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                s_red[w][gid    ][8 * n + 2 * tig    ] = s[n][0];
                s_red[w][gid    ][8 * n + 2 * tig + 1] = s[n][1];
                s_red[w][gid + 8][8 * n + 2 * tig    ] = s[n][2];
                s_red[w][gid + 8][8 * n + 2 * tig + 1] = s[n][3];
            }
            __syncthreads();
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    t0 += s_red[u][gid    ][8 * n + 2 * tig    ];
                    t1 += s_red[u][gid    ][8 * n + 2 * tig + 1];
                    t2 += s_red[u][gid + 8][8 * n + 2 * tig    ];
                    t3 += s_red[u][gid + 8][8 * n + 2 * tig + 1];
                }
                s[n][0] = t0; s[n][1] = t1; s[n][2] = t2; s[n][3] = t3;
            }

            float f_scale[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const long long own = p0 + (tok_off + i);
                float mx = -INFINITY;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
#pragma unroll
                    for (int j = 2 * i; j < 2 * i + 2; ++j) {
                        const long long key = k0 + 8 * n + 2 * tig + (j & 1);
                        if (key < lo || key >= k_hi || key > own || (window > 0 && key <= own - window)) {
                            s[n][j] = -INFINITY;
                        }
                        mx = fmaxf(mx, s[n][j]);
                    }
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float now = fmaxf(m[i], mx);
                const float base = (now == -INFINITY) ? 0.0f : now;
                f_scale[i] = exp2f(m[i] - base);
                m[i] = now;
                l[i] *= f_scale[i];
#pragma unroll
                for (int n = 0; n < 2; ++n) {
#pragma unroll
                    for (int j = 2 * i; j < 2 * i + 2; ++j) {
                        s[n][j] = exp2f(s[n][j] - base);
                        l[i] += s[n][j];
                    }
                }
            }
            if (!__all_sync(0xffffffffu, f_scale[0] == 1.0f && f_scale[1] == 1.0f)) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    o[n][0] *= f_scale[0]; o[n][1] *= f_scale[0];
                    o[n][2] *= f_scale[1]; o[n][3] *= f_scale[1];
                }
            }
            const uint32_t pa[4] = {
                half2_bits(s[0][0], s[0][1]),
                half2_bits(s[0][2], s[0][3]),
                half2_bits(s[1][0], s[1][1]),
                half2_bits(s[1][2], s[1][3])
            };

            flash_wait<0>();
            __syncthreads();
            if (k0 + KEYS < k_hi) fetch_k(k0 + KEYS);

            dequant_slice(raw_v, raw_vs);
            __syncwarp();
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &kv_h[w][(lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
            if (k0 + KEYS < k_hi) {
                flash_wait<0>();
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        const int tok = tok_off + i;
        if (tok >= rows) continue;
        if (n_splits == 1) {
            const float inv_l = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
            float* y = out + (static_cast<size_t>(tok) * n_head + head) * DIM + d_base + 2 * tig;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
            }
        } else {
            float* pb = part + ((static_cast<size_t>(tok) * n_head + head) *
                                    static_cast<size_t>(n_splits) +
                                static_cast<size_t>(split_idx)) * kPartStride;
            if (m[i] != -INFINITY) {
                float* py = pb + d_base + 2 * tig;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
                }
            }
            if (w == 0 && tig == 0) {
                pb[DIM] = m[i];
                pb[DIM + 1] = l[i];
            }
        }
    }
#else
    (void) q; (void) part; (void) out;
    (void) rows; (void) n_head; (void) kv_heads; (void) pos; (void) scale_log2;
    (void) window; (void) ring; (void) at; (void) n_splits;
    (void) kcodes; (void) kscales; (void) krs; (void) kss;
    (void) vcodes; (void) vscales; (void) vrs; (void) vss;
#endif
}

// Parallel QGROUPS x 4 D-slice kernel (QGROUPS=2: 8 warps = 256 thr; QGROUPS=3: 12 warps = 384 thr):
//   - Each Q-group (4 warps) handles 2 tokens x 8 heads = 16 queries in parallel with all other Q-groups!
//   - Each warp owns 128 dims (16 x 4 = 64 O regs, 8 x 4 = 32 Q regs -> ~140 regs, ZERO spills!).
//   - All Q-groups share kv_h[4][16][136] (17.0 KiB) and do ONE single 4-way s_red reduction barrier per 16 keys!
//   - Total static SMEM <= 47.0 KiB (fits default 48 KiB!).
template <int QGROUPS>
__global__ void __launch_bounds__(QGROUPS * 4 * kWarp, 1)
flash_dec512_q8_qg_kernel(
    const float* __restrict__ q, float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    int window, int ring, const long long* __restrict__ at, int n_splits,
    const int8_t* __restrict__ kcodes, const uint16_t* __restrict__ kscales, size_t krs, size_t kss,
    const int8_t* __restrict__ vcodes, const uint16_t* __restrict__ vscales, size_t vrs, size_t vss) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void) kv_heads;
    constexpr int G = 8;
    constexpr int DIM = kDim;
    constexpr int KEYS = kKeys;
    constexpr int WD = 128;
    constexpr int WDP = 136;  // 128 + 8 halves: 16B aligned, bank-conflict-free for ldmatrix.x4
    constexpr int NTHR = QGROUPS * 4 * kWarp;

    __shared__ __align__(16) int8_t   raw_k[KEYS][DIM];                 //  8,192 B
    __shared__ __align__(16) int8_t   raw_v[KEYS][DIM];                 //  8,192 B
    __shared__ __align__(16) uint16_t raw_ks[KEYS][16];                 //    512 B
    __shared__ __align__(16) uint16_t raw_vs[KEYS][16];                 //    512 B
    __shared__ __align__(16) half     kv_h[4][KEYS][WDP];               // 17,408 B
    __shared__ __align__(16) float    s_red[QGROUPS][4][16][KEYS + 1];  //  8,704 or 13,056 B
    static_assert(sizeof(raw_k) + sizeof(raw_v) + sizeof(raw_ks) + sizeof(raw_vs) +
                      sizeof(kv_h) + sizeof(s_red) <= 49152u,
                  "static SMEM must fit 48 KiB default");

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int qg = w >> 2;      // 0..QGROUPS-1
    const int ds = w & 3;       // 0..3 (each owns 128 dims)
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7 -> head within KV group
    const int tig = lane & 3;   // 0..3

    const int split_idx = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int tok_base = static_cast<int>(blockIdx.z) * (2 * QGROUPS) + 2 * qg;
    const int head = g * G + gid;
    const int d_base = ds * WD;

    const long long p0 = at ? at[0] : pos;
    const long long hi = p0 + rows;
    const long long lo = (window > 0) ? dmax_ll(0LL, p0 - window + 1) : 0LL;
    const long long first_blk = lo / KEYS;
    const long long end_blk = (hi + KEYS - 1) / KEYS;
    const long long total_blks = dmax_ll(0LL, end_blk - first_blk);
    const long long blk_lo = first_blk + (total_blks * split_idx) / n_splits;
    const long long blk_hi = first_blk + (total_blks * (split_idx + 1)) / n_splits;

    if (blk_lo >= blk_hi && n_splits > 1) {
        if (ds == 0 && tig == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int tok = tok_base + i;
                if (tok < rows) {
                    float* pb = part + ((static_cast<size_t>(tok) * n_head + head) *
                                            static_cast<size_t>(n_splits) +
                                        static_cast<size_t>(split_idx)) * kPartStride;
                    pb[DIM] = -INFINITY;
                    pb[DIM + 1] = 0.0f;
                }
            }
        }
        return;
    }

    uint32_t qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int tok = tok_base + i;
#pragma unroll
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok < rows) {
                    x = *reinterpret_cast<const float2*>(
                        q + (static_cast<size_t>(tok) * n_head + head) * DIM +
                        d_base + 16 * k + 8 * hi2 + 2 * tig);
                }
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }
        }
    }

    float o[16][4];
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long k_lo = blk_lo * KEYS;
    const long long k_hi = dmin_ll(hi, blk_hi * KEYS);

    const size_t g_col_off = static_cast<size_t>(g) * DIM;
    const size_t g_sc_off = static_cast<size_t>(g) * 16u;
    // First 256 threads issue 2 x 16B coalesced cp.async = 8 KiB (16 rows x 512 B).
    const int fetch_r = tid >> 4;
    const int fetch_c0 = (tid & 15) << 4;
    const int fetch_c1 = fetch_c0 + 256;
    const int sc_r = tid >> 1;
    const int sc_c = (tid & 1) << 3;

    const auto fetch_k = [&](long long k0) {
        if (tid < 256) {
            const long long key = k0 + fetch_r;
            const bool ok = (key >= lo && key < k_hi);
            const size_t row_idx = ok ? static_cast<size_t>(ring > 0 ? key % ring : key) : 0u;
            const size_t base = ok ? row_idx * krs + g_col_off : 0u;
            flash_copy_ca16(&raw_k[fetch_r][fetch_c0], kcodes + (ok ? base + fetch_c0 : 0u), ok);
            flash_copy_ca16(&raw_k[fetch_r][fetch_c1], kcodes + (ok ? base + fetch_c1 : 0u), ok);
        }
        if (tid < 32) {
            const long long skey = k0 + sc_r;
            const bool sok = (skey >= lo && skey < k_hi);
            const size_t srow = sok ? static_cast<size_t>(ring > 0 ? skey % ring : skey) : 0u;
            flash_copy_ca16(&raw_ks[sc_r][sc_c], kscales + (sok ? srow * kss + g_sc_off + sc_c : 0u), sok);
        }
        flash_commit();
    };

    const auto fetch_v = [&](long long k0) {
        if (tid < 256) {
            const long long key = k0 + fetch_r;
            const bool ok = (key >= lo && key < k_hi);
            const size_t row_idx = ok ? static_cast<size_t>(ring > 0 ? key % ring : key) : 0u;
            const size_t base = ok ? row_idx * vrs + g_col_off : 0u;
            flash_copy_ca16(&raw_v[fetch_r][fetch_c0], vcodes + (ok ? base + fetch_c0 : 0u), ok);
            flash_copy_ca16(&raw_v[fetch_r][fetch_c1], vcodes + (ok ? base + fetch_c1 : 0u), ok);
        }
        if (tid < 32) {
            const long long skey = k0 + sc_r;
            const bool sok = (skey >= lo && skey < k_hi);
            const size_t srow = sok ? static_cast<size_t>(ring > 0 ? skey % ring : skey) : 0u;
            flash_copy_ca16(&raw_vs[sc_r][sc_c], vscales + (sok ? srow * vss + g_sc_off + sc_c : 0u), sok);
        }
        flash_commit();
    };

    // Cooperative dequant across ALL NTHR threads (1024 x 8B chunks -> 3 or 4 chunks/thread) into shared kv_h[4][16][136].
    const auto dequant_all = [&](const int8_t raw[KEYS][DIM], const uint16_t raw_s[KEYS][16]) {
#pragma unroll
        for (int ch = tid; ch < KEYS * (DIM / 8); ch += NTHR) {
            const int r = ch >> 6;           // 0..15 (64 chunks of 8B per row)
            const int c_glob = (ch & 63) << 3;
            const int sl = c_glob >> 7;      // 0..3 (128-dim slice)
            const int c_loc = c_glob & 127;
            const uint2 p = *reinterpret_cast<const uint2*>(&raw[r][c_glob]);
            *reinterpret_cast<uint4*>(&kv_h[sl][r][c_loc]) = dequant_i8x8_to_h2x4_fast(p, raw_s[r][c_glob >> 5]);
        }
    };

    if (k_lo < k_hi) {
        fetch_k(k_lo);
        flash_wait<0>();
        __syncthreads();

        for (long long k0 = k_lo; k0 < k_hi; k0 += KEYS) {
            // Overlap V(k0) load with K(k0) dequant + QK^T + softmax
            fetch_v(k0);
            dequant_all(raw_k, raw_ks);
            __syncthreads();

            float s[2][4];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    ldmatrix_x4(b, &kv_h[ds][8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                    mma16816(s[n], qa[k], b);
                    mma16816(s[n], qa[k + 1], b + 2);
                }
            }
            // 4-way D-slice reduction in parallel for ALL Q-groups (ONE barrier!)
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                s_red[qg][ds][gid    ][8 * n + 2 * tig    ] = s[n][0];
                s_red[qg][ds][gid    ][8 * n + 2 * tig + 1] = s[n][1];
                s_red[qg][ds][gid + 8][8 * n + 2 * tig    ] = s[n][2];
                s_red[qg][ds][gid + 8][8 * n + 2 * tig + 1] = s[n][3];
            }
            __syncthreads();
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    t0 += s_red[qg][u][gid    ][8 * n + 2 * tig    ];
                    t1 += s_red[qg][u][gid    ][8 * n + 2 * tig + 1];
                    t2 += s_red[qg][u][gid + 8][8 * n + 2 * tig    ];
                    t3 += s_red[qg][u][gid + 8][8 * n + 2 * tig + 1];
                }
                s[n][0] = t0; s[n][1] = t1; s[n][2] = t2; s[n][3] = t3;
            }

            float f_scale[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const long long own = p0 + (tok_base + i);
                float mx = -INFINITY;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
#pragma unroll
                    for (int j = 2 * i; j < 2 * i + 2; ++j) {
                        const long long key = k0 + 8 * n + 2 * tig + (j & 1);
                        if (key < lo || key >= k_hi || key > own || (window > 0 && key <= own - window)) {
                            s[n][j] = -INFINITY;
                        }
                        mx = fmaxf(mx, s[n][j]);
                    }
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float now = fmaxf(m[i], mx);
                const float base = (now == -INFINITY) ? 0.0f : now;
                f_scale[i] = exp2f(m[i] - base);
                m[i] = now;
                l[i] *= f_scale[i];
#pragma unroll
                for (int n = 0; n < 2; ++n) {
#pragma unroll
                    for (int j = 2 * i; j < 2 * i + 2; ++j) {
                        s[n][j] = exp2f(s[n][j] - base);
                        l[i] += s[n][j];
                    }
                }
            }
            if (!__all_sync(0xffffffffu, f_scale[0] == 1.0f && f_scale[1] == 1.0f)) {
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    o[n][0] *= f_scale[0]; o[n][1] *= f_scale[0];
                    o[n][2] *= f_scale[1]; o[n][3] *= f_scale[1];
                }
            }
            const uint32_t pa[4] = {
                half2_bits(s[0][0], s[0][1]),
                half2_bits(s[0][2], s[0][3]),
                half2_bits(s[1][0], s[1][1]),
                half2_bits(s[1][2], s[1][3])
            };

            // Wait for V(k0), launch K(k0 + KEYS) overlap, dequant V(k0) into kv_h, compute PV!
            flash_wait<0>();
            __syncthreads();
            if (k0 + KEYS < k_hi) fetch_k(k0 + KEYS);

            dequant_all(raw_v, raw_vs);
            __syncthreads();
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &kv_h[ds][(lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
            if (k0 + KEYS < k_hi) {
                flash_wait<0>();
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        const int tok = tok_base + i;
        if (tok >= rows) continue;
        if (n_splits == 1) {
            const float inv_l = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
            float* y = out + (static_cast<size_t>(tok) * n_head + head) * DIM + d_base + 2 * tig;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
            }
        } else {
            float* pb = part + ((static_cast<size_t>(tok) * n_head + head) *
                                    static_cast<size_t>(n_splits) +
                                static_cast<size_t>(split_idx)) * kPartStride;
            if (m[i] != -INFINITY) {
                float* py = pb + d_base + 2 * tig;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
                }
            }
            if (ds == 0 && tig == 0) {
                pb[DIM] = m[i];
                pb[DIM + 1] = l[i];
            }
        }
    }
#else
    (void) q; (void) part; (void) out;
    (void) rows; (void) n_head; (void) kv_heads; (void) pos; (void) scale_log2;
    (void) window; (void) ring; (void) at; (void) n_splits;
    (void) kcodes; (void) kscales; (void) krs; (void) kss;
    (void) vcodes; (void) vscales; (void) vrs; (void) vss;
#endif
}

__global__ void __launch_bounds__(256)
flash_dec512_join_kernel(const float* __restrict__ part, float* __restrict__ out, int n_head, int n_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float sm_red[8];
    __shared__ float sm_w[kMaxSplits];
    const int d0 = static_cast<int>(threadIdx.x);
    const int d1 = d0 + 256;
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const float* pb = part + (static_cast<size_t>(t) * n_head + h) * static_cast<size_t>(n_splits) * kPartStride;

    float ms_local = -INFINITY;
    for (int s = d0; s < n_splits; s += 256) {
        ms_local = fmaxf(ms_local, pb[static_cast<size_t>(s) * kPartStride + kDim]);
    }
    const float mx = block_max_256(ms_local, sm_red);
    __syncthreads();  // prevent WAR hazard on sm_red before block_sum_256 reuses it
    const float base = (mx == -INFINITY) ? 0.0f : mx;

    float wl_local = 0.0f;
    for (int s = d0; s < n_splits; s += 256) {
        const float ms = pb[static_cast<size_t>(s) * kPartStride + kDim];
        const float ls = pb[static_cast<size_t>(s) * kPartStride + kDim + 1];
        const float w = (ms != -INFINITY) ? exp2f(ms - base) : 0.0f;
        sm_w[s] = w;
        wl_local += w * ls;
    }
    const float tot_l = block_sum_256(wl_local, sm_red);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ws = sm_w[s];
        if (ws != 0.0f) {
            const float* ps = pb + static_cast<size_t>(s) * kPartStride;
            acc0 += ws * ps[d0];
            acc1 += ws * ps[d1];
        }
    }
    const float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
    float* dst = out + (static_cast<size_t>(t) * n_head + h) * kDim;
    dst[d0] = acc0 * inv_l;
    dst[d1] = acc1 * inv_l;
#else
    (void) part; (void) out; (void) n_head; (void) n_splits;
#endif
}

inline bool device_supported_and_sm(cudaStream_t st, int* out_sm_count) noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < kMaxDevices) {
        const int cached = g_dev_state[dev].load(std::memory_order_acquire);
        if (cached != 0) {
            if (cached == 2) {
                if (out_sm_count) *out_sm_count = g_dev_sms[dev].load(std::memory_order_relaxed);
                return true;
            }
            return false;
        }
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(st, &cap);
    if (cap_err != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }

    int major = 0;
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (major < 8 || sm_count <= 0) {
        if (dev < kMaxDevices) g_dev_state[dev].store(1, std::memory_order_release);
        return false;
    }

    const void* const fns[4] = {
        reinterpret_cast<const void*>(flash_dec512_q8_8w_kernel),
        reinterpret_cast<const void*>(flash_dec512_q8_qg_kernel<2>),
        reinterpret_cast<const void*>(flash_dec512_q8_qg_kernel<3>),
        reinterpret_cast<const void*>(flash_dec512_join_kernel),
    };
    for (int i = 0; i < 4; ++i) {
        cudaFuncAttributes fa{};
        const cudaError_t err = cudaFuncGetAttributes(&fa, fns[i]);
        if (err == cudaErrorStreamCaptureUnsupported ||
            err == cudaErrorStreamCaptureInvalidated ||
            err == cudaErrorStreamCaptureImplicit) {
            (void) cudaGetLastError();
            return false;
        }
        if (err != cudaSuccess || fa.ptxVersion < 80 || fa.binaryVersion < 80) {
            (void) cudaGetLastError();
            if (dev < kMaxDevices) g_dev_state[dev].store(1, std::memory_order_release);
            return false;
        }
    }

    if (dev < kMaxDevices) {
        g_dev_sms[dev].store(sm_count, std::memory_order_relaxed);
        g_dev_state[dev].store(2, std::memory_order_release);
    }
    if (out_sm_count) *out_sm_count = sm_count;
    return true;
}

inline int choose_splits(int kv_heads, int row_tiles, int span, int sm_count, int max_splits, int ctas_per_sm) noexcept {
    const int64_t by_keys64 = (static_cast<int64_t>(span) + 63) / 64;
    const int by_keys = (by_keys64 > INT_MAX) ? INT_MAX : static_cast<int>(std::max<int64_t>(1, by_keys64));
    const int base_ctas = std::max(1, kv_heads * row_tiles);
    const int target_ctas = (span >= 8192) ? (ctas_per_sm * sm_count) : sm_count;
    const int cap = std::max(1, target_ctas / base_ctas);
    return std::max(1, std::clamp(by_keys, 1, std::min(max_splits, cap)));
}

}  // namespace detail

bool enabled() noexcept {
    const int ov = detail::g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool en = strata::poly::env::env_flag_default("STRATA_POLY_CUDA_FLASH_DEC512_Q8", false, strata::poly::env::BoolParse::WordBool);
    return en;
}

void set_override_for_test(int mode) noexcept {
    detail::g_override.store(mode, std::memory_order_relaxed);
}

bool device_supported() noexcept {
    return detail::device_supported_and_sm(nullptr, nullptr);
}

bool try_launch(const float* q, float* score, size_t score_floats, float* out,
                int rows, int dim, int n_head, int kv_heads, int64_t pos, float scale,
                int window, int ring, bool whole, const long long* at, int room,
                const int8_t* kcodes, const uint16_t* kscales, size_t krs, size_t kss,
                const int8_t* vcodes, const uint16_t* vscales, size_t vrs, size_t vss,
                void* stream) noexcept {
    if (!enabled()) return false;
    if (dim != 512 || rows <= 0 || rows > 65535 || kv_heads <= 0 || kv_heads > 65535 ||
        n_head <= 0 || n_head > 65535 || (n_head % kv_heads) != 0) {
        return false;
    }
    const int per = n_head / kv_heads;
    if (per != 8) return false;
    if (whole || window < 0 || ring < 0) return false;
    if (!q || !out || !kcodes || !kscales || !vcodes || !vscales) return false;
    if ((at == nullptr && pos < 0) || (at != nullptr && room < rows)) return false;

    const size_t min_rs = static_cast<size_t>(kv_heads) * 512u;
    const size_t min_ss = static_cast<size_t>(kv_heads) * 16u;
    const size_t eff_krs = krs ? krs : min_rs;
    const size_t eff_vrs = vrs ? vrs : min_rs;
    const size_t eff_kss = kss ? kss : (eff_krs >> 5);
    const size_t eff_vss = vss ? vss : (eff_vrs >> 5);
    if (eff_krs < min_rs || eff_vrs < min_rs || eff_kss < min_ss || eff_vss < min_ss) return false;

    if ((reinterpret_cast<uintptr_t>(q) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(out) & 7u) != 0u ||
        (score != nullptr && (reinterpret_cast<uintptr_t>(score) & 7u) != 0u) ||
        (at != nullptr && (reinterpret_cast<uintptr_t>(at) & 7u) != 0u) ||
        (reinterpret_cast<uintptr_t>(kcodes) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(vcodes) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(kscales) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(vscales) & 15u) != 0u ||
        (eff_krs & 15u) != 0u || (eff_vrs & 15u) != 0u ||
        (eff_kss & 7u) != 0u || (eff_vss & 7u) != 0u) {
        return false;
    }

    if (cudaPeekAtLastError() != cudaSuccess) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    int sm_count = 0;
    if (!detail::device_supported_and_sm(st, &sm_count) || sm_count <= 0) return false;

    int64_t span64 = 1;
    if (at != nullptr) {
        span64 = (window > 0)
            ? std::min<int64_t>(static_cast<int64_t>(window) + static_cast<int64_t>(rows) - 1,
                                static_cast<int64_t>(room))
            : static_cast<int64_t>(room);
    } else {
        const int64_t lo = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
        span64 = (pos + static_cast<int64_t>(rows) - 1) - lo + 1;
    }
    const int span_max = (span64 > INT_MAX) ? INT_MAX : static_cast<int>(std::max<int64_t>(1, span64));

    const int qgroups = (rows <= 2) ? 1 : (rows <= 4) ? 2 : 3;
    const int tpc = 2 * qgroups;
    const int row_tiles = (rows + tpc - 1) / tpc;
    if (row_tiles < 1 || row_tiles > 65535) return false;

    const size_t per_split_floats =
        static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(detail::kPartStride);
    const int max_splits = (score != nullptr && score_floats >= per_split_floats)
        ? static_cast<int>(std::min<size_t>(static_cast<size_t>(detail::kMaxSplits), score_floats / per_split_floats))
        : 1;
    const int ctas_per_sm = (qgroups == 1) ? 2 : 1;
    const int ns = detail::choose_splits(kv_heads, row_tiles, span_max, sm_count, std::max(1, max_splits), ctas_per_sm);
    const float scale_log2 = scale * detail::kLog2E;
    const dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(kv_heads), static_cast<unsigned>(row_tiles));

    if (qgroups == 1) {
        detail::flash_dec512_q8_8w_kernel<<<grid, 8u * detail::kWarp, 0, st>>>(
            q, score, out, rows, n_head, kv_heads, static_cast<long long>(pos), scale_log2,
            window, ring, at, ns, kcodes, kscales, eff_krs, eff_kss, vcodes, vscales, eff_vrs, eff_vss);
    } else if (qgroups == 2) {
        detail::flash_dec512_q8_qg_kernel<2><<<grid, 8u * detail::kWarp, 0, st>>>(
            q, score, out, rows, n_head, kv_heads, static_cast<long long>(pos), scale_log2,
            window, ring, at, ns, kcodes, kscales, eff_krs, eff_kss, vcodes, vscales, eff_vrs, eff_vss);
    } else {
        detail::flash_dec512_q8_qg_kernel<3><<<grid, 12u * detail::kWarp, 0, st>>>(
            q, score, out, rows, n_head, kv_heads, static_cast<long long>(pos), scale_log2,
            window, ring, at, ns, kcodes, kscales, eff_krs, eff_kss, vcodes, vscales, eff_vrs, eff_vss);
    }
    if (ns > 1) {
        detail::flash_dec512_join_kernel<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(rows)),
                                           256u, 0, st>>>(score, out, n_head, ns);
    }
    return true;
}

}  // namespace strata::poly::attn_flash_dec512_q8

#endif
