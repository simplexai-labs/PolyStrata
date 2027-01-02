// src/poly/wide_mmvq_q6k_cg_smemx.cuh - 0-ULP bit-exact cp.async.cg.L2::128B Q6_K weights +
// coalesced SMEM Q8_1 activation staging (NTILES = 1, 2, 4) for CUDA SM80+.
//
// Included inside `wide_mmvq.cu` anonymous namespace (CUDA non-HIP builds only).
// Replaces 14 synchronous 2-byte uint16_t global loads/thread with 2 aligned 16-byte
// cp.async.cg.L2::128B transfers over a 224-byte aligned envelope (with exact safe_vec16
// boundary fallback for unpadded tensor edges), while staging WideQ81Block activations in
// SMEM (`s_x`) to eliminate 4x redundant warp reads. Static SMEM <= 17.5 KiB (0 extended SMEM,
// 0 stack/local spills, 100% CUDA-Graph safe on sm_80/sm_89/sm_120).
#pragma once

template <int NTILES>
__device__ __forceinline__ void
poly_q6k_mma_fast_cg_smemx_body(const WideQ6KBlock* __restrict__ w, const WideQ81Block* x, float* y,
                                int n_in, int n_out, int ncols, int row0) {
    static_assert(NTILES == 1 || NTILES == 2 || NTILES == 4,
                  "poly_q6k_mma_fast_cg_smemx_body supports NTILES = 1, 2, 4");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kXCols = 8 * NTILES;
    constexpr int kXRowBytes = 8 * int(sizeof(WideQ81Block));  // 288 B = 18 * 16 B
    __shared__ union {
        uint8_t w_smem[2][16][224];
        float smem[4][16][kXCols];
        uint4 align_dummy;
    } u;
    __shared__ uint8_t w_off[2][16];
    __shared__ alignas(16) uint8_t s_x[kXCols][kXRowBytes];

    pdl_trigger();
    pdl_wait();

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hs = wp;
    const int half = hs >> 1;
    const int sub = hs & 1;
    const int bq8_0 = 4 * half + sub;
    const int ql_w0 = 8 * hs + t, ql_w1 = 8 * hs + 4 + t;
    const int qh_w0 = 8 * half + t, qh_w1 = 8 * half + 4 + t;
    const int vh_shift = 2 * sub;
    const int sc_base = 8 * half + 2 * sub;

    const int c0 = int(blockIdx.y) * kXCols;
    const int nc = min(kXCols, ncols - c0);
    if (nc <= 0) return;
    const int nb = n_in / kWideQK;
    const int x_stride = n_in / kWideQ8K;

    const int r_ld = tid >> 3;
    const int l8 = tid & 7;
    const WideQ6KBlock* w_ld_base = w + std::size_t(min(row0 + r_ld, n_out - 1)) * nb;
    const std::uintptr_t w_base_addr = reinterpret_cast<std::uintptr_t>(w);
    const std::uintptr_t w_end_addr =
        w_base_addr + std::uintptr_t(std::size_t(n_out) * std::size_t(nb) * sizeof(WideQ6KBlock));

    auto stage_block = [&](int kbx, int st) {
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(w_ld_base + kbx);
        const std::uintptr_t aligned_addr = addr & ~std::uintptr_t(15);
        const uint8_t off = static_cast<uint8_t>(addr & std::uintptr_t(15));
        const bool safe_vec16 =
            (aligned_addr >= w_base_addr) && (w_end_addr - aligned_addr >= std::uintptr_t(224));
        if (safe_vec16) {
            const uint8_t* aligned_src = reinterpret_cast<const uint8_t*>(aligned_addr);
            qm_copy16_cg128(&u.w_smem[st][r_ld][l8 * 16], aligned_src + l8 * 16);
            if (l8 < 6) {
                qm_copy16_cg128(&u.w_smem[st][r_ld][(l8 + 8) * 16], aligned_src + (l8 + 8) * 16);
            }
            if (l8 == 0) w_off[st][r_ld] = off;
        } else {
            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(addr);
            uint16_t* dst16 = reinterpret_cast<uint16_t*>(u.w_smem[st][r_ld]);
#pragma unroll
            for (int i = 0; i < 13; ++i) {
                dst16[i * 8 + l8] = src16[i * 8 + l8];
            }
            if (l8 == 0) {
                dst16[104] = src16[104];
                w_off[st][r_ld] = 0;
            }
        }
        qm_commit();
    };

    const int x_lc = (NTILES == 4) ? (tid >> 2) : ((NTILES == 2) ? (tid >> 3) : (tid >> 4));
    const int x_lane = (NTILES == 4) ? (tid & 3) : ((NTILES == 2) ? (tid & 7) : (tid & 15));
    const uint8_t* x_col_base =
        (x_lc < nc) ? reinterpret_cast<const uint8_t*>(x + std::size_t(c0 + x_lc) * x_stride) : nullptr;
    auto stage_x = [&](int kbx) {
        if (x_col_base != nullptr) {
            const uint8_t* xsrc = x_col_base + std::size_t(kbx) * kXRowBytes;
            if constexpr (NTILES == 4) {
                qm_copy16(&s_x[x_lc][x_lane * 16], xsrc + x_lane * 16);
                qm_copy16(&s_x[x_lc][(x_lane + 4) * 16], xsrc + (x_lane + 4) * 16);
                qm_copy16(&s_x[x_lc][(x_lane + 8) * 16], xsrc + (x_lane + 8) * 16);
                qm_copy16(&s_x[x_lc][(x_lane + 12) * 16], xsrc + (x_lane + 12) * 16);
                if (x_lane < 2) {
                    qm_copy16(&s_x[x_lc][(x_lane + 16) * 16], xsrc + (x_lane + 16) * 16);
                }
            } else if constexpr (NTILES == 2) {
                qm_copy16(&s_x[x_lc][x_lane * 16], xsrc + x_lane * 16);
                qm_copy16(&s_x[x_lc][(x_lane + 8) * 16], xsrc + (x_lane + 8) * 16);
                if (x_lane < 2) {
                    qm_copy16(&s_x[x_lc][(x_lane + 16) * 16], xsrc + (x_lane + 16) * 16);
                }
            } else {
                qm_copy16(&s_x[x_lc][x_lane * 16], xsrc + x_lane * 16);
                if (x_lane < 2) {
                    qm_copy16(&s_x[x_lc][(x_lane + 16) * 16], xsrc + (x_lane + 16) * 16);
                }
            }
        }
        qm_commit();
    };

    if (nb > 0) stage_block(0, 0);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    for (int kbx = 0; kbx < nb; ++kbx) {
        const int cur = kbx & 1;
        const int nxt = cur ^ 1;
        stage_x(kbx);
        if (kbx + 1 < nb) {
            stage_block(kbx + 1, nxt);
            qm_wait<1>();
        } else {
            qm_wait<0>();
        }
        __syncthreads();

        const WideQ6KBlock* ba = reinterpret_cast<const WideQ6KBlock*>(u.w_smem[cur][g] + w_off[cur][g]);
        const WideQ6KBlock* bb = reinterpret_cast<const WideQ6KBlock*>(u.w_smem[cur][g + 8] + w_off[cur][g + 8]);
        const int vl_a0 = wide_load_int_b2(ba->ql, ql_w0);
        const int vl_a1 = wide_load_int_b2(ba->ql, ql_w1);
        const int vh_a0 = wide_load_int_b2(ba->qh, qh_w0) >> vh_shift;
        const int vh_a1 = wide_load_int_b2(ba->qh, qh_w1) >> vh_shift;
        const int vl_b0 = wide_load_int_b2(bb->ql, ql_w0);
        const int vl_b1 = wide_load_int_b2(bb->ql, ql_w1);
        const int vh_b0 = wide_load_int_b2(bb->qh, qh_w0) >> vh_shift;
        const int vh_b1 = wide_load_int_b2(bb->qh, qh_w1) >> vh_shift;

        const uint32_t a0_0 = uint32_t(__vsubss4((vl_a0 & 0x0f0f0f0f) | int((uint32_t(vh_a0) << 4) & 0x30303030u), 0x20202020));
        const uint32_t a2_0 = uint32_t(__vsubss4((vl_a1 & 0x0f0f0f0f) | int((uint32_t(vh_a1) << 4) & 0x30303030u), 0x20202020));
        const uint32_t a1_0 = uint32_t(__vsubss4((vl_b0 & 0x0f0f0f0f) | int((uint32_t(vh_b0) << 4) & 0x30303030u), 0x20202020));
        const uint32_t a3_0 = uint32_t(__vsubss4((vl_b1 & 0x0f0f0f0f) | int((uint32_t(vh_b1) << 4) & 0x30303030u), 0x20202020));

        const uint32_t a0_1 = uint32_t(__vsubss4(((vl_a0 >> 4) & 0x0f0f0f0f) | (vh_a0 & 0x30303030), 0x20202020));
        const uint32_t a2_1 = uint32_t(__vsubss4(((vl_a1 >> 4) & 0x0f0f0f0f) | (vh_a1 & 0x30303030), 0x20202020));
        const uint32_t a1_1 = uint32_t(__vsubss4(((vl_b0 >> 4) & 0x0f0f0f0f) | (vh_b0 & 0x30303030), 0x20202020));
        const uint32_t a3_1 = uint32_t(__vsubss4(((vl_b1 >> 4) & 0x0f0f0f0f) | (vh_b1 & 0x30303030), 0x20202020));

        const float da = __half2float(ba->d);
        const float db = __half2float(bb->d);
        const int sc0_a_lo = ba->scales[sc_base + 0], sc0_a_hi = ba->scales[sc_base + 1];
        const int sc1_a_lo = ba->scales[sc_base + 4], sc1_a_hi = ba->scales[sc_base + 5];
        const int sc0_b_lo = bb->scales[sc_base + 0], sc0_b_hi = bb->scales[sc_base + 1];
        const int sc1_b_lo = bb->scales[sc_base + 4], sc1_b_hi = bb->scales[sc_base + 5];

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            if (c0 + 8 * nt >= ncols) continue;
            const int lcg = 8 * nt + g;
            const WideQ81Block* xg0 =
                (lcg < nc) ? (reinterpret_cast<const WideQ81Block*>(s_x[lcg]) + bq8_0) : nullptr;
            const uint32_t b0_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0[0].qs)[t]) : 0u;
            const uint32_t b1_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0[0].qs)[4 + t]) : 0u;
            const uint32_t b0_1 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0[2].qs)[t]) : 0u;
            const uint32_t b1_1 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0[2].qs)[4 + t]) : 0u;

            int d0_lo[4], d0_hi[4], d1_lo[4], d1_hi[4];
            wide_mma_s8(d0_lo, a0_0, a1_0, 0u, 0u, b0_0, b1_0);
            wide_mma_s8(d0_hi, 0u, 0u, a2_0, a3_0, b0_0, b1_0);
            wide_mma_s8(d1_lo, a0_1, a1_1, 0u, 0u, b0_1, b1_1);
            wide_mma_s8(d1_hi, 0u, 0u, a2_1, a3_1, b0_1, b1_1);

            const int lcc0 = min(8 * nt + 2 * t, nc - 1);
            const int lcc1 = min(8 * nt + 2 * t + 1, nc - 1);
            const WideQ81Block* xc0 = reinterpret_cast<const WideQ81Block*>(s_x[lcc0]) + bq8_0;
            const WideQ81Block* xc1 = reinterpret_cast<const WideQ81Block*>(s_x[lcc1]) + bq8_0;
            const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[2].ds);
            const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[2].ds);

            acc[nt][0] += da * (d8_0_c0 * float(d0_lo[0] * sc0_a_lo + d0_hi[0] * sc0_a_hi) +
                                d8_1_c0 * float(d1_lo[0] * sc1_a_lo + d1_hi[0] * sc1_a_hi));
            acc[nt][1] += da * (d8_0_c1 * float(d0_lo[1] * sc0_a_lo + d0_hi[1] * sc0_a_hi) +
                                d8_1_c1 * float(d1_lo[1] * sc1_a_lo + d1_hi[1] * sc1_a_hi));
            acc[nt][2] += db * (d8_0_c0 * float(d0_lo[2] * sc0_b_lo + d0_hi[2] * sc0_b_hi) +
                                d8_1_c0 * float(d1_lo[2] * sc1_b_lo + d1_hi[2] * sc1_b_hi));
            acc[nt][3] += db * (d8_0_c1 * float(d0_lo[3] * sc0_b_lo + d0_hi[3] * sc0_b_hi) +
                                d8_1_c1 * float(d1_lo[3] * sc1_b_lo + d1_hi[3] * sc1_b_hi));
        }

        if (kbx + 1 < nb) __syncthreads();
    }

    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int lcol_base = nt * 8;
        if (c0 + lcol_base >= ncols) continue;
        u.smem[wp][g][lcol_base + 2 * t] = acc[nt][0];
        u.smem[wp][g][lcol_base + 2 * t + 1] = acc[nt][1];
        u.smem[wp][g + 8][lcol_base + 2 * t] = acc[nt][2];
        u.smem[wp][g + 8][lcol_base + 2 * t + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * nc; idx += 128) {
        const int row = idx & 15;
        const int lcol = idx >> 4;
        if (row0 + row < n_out) {
            y[std::size_t(c0 + lcol) * n_out + row0 + row] =
                (u.smem[0][row][lcol] + u.smem[1][row][lcol]) + (u.smem[2][row][lcol] + u.smem[3][row][lcol]);
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols; (void) row0;
#endif
}

template <int NTILES>
__global__ void __launch_bounds__(128, NTILES == 1 ? 4 : 2)
poly_q6k_mma_fast_cg_smemx_kernel(const WideQ6KBlock* __restrict__ w, const WideQ81Block* x,
                                  float* y, int n_in, int n_out, int ncols) {
    poly_q6k_mma_fast_cg_smemx_body<NTILES>(w, x, y, n_in, n_out, ncols, int(blockIdx.x) * 16);
}

template <int NTILES>
__global__ void __launch_bounds__(128, NTILES == 1 ? 4 : 2)
poly_q6k_mma_fast_cg_smemx_many_kernel(const WideManyArgs args, const WideQ81Block* x, int n_in, int ncols) {
    const int bx = int(blockIdx.x);
    const void* wp = args.w[0];
    float* yp = args.y[0];
    int no = args.n_out[0];
    int b0 = args.blk0[0];
    if (args.n_segs > 3 && bx >= args.blk0[3]) {
        wp = args.w[3];
        yp = args.y[3];
        no = args.n_out[3];
        b0 = args.blk0[3];
    } else if (args.n_segs > 2 && bx >= args.blk0[2]) {
        wp = args.w[2];
        yp = args.y[2];
        no = args.n_out[2];
        b0 = args.blk0[2];
    } else if (args.n_segs > 1 && bx >= args.blk0[1]) {
        wp = args.w[1];
        yp = args.y[1];
        no = args.n_out[1];
        b0 = args.blk0[1];
    }
    poly_q6k_mma_fast_cg_smemx_body<NTILES>(static_cast<const WideQ6KBlock*>(wp), x, yp, n_in, no, ncols,
                                            (bx - b0) * 16);
}
