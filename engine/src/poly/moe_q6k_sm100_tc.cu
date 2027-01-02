// src/poly/moe_q6k_sm100_tc.cu - SM100+ (Blackwell) 128x128 512T Q6_K fused MoE prefill TC kernels.
//
// Strictly gated to SM100+ (major >= 10) with opt-in dynamic SMEM >= 69,920 B (<= 99 KiB):
//   - gu_q6k_sm100_128_k<N_SB_FIXED>  (512T, 128M x 128N, 69,920 B SMEM, cp.async.cg W overlap +
//                                      register-pipelined X + exact int32 half-subblock scale fusion
//                                      + exact 0-ULP expf SwiGLU+clamp+Q8_1 2-pass epilogue)
//   - dn_q6k_sm100_128_k<N_SB_FIXED>  (512T, 128M x 128N, 69,408 B SMEM, swapped grid
//                                      (max_groups, n_embd/128) pinning 128-col out slices in L2
//                                      across concurrent atomicAdd writers + 2-pass coalesced scatter)
// Zero edits to upstream Strata core, zero new switches, 0 spills.
#include "moe_q6k_q80_tc.hpp"

#if defined(STRATA_POLY_NO_SM80_CUDA)

namespace strata::poly::moe_q6k_q80_tc::q6k_sm100_detail {

bool device_supported() noexcept { return false; }
bool launch_gu_128(const Args&, const GroupDesc*, int, const uint8_t*, const float*,
                   uint8_t*, float*, float*, void*) noexcept {
    return false;
}
bool launch_dn_scatter_128(const Args&, const GroupDesc*, int, const uint8_t*, const float*, void*) noexcept {
    return false;
}
void preload_cubins() noexcept {}

}  // namespace strata::poly::moe_q6k_q80_tc::q6k_sm100_detail

#else  // !STRATA_POLY_NO_SM80_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace strata::poly::moe_q6k_q80_tc::q6k_sm100_detail {
namespace {

constexpr int kMaxDevs = 64;
constexpr int kQ6kSbBytes = 210;
constexpr int kQ6kRawStride = 224;  // 14 * 16 B >= max(s_off + 210) = 224 B
constexpr int kTileCn128 = 128;
constexpr int kXSubs = 4;
constexpr int kWLd = kXSubs * 8 + 4;  // 36 uint32_t (144 B/row, bank-conflict free for ldmatrix)
constexpr int kXLd = kXSubs * 8 + 4;
constexpr int kXdStr128 = kTileCn128 / 2 + 1;  // 65 pairs/sub-block
constexpr int kScStr = 5;                      // 5 uint16_t/row (odd stride -> 0 bank conflicts)
constexpr int kEpStr64 = 33;                   // 2-pass 32-col GU epilogue
constexpr int kDnEpStr128 = 65;                // 2-pass 64-col DN epilogue

union GuQ6kSm100Smem128 {
    struct Main {
        alignas(16) uint32_t s_w[128 * kWLd];                 // 18,432 B
        alignas(16) uint32_t s_x[kTileCn128 * kXLd];          // 18,432 B
        alignas(16) uint8_t  s_raw[128][kQ6kRawStride];       // 28,672 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr128];        //  2,080 B
        alignas(4)  uint16_t s_sc[128 * kScStr];              //  1,280 B
        alignas(4)  float    s_wd[128];                       //    512 B
        alignas(4)  int      s_tok[kTileCn128];               //    512 B
    } m;
    struct Ep {
        alignas(16) float    s_ep[2][kTileCn128][kEpStr64];   // 33,792 B
    } e;
};

union DnQ6kSm100Smem128 {
    struct Main {
        alignas(16) uint32_t s_w[128 * kWLd];                 // 18,432 B
        alignas(16) uint32_t s_x[kTileCn128 * kXLd];          // 18,432 B
        alignas(16) uint8_t  s_raw[128][kQ6kRawStride];       // 28,672 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr128];        //  2,080 B
        alignas(4)  uint16_t s_sc[128 * kScStr];              //  1,280 B
        alignas(4)  float    s_wd[128];                       //    512 B
    } m;
    struct Ep {
        alignas(16) float    s_ep[kTileCn128][kDnEpStr128];   // 33,280 B
    } e;
};

static_assert(sizeof(GuQ6kSm100Smem128) == 69920u && sizeof(GuQ6kSm100Smem128) <= 98304u,
              "GuQ6kSm100Smem128 must fit SM100+ opt-in SMEM (<= 96 KiB)");
static_assert(sizeof(DnQ6kSm100Smem128) == 69408u && sizeof(DnQ6kSm100Smem128) <= 98304u,
              "DnQ6kSm100Smem128 must fit SM100+ opt-in SMEM (<= 96 KiB)");

constexpr uint32_t q6k_sub32_const(uint32_t x) noexcept {
    return (x + 0x60606060u) ^ 0x80808080u;
}
static_assert(q6k_sub32_const(0x001F203Fu) == 0xE0FF001Fu,
              "q6k_sub32_const must map {0,31,32,63} -> {-32,-1,0,+31} with zero carry");

std::atomic<int> g_dev_supported[kMaxDevs]{};  // 0 = unknown, 1 = unsupported, 2 = supported

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

bool report_cuda_err(const char* where) noexcept {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[strata-poly] moe_q6k_sm100_tc: %s failed: %s\n", where, cudaGetErrorString(e));
        return false;
    }
    return true;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_cg_full(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void cp_async16_cg_z(void* dst, const void* src, int sz) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32(dst)), "l"(src), "r"(sz));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ uint32_t ld_u16_smem(const uint8_t* p) {
    uint16_t v;
    asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(smem_u32(p)));
    return v;
}

__device__ __forceinline__ float load_f16_smem(const uint8_t* p) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(ld_u16_smem(p))));
}

__device__ __forceinline__ uint32_t ld_u32_smem(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(p)));
    return v;
}

__device__ __forceinline__ void ld_4u32_align2_smem(const uint8_t* p, uint32_t align_sh, uint32_t out[4]) {
    if (align_sh == 0u) {
        out[0] = ld_u32_smem(p + 0);
        out[1] = ld_u32_smem(p + 4);
        out[2] = ld_u32_smem(p + 8);
        out[3] = ld_u32_smem(p + 12);
    } else {
        const uint8_t* const pa = p - 2;
        const uint32_t w0 = ld_u32_smem(pa + 0);
        const uint32_t w1 = ld_u32_smem(pa + 4);
        const uint32_t w2 = ld_u32_smem(pa + 8);
        const uint32_t w3 = ld_u32_smem(pa + 12);
        const uint32_t w4 = ld_u32_smem(pa + 16);
        out[0] = __funnelshift_r(w0, w1, 16);
        out[1] = __funnelshift_r(w1, w2, 16);
        out[2] = __funnelshift_r(w2, w3, 16);
        out[3] = __funnelshift_r(w3, w4, 16);
    }
}

__device__ __forceinline__ uint32_t q6k_sub32(uint32_t x) {
    // Each byte in x is in [0, 63]: adding 0x60 stays in [0x60, 0x9F] (zero carry),
    // then XOR 0x80 produces exact signed two's-complement (x - 32) in [-32, +31].
    return (x + 0x60606060u) ^ 0x80808080u;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t d[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t d[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_s8_k16_zero(int d[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {0, 0, 0, 0};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
}

template <bool IS_GU>
__device__ __forceinline__ void decode_q6k_half_sb_512(
    const uint8_t (*s_raw)[kQ6kRawStride],
    uint32_t* __restrict__ s_w,
    uint16_t* __restrict__ s_sc,
    float* __restrict__ s_wd,
    int r0, int rb_mod16, int k_off, int xh, int tid) {
    // 512 threads = 128 rows * 4 sub-blocks -> 100% utilization, 0 idle threads.
    const int row = tid >> 2;
    const int sb = tid & 3;
    const int ib = xh * 4 + sb;
    const int mat_row = r0 + (IS_GU ? (row & 63) : row);
    const int s_off = (mat_row * rb_mod16 + k_off) & 15;
    const uint8_t* const p = s_raw[row] + s_off;

    const uint32_t align_sh = static_cast<uint32_t>(s_off & 2) << 3;
    const int ql_sh = 4 * (sb >> 1);
    const int qh_sh = 2 * sb;
    const uint8_t* const ql_base = p + 64 * xh + 32 * (sb & 1);
    const uint8_t* const qh_base = p + 128 + 32 * xh;
    uint4* const dst = reinterpret_cast<uint4*>(s_w + row * kWLd + sb * 8);

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint32_t ql[4], qh[4];
        ld_4u32_align2_smem(ql_base + half * 16, align_sh, ql);
        ld_4u32_align2_smem(qh_base + half * 16, align_sh, qh);
        const uint32_t q0 = q6k_sub32(((ql[0] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[0] >> qh_sh) & 0x03030303u) << 4));
        const uint32_t q1 = q6k_sub32(((ql[1] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[1] >> qh_sh) & 0x03030303u) << 4));
        const uint32_t q2 = q6k_sub32(((ql[2] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[2] >> qh_sh) & 0x03030303u) << 4));
        const uint32_t q3 = q6k_sub32(((ql[3] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[3] >> qh_sh) & 0x03030303u) << 4));
        dst[half] = make_uint4(q0, q1, q2, q3);
    }

    s_sc[row * kScStr + sb] = static_cast<uint16_t>(ld_u16_smem(p + 192 + 2 * ib));
    if (xh == 0 && sb == 0) {
        s_wd[row] = load_f16_smem(p + 208);
    }
}

__device__ __forceinline__ void prefetch_x_512(
    const uint8_t* __restrict__ X, const float* __restrict__ XD,
    const int* __restrict__ s_tok, int c0, int cn, int k_stride, int xd_cols,
    int kbx, int xh, int tid, uint4 (&xv)[2], float2& dv) {
    const int c = tid & 7;
    const int r_base = tid >> 3;  // 0..63
    const int x_col = kbx * 256 + xh * 128 + c * 16;
    const int r0 = r_base;
    const int r1 = r_base + 64;
    xv[0] = make_uint4(0u, 0u, 0u, 0u);
    xv[1] = make_uint4(0u, 0u, 0u, 0u);
    if (r0 < cn) {
        const int row0 = s_tok ? s_tok[r0] : (c0 + r0);
        xv[0] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(row0) * k_stride + x_col));
    }
    if (r1 < cn) {
        const int row1 = s_tok ? s_tok[r1] : (c0 + r1);
        xv[1] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(row1) * k_stride + x_col));
    }
    dv = make_float2(0.0f, 0.0f);
    if (tid < 256) {
        const int kb_l = tid >> 6;
        const int p = tid & 63;
        if (2 * p < cn) {
            const int t0 = 2 * p;
            const int t1 = (t0 + 1 < cn) ? (t0 + 1) : (cn - 1);
            const int row0 = s_tok ? s_tok[t0] : (c0 + t0);
            const int row1 = s_tok ? s_tok[t1] : (c0 + t1);
            const int blk = kbx * 8 + xh * 4 + kb_l;
            dv = make_float2(__ldg(XD + static_cast<size_t>(row0) * xd_cols + blk),
                             __ldg(XD + static_cast<size_t>(row1) * xd_cols + blk));
        }
    }
}

__device__ __forceinline__ void store_x_512(
    uint32_t* __restrict__ s_x, float2* __restrict__ s_xd,
    int tid, const uint4 (&xv)[2], float2 dv) {
    const int c = tid & 7;
    const int r_base = tid >> 3;
    // Unconditional store (zeros for r >= cn) keeps s_x 100% initialized for partial-tile ldmatrix.
    *reinterpret_cast<uint4*>(s_x + r_base * kXLd + c * 4) = xv[0];
    *reinterpret_cast<uint4*>(s_x + (r_base + 64) * kXLd + c * 4) = xv[1];
    if (tid < 256) {
        const int kb_l = tid >> 6;
        const int p = tid & 63;
        s_xd[kb_l * kXdStr128 + p] = dv;
    }
}

// 4Mx4N 512T MMA with exact int32 half-subblock scale fusion:
// |c_lo * s_lo + c_hi * s_hi| <= 2 * 65,024 * 128 = 16,646,144 << INT32_MAX (zero overflow, exact).
__device__ __forceinline__ void mma_q6k_128x128_i32sc(
    const uint32_t* __restrict__ s_w, const uint32_t* __restrict__ s_x,
    const uint16_t* __restrict__ s_sc, const float* __restrict__ s_wd,
    const float2* __restrict__ s_xd,
    int row_a0, int row_a1, int cb_warp, int cn, int lane, int g, int tg,
    float (&acc0)[4][4], float (&acc1)[4][4]) {
    if (cb_warp >= cn) return;
    const uint32_t* const a0_ptr = s_w + (row_a0 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    const uint32_t* const a1_ptr = s_w + (row_a1 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    const uint32_t* const b_ptr = s_x + (cb_warp + (lane & 7)) * kXLd + ((lane >> 3) & 1) * 4;

    const float d0_t = s_wd[row_a0 + g];
    const float d0_b = s_wd[row_a0 + g + 8];
    const float d1_t = s_wd[row_a1 + g];
    const float d1_b = s_wd[row_a1 + g + 8];

#pragma unroll 1
    for (int kb_l = 0; kb_l < kXSubs; ++kb_l) {
        uint32_t A0[4], A1[4];
        ldmatrix_x4(A0, a0_ptr + kb_l * 8);
        ldmatrix_x4(A1, a1_ptr + kb_l * 8);

        const uint16_t p0t = s_sc[(row_a0 + g) * kScStr + kb_l];
        const uint16_t p0b = s_sc[(row_a0 + g + 8) * kScStr + kb_l];
        const uint16_t p1t = s_sc[(row_a1 + g) * kScStr + kb_l];
        const uint16_t p1b = s_sc[(row_a1 + g + 8) * kScStr + kb_l];
        const int s0t_l = static_cast<int8_t>(p0t & 0xFFu), s0t_h = static_cast<int8_t>(p0t >> 8);
        const int s0b_l = static_cast<int8_t>(p0b & 0xFFu), s0b_h = static_cast<int8_t>(p0b >> 8);
        const int s1t_l = static_cast<int8_t>(p1t & 0xFFu), s1t_h = static_cast<int8_t>(p1t >> 8);
        const int s1b_l = static_cast<int8_t>(p1b & 0xFFu), s1b_h = static_cast<int8_t>(p1b >> 8);

        const uint32_t* const b_kb = b_ptr + kb_l * 8;
        const float2* const xd_kb = s_xd + kb_l * kXdStr128;

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cb = cb_warp + nt * 8;
            if (cb >= cn) break;
            uint32_t B[2];
            ldmatrix_x2(B, b_kb + nt * 8 * kXLd);
            const float2 x0 = xd_kb[(cb >> 1) + tg];

            int c0l[4], c1l[4], c0h[4], c1h[4];
            mma_s8_k16_zero(c0l, A0[0], A0[1], B[0]);
            mma_s8_k16_zero(c1l, A1[0], A1[1], B[0]);
            mma_s8_k16_zero(c0h, A0[2], A0[3], B[1]);
            mma_s8_k16_zero(c1h, A1[2], A1[3], B[1]);

            acc0[nt][0] = fmaf(static_cast<float>(c0l[0] * s0t_l + c0h[0] * s0t_h), d0_t * x0.x, acc0[nt][0]);
            acc0[nt][1] = fmaf(static_cast<float>(c0l[1] * s0t_l + c0h[1] * s0t_h), d0_t * x0.y, acc0[nt][1]);
            acc0[nt][2] = fmaf(static_cast<float>(c0l[2] * s0b_l + c0h[2] * s0b_h), d0_b * x0.x, acc0[nt][2]);
            acc0[nt][3] = fmaf(static_cast<float>(c0l[3] * s0b_l + c0h[3] * s0b_h), d0_b * x0.y, acc0[nt][3]);
            acc1[nt][0] = fmaf(static_cast<float>(c1l[0] * s1t_l + c1h[0] * s1t_h), d1_t * x0.x, acc1[nt][0]);
            acc1[nt][1] = fmaf(static_cast<float>(c1l[1] * s1t_l + c1h[1] * s1t_h), d1_t * x0.y, acc1[nt][1]);
            acc1[nt][2] = fmaf(static_cast<float>(c1l[2] * s1b_l + c1h[2] * s1b_h), d1_b * x0.x, acc1[nt][2]);
            acc1[nt][3] = fmaf(static_cast<float>(c1l[3] * s1b_l + c1h[3] * s1b_h), d1_b * x0.y, acc1[nt][3]);
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

// ============================================================================================================
// Kernel 1: gu_q6k_sm100_128_k<N_SB_FIXED> (512T, 128M x 128N, 69,920 B opt-in SMEM, 0-ULP expf SwiGLU)
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(512, 1) gu_q6k_sm100_128_k(
    const uint8_t* __restrict__ slot0, const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups, const int32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ X, const float* __restrict__ XD,
    uint8_t* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hds,
    int n_embd, int n_ff, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ unsigned char smem_raw[];
    auto& smem = *reinterpret_cast<GuQ6kSm100Smem128*>(smem_raw);

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g, c0 = gd.start;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tg = lane & 3;
    const int mw = warp >> 2, nw = warp & 3;
    const int cb_warp = nw * 32;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_embd >> 8);
    const int row_bytes = n_sb * kQ6kSbBytes;
    const int xd_cols = n_embd >> 5;
    const int h_xd_cols = n_ff >> 5;
    const int rb_mod16 = (N_SB_FIXED == 8) ? 0 : (row_bytes & 15);
    const size_t mat_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(row_bytes);

    const uint8_t* const gate_base = slot0 + static_cast<size_t>(slot_at[e]);
    const uint8_t* const gate_end = gate_base + mat_bytes;
    const uint8_t* const up_base = gate_end;
    const uint8_t* const up_end = up_base + mat_bytes;

    // Precompute the 4 (row, chunk) indices once outside the kbx loop (eliminates /14 per iter).
    constexpr int kChunks = 14;
    constexpr int kTot = 128 * kChunks;
    int st_r[4], st_c[4];
    const uint8_t* st_row_ptr[4];
    const uint8_t* st_end_ptr[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i = it * 512 + tid;
        if (i < kTot) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const bool is_u = (r >= 64);
            const uint8_t* const base = is_u ? up_base : gate_base;
            st_r[it] = r;
            st_c[it] = c;
            st_row_ptr[it] = base + static_cast<size_t>(r0 + (r & 63)) * static_cast<size_t>(row_bytes);
            st_end_ptr[it] = is_u ? up_end : gate_end;
        } else {
            st_r[it] = -1;
            st_c[it] = 0;
            st_row_ptr[it] = gate_base;
            st_end_ptr[it] = gate_end;
        }
    }

    auto stage_raw = [&](int kbx) {
        if constexpr (N_SB_FIXED == 8) {
            // For n_sb=8, row_bytes=1680 (16B-aligned): k_off=kbx*210, aln_off=kbx*208,
            // and max end offset at kbx=7, c=13 is 1456 + 224 = 1680 == row_bytes (100% in-bounds).
            const size_t aln_off = static_cast<size_t>(kbx) * 208u;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                if (st_r[it] >= 0) {
                    cp_async16_cg_full(smem.m.s_raw[st_r[it]] + st_c[it] * 16,
                                       st_row_ptr[it] + aln_off + static_cast<size_t>(st_c[it]) * 16u);
                }
            }
        } else {
            const size_t k_off = static_cast<size_t>(kbx) * kQ6kSbBytes;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                if (st_r[it] >= 0) {
                    const uint8_t* const src = st_row_ptr[it] + k_off;
                    const uint8_t* const src_aln = reinterpret_cast<const uint8_t*>(
                        reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(15u));
                    const uint8_t* const cp = src_aln + static_cast<size_t>(st_c[it]) * 16u;
                    const uint8_t* const end = st_end_ptr[it];
                    const bool active = (cp < src + kQ6kSbBytes) && (cp < end);
                    int sz = 0;
                    if (active) {
                        const ptrdiff_t rem = end - cp;
                        sz = rem < 16 ? static_cast<int>(rem) : 16;
                    }
                    cp_async16_cg_z(smem.m.s_raw[st_r[it]] + st_c[it] * 16, active ? cp : gate_base, sz);
                }
            }
        }
        cp_commit();
    };

    if (tid < kTileCn128) smem.m.s_tok[tid] = (tid < cn) ? tok_ids[c0 + tid] : -1;
    stage_raw(0);
    __syncthreads();  // publishes s_tok before prefetch_x_512

    uint4 xv[2];
    float2 dv;
    prefetch_x_512(X, XD, smem.m.s_tok, c0, cn, n_embd, xd_cols, 0, 0, tid, xv, dv);

    float acc0[4][4], acc1[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc0[nt][k] = 0.0f;
            acc1[nt][k] = 0.0f;
        }
    }

    const int row_a0 = mw * 32;
    const int row_a1 = mw * 32 + 16;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        const int k_off = (kbx & 7) * 2;
        // Half 0 (sub-blocks 0..3)
        decode_q6k_half_sb_512<true>(smem.m.s_raw, smem.m.s_w, smem.m.s_sc, smem.m.s_wd,
                                     r0, rb_mod16, k_off, 0, tid);
        store_x_512(smem.m.s_x, smem.m.s_xd, tid, xv, dv);
        __syncthreads();

        prefetch_x_512(X, XD, smem.m.s_tok, c0, cn, n_embd, xd_cols, kbx, 1, tid, xv, dv);
        mma_q6k_128x128_i32sc(smem.m.s_w, smem.m.s_x, smem.m.s_sc, smem.m.s_wd, smem.m.s_xd,
                              row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);
        __syncthreads();

        // Half 1 (sub-blocks 4..7): decode s_raw -> s_w, then overlap cp.async(kbx+1) with xh=1 MMA.
        decode_q6k_half_sb_512<true>(smem.m.s_raw, smem.m.s_w, smem.m.s_sc, smem.m.s_wd,
                                     r0, rb_mod16, k_off, 1, tid);
        store_x_512(smem.m.s_x, smem.m.s_xd, tid, xv, dv);
        __syncthreads();

        if (kbx + 1 < n_sb) {
            stage_raw(kbx + 1);
            prefetch_x_512(X, XD, smem.m.s_tok, c0, cn, n_embd, xd_cols, kbx + 1, 0, tid, xv, dv);
        }
        mma_q6k_128x128_i32sc(smem.m.s_w, smem.m.s_x, smem.m.s_sc, smem.m.s_wd, smem.m.s_xd,
                              row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);
        if (kbx + 1 < n_sb) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    // 2-pass 32-col epilogue (union Ep reuse protected by __syncthreads() on each pass).
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        if (cb_warp < cn && ((mw & 1) == pass)) {
            const int is_up = mw >> 1;
            const int mr0 = g, mr1 = g + 8, mr2 = g + 16, mr3 = g + 24;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int cb = cb_warp + nt * 8;
                if (cb >= cn) break;
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const int tl = cb + 2 * tg + l;
                    if (tl < cn) {
                        smem.e.s_ep[is_up][tl][mr0] = acc0[nt][l];
                        smem.e.s_ep[is_up][tl][mr1] = acc0[nt][2 + l];
                        smem.e.s_ep[is_up][tl][mr2] = acc1[nt][l];
                        smem.e.s_ep[is_up][tl][mr3] = acc1[nt][2 + l];
                    }
                }
            }
        }
        __syncthreads();

        const int col_base = r0 + pass * 32;
        const int q_blk = col_base >> 5;
        for (int tl = warp; tl < cn; tl += 16) {
            const float gv = fminf(smem.e.s_ep[0][tl][lane], limit);
            const float uv = fminf(fmaxf(smem.e.s_ep[1][tl][lane], -limit), limit);
            const float v = (gv / (1.0f + expf(-gv))) * uv;
            float am = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float d_inv = 127.0f / am;
            const int code = (am == 0.0f) ? 0 : static_cast<int>(roundf(v * d_inv));
            int sum = code;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            uint32_t w = static_cast<uint32_t>(code & 255) << (8 * (lane & 3));
            w |= __shfl_xor_sync(0xffffffffu, w, 1);
            w |= __shfl_xor_sync(0xffffffffu, w, 2);
            const size_t entry = static_cast<size_t>(c0 + tl);
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(hq)[(entry * static_cast<size_t>(n_ff) + col_base + lane) / 4] = w;
            }
            if (lane == 0) {
                const float sc = (am == 0.0f) ? 0.0f : (1.0f / d_inv);
                const size_t idx = entry * static_cast<size_t>(h_xd_cols) + q_blk;
                hd[idx] = sc;
                hds[idx] = sc * static_cast<float>(sum);
            }
        }
    }
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)X; (void)XD;
    (void)hq; (void)hd; (void)hds; (void)n_embd; (void)n_ff; (void)limit;
#endif
}

// ============================================================================================================
// Kernel 2: dn_q6k_sm100_128_k<N_SB_FIXED> (512T, 128M x 128N, 69,408 B SMEM, SWAPPED GRID L2-pinned)
// Grid: (max_groups, n_embd / 128) — consecutive CTAs pin 128-col out slices in L2 across atomicAdd writers.
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(512, 1) dn_q6k_sm100_128_k(
    const uint8_t* __restrict__ slot0, const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups, const int32_t* __restrict__ tok_ids,
    const float* __restrict__ row_w,
    const uint8_t* __restrict__ HQ, const float* __restrict__ HD,
    float* __restrict__ out, size_t down_off,
    int n_embd, int n_ff, int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ unsigned char smem_raw[];
    auto& smem = *reinterpret_cast<DnQ6kSm100Smem128*>(smem_raw);

    const GroupDesc gd = groups[blockIdx.x];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g, c0 = gd.start;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tg = lane & 3;
    const int mw = warp >> 2, nw = warp & 3;
    const int cb_warp = nw * 32;
    const int r0 = static_cast<int>(blockIdx.y) * 128;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kQ6kSbBytes;
    const int hd_cols = n_ff >> 5;
    const int rb_mod16 = row_bytes & 15;
    const size_t mat_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(row_bytes);

    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;
    const uint8_t* const dn_end = dn_base + mat_bytes;

    constexpr int kChunks = 14;
    constexpr int kTot = 128 * kChunks;
    int st_r[4], st_c[4];
    const uint8_t* st_row_ptr[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i = it * 512 + tid;
        if (i < kTot) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            st_r[it] = r;
            st_c[it] = c;
            st_row_ptr[it] = dn_base + static_cast<size_t>(r0 + r) * static_cast<size_t>(row_bytes);
        } else {
            st_r[it] = -1;
            st_c[it] = 0;
            st_row_ptr[it] = dn_base;
        }
    }

    auto stage_raw = [&](int kbx) {
        const size_t k_off = static_cast<size_t>(kbx) * kQ6kSbBytes;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (st_r[it] >= 0) {
                const uint8_t* const src = st_row_ptr[it] + k_off;
                const uint8_t* const src_aln = reinterpret_cast<const uint8_t*>(
                    reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(15u));
                const uint8_t* const cp = src_aln + static_cast<size_t>(st_c[it]) * 16u;
                const bool active = (cp < src + kQ6kSbBytes) && (cp < dn_end);
                int sz = 0;
                if (active) {
                    const ptrdiff_t rem = dn_end - cp;
                    sz = rem < 16 ? static_cast<int>(rem) : 16;
                }
                cp_async16_cg_z(smem.m.s_raw[st_r[it]] + st_c[it] * 16, active ? cp : dn_base, sz);
            }
        }
        cp_commit();
    };

    stage_raw(0);
    uint4 xv[2];
    float2 dv;
    prefetch_x_512(HQ, HD, nullptr, c0, cn, n_ff, hd_cols, 0, 0, tid, xv, dv);

    float acc0[4][4], acc1[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc0[nt][k] = 0.0f;
            acc1[nt][k] = 0.0f;
        }
    }

    const int row_a0 = mw * 32;
    const int row_a1 = mw * 32 + 16;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        const int k_off = (kbx & 7) * 2;
        decode_q6k_half_sb_512<false>(smem.m.s_raw, smem.m.s_w, smem.m.s_sc, smem.m.s_wd,
                                      r0, rb_mod16, k_off, 0, tid);
        store_x_512(smem.m.s_x, smem.m.s_xd, tid, xv, dv);
        __syncthreads();

        prefetch_x_512(HQ, HD, nullptr, c0, cn, n_ff, hd_cols, kbx, 1, tid, xv, dv);
        mma_q6k_128x128_i32sc(smem.m.s_w, smem.m.s_x, smem.m.s_sc, smem.m.s_wd, smem.m.s_xd,
                              row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);
        __syncthreads();

        decode_q6k_half_sb_512<false>(smem.m.s_raw, smem.m.s_w, smem.m.s_sc, smem.m.s_wd,
                                      r0, rb_mod16, k_off, 1, tid);
        store_x_512(smem.m.s_x, smem.m.s_xd, tid, xv, dv);
        __syncthreads();

        if (kbx + 1 < n_sb) {
            stage_raw(kbx + 1);
            prefetch_x_512(HQ, HD, nullptr, c0, cn, n_ff, hd_cols, kbx + 1, 0, tid, xv, dv);
        }
        mma_q6k_128x128_i32sc(smem.m.s_w, smem.m.s_x, smem.m.s_sc, smem.m.s_wd, smem.m.s_xd,
                              row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);
        if (kbx + 1 < n_sb) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    // 2-pass 64-col coalesced weighted scatter epilogue.
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        if (cb_warp < cn && ((mw >> 1) == pass)) {
            const int mr_base = (mw & 1) * 32;
            const int mr0 = mr_base + g, mr1 = mr0 + 8, mr2 = mr0 + 16, mr3 = mr0 + 24;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int cb = cb_warp + nt * 8;
                if (cb >= cn) break;
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const int tl = cb + 2 * tg + l;
                    if (tl < cn) {
                        smem.e.s_ep[tl][mr0] = acc0[nt][l];
                        smem.e.s_ep[tl][mr1] = acc0[nt][2 + l];
                        smem.e.s_ep[tl][mr2] = acc1[nt][l];
                        smem.e.s_ep[tl][mr3] = acc1[nt][2 + l];
                    }
                }
            }
        }
        __syncthreads();

        const int col_base = r0 + pass * 64;
        for (int tl = warp; tl < cn; tl += 16) {
            const int dst_tok = __ldg(tok_ids + c0 + tl);
            if (dst_tok < 0 || dst_tok >= acc_rows) continue;
            const float w = __ldg(row_w + c0 + tl);
            float* const y_row = out + static_cast<size_t>(dst_tok) * static_cast<size_t>(n_embd) + col_base;
            atomicAdd(y_row + lane, smem.e.s_ep[tl][lane] * w);
            atomicAdd(y_row + lane + 32, smem.e.s_ep[tl][lane + 32] * w);
        }
    }
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)row_w;
    (void)HQ; (void)HD; (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

bool check_kernel_sm100_optin(const void* fn, int smem_bytes, bool& ok) noexcept {
    cudaFuncAttributes fa{};
    const cudaError_t err = cudaFuncGetAttributes(&fa, fn);
    if (err == cudaErrorStreamCaptureUnsupported || err == cudaErrorStreamCaptureInvalidated) {
        (void) cudaGetLastError();
        return false;
    }
    if (err != cudaSuccess || fa.binaryVersion < 80) {
        (void) cudaGetLastError();
        ok = false;
        return true;
    }
    const cudaError_t se = cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    if (se == cudaErrorStreamCaptureUnsupported || se == cudaErrorStreamCaptureInvalidated) {
        (void) cudaGetLastError();
        return false;
    }
    if (se != cudaSuccess) {
        (void) cudaGetLastError();
        ok = false;
    }
    return true;
}

}  // namespace

bool device_supported() noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) return false;
    const int cached = g_dev_supported[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;
    int major = 0, max_optin = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    bool ok = (major >= 10) && (max_optin >= static_cast<int>(sizeof(GuQ6kSm100Smem128)));
    if (ok) {
        if (!check_kernel_sm100_optin(reinterpret_cast<const void*>(gu_q6k_sm100_128_k<8>),
                                      static_cast<int>(sizeof(GuQ6kSm100Smem128)), ok) ||
            !check_kernel_sm100_optin(reinterpret_cast<const void*>(gu_q6k_sm100_128_k<0>),
                                      static_cast<int>(sizeof(GuQ6kSm100Smem128)), ok) ||
            !check_kernel_sm100_optin(reinterpret_cast<const void*>(dn_q6k_sm100_128_k<2>),
                                      static_cast<int>(sizeof(DnQ6kSm100Smem128)), ok) ||
            !check_kernel_sm100_optin(reinterpret_cast<const void*>(dn_q6k_sm100_128_k<0>),
                                      static_cast<int>(sizeof(DnQ6kSm100Smem128)), ok)) {
            return false;
        }
    }
    g_dev_supported[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

bool launch_gu_128(const Args& a, const GroupDesc* groups, int max_groups,
                   const uint8_t* x_q, const float* x_d,
                   uint8_t* h_q, float* h_d, float* h_ds, void* stream) noexcept {
    if (!device_supported()) return false;
    cudaStream_t s = cs(stream);
    const dim3 grid(static_cast<unsigned>(a.n_ff / 64), static_cast<unsigned>(max_groups));
    if (a.n_embd == 2048) {
        gu_q6k_sm100_128_k<8><<<grid, 512, sizeof(GuQ6kSm100Smem128), s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
            h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
    } else {
        gu_q6k_sm100_128_k<0><<<grid, 512, sizeof(GuQ6kSm100Smem128), s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
            h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
    }
    return report_cuda_err("gu_q6k_sm100_128_k");
}

bool launch_dn_scatter_128(const Args& a, const GroupDesc* groups, int max_groups,
                           const uint8_t* h_q, const float* h_d, void* stream) noexcept {
    if (!device_supported()) return false;
    cudaStream_t s = cs(stream);
    const dim3 grid(static_cast<unsigned>(max_groups), static_cast<unsigned>(a.n_embd / 128));
    if (a.n_ff == 512) {
        dn_q6k_sm100_128_k<2><<<grid, 512, sizeof(DnQ6kSm100Smem128), s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
            a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
    } else {
        dn_q6k_sm100_128_k<0><<<grid, 512, sizeof(DnQ6kSm100Smem128), s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
            a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
    }
    return report_cuda_err("dn_q6k_sm100_128_k");
}

void preload_cubins() noexcept {
    (void) device_supported();
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gu_q6k_sm100_128_k<8>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q6k_sm100_128_k<2>));
}

}  // namespace strata::poly::moe_q6k_q80_tc::q6k_sm100_detail

#endif  // !STRATA_POLY_NO_SM80_CUDA
