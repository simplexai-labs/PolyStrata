// src/poly/nemotron_h_mamba2.cu - CUDA kernels for NVIDIA Nemotron-H Mamba-2 SSM and ReLU^2 activation.
#include "nemotron_h.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>
#include <cmath>

namespace strata::poly {
namespace {

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float* m2_snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    return (snap && row < 32 && ((snaps >> row) & 1u))
        ? snap + (size_t) __popc(snaps & ((1u << row) - 1u)) * stride
        : nullptr;
}

// Causal 1D convolution over xBC (d_xbc channels, d_conv=4 taps) across n_tokens sequential tokens.
// zxBCdt layout: [n_tokens, d_in_proj], where xBC starts at offset d_inner in each token row.
// conv_state layout: [d_conv - 1, d_xbc] (row-major: oldest tap at 0, most recent at d_conv - 2).
// conv_w layout in GGUF: [d_xbc, d_conv] (ne[0]=d_conv contiguous per channel).
__global__ void mamba2_conv_silu_kernel(const float* __restrict__ zxBCdt, int d_in_proj, int d_inner,
                                        int d_xbc, int d_conv,
                                        float* __restrict__ conv_state,
                                        const float* __restrict__ conv_w,
                                        const float* __restrict__ conv_b,
                                        float* __restrict__ xbc_out,
                                        int n_tokens,
                                        float* __restrict__ snap, size_t snap_stride, unsigned snap_bits) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_xbc) return;

    const float* w = conv_w + (size_t) c * d_conv;
    const float b = conv_b ? conv_b[c] : 0.0f;

    // Load d_conv - 1 (= 3) past taps into registers.
    float s0 = conv_state[0 * (size_t) d_xbc + c];
    float s1 = conv_state[1 * (size_t) d_xbc + c];
    float s2 = conv_state[2 * (size_t) d_xbc + c];

    for (int t = 0; t < n_tokens; ++t) {
        const float cur = zxBCdt[(size_t) t * d_in_proj + d_inner + c];
        const float acc = s0 * w[0] + s1 * w[1] + s2 * w[2] + cur * w[3] + b;
        xbc_out[(size_t) t * d_xbc + c] = d_silu(acc);
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (float* m = m2_snap_of(snap, snap_stride, snap_bits, t)) {
            m[0 * (size_t) d_xbc + c] = s0;
            m[1 * (size_t) d_xbc + c] = s1;
            m[2 * (size_t) d_xbc + c] = s2;
        }
    }

    conv_state[0 * (size_t) d_xbc + c] = s0;
    conv_state[1 * (size_t) d_xbc + c] = s1;
    conv_state[2 * (size_t) d_xbc + c] = s2;
}

// Mamba-2 SSM scan + D skip + SiLU(z) gate.
// One block per (head, p) pair? Even better: grid = n_head (64), block = head_dim (64) threads -> each thread
// owns one p in [0..head_dim-1] and keeps state[d_state] in registers/local or loops cleanly!
// Wait: d_state = 128 floats = 512 bytes per thread; 64 threads * 128 regs spills.
// Better: grid = dim3(n_head, head_dim) (64 x 64 = 4096 blocks), block = 128 threads (1 thread per state dim s)!
// Each block loads state[h, p, 0..127] into 1 register per thread -> ZERO register spill, 100% coalesced!
__global__ void mamba2_scan_gate_kernel(const float* __restrict__ zxBCdt, int d_in_proj,
                                        const float* __restrict__ xbc,
                                        float* __restrict__ ssm_state,
                                        const float* __restrict__ dt_b,
                                        const float* __restrict__ ssm_a,
                                        const float* __restrict__ ssm_d,
                                        float* __restrict__ y_out,
                                        int d_inner, int d_state, int n_head, int n_group,
                                        int n_tokens,
                                        float* __restrict__ snap, size_t snap_stride, unsigned snap_bits) {
    const int h = blockIdx.x;
    const int p = blockIdx.y;
    const int s = threadIdx.x;
    const int head_dim = d_inner / n_head;
    const int g = h / (n_head / n_group);
    const int d_xbc = d_inner + 2 * n_group * d_state;
    const int dt_off = 2 * d_inner + 2 * n_group * d_state;

    const size_t st_idx = ((size_t) h * head_dim + p) * d_state + s;
    float* st_ptr = ssm_state + st_idx;
    float st = *st_ptr;
    const float a_val = ssm_a[h];
    const float d_val = ssm_d[h];
    const float dt_bias = dt_b[h];

    __shared__ float smem[4];  // for 4-warp reduction (128 threads = 4 warps)

    for (int t = 0; t < n_tokens; ++t) {
        const float* zx_row = zxBCdt + (size_t) t * d_in_proj;
        const float* xbc_row = xbc + (size_t) t * d_xbc;

        const float dt_raw = zx_row[dt_off + h] + dt_bias;
        const float dt_sp = (dt_raw <= 20.0f) ? log1pf(expf(dt_raw)) : dt_raw;
        const float dA = expf(dt_sp * a_val);

        const float x_val = xbc_row[h * head_dim + p];
        const float b_val = xbc_row[d_inner + g * d_state + s];
        const float c_val = xbc_row[d_inner + n_group * d_state + g * d_state + s];

        st = st * dA + (b_val * x_val * dt_sp);
        if (float* m = m2_snap_of(snap, snap_stride, snap_bits, t)) {
            m[st_idx] = st;
        }
        float prod = st * c_val;

        // Warp reduce sum over 128 threads (4 warps).
        for (int offset = 16; offset > 0; offset >>= 1) {
            prod += __shfl_down_sync(0xffffffff, prod, offset);
        }
        const int lane = s & 31;
        const int warp = s >> 5;
        if (lane == 0) smem[warp] = prod;
        __syncthreads();

        if (s == 0) {
            float y = smem[0] + smem[1] + smem[2] + smem[3];
            y += x_val * d_val;
            const float z_val = zx_row[h * head_dim + p];
            y_out[(size_t) t * d_inner + h * head_dim + p] = y * d_silu(z_val);
        }
        __syncthreads();
    }

    *st_ptr = st;
}

// Grouped RMSNorm in-place on y_out: [n_tokens, n_group, group_dim], multiplied by ssm_norm [n_group, group_dim].
__global__ void mamba2_group_rmsnorm_kernel(float* __restrict__ y, const float* __restrict__ norm_w,
                                            int d_inner, int n_group, float eps) {
    const int g = blockIdx.x;
    const int t = blockIdx.y;
    const int group_dim = d_inner / n_group;
    float* row = y + (size_t) t * d_inner + (size_t) g * group_dim;
    const float* w = norm_w + (size_t) g * group_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
        const float v = row[i];
        sum_sq += v * v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int k = 0; k < nwarps; ++k) tot += smem[k];
        inv_rms = rsqrtf(tot / (float) group_dim + eps);
    }
    __syncthreads();

    const float sc = inv_rms;
    for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
        row[i] = row[i] * sc * w[i];
    }
}

__global__ void relu2_vec_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = in[i] > 0.0f ? in[i] : 0.0f;
        out[i] = v * v;
    }
}

__global__ void relu2_rows_kernel(const float* __restrict__ gate_up, float* __restrict__ out,
                                  int n, int rows, ExpertScales scales) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = blockIdx.y;
    const float sc = scales.up ? scales.up[scales.ids ? scales.ids[r] : scales.e[r]] : 1.0f;
    const float v = gate_up[(size_t) r * (size_t) (2 * n) + i] * sc;
    const float pos = v > 0.0f ? v : 0.0f;
    out[(size_t) r * (size_t) n + i] = pos * pos;
}

}  // namespace

void relu2_rows(const float* gate_up, float* out, int n, int rows, void* stream, const ExpertScales* scales) {
    if (n <= 0 || rows <= 0) return;
    const ExpertScales s = scales ? *scales : ExpertScales{};
    const int threads = 256;
    relu2_rows_kernel<<<dim3((unsigned) ((n + threads - 1) / threads), (unsigned) rows), threads, 0, cs(stream)>>>(
        gate_up, out, n, rows, s);
}

void mamba2_conv_silu(const float* zxBCdt, int d_in_proj, int d_inner, int d_xbc, int d_conv,
                      float* conv_state, const float* conv_w, const float* conv_b,
                      float* xbc_out, int n_tokens, void* stream,
                      float* snap, size_t snap_stride, unsigned snap_bits) {
    if (n_tokens <= 0) return;
    const int threads = 256;
    const int blocks = (d_xbc + threads - 1) / threads;
    mamba2_conv_silu_kernel<<<blocks, threads, 0, cs(stream)>>>(
        zxBCdt, d_in_proj, d_inner, d_xbc, d_conv, conv_state, conv_w, conv_b, xbc_out, n_tokens,
        snap, snap_stride, snap_bits);
}

void mamba2_scan_norm_gate(const float* zxBCdt, int d_in_proj, const float* xbc,
                           float* ssm_state, const float* dt_b, const float* ssm_a,
                           const float* ssm_d, const float* ssm_norm,
                           float* y_out, int d_inner, int d_state, int n_head, int n_group,
                           float rms_eps, int n_tokens, void* stream,
                           float* snap, size_t snap_stride, unsigned snap_bits) {
    if (n_tokens <= 0) return;
    const int head_dim = d_inner / n_head;
    mamba2_scan_gate_kernel<<<dim3(n_head, head_dim), d_state, 0, cs(stream)>>>(
        zxBCdt, d_in_proj, xbc, ssm_state, dt_b, ssm_a, ssm_d, y_out,
        d_inner, d_state, n_head, n_group, n_tokens,
        snap, snap_stride, snap_bits);
    if (ssm_norm) {
        mamba2_group_rmsnorm_kernel<<<dim3(n_group, n_tokens), 256, 0, cs(stream)>>>(
            y_out, ssm_norm, d_inner, n_group, rms_eps);
    }
}

void relu2_vec(const float* in, float* out, int n, void* stream) {
    if (n <= 0) return;
    const int threads = 256;
    relu2_vec_kernel<<<(n + threads - 1) / threads, threads, 0, cs(stream)>>>(in, out, n);
}

}  // namespace strata::poly
