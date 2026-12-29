// src/poly/raon1.cu - the kernels only Raon-1's layers use (raon1_kernels.hpp).  CUDA.
//
// The math follows KRAFTON's llama.cpp fork (branch raon-1-mini, src/models/raon1.cpp): its mHC read with the
// Helmert-chart combination, RDA's write gate, and the absorbed MLA over a cache of normed latents with NoPE keys.
#include "raon1_kernels.hpp"

#if !defined(STRATA_USE_HIP)

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int HC = 4;                      // the residual streams; raon1.cpp checks the file has 4
constexpr int NM = HC - 1;                 // Helmert coordinates a side
constexpr int N_MIX = 2 * HC + NM * NM;    // pre, post, then the combination's coordinates: 17

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }
inline int grid(size_t n, int per) { return (int) ((n + (size_t) per - 1) / (size_t) per); }

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void blas_ok(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cuBLAS error " + std::to_string((int) s));
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
// log(1 + e^x) without overflow
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// The sum of a block's values (blockDim.x a multiple of 32, at most 1024), in every thread.
__device__ float block_sum(float v, float* part) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = lane < warps ? part[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    return s;
}

__device__ float block_max(float v, float* part) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = lane < warps ? part[lane] : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffff, s, o));
    return s;
}

// mix[o] = fn row o . r (o < N_MIX), mix[N_MIX] = sum of r^2: a block a token
__global__ void __launch_bounds__(512) raon_hc_mix_kernel(const float* __restrict__ r, const float* __restrict__ fn,
                                                          float* __restrict__ mix, int n) {
    __shared__ float part[32];
    r += size_t(blockIdx.x) * n;
    mix += size_t(blockIdx.x) * (N_MIX + 1);
    float acc[N_MIX + 1];
#pragma unroll
    for (int o = 0; o <= N_MIX; ++o) acc[o] = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = r[i];
#pragma unroll
        for (int o = 0; o < N_MIX; ++o) acc[o] += fn[size_t(o) * n + i] * v;
        acc[N_MIX] += v * v;
    }
#pragma unroll
    for (int o = 0; o <= N_MIX; ++o) {
        const float s = block_sum(acc[o], part);
        if (threadIdx.x == 0) mix[o] = s;
    }
}

// The Helmert basis of the sum-zero subspace: column j of H (HC x NM).
__device__ __forceinline__ float helmert(int i, int j) {
    const float v = i <= j ? 1.0f : (i == j + 1 ? -float(j + 1) : 0.0f);
    return v / sqrtf(float((j + 1) * (j + 2)));
}

__global__ void raon_hc_read_kernel(const float* __restrict__ r, const float* __restrict__ mix,
                                    const float* __restrict__ scale, const float* __restrict__ base,
                                    float* __restrict__ hcw, float* __restrict__ cur, int n_embd, float hc_eps,
                                    float magnitude) {
    __shared__ float pre[HC];
    r += size_t(blockIdx.y) * HC * n_embd;
    mix += size_t(blockIdx.y) * (N_MIX + 1);
    hcw += size_t(blockIdx.y) * (HC + HC * HC);
    cur += size_t(blockIdx.y) * n_embd;
    if (threadIdx.x == 0) {
        const float rs = 1.0f / sqrtf(mix[N_MIX] / float(HC * n_embd) + hc_eps);
        for (int h = 0; h < HC; ++h) pre[h] = sigmoidf(mix[h] * rs * scale[0] + base[h]);
        if (blockIdx.x == 0) {
            for (int h = 0; h < HC; ++h) hcw[h] = magnitude * sigmoidf(mix[HC + h] * rs * scale[1] + base[HC + h]);
            // z: the NM x NM coordinates, z[j + NM * k]; m = H z H^T (HC x HC); e(dst, src) as ggml holds it is
            // m[src][dst], so comb[dst + HC * src] = m[src][dst]
            float z[NM * NM];
            for (int f = 0; f < NM * NM; ++f) z[f] = mix[2 * HC + f] * rs * scale[2] + base[2 * HC + f];
            float e[HC * HC];
            float most = -INFINITY;
            for (int src = 0; src < HC; ++src)
                for (int dst = 0; dst < HC; ++dst) {
                    float s = 0.0f;
                    for (int j = 0; j < NM; ++j)
                        for (int k = 0; k < NM; ++k) s += helmert(src, j) * z[j + NM * k] * helmert(dst, k);
                    e[dst + HC * src] = s;
                    const float chart = (dst == src ? 0.5f : 0.0f) + 0.5f / HC;
                    most = fmaxf(most, -s / chart);
                }
            const float rho = 1.0f + fmaxf(most, 0.0f);
            const float gamma = sigmoidf(scale[3]);
            for (int src = 0; src < HC; ++src)
                for (int dst = 0; dst < HC; ++dst) {
                    const float id = dst == src ? 1.0f : 0.0f;
                    const float phi = e[dst + HC * src] / rho + id * 0.5f + 0.5f / HC;
                    hcw[HC + dst + HC * src] = id + gamma * (phi - id);
                }
        }
    }
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float s = 0.0f;
    for (int h = 0; h < HC; ++h) s += r[size_t(h) * n_embd + i] * pre[h];
    cur[i] = s;
}

__global__ void rda_scale_v_kernel(float* __restrict__ v, size_t stride, const float* __restrict__ beta,
                                   const float* __restrict__ delta, int head_dim, int n_head) {
    const int row = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= head_dim * n_head) return;
    const int h = i / head_dim;
    const float b = beta[size_t(row) * n_head + h], d = delta[size_t(row) * n_head + h];
    v[size_t(row) * stride + i] *= expf(softplusf(-b) - softplusf(-(b + d)));
}

__global__ void mla_q_nope_kernel(const float* __restrict__ q, float* __restrict__ qn, int nope, int dim_k,
                                  int n_head) {
    const int row = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nope * n_head) return;
    const int h = i / nope, d = i % nope;
    qn[size_t(row) * n_head * nope + i] = q[size_t(row) * n_head * dim_k + size_t(h) * dim_k + d];
}

__global__ void mla_q_full_kernel(const float* __restrict__ qabs, const float* __restrict__ q, float* __restrict__ qf,
                                  int rank, int nope, int dim_k, int n_head) {
    const int extra = dim_k - nope, dim = rank + extra;
    const int row = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim * n_head) return;
    const int h = i / dim, d = i % dim;
    qf[size_t(row) * n_head * dim + i] =
        d < rank ? qabs[size_t(row) * n_head * rank + size_t(h) * rank + d]
                 : q[size_t(row) * n_head * dim_k + size_t(h) * dim_k + nope + (d - rank)];
}

__global__ void mla_store_kernel(const float* __restrict__ kv, const float* __restrict__ w, half* __restrict__ cache,
                                 int rank, int extra, float eps) {
    __shared__ float part[32];
    const int dim = rank + extra;
    kv += size_t(blockIdx.x) * dim;
    cache += size_t(blockIdx.x) * dim;
    float s = 0.0f;
    for (int i = threadIdx.x; i < rank; i += blockDim.x) s += kv[i] * kv[i];
    s = block_sum(s, part);
    const float rs = 1.0f / sqrtf(s / float(rank) + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        cache[i] = __float2half(i < rank ? kv[i] * rs * w[i] : kv[i]);
}

__global__ void to_half_kernel(const float* __restrict__ x, half* __restrict__ y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

// One block of keys of the online softmax (flash attention's, over cuBLAS products).  Row j of the scores (len
// keys from key kb0, ld apart) is query row j's: token j / n_head of the chunk, which sees the keys before seen0 +
// j / n_head + 1.  m and l are the row's running maximum and sum; alpha gets what its output so far is scaled by.
__global__ void mla_online_kernel(const float* __restrict__ score, half* __restrict__ p, int len, int n_head,
                                  long long seen0, long long kb0, float* __restrict__ m, float* __restrict__ l,
                                  float* __restrict__ alpha, int first_block) {
    __shared__ float part[32];
    const int j = blockIdx.x;
    const float* s = score + size_t(j) * len;
    half* pr = p + size_t(j) * len;
    const long long seen = seen0 + j / n_head + 1 - kb0;
    const int valid = seen <= 0 ? 0 : seen < len ? (int) seen : len;
    float mx = -INFINITY;
    for (int k = threadIdx.x; k < valid; k += blockDim.x) mx = fmaxf(mx, s[k]);
    mx = block_max(mx, part);
    const float m_old = first_block ? -INFINITY : m[j];
    const float m_new = fmaxf(m_old, mx);
    float sum = 0.0f;
    for (int k = threadIdx.x; k < len; k += blockDim.x) {
        const float e = k < valid ? expf(s[k] - m_new) : 0.0f;
        pr[k] = __float2half(e);
        sum += e;
    }
    sum = block_sum(sum, part);
    if (threadIdx.x == 0) {
        const float a = first_block ? 0.0f : expf(m_old - m_new);
        alpha[j] = a;
        m[j] = m_new;
        l[j] = (first_block ? 0.0f : l[j] * a) + sum;
    }
}

// o[j][i] *= alpha[j], or with `divide`, /= l[j]: rows of `rank` values
__global__ void mla_rescale_kernel(float* __restrict__ o, const float* __restrict__ f, int rank, int divide) {
    const int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rank) return;
    const float v = f[j];
    o[size_t(j) * rank + i] = divide ? o[size_t(j) * rank + i] / v : o[size_t(j) * rank + i] * v;
}

__global__ void raon_situ_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out,
                                 size_t n, float beta, float lb) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    float uv = u[i];
    if (lb > 0.0f) uv = lb * tanhf(uv / lb);
    out[i] = beta * tanhf(gv / beta) * sigmoidf(gv) * uv;
}

__global__ void add_scaled_rows_kernel(const float* __restrict__ v, float alpha, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[size_t(blockIdx.y) * n + i] += alpha * v[i];
}

__global__ void mul_sigmoid_kernel(const float* __restrict__ g, float* __restrict__ y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= sigmoidf(g[i]);
}

constexpr size_t kAlign = 256;
inline size_t up(size_t b) { return (b + kAlign - 1) / kAlign * kAlign; }

}  // namespace

void raon_hc_pre(const float* r, const float* fn, const float* scale, const float* base, float* mix, float* hcw,
                 float* cur, int n_embd, int rows, float hc_eps, float magnitude, void* stream) {
    if (rows <= 0) return;
    raon_hc_mix_kernel<<<rows, 512, 0, cs(stream)>>>(r, fn, mix, HC * n_embd);
    raon_hc_read_kernel<<<dim3(grid(n_embd, 256), rows), 256, 0, cs(stream)>>>(r, mix, scale, base, hcw, cur, n_embd,
                                                                              hc_eps, magnitude);
    launched("raon_hc_pre");
}

void rda_scale_v(float* v, size_t stride, const float* beta, const float* delta, int head_dim, int n_head, int rows,
                 void* stream) {
    if (rows <= 0) return;
    rda_scale_v_kernel<<<dim3(grid((size_t) head_dim * n_head, 256), rows), 256, 0, cs(stream)>>>(v, stride, beta,
                                                                                                  delta, head_dim,
                                                                                                  n_head);
    launched("rda_scale_v");
}

void mla_q_nope(const float* q, float* qn, int nope, int dim_k, int n_head, int rows, void* stream) {
    if (rows <= 0) return;
    mla_q_nope_kernel<<<dim3(grid((size_t) nope * n_head, 256), rows), 256, 0, cs(stream)>>>(q, qn, nope, dim_k, n_head);
    launched("mla_q_nope");
}

void mla_q_full(const float* qabs, const float* q, float* qf, int rank, int nope, int dim_k, int n_head, int rows,
                void* stream) {
    if (rows <= 0) return;
    const size_t dim = (size_t) rank + dim_k - nope;
    mla_q_full_kernel<<<dim3(grid(dim * n_head, 256), rows), 256, 0, cs(stream)>>>(qabs, q, qf, rank, nope, dim_k,
                                                                                  n_head);
    launched("mla_q_full");
}

void mla_store(const float* kv, const float* w, uint16_t* cache, int rank, int extra, int64_t pos, int rows, float eps,
               void* stream) {
    if (rows <= 0) return;
    mla_store_kernel<<<rows, 256, 0, cs(stream)>>>(kv, w, (half*) cache + size_t(pos) * (rank + extra), rank, extra, eps);
    launched("mla_store");
}

size_t mla_work_bytes(int n_head, int dim, int rows, size_t score_floats) {
    return up((size_t) rows * n_head * dim * sizeof(half)) + up(score_floats * sizeof(float)) +
           up(score_floats * sizeof(half)) + 3 * up((size_t) rows * n_head * sizeof(float));
}

void mla_attend(void* blas, const float* q, const uint16_t* cache, int64_t pos, int n, float* out, int rank, int dim,
                int n_head, float scale, void* work, size_t score_floats, void* stream) {
    if (n <= 0) return;
    const cublasHandle_t h = (cublasHandle_t) blas;
    uint8_t* w = (uint8_t*) work;
    half* qh = (half*) w;
    w += up((size_t) n * n_head * dim * sizeof(half));
    float* score = (float*) w;
    w += up(score_floats * sizeof(float));
    half* p = (half*) w;
    w += up(score_floats * sizeof(half));
    float* m = (float*) w;
    w += up((size_t) n * n_head * sizeof(float));
    float* l = (float*) w;
    w += up((size_t) n * n_head * sizeof(float));
    float* alpha = (float*) w;
    const half* keys = (const half*) cache;
    to_half_kernel<<<grid((size_t) n * n_head * dim, 256), 256, 0, cs(stream)>>>(q, qh, (size_t) n * n_head * dim);
    const float one = 1.0f, zero = 0.0f;
    // Chunks of up to 128 tokens (5,120 query rows at 40 heads) against blocks of keys whose scores fit: each
    // chunk reads the cache once, whatever the context.
    const int chunk = std::min(n, 128);
    const int64_t kb_fit = (int64_t) (score_floats / ((size_t) chunk * n_head)) / 256 * 256;
    if (kb_fit < 256) throw std::runtime_error("mla_attend: the attention scratch holds too few scores");
    for (int first = 0; first < n; first += chunk) {
        const int c = std::min(chunk, n - first), rows = c * n_head;
        const int64_t keys_end = pos + first + c;
        const half* qc = qh + (size_t) first * n_head * dim;
        float* oc = out + (size_t) first * n_head * rank;
        for (int64_t kb0 = 0; kb0 < keys_end; kb0 += kb_fit) {
            const int len = (int) std::min<int64_t>(kb_fit, keys_end - kb0);
            const bool first_block = kb0 == 0;
            const half* kblk = keys + (size_t) kb0 * dim;
            // score (len x rows, column-major) = keys^T q, scaled
            blas_ok(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, len, rows, dim, &scale, kblk, CUDA_R_16F, dim, qc,
                                 CUDA_R_16F, dim, &zero, score, CUDA_R_32F, len, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                    "mla scores");
            mla_online_kernel<<<rows, 256, 0, cs(stream)>>>(score, p, len, n_head, (long long) (pos + first),
                                                            (long long) kb0, m, l, alpha, first_block ? 1 : 0);
            if (!first_block)
                mla_rescale_kernel<<<dim3(grid(rank, 256), rows), 256, 0, cs(stream)>>>(oc, alpha, rank, 0);
            // out (rank x rows) += values (the keys' first rank values) . p
            blas_ok(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, rank, rows, len, &one, kblk, CUDA_R_16F, dim, p,
                                 CUDA_R_16F, len, first_block ? &zero : &one, oc, CUDA_R_32F, rank, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT),
                    "mla values");
        }
        mla_rescale_kernel<<<dim3(grid(rank, 256), rows), 256, 0, cs(stream)>>>(oc, l, rank, 1);
    }
    launched("mla_attend");
}

void raon_situ(const float* gate, const float* up_, float* out, size_t n, float beta, float lb, void* stream) {
    if (n == 0) return;
    raon_situ_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(gate, up_, out, n, beta, lb);
    launched("raon_situ");
}

void mul_sigmoid(const float* g, float* y, size_t n, void* stream) {
    if (n == 0) return;
    mul_sigmoid_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(g, y, n);
    launched("mul_sigmoid");
}

void add_scaled_rows(const float* v, float alpha, float* y, int n, int rows, void* stream) {
    if (rows <= 0 || alpha == 0.0f) return;
    add_scaled_rows_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(v, alpha, y, n);
    launched("add_scaled_rows");
}

}  // namespace strata::poly
#endif  // !STRATA_USE_HIP
