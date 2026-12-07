// sycl/src/poly/mmq_own.dp.cpp - SYCL port of strata-poly prompt quantized matrix products (iq_dequant_f16 + oneMKL BLAS).
#include "mmq.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/sycl_queue.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr float kHalfMax = 65504.f;

bool dequantized(int t) {
    switch (t) {
        case 2: case 3: case 6: case 7: case 8:
        case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23: case 29:
        case 39: case 40: case 42:
        case 1: case 30:
            return true;
        default:
            return false;
    }
}

int block_values(int t) {
    switch (t) {
        case 1: case 30: return 1;
        case 2: case 3: case 6: case 7: case 8: case 20: case 39: return 32;
        case 40: case 42: return 64;
        default: return 256;
    }
}

bool by_blas(int t, int64_t rows, int64_t cols) {
    return dequantized(t) && cols % block_values(t) == 0 && (rows * cols) % 256 == 0;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("strata-poly prompt product: ") + what + ": " + cudaGetErrorString(e));
}

size_t halves_bytes(int64_t rows, int64_t cols) { return ((size_t)rows * (size_t)cols * 2 + 3) / 4 * 4; }

struct Ctx {
    int32_t* bounds = nullptr;
    int32_t bounds_host[2] = {0, 0};
    float* y = nullptr;
    size_t y_floats = 0;
    cublasHandle_t blas = nullptr;
    sycl::half* dq = nullptr;
    size_t dq_halves = 0;
    bool own_y = true, own_dq = true, own_blas = true;
};

template <class T>
void grow(T*& p, size_t& have, bool& own, size_t need, cudaStream_t s, const char* what) {
    if (need <= have) return;
    ck(cudaStreamSynchronize(s), "waiting for the launches before");
    if (own) cudaFree(p);
    p = nullptr;
    have = 0;
    own = true;
    ck(cudaMalloc((void**)&p, need * sizeof(T)), what);
    have = need;
}

}  // namespace

Mmq::Mmq() {
    Ctx* c = new Ctx;
    if (cudaMalloc((void**)&c->bounds, 2 * sizeof(int32_t)) != cudaSuccess) {
        delete c;
        throw std::runtime_error("strata-poly prompt product: no memory on the card for two numbers");
    }
    ctx_ = c;
}

Mmq::~Mmq() {
    Ctx* c = (Ctx*)ctx_;
    cudaFree(c->bounds);
    if (c->own_y) cudaFree(c->y);
    if (c->own_dq) cudaFree(c->dq);
    if (c->blas && c->own_blas) cublasDestroy(c->blas);
    delete c;
}

void Mmq::mul_at(const void*, const int64_t*, int, int64_t, int64_t, int, const void*, const int32_t*, const int32_t*,
                 int64_t, int64_t, float*, int64_t, void*, const int32_t*) {
    throw std::runtime_error("strata-poly SYCL: mul_at requires int8 kernel");
}

Mmq::Work Mmq::work(int ggml_type, int64_t w_rows, int64_t w_cols, int64_t rows, bool by_ids, int64_t ld_dst) {
    Work w;
    if (!fits(ggml_type, w_rows, w_cols)) return w;
    if (by_ids || ld_dst % 4 != 0) w.floats = (size_t)rows * (size_t)((w_rows + 3) / 4 * 4);
    w.halves = (size_t)w_rows * (size_t)w_cols;
    return w;
}

void Mmq::give(float* y, size_t floats, void* dq, size_t halves, void* blas) {
    Ctx& c = *(Ctx*)ctx_;
    if (c.own_y) cudaFree(c.y);
    if (c.own_dq) cudaFree(c.dq);
    if (c.blas && c.own_blas) cublasDestroy(c.blas);
    c.y = y;
    c.y_floats = y ? floats : 0;
    c.dq = (sycl::half*)dq;
    c.dq_halves = dq ? halves : 0;
    c.blas = (cublasHandle_t)blas;
    c.own_y = c.own_dq = c.own_blas = false;
}

bool Mmq::fits(int ggml_type, int64_t w_rows, int64_t w_cols) { return by_blas(ggml_type, w_rows, w_cols); }

size_t Mmq::q8_bytes(int64_t rows, int64_t cols) {
    return (halves_bytes(rows, cols) + (size_t)rows * sizeof(float) + 255) / 256 * 256;
}

bool Mmq::half_sums(int) { return false; }
bool Mmq::split_exact(int, int64_t) { return false; }
bool Mmq::reads_by_index(int, int64_t) { return false; }
bool Mmq::int8(int, int64_t) { return false; }

void Mmq::quantize(const float* x, const int32_t* ids, void* xq, int, int64_t cols, int64_t ld, int64_t rows,
                   void* stream) {
    if (rows <= 0) return;
    sycl::queue& q = *strata::q_of(stream);
    sycl::half* xq_h = static_cast<sycl::half*>(xq);
    float* back = reinterpret_cast<float*>(reinterpret_cast<char*>(xq) + halves_bytes(rows, cols));
    const int icols = (int)cols;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> most(sycl::range<1>(256), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)rows * 256), sycl::range<1>(256)),
                       [=](sycl::nd_item<1> item) {
                           const int64_t row = (int64_t)item.get_group(0);
                           const int tid = (int)item.get_local_id(0);
                           const float* src = x + (ids ? (int64_t)ids[row] : row) * ld;
                           float m = 0.f;
                           for (int c = tid; c < icols; c += 256) m = sycl::fmax(m, sycl::fabs(src[c]));
                           most[tid] = m;
                           item.barrier(sycl::access::fence_space::local_space);
                           for (int step = 128; step > 0; step >>= 1) {
                               if (tid < step) most[tid] = sycl::fmax(most[tid], most[tid + step]);
                               item.barrier(sycl::access::fence_space::local_space);
                           }
                           int e = 11;
                           if (most[0] > 0.f && most[0] <= 3.0e38f) {
                               sycl::frexp(most[0], &e);
                               if (e < -100) e = -100;
                               if (e > 127) e = 127;
                           }
                           const float f = sycl::ldexp(1.f, 11 - e);
                           sycl::half* dst = xq_h + row * icols;
                           for (int c = tid; c < icols; c += 256)
                               dst[c] = sycl::half(sycl::fmin(sycl::fmax(src[c] * f, -kHalfMax), kHalfMax));
                           if (tid == 0) back[row] = sycl::ldexp(1.f, e - 11);
                       });
    });
}

void Mmq::mul(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
              const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
              int64_t ld_dst, void* stream, const int32_t* from) {
    (void)max_rows;
    if (n <= 0 || total_rows <= 0) return;
    if (from) throw std::logic_error("strata-poly prompt product: rows by index need the int8 kernel");
    Ctx& c = *(Ctx*)ctx_;
    const cudaStream_t s = (cudaStream_t)stream;
    const int32_t* host_bounds = c.bounds_host;
    if (!bounds) {
        if (n != 1) throw std::runtime_error("strata-poly prompt product: several matrices need their bounds");
        c.bounds_host[0] = 0;
        c.bounds_host[1] = (int32_t)total_rows;
        ck(cudaMemcpyAsync(c.bounds, c.bounds_host, sizeof c.bounds_host, cudaMemcpyHostToDevice, s), "a matrix's bounds");
        bounds = c.bounds;
    } else {
        const char* d = (const char*)bounds;
        const char* lo = (const char*)mirror_dev_;
        if (lo && d >= lo && d + (size_t)(n + 1) * sizeof(int32_t) <= lo + mirror_bytes_)
            host_bounds = (const int32_t*)((const char*)mirror_host_ + (d - lo));
        else
            host_bounds = nullptr;
    }
    float* y = dst;
    int64_t ldy = ld_dst;
    if (ids || ld_dst % 4 != 0) {
        ldy = (w_rows + 3) / 4 * 4;
        grow(c.y, c.y_floats, c.own_y, (size_t)total_rows * (size_t)ldy, s, "memory for a launch's products");
        y = c.y;
    }
    if (!by_blas(ggml_type, w_rows, w_cols))
        throw std::runtime_error("strata-poly prompt product: no product for tensor type " + std::to_string(ggml_type));
    if (!host_bounds)
        throw std::logic_error("strata-poly prompt product: the matrices' bounds are not where mirror() says");
    if (!c.blas) {
        if (cublasCreate(&c.blas) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("strata-poly prompt product: the BLAS library did not start");
        c.own_blas = true;
    }
    if (cublasSetStream(c.blas, s) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("strata-poly prompt product: the BLAS library took no stream");
    const int64_t values = w_rows * w_cols;
    grow(c.dq, c.dq_halves, c.own_dq, (size_t)values, s, "memory for a matrix's halves");
    const sycl::half* x = (const sycl::half*)xq;
    const float one = 1.f, zero = 0.f;
    for (int e = 0; e < n; ++e) {
        const int64_t r0 = host_bounds[e], r = host_bounds[e + 1] - r0;
        if (r <= 0) continue;
        kernels::iq_dequant_f16(ggml_type, (const char*)w + (size_t)e * stride, values, (uint16_t*)c.dq, stream);
        if (cublasGemmEx(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)w_rows, (int)r, (int)w_cols, &one, c.dq, CUDA_R_16F,
                         (int)w_cols, x + r0 * w_cols, CUDA_R_16F, (int)w_cols, &zero, y + r0 * ldy, CUDA_R_32F,
                         (int)ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("strata-poly prompt product: the BLAS product failed for tensor type " +
                                     std::to_string(ggml_type));
    }
    const float* back = reinterpret_cast<const float*>(reinterpret_cast<const char*>(xq) + halves_bytes(total_rows, w_cols));
    sycl::queue& q = *strata::q_of(stream);
    const int icols = (int)w_rows;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)total_rows * 256), sycl::range<1>(256)),
                   [=](sycl::nd_item<1> item) {
                       const int64_t row = (int64_t)item.get_group(0);
                       if (row >= total_rows || row < bounds[0] || row >= bounds[n]) return;
                       const int tid = (int)item.get_local_id(0);
                       const float* src = y + row * ldy;
                       float* out = dst + (ids ? (int64_t)ids[row] : row) * ld_dst;
                       const float b = back[row];
                       for (int c = tid; c < icols; c += 256) out[c] = src[c] * b;
                   });
}

}  // namespace strata::poly
