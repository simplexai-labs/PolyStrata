// terminal/tools/omni/omni_gpu_internal.hpp - Shared GPU (CUDA or HIP) helpers for strata-omni.
// Internal header included only by *.cu translation units (never by .hpp or .mm files).
// One source compiles for NVIDIA CUDA (cuBLAS) and AMD HIP (hipBLAS); STRATA_OMNI_HIP maps the runtime,
// BLAS and graph names below to their HIP counterparts (the same approach as tools/vision/own/vit_gpu.cu).
#pragma once

#include "vit_f16.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>

#if defined(STRATA_OMNI_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaSetDevice hipSetDevice
#define cudaGetLastError hipGetLastError
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemsetAsync hipMemsetAsync
#define cudaMallocHost hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaStream_t hipStream_t
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaGraph_t hipGraph_t
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphInstantiate hipGraphInstantiate
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cublasHandle_t hipblasHandle_t
#define cublasStatus_t hipblasStatus_t
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetStream hipblasSetStream
#define cublasSetPointerMode hipblasSetPointerMode
#define cublasSgemm hipblasSgemm
#define cublasGemmEx hipblasGemmEx
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_STATUS_ALLOC_FAILED HIPBLAS_STATUS_ALLOC_FAILED
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_POINTER_MODE_HOST HIPBLAS_POINTER_MODE_HOST
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_32F HIP_R_32F
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#else
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace strata_omni::gpu_detail {

#if defined(STRATA_OMNI_HIP)
inline constexpr const char* kGpuRuntimeName = "HIP";
inline constexpr const char* kGpuBlasName = "hipBLAS";
#else
inline constexpr const char* kGpuRuntimeName = "CUDA";
inline constexpr const char* kGpuBlasName = "cuBLAS";
#endif

inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

inline bool checked_mul_size(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool gpu_available() {
    int n = 0;
    const cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return n > 0;
}

inline bool gpu_check(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    (void)cudaGetLastError();
    err = std::string(what ? what : kGpuRuntimeName) + ": " + cudaGetErrorString(e);
    return false;
}

inline bool blas_check(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    const std::string prefix = what ? what : kGpuBlasName;
    if (s == CUBLAS_STATUS_ALLOC_FAILED) {
        err = prefix + ": BLAS allocation failed (out of memory)";
    } else {
        err = prefix + ": status=" + std::to_string(static_cast<int>(s));
    }
    return false;
}

inline bool query_vram_bytes(size_t& free_b, size_t& total_b) {
    free_b = 0;
    total_b = 0;
    const cudaError_t e = cudaMemGetInfo(&free_b, &total_b);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

struct SharedGpuEntry {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    size_t ref_count = 0;
};

struct SharedGpuRegistry {
    std::mutex mu;
    std::unordered_map<int, SharedGpuEntry> by_dev;
};

inline SharedGpuRegistry& shared_gpu_registry() {
    static SharedGpuRegistry reg;
    return reg;
}

// Callers on the same CUDA device share one non-blocking stream and cuBLAS handle;
// execution must remain serialized/single-threaded per device (as in strata-omni's command loop).
inline bool acquire_shared_gpu(cudaStream_t& stream_out,
                                cublasHandle_t& blas_out,
                                int& dev_out,
                                std::string& err) {
    stream_out = nullptr;
    blas_out = nullptr;
    dev_out = -1;

    int dev = -1;
    if (!gpu_check(cudaGetDevice(&dev), "cudaGetDevice(shared)", err)) {
        return false;
    }

    auto& reg = shared_gpu_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    auto it = reg.by_dev.find(dev);
    if (it != reg.by_dev.end()) {
        ++it->second.ref_count;
        stream_out = it->second.stream;
        blas_out = it->second.blas;
        dev_out = dev;
        return true;
    }

    SharedGpuEntry e;
    if (!gpu_check(cudaStreamCreateWithFlags(&e.stream, cudaStreamNonBlocking),
                    "cudaStreamCreateWithFlags(shared)", err)) {
        return false;
    }
    if (!blas_check(cublasCreate(&e.blas), "cublasCreate(shared)", err)) {
        (void)cudaStreamDestroy(e.stream);
        return false;
    }
    if (!blas_check(cublasSetStream(e.blas, e.stream), "cublasSetStream(shared)", err) ||
        !blas_check(cublasSetPointerMode(e.blas, CUBLAS_POINTER_MODE_HOST),
                      "cublasSetPointerMode(shared)", err)) {
        (void)cublasDestroy(e.blas);
        (void)cudaStreamDestroy(e.stream);
        return false;
    }
    e.ref_count = 1;
    reg.by_dev.emplace(dev, e);
    stream_out = e.stream;
    blas_out = e.blas;
    dev_out = dev;
    return true;
}

inline void release_shared_gpu(int dev) {
    if (dev < 0) return;

    auto& reg = shared_gpu_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    auto it = reg.by_dev.find(dev);
    if (it == reg.by_dev.end()) return;
    if (--it->second.ref_count > 0) return;

    const cublasHandle_t blas = it->second.blas;
    const cudaStream_t stream = it->second.stream;
    reg.by_dev.erase(it);

    int cur_dev = -1;
    const bool got_cur = (cudaGetDevice(&cur_dev) == cudaSuccess);
    if (!got_cur) (void)cudaGetLastError();
    bool switched = false;
    if (!got_cur || cur_dev != dev) {
        if (cudaSetDevice(dev) == cudaSuccess) {
            switched = true;
        } else {
            (void)cudaGetLastError();
            return;  // Avoid destroying handles on the wrong device context.
        }
    }
    if (blas) (void)cublasDestroy(blas);
    if (stream) (void)cudaStreamDestroy(stream);
    if (switched && got_cur && cur_dev >= 0) {
        if (cudaSetDevice(cur_dev) != cudaSuccess) (void)cudaGetLastError();
    }
}

inline bool validate_mat_f16(size_t off,
                             int rows,
                             int cols,
                             int exp_rows,
                             int exp_cols,
                             size_t arena_bytes,
                             const char* what,
                             std::string& err) {
    if (rows <= 0 || cols <= 0 || rows != exp_rows || cols != exp_cols) {
        err = std::string(kGpuRuntimeName) + " backend: invalid matrix shape for " + what +
              " (got [" + std::to_string(rows) + ", " + std::to_string(cols) +
              "], expected [" + std::to_string(exp_rows) + ", " + std::to_string(exp_cols) + "])";
        return false;
    }
    size_t elems = 0;
    size_t bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(rows), static_cast<size_t>(cols), elems) ||
        !checked_mul_size(elems, sizeof(uint16_t), bytes) ||
        off > arena_bytes || bytes > arena_bytes - off || (off & 7u) != 0u) {
        err = std::string(kGpuRuntimeName) + " backend: matrix out of bounds or misaligned in f16 arena for " + what;
        return false;
    }
    return true;
}

inline bool validate_mat_f32(size_t off,
                             int rows,
                             int cols,
                             int exp_rows,
                             int exp_cols,
                             size_t arena_bytes,
                             const char* what,
                             std::string& err) {
    if (rows <= 0 || cols <= 0 || rows != exp_rows || cols != exp_cols) {
        err = std::string(kGpuRuntimeName) + " backend: invalid matrix shape for " + what +
              " (got [" + std::to_string(rows) + ", " + std::to_string(cols) +
              "], expected [" + std::to_string(exp_rows) + ", " + std::to_string(exp_cols) + "])";
        return false;
    }
    size_t elems = 0;
    size_t bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(rows), static_cast<size_t>(cols), elems) ||
        !checked_mul_size(elems, sizeof(float), bytes) ||
        off > arena_bytes || bytes > arena_bytes - off || (off & 3u) != 0u) {
        err = std::string(kGpuRuntimeName) + " backend: matrix out of bounds or misaligned in f32 arena for " + what;
        return false;
    }
    return true;
}

inline bool validate_vec_f32(size_t off,
                             size_t elems,
                             size_t arena_bytes,
                             const char* what,
                             std::string& err) {
    size_t bytes = 0;
    if (!checked_mul_size(elems, sizeof(float), bytes) ||
        off > arena_bytes || bytes > arena_bytes - off || (off & 3u) != 0u) {
        err = std::string(kGpuRuntimeName) + " backend: vector out of bounds or misaligned in f32 arena for " + what;
        return false;
    }
    return true;
}

// Row-major Y[M, N] = X[M, K] @ W[N, K]^T + beta * Y[M, N]
// Mapped to column-major cuBLAS as Y^T[N, M] = W[N, K] @ X^T[K, M] + beta * Y^T[N, M].
inline bool gemm_f32_nt(cublasHandle_t blas,
                        int M,
                        int N,
                        int K,
                        const float* X,
                        const float* W,
                        float* Y,
                        float beta,
                        std::string& err) {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    const float alpha = 1.0f;
    return blas_check(
        cublasSgemm(blas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    N,
                    M,
                    K,
                    &alpha,
                    W,
                    K,
                    X,
                    K,
                    &beta,
                    Y,
                    N),
        "blasSgemm(NT)",
        err);
}

// Row-major C[M, N] = A[M, K] @ B[K, N] + beta * C[M, N]
// Mapped to column-major cuBLAS as C^T[N, M] = B^T[N, K] @ A^T[K, M] + beta * C^T[N, M].
inline bool gemm_f32_nn(cublasHandle_t blas,
                        int M,
                        int N,
                        int K,
                        const float* A,
                        int lda,
                        const float* B,
                        int ldb,
                        float* C,
                        int ldc,
                        float beta,
                        std::string& err) {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    if (lda < K || ldb < N || ldc < N) {
        err = "blasSgemm(NN): invalid leading dimension";
        return false;
    }
    const float alpha = 1.0f;
    return blas_check(
        cublasSgemm(blas,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    N,
                    M,
                    K,
                    &alpha,
                    B,
                    ldb,
                    A,
                    lda,
                    &beta,
                    C,
                    ldc),
        "blasSgemm(NN)",
        err);
}

// Row-major Y[M, N] = X[M, K] @ W[N, K]^T + beta * Y[M, N]
// Mapped to column-major cuBLAS as Y^T[N, M] = W[N, K] @ X^T[K, M] + beta * Y^T[N, M].
inline bool gemm_f16_f32(cublasHandle_t blas,
                         int M,
                         int N,
                         int K,
                         const void* X_f16,
                         const void* W_f16,
                         float* Y_f32,
                         float beta,
                         std::string& err) {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    const float alpha = 1.0f;
    return blas_check(
        cublasGemmEx(blas,
                     CUBLAS_OP_T,
                     CUBLAS_OP_N,
                     N,
                     M,
                     K,
                     &alpha,
                     W_f16,
                     CUDA_R_16F,
                     K,
                     X_f16,
                     CUDA_R_16F,
                     K,
                     &beta,
                     Y_f32,
                     CUDA_R_32F,
                     N,
                     CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT),
        "blasGemmEx(f16->f32)",
        err);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#if defined(STRATA_OMNI_HIP)
        // Width 32 keeps the 32-lane reduction the kernels assume on wave64 GPUs too (wave32 on RDNA).
        v += __shfl_xor(v, offset, 32);
#else
        v += __shfl_xor_sync(0xffffffffu, v, offset);
#endif
    }
    return v;
}

__host__ __device__ __forceinline__ __half float_to_half_clamped(float v) {
    return __float2half_rn(strata_vit::f16_clamp(v));
}

}  // namespace strata_omni::gpu_detail
