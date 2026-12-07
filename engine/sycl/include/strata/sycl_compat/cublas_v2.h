#pragma once
// sycl_compat/cublas_v2.h - Maps strata-poly's cuBLAS calls onto oneMKL SYCL BLAS.
#include "cuda_runtime.h"
#include <oneapi/mkl/blas.hpp>

typedef int cublasStatus_t;
enum {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_INVALID_VALUE = 7,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_NOT_SUPPORTED = 15
};

enum cublasOperation_t {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2
};

enum cudaDataType_t {
    CUDA_R_16F = 2,
    CUDA_R_32F = 0,
    CUDA_R_16BF = 14
};
typedef cudaDataType_t cudaDataType;

enum cublasComputeType_t {
    CUBLAS_COMPUTE_32F = 68,
    CUBLAS_COMPUTE_16F = 64
};

enum cublasGemmAlgo_t {
    CUBLAS_GEMM_DEFAULT = -1,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};

enum cublasMath_t {
    CUBLAS_DEFAULT_MATH = 0,
    CUBLAS_TENSOR_OP_MATH = 1
};

struct cublasContext {
    cudaStream_t stream = nullptr;
};
typedef cublasContext* cublasHandle_t;

inline cublasStatus_t cublasCreate(cublasHandle_t* h) {
    if (!h) return CUBLAS_STATUS_INVALID_VALUE;
    *h = new cublasContext();
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasDestroy(cublasHandle_t h) {
    delete h;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetStream(cublasHandle_t h, cudaStream_t s) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    h->stream = s;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetStream(cublasHandle_t h, cudaStream_t* s) {
    if (!h || !s) return CUBLAS_STATUS_INVALID_VALUE;
    *s = h->stream;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetMathMode(cublasHandle_t, cublasMath_t) { return CUBLAS_STATUS_SUCCESS; }

namespace strata::sycl_compat {
inline oneapi::mkl::transpose to_mkl_op(cublasOperation_t op) {
    return op == CUBLAS_OP_T ? oneapi::mkl::transpose::trans
         : op == CUBLAS_OP_C ? oneapi::mkl::transpose::conjtrans
                             : oneapi::mkl::transpose::nontrans;
}
}  // namespace strata::sycl_compat

inline cublasStatus_t cublasSgemm(cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
                                  int m, int n, int k, const float* alpha,
                                  const float* A, int lda, const float* B, int ldb,
                                  const float* beta, float* C, int ldc) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    try {
        oneapi::mkl::blas::column_major::gemm(
            strata::sycl_compat::q(h->stream),
            strata::sycl_compat::to_mkl_op(transa), strata::sycl_compat::to_mkl_op(transb),
            m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
        return CUBLAS_STATUS_SUCCESS;
    } catch (...) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
}

inline cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
                                                int m, int n, int k, const float* alpha,
                                                const float* A, int lda, long long strideA,
                                                const float* B, int ldb, long long strideB,
                                                const float* beta, float* C, int ldc, long long strideC,
                                                int batchCount) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    try {
        oneapi::mkl::blas::column_major::gemm_batch(
            strata::sycl_compat::q(h->stream),
            strata::sycl_compat::to_mkl_op(transa), strata::sycl_compat::to_mkl_op(transb),
            m, n, k, *alpha, A, lda, strideA, B, ldb, strideB, *beta, C, ldc, strideC, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    } catch (...) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
}

inline cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
                                   int m, int n, int k, const void* alpha,
                                   const void* A, cudaDataType Atype, int lda,
                                   const void* B, cudaDataType Btype, int ldb,
                                   const void* beta, void* C, cudaDataType Ctype, int ldc,
                                   cublasComputeType_t, cublasGemmAlgo_t) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto& qu = strata::sycl_compat::q(h->stream);
    auto ta = strata::sycl_compat::to_mkl_op(transa);
    auto tb = strata::sycl_compat::to_mkl_op(transb);
    const float a = *static_cast<const float*>(alpha);
    const float b = *static_cast<const float*>(beta);
    try {
        if (Atype == CUDA_R_32F && Btype == CUDA_R_32F && Ctype == CUDA_R_32F) {
            oneapi::mkl::blas::column_major::gemm(qu, ta, tb, m, n, k, a,
                static_cast<const float*>(A), lda, static_cast<const float*>(B), ldb, b, static_cast<float*>(C), ldc);
            return CUBLAS_STATUS_SUCCESS;
        }
        if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_32F) {
            oneapi::mkl::blas::column_major::gemm(qu, ta, tb, m, n, k, a,
                static_cast<const sycl::half*>(A), lda, static_cast<const sycl::half*>(B), ldb, b, static_cast<float*>(C), ldc);
            return CUBLAS_STATUS_SUCCESS;
        }
        if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_16F) {
            oneapi::mkl::blas::column_major::gemm(qu, ta, tb, m, n, k, sycl::half(a),
                static_cast<const sycl::half*>(A), lda, static_cast<const sycl::half*>(B), ldb, sycl::half(b), static_cast<sycl::half*>(C), ldc);
            return CUBLAS_STATUS_SUCCESS;
        }
        if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_32F) {
            oneapi::mkl::blas::column_major::gemm(qu, ta, tb, m, n, k, a,
                static_cast<const oneapi::mkl::bfloat16*>(A), lda, static_cast<const oneapi::mkl::bfloat16*>(B), ldb, b, static_cast<float*>(C), ldc);
            return CUBLAS_STATUS_SUCCESS;
        }
        if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_16BF) {
            oneapi::mkl::blas::column_major::gemm(qu, ta, tb, m, n, k, a,
                static_cast<const oneapi::mkl::bfloat16*>(A), lda, static_cast<const oneapi::mkl::bfloat16*>(B), ldb, b, static_cast<oneapi::mkl::bfloat16*>(C), ldc);
            return CUBLAS_STATUS_SUCCESS;
        }
        return CUBLAS_STATUS_NOT_SUPPORTED;
    } catch (...) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
}

inline cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
                                                 int m, int n, int k, const void* alpha,
                                                 const void* A, cudaDataType Atype, int lda, long long strideA,
                                                 const void* B, cudaDataType Btype, int ldb, long long strideB,
                                                 const void* beta, void* C, cudaDataType Ctype, int ldc, long long strideC,
                                                 int batchCount, cublasComputeType_t, cublasGemmAlgo_t) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto& qu = strata::sycl_compat::q(h->stream);
    auto ta = strata::sycl_compat::to_mkl_op(transa);
    auto tb = strata::sycl_compat::to_mkl_op(transb);
    const float a = *static_cast<const float*>(alpha);
    const float b = *static_cast<const float*>(beta);
    try {
        if (Atype == CUDA_R_32F && Btype == CUDA_R_32F && Ctype == CUDA_R_32F) {
            oneapi::mkl::blas::column_major::gemm_batch(qu, ta, tb, m, n, k, a,
                static_cast<const float*>(A), lda, strideA, static_cast<const float*>(B), ldb, strideB,
                b, static_cast<float*>(C), ldc, strideC, batchCount);
            return CUBLAS_STATUS_SUCCESS;
        }
        if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_32F) {
            oneapi::mkl::blas::column_major::gemm_batch(qu, ta, tb, m, n, k, a,
                static_cast<const sycl::half*>(A), lda, strideA, static_cast<const sycl::half*>(B), ldb, strideB,
                b, static_cast<float*>(C), ldc, strideC, batchCount);
            return CUBLAS_STATUS_SUCCESS;
        }
        if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_16F) {
            oneapi::mkl::blas::column_major::gemm_batch(qu, ta, tb, m, n, k, sycl::half(a),
                static_cast<const sycl::half*>(A), lda, strideA, static_cast<const sycl::half*>(B), ldb, strideB,
                sycl::half(b), static_cast<sycl::half*>(C), ldc, strideC, batchCount);
            return CUBLAS_STATUS_SUCCESS;
        }
        if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_32F) {
            oneapi::mkl::blas::column_major::gemm_batch(qu, ta, tb, m, n, k, a,
                static_cast<const oneapi::mkl::bfloat16*>(A), lda, strideA, static_cast<const oneapi::mkl::bfloat16*>(B), ldb, strideB,
                b, static_cast<float*>(C), ldc, strideC, batchCount);
            return CUBLAS_STATUS_SUCCESS;
        }
        return CUBLAS_STATUS_NOT_SUPPORTED;
    } catch (...) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
}
