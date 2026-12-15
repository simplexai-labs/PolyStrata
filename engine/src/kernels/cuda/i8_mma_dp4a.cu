// src/kernels/cuda/i8_mma_dp4a.cu - the int8 prompt products on the signed dot4 (__dp4a) for an sm_75 card without
// tensor cores (GTX 16 / Quadro T), where i8_mma.cuh's tensor-core body runs as emulation.  The same kernel built
// with STRATA_I8M_CUDA_DP4A - the dot4 body HIP's RDNA2 pass runs - with the same layout and sums, so the bits are
// the MMA body's.  gemm_iq_i8_grouped sends those cards here once --prompt-int8 and its checks passed; a HIP pass
// leaves this file empty.  STRATA_I8M_DP4A=0 keeps the tensor-core body everywhere, =1 the dot4 body on every sm_75.
#if !defined(__HIPCC__)
#define STRATA_I8M_CUDA_DP4A
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cstdint>
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

#define ggml_cuda_dp4a(a, b, c) STRATA_DP4A((a), (b), (c))

namespace strata::kernels {
namespace {
#include "i8_expert.cuh"
#include "i8_mma.cuh"
}  // namespace

// The caller (gemm_iq_i8_grouped) has checked gemm_iq_i8_takes() and that the card is an sm_75 one without tensor
// cores; the checks repeat here so a call from elsewhere stays safe.  i8m_turing is per translation unit, so this
// file's i8m_card() decides on shared memory and architecture only.
bool gemm_iq_i8_dp4a_grouped(int ty, const void* W, size_t mat_bytes, int n_out, int K, const void* xq, int64_t total_rows,
                             const int32_t* bounds, int n_mats, int max_rows, const int32_t* ids, float* Y, int64_t ldy,
                             void* stream, const int32_t* from, const int64_t* at) {
    if (!gemm_iq_i8_takes(ty, K) || n_out <= 0 || n_mats <= 0 || max_rows <= 0 || total_rows <= 0) return false;
    const I8mCard card = i8m_card();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    const size_t row_bytes = iq_row_bytes(ty, K);
    const uint8_t* X = (const uint8_t*) xq;
    const float* XD = (const float*) (X + (size_t) total_rows * (size_t) K);
    const float* XS = XD + (size_t) total_rows * (size_t) (K / 32);
    cudaStream_t s = (cudaStream_t) stream;
    switch (ty) {
#define STRATA_I8M_CASE(T) \
        case T: \
            return i8m_launch_type<T>(card, dev, s, (const uint8_t*) W, mat_bytes, row_bytes, n_out, K, X, XD, XS, bounds, n_mats, max_rows, \
                                      ids, from, (const long long*) at, Y, (long long) ldy);
        STRATA_I8M_TYPES(STRATA_I8M_CASE)
#undef STRATA_I8M_CASE
        default: return false;
    }
}
}  // namespace strata::kernels
#endif
