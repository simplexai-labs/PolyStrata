// sycl/src/poly/fattn.dp.cpp - SYCL stub for NVIDIA MMA flash-attention (strata-poly uses attend_batch/attend).
#include "fattn.hpp"
#include "strata/kernels/native_mmvq.hpp"

namespace strata::kernels {
void native_add_rms_norm_q8_1(float* x, const float* add, const float* w, float* y, void* y_q8_1, int n, int rows,
                              float eps, int, void* stream) {
    if (add) strata::poly::axpy(add, 1.0f, x, n * rows, true, stream);
    strata::poly::rms_norm(x, w, y, n, rows, eps, stream);
    native_quantize_q8_1(y, y_q8_1, n, rows, stream);
}
}  // namespace strata::kernels

namespace strata::poly {

bool fattn_fits(int, int, int, int, size_t) { return false; }
bool fattn_q8(const float*, Kvq8, Kvq8, int64_t, int, float*, int, int, int, float, float*, size_t, void*) { return false; }
bool fattn_f16(const float*, const uint16_t*, const uint16_t*, int64_t, int, float*, int, int, int, float, float*, size_t, void*) { return false; }
bool fdec_fits(int, int, int, int, size_t) { return false; }
bool fdec_q8(const float*, Kvq8, Kvq8, int64_t, int, const long long*, int, float*, int, int, int, float, float*, size_t, void*, bool, float*) { return false; }
bool fdec_f16(const float*, const uint16_t*, const uint16_t*, int64_t, int, const long long*, int, float*, int, int, int, float, float*, size_t, void*, bool, float*) { return false; }

}  // namespace strata::poly
