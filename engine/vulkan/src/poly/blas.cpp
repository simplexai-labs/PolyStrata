// F32 / BF16 prompt products.  gemm_f32 lives in basic.cpp; this file keeps the convert helpers
// the SYCL tree puts in blas.cpp so a missing symbol is obvious.
#include "strata/poly/kernels.hpp"
