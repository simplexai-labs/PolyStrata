#pragma once
// src/poly/cpu_q5_1_ext.hpp - Poly-owned bit-exact AVX2 / AVX-VNNI multi-row (dot_x4) and
// multi-activation (dot_rows, up to 6 rows) CPU expert dot kernels for Q5_1 x Q8_1 and
// AVX-VNNI Q8_0 x Q8_0 dot_x4. Zero static constructors.

#include <cstddef>

namespace strata::poly::detail {

void cpu_q5_1_dot_x4_avx2(int n, float out[4], const void* w_base, size_t row_bytes, const void* vy);
void cpu_q5_1_dot_rows_avx2(int n, int rows, float* s, const void* w, const void* const* a);

#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
void cpu_q5_1_dot_x4_avxvnni(int n, float out[4], const void* w_base, size_t row_bytes, const void* vy);
void cpu_q5_1_dot_rows_avxvnni(int n, int rows, float* s, const void* w, const void* const* a);
void cpu_q8_0_dot_x4_avxvnni(int n, float out[4], const void* w_base, size_t row_bytes, const void* vy);
#endif

}  // namespace strata::poly::detail
