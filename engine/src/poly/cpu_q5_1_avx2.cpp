// src/poly/cpu_q5_1_avx2.cpp - AVX2 bit-exact Q5_1 x Q8_1 dot_x4 and 6-row dot_rows kernels.
// Compiled with -mavx2 -mfma -mf16c (GCC/Clang) or /arch:AVX2 (MSVC). Zero static constructors.
#include "cpu_q5_1_ext.hpp"

#define STRATA_POLY_Q51_X4_FN cpu_q5_1_dot_x4_avx2
#define STRATA_POLY_Q51_ROWS_FN cpu_q5_1_dot_rows_avx2
#include "cpu_q5_1_ext.inc"
