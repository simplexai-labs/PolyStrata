// src/poly/cpu_q5_1_avxvnni.cpp - AVX-VNNI (vpdpbusd) bit-exact Q5_1 x Q8_1 dot_x4 / 6-row dot_rows
// and Q8_0 x Q8_0 dot_x4 kernels. Compiled with -mavx2 -mfma -mf16c -mavxvnni (GCC/Clang) or /arch:AVX2 (MSVC).
#if defined(_MSC_VER) && !defined(__clang__) && !defined(__AVXVNNI__)
#define __AVXVNNI__ 1
#endif
#include "cpu_q5_1_ext.hpp"

#define STRATA_POLY_Q51_VNNI 1
#define STRATA_POLY_Q51_X4_FN cpu_q5_1_dot_x4_avxvnni
#define STRATA_POLY_Q51_ROWS_FN cpu_q5_1_dot_rows_avxvnni
#define STRATA_POLY_Q80_X4_FN cpu_q8_0_dot_x4_avxvnni
#include "cpu_q5_1_ext.inc"
