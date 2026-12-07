#pragma once
// sycl_compat/cuda_fp8.h - minimal stub for SYCL builds (FP8 tensor-core paths are CUDA-only).
#include <cstdint>
typedef uint8_t __nv_fp8_storage_t;
enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 };
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 };
struct __nv_fp8_e4m3 { uint8_t __x; };
struct __nv_fp8_e5m2 { uint8_t __x; };
inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(float, __nv_saturation_t, __nv_fp8_interpretation_t) { return 0; }
inline uint16_t __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t, __nv_fp8_interpretation_t) { return 0; }
