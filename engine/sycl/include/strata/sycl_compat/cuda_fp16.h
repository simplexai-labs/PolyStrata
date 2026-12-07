#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstring>

#ifndef STRATA_SYCL_FLOAT2_DEFINED
#define STRATA_SYCL_FLOAT2_DEFINED
struct float2 { float x, y; };
inline float2 make_float2(float x, float y) { return {x, y}; }
#endif

typedef sycl::half __half;
typedef sycl::half half;
typedef sycl::half2 __half2;
typedef sycl::half2 half2;

inline float __half2float(sycl::half h) { return static_cast<float>(h); }
inline sycl::half __float2half(float f) { return static_cast<sycl::half>(f); }
inline sycl::half __float2half_rn(float f) { return static_cast<sycl::half>(f); }
inline float __low2float(sycl::half2 h) { return static_cast<float>(h.x()); }
inline float __high2float(sycl::half2 h) { return static_cast<float>(h.y()); }
inline float2 __half22float2(sycl::half2 h) { return float2{static_cast<float>(h.x()), static_cast<float>(h.y())}; }
inline sycl::half2 __float22half2_rn(float2 f) { return sycl::half2(static_cast<sycl::half>(f.x), static_cast<sycl::half>(f.y)); }
inline sycl::half2 __floats2half2_rn(float lo, float hi) { return sycl::half2(static_cast<sycl::half>(lo), static_cast<sycl::half>(hi)); }
inline sycl::half2 __halves2half2(sycl::half a, sycl::half b) { return sycl::half2(a, b); }
inline sycl::half2 make_half2(sycl::half a, sycl::half b) { return sycl::half2(a, b); }
inline sycl::half2 __half2half2(sycl::half a) { return sycl::half2(a, a); }
inline sycl::half2 __hmul2(sycl::half2 a, sycl::half2 b) { return a * b; }
inline sycl::half2 __hadd2(sycl::half2 a, sycl::half2 b) { return a + b; }
inline sycl::half2 __hsub2(sycl::half2 a, sycl::half2 b) { return a - b; }
inline sycl::half2 __hfma2(sycl::half2 a, sycl::half2 b, sycl::half2 c) { return a * b + c; }
inline sycl::half __ushort_as_half(unsigned short u) { sycl::half h; std::memcpy(&h, &u, 2); return h; }
inline unsigned short __half_as_ushort(sycl::half h) { unsigned short u; std::memcpy(&u, &h, 2); return u; }
