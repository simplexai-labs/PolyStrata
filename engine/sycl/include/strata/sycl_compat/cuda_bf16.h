#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstring>

typedef sycl::ext::oneapi::bfloat16 __nv_bfloat16;
typedef sycl::vec<sycl::ext::oneapi::bfloat16, 2> __nv_bfloat162;

inline float __bfloat162float(__nv_bfloat16 b) { return static_cast<float>(b); }
inline __nv_bfloat16 __float2bfloat16(float f) { return __nv_bfloat16(f); }
inline __nv_bfloat16 __float2bfloat16_rn(float f) { return __nv_bfloat16(f); }
inline __nv_bfloat16 __ushort_as_bfloat16(unsigned short u) { __nv_bfloat16 b; std::memcpy(&b, &u, 2); return b; }
inline unsigned short __bfloat16_as_ushort(__nv_bfloat16 b) { unsigned short u; std::memcpy(&u, &b, 2); return u; }
inline __nv_bfloat162 __floats2bfloat162_rn(float lo, float hi) { return __nv_bfloat162(__nv_bfloat16(lo), __nv_bfloat16(hi)); }
inline __nv_bfloat16 __low2bfloat16(__nv_bfloat162 v) { return v.x(); }
inline __nv_bfloat16 __high2bfloat16(__nv_bfloat162 v) { return v.y(); }
inline float __low2float(__nv_bfloat162 v) { return static_cast<float>(v.x()); }
inline float __high2float(__nv_bfloat162 v) { return static_cast<float>(v.y()); }
