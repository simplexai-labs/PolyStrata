#pragma once
#include "cuda_fp16.h"
#include <cstdint>
#include <cstring>

typedef uint16_t __nv_bfloat16;
typedef uint16_t __nv_bfloat162;
typedef uint8_t __nv_fp8_storage_t;

static inline uint16_t strata_f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return (uint16_t) r;
}

static inline __nv_bfloat16 __float2bfloat16_rn(float f) { return strata_f32_to_bf16_rn(f); }
static inline uint16_t __bfloat16_as_ushort(__nv_bfloat16 v) { return v; }

static inline float __bfloat162float(__nv_bfloat16 v) {
    uint32_t bits = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

static inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(float f, int, int) {
    if (f != f) return 0x7f;
    float a = f < 0 ? -f : f;
    int sign = f < 0 ? 0x80 : 0;
    if (a == 0.0f) return (__nv_fp8_storage_t) sign;
    if (a >= 448.0f) return (__nv_fp8_storage_t) (sign | 0x7e);
    int e = 0;
    while (a >= 2.0f) { a *= 0.5f; ++e; }
    while (a < 1.0f) { a *= 2.0f; --e; }
    float scaled = (a - 1.0f) * 8.0f;
    int m = (int) (scaled + 0.5f);
    int biased = e + 7;
    if (m == 8) { m = 0; ++biased; }
    if (biased <= 0) return (__nv_fp8_storage_t) sign;
    if (biased >= 15) return (__nv_fp8_storage_t) (sign | 0x7e);
    return (__nv_fp8_storage_t) (sign | (biased << 3) | (m & 7));
}
