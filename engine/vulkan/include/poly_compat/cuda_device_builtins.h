// engine/vulkan/include/poly_compat/cuda_device_builtins.h - CUDA device built-ins for the host compile of
// strata-poly on Vulkan.  Host files never run these as kernels; they only need the names while compiling as C++.
// MSVC has no GCC __builtin_* names, so this header uses portable C++ and MSVC intrinsics.
#pragma once

#include <cstdint>
#include <cstring>
#include <cmath>

#ifndef __grid_constant__
#define __grid_constant__
#endif
#ifndef __device_builtin__
#define __device_builtin__
#endif

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned _x = 1, unsigned _y = 1, unsigned _z = 1) : x(_x), y(_y), z(_z) {}
};
struct strata_dim3 { unsigned x, y, z; };
static strata_dim3 threadIdx{0, 0, 0}, blockIdx{0, 0, 0}, blockDim{1, 1, 1}, gridDim{1, 1, 1};

static inline void __syncthreads() {}
static inline void __syncwarp(unsigned = 0xffffffffu) {}
static inline unsigned __ballot_sync(unsigned, int) { return 0; }

#if defined(_MSC_VER)
#include <intrin.h>
static inline int __popc(unsigned v) { return (int) __popcnt(v); }
static inline int __ffs(unsigned v) {
    unsigned long i = 0;
    return _BitScanForward(&i, v) ? (int) i + 1 : 0;
}
static inline int __clz(int v) {
    unsigned long i = 0;
    return v ? (int) (31 - (_BitScanReverse(&i, (unsigned) v) ? i : 0)) : 32;
}
static inline int __clzll(long long v) {
    unsigned long i = 0;
    return v ? (int) (63 - (_BitScanReverse64(&i, (unsigned long long) v) ? i : 0)) : 64;
}
#else
static inline int __popc(unsigned v) { return __builtin_popcount(v); }
static inline int __ffs(unsigned v) { return __builtin_ffs((int) v); }
static inline int __clz(int v) { return v ? __builtin_clz((unsigned) v) : 32; }
static inline int __clzll(long long v) { return v ? __builtin_clzll((unsigned long long) v) : 64; }
#endif

static inline unsigned strata_brev32(unsigned v) {
    v = ((v >> 1) & 0x55555555u) | ((v & 0x55555555u) << 1);
    v = ((v >> 2) & 0x33333333u) | ((v & 0x33333333u) << 2);
    v = ((v >> 4) & 0x0f0f0f0fu) | ((v & 0x0f0f0f0fu) << 4);
    v = ((v >> 8) & 0x00ff00ffu) | ((v & 0x00ff00ffu) << 8);
    return (v >> 16) | (v << 16);
}
#undef __brev
static inline unsigned __brev(unsigned v) { return strata_brev32(v); }

static inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s) {
    unsigned out = 0;
    const unsigned long long src = ((unsigned long long) y << 32) | x;
    for (int i = 0; i < 4; ++i) {
        const unsigned sel = (s >> (4 * i)) & 0x7u;
        out |= (unsigned) ((src >> (8 * sel)) & 0xffu) << (8 * i);
    }
    return out;
}
static inline int __mul24(int a, int b) { return a * b; }
static inline unsigned __umul24(unsigned a, unsigned b) { return a * b; }
static inline float __fdividef(float a, float b) { return a / b; }
static inline float __saturatef(float a) { return a < 0.0f ? 0.0f : (a > 1.0f ? 1.0f : a); }
static inline float __int_as_float(int v) { float f; std::memcpy(&f, &v, 4); return f; }
static inline int __float_as_int(float f) { int v; std::memcpy(&v, &f, 4); return v; }
static inline unsigned __float_as_uint(float f) { unsigned v; std::memcpy(&v, &f, 4); return v; }
static inline float __uint_as_float(unsigned v) { float f; std::memcpy(&f, &v, 4); return f; }
static inline void __threadfence() {}
static inline void __threadfence_block() {}
static inline float atomicAdd(float* p, float v) { const float o = *p; *p = o + v; return o; }
static inline int atomicAdd(int* p, int v) { const int o = *p; *p = o + v; return o; }
static inline unsigned atomicAdd(unsigned* p, unsigned v) { const unsigned o = *p; *p = o + v; return o; }
static inline int atomicMax(int* p, int v) { const int o = *p; if (v > o) *p = v; return o; }
static inline int atomicCAS(int* p, int c, int v) { const int o = *p; if (o == c) *p = v; return o; }

static inline unsigned __vsub4(unsigned a, unsigned b) {
    unsigned out = 0;
    for (int i = 0; i < 4; ++i) {
        const int d = (int) ((a >> (8 * i)) & 0xffu) - (int) ((b >> (8 * i)) & 0xffu);
        out |= (unsigned) ((d < 0 ? 0 : d) & 0xff) << (8 * i);
    }
    return out;
}
static inline unsigned __vsubss4(unsigned a, unsigned b) {
    unsigned out = 0;
    for (int i = 0; i < 4; ++i) {
        int d = (int) ((a >> (8 * i)) & 0xffu) - (int) ((b >> (8 * i)) & 0xffu);
        if (d < -128) d = -128;
        if (d > 127) d = 127;
        out |= (unsigned) (d & 0xff) << (8 * i);
    }
    return out;
}
static inline unsigned __vadd4(unsigned a, unsigned b) {
    unsigned out = 0;
    for (int i = 0; i < 4; ++i) {
        const int d = (int) ((a >> (8 * i)) & 0xffu) + (int) ((b >> (8 * i)) & 0xffu);
        out |= (unsigned) ((d > 255 ? 255 : d) & 0xff) << (8 * i);
    }
    return out;
}
static inline unsigned __vaddss4(unsigned a, unsigned b) {
    unsigned out = 0;
    for (int i = 0; i < 4; ++i) {
        int d = (int) ((a >> (8 * i)) & 0xffu) + (int) ((b >> (8 * i)) & 0xffu);
        if (d > 127) d = 127;
        out |= (unsigned) (d & 0xff) << (8 * i);
    }
    return out;
}
static inline unsigned __vcmpeq4(unsigned a, unsigned b) {
    unsigned out = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned ea = (a >> (8 * i)) & 0xffu, eb = (b >> (8 * i)) & 0xffu;
        out |= (ea == eb ? 0xffu : 0u) << (8 * i);
    }
    return out;
}
static inline unsigned __vcmpgtu4(unsigned a, unsigned b) {
    unsigned out = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned ea = (a >> (8 * i)) & 0xffu, eb = (b >> (8 * i)) & 0xffu;
        out |= (ea > eb ? 0xffu : 0u) << (8 * i);
    }
    return out;
}
static inline int __dp4a(unsigned a, unsigned b, int c) {
    for (int i = 0; i < 4; ++i)
        c += (int) (signed char) ((a >> (8 * i)) & 0xffu) * (int) (signed char) ((b >> (8 * i)) & 0xffu);
    return c;
}

static inline float __fsub_rn(float a, float b) { return a - b; }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __frcp_rn_(float a) { return 1.0f / a; }
template <typename T> static inline T strata_min(T a, T b) { return a < b ? a : b; }
template <typename T> static inline T strata_max(T a, T b) { return a > b ? a : b; }

static inline void __threadfence_system() {}
static inline unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned shift) {
    const unsigned long long v = ((unsigned long long) hi << 32) | lo;
    return (unsigned) ((v >> (shift & 31)) & 0xffffffffu);
}
static inline unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned shift) {
    const unsigned long long v = ((unsigned long long) hi << 32) | lo;
    return (unsigned) (((v << (shift & 31)) >> 32) & 0xffffffffu);
}
static inline float rsqrtf(float a) { return 1.0f / std::sqrt(a); }
// glibc already declares the CUDA host names __expf/__logf/__sinf/__cosf/sincosf.
#if defined(_MSC_VER)
static inline float __expf(float a) { return std::exp(a); }
static inline float __logf(float a) { return std::log(a); }
static inline float __sinf(float a) { return std::sin(a); }
static inline float __cosf(float a) { return std::cos(a); }
static inline void sincosf(float a, float* s, float* c) { *s = std::sin(a); *c = std::cos(a); }
#endif
static inline int __float2int_rn(float a) { return (int) std::nearbyintf(a); }
static inline int __float2int_rz(float a) { return (int) a; }
static inline int __float2int_rd(float a) { return (int) std::floor(a); }
static inline int __float2int_ru(float a) { return (int) std::ceil(a); }
template <typename T> static inline T __ldg(const T* p) { return *p; }
template <typename T> static inline T __ldcv(const T* p) { return *p; }

template <typename T> static inline T __shfl_xor_sync(unsigned, T v, int) { return v; }
template <typename T> static inline T __shfl_down_sync(unsigned, T v, int) { return v; }
template <typename T> static inline T __shfl_up_sync(unsigned, T v, int) { return v; }
template <typename T> static inline T __shfl_sync(unsigned, T v, int) { return v; }

static inline unsigned __umulhi(unsigned a, unsigned b) { return (unsigned) (((unsigned long long) a * b) >> 32); }
static inline int __mulhi(int a, int b) { return (int) (((long long) a * b) >> 32); }
static inline unsigned atomicOr(unsigned* p, unsigned v) { const unsigned o = *p; *p = o | v; return o; }
static inline unsigned atomicAnd(unsigned* p, unsigned v) { const unsigned o = *p; *p = o & v; return o; }
static inline unsigned atomicXor(unsigned* p, unsigned v) { const unsigned o = *p; *p = o ^ v; return o; }
static inline unsigned atomicExch(unsigned* p, unsigned v) { const unsigned o = *p; *p = v; return o; }
static inline unsigned atomicInc(unsigned* p, unsigned v) { const unsigned o = *p; *p = (o >= v ? 0 : o + 1); return o; }
static inline unsigned atomicDec(unsigned* p, unsigned v) { const unsigned o = *p; *p = (o == 0 || o > v ? v : o - 1); return o; }
