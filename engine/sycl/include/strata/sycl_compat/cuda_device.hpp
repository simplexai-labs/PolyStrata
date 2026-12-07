#pragma once
// sycl_compat/cuda_device.hpp - Device-side CUDA -> SYCL compatibility primitives for migrated strata-poly kernels.
// Uses SYCL 2020 + oneAPI free-function queries (this_work_item::get_nd_item<3>) and kernel-scope local memory.
#include "cuda_runtime.h"
#include "cuda_fp16.h"
#include "cuda_bf16.h"
#include "math_constants.h"

#include <sycl/sycl.hpp>
#include "strata/kprof.hpp"
#include <dpct/dpct.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef __global__
#define __global__
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __restrict__
#define __restrict__
#endif
#ifndef __constant__
#define __constant__ const
#endif
#ifndef __align__
#define __align__(n) alignas(n)
#endif

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3() : x(1), y(1), z(1) {}
    constexpr dim3(const dim3&) = default;
    template <typename X>
    constexpr dim3(X vx) : x((unsigned int)vx), y(1), z(1) {}
    template <typename X, typename Y>
    constexpr dim3(X vx, Y vy) : x((unsigned int)vx), y((unsigned int)vy), z(1) {}
    template <typename X, typename Y, typename Z>
    constexpr dim3(X vx, Y vy, Z vz) : x((unsigned int)vx), y((unsigned int)vy), z((unsigned int)vz) {}
};

struct float4 { float x, y, z, w; };
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
struct uint2 { unsigned int x, y; };
struct uint4 { unsigned int x, y, z, w; };
struct char4 { signed char x, y, z, w; };
struct uchar4 { unsigned char x, y, z, w; };

inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline int2 make_int2(int x, int y) { return {x, y}; }
inline int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
inline uint2 make_uint2(unsigned int x, unsigned int y) { return {x, y}; }
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x, y, z, w}; }
inline uchar4 make_uchar4(unsigned char x, unsigned char y, unsigned char z, unsigned char w) { return {x, y, z, w}; }

namespace strata::sycl_dev {
struct ThreadIdxProxy {
    struct X { operator unsigned int() const { return (unsigned int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(2); } } x;
    struct Y { operator unsigned int() const { return (unsigned int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(1); } } y;
    struct Z { operator unsigned int() const { return (unsigned int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(0); } } z;
};
struct BlockIdxProxy {
    struct X { operator unsigned int() const { return (unsigned int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group(2); } } x;
    struct Y { operator unsigned int() const { return (unsigned int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group(1); } } y;
    struct Z { operator unsigned int() const { return (unsigned int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group(0); } } z;
};
struct BlockDimProxy {
    struct X { operator unsigned int() const { return (unsigned int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_range(2); } } x;
    struct Y { operator unsigned int() const { return (unsigned int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_range(1); } } y;
    struct Z { operator unsigned int() const { return (unsigned int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_range(0); } } z;
};
struct GridDimProxy {
    struct X { operator unsigned int() const { return (unsigned int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group_range(2); } } x;
    struct Y { operator unsigned int() const { return (unsigned int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group_range(1); } } y;
    struct Z { operator unsigned int() const { return (unsigned int)sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group_range(0); } } z;
};
inline constexpr ThreadIdxProxy threadIdx{};
inline constexpr BlockIdxProxy blockIdx{};
inline constexpr BlockDimProxy blockDim{};
inline constexpr GridDimProxy gridDim{};
}  // namespace strata::sycl_dev

using strata::sycl_dev::threadIdx;
using strata::sycl_dev::blockIdx;
using strata::sycl_dev::blockDim;
using strata::sycl_dev::gridDim;

inline void __syncthreads() {
    sycl::ext::oneapi::this_work_item::get_nd_item<3>().barrier(sycl::access::fence_space::global_and_local);
}
inline void __syncwarp(unsigned int = 0xffffffffu) {
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_sub_group());
}
inline void __threadfence_block() {
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::work_group);
}
inline void __threadfence() {
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
}
inline void __threadfence_system() {
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
}

template <typename T>
inline T __shfl_xor_sync(unsigned int, T val, int lane_mask, int width = 32) {
    auto sg = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_sub_group();
    if (width == 32) return sycl::permute_group_by_xor(sg, val, (unsigned int)lane_mask);
    return dpct::permute_sub_group_by_xor(sg, val, (unsigned int)lane_mask, width);
}
template <typename T>
inline T __shfl_down_sync(unsigned int, T val, unsigned int delta, int width = 32) {
    auto sg = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_sub_group();
    if (width == 32) return sycl::shift_group_left(sg, val, delta);
    return dpct::shift_sub_group_left(sg, val, delta, width);
}
template <typename T>
inline T __shfl_up_sync(unsigned int, T val, unsigned int delta, int width = 32) {
    auto sg = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_sub_group();
    if (width == 32) return sycl::shift_group_right(sg, val, delta);
    return dpct::shift_sub_group_right(sg, val, delta, width);
}
template <typename T>
inline T __shfl_sync(unsigned int, T val, int src_lane, int width = 32) {
    auto sg = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_sub_group();
    if (width == 32) return sycl::select_from_group(sg, val, (unsigned int)src_lane);
    return dpct::select_from_sub_group(sg, val, src_lane, width);
}
inline unsigned int __ballot_sync(unsigned int mask, int pred) {
    auto sg = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_sub_group();
    auto b = sycl::ext::oneapi::group_ballot(sg, pred != 0);
    unsigned int bits = 0;
    b.extract_bits(bits, 0);
    return bits & mask;
}
inline int __any_sync(unsigned int, int pred) {
    return sycl::any_of_group(sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_sub_group(), pred != 0) ? 1 : 0;
}
inline int __all_sync(unsigned int, int pred) {
    return sycl::all_of_group(sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_sub_group(), pred != 0) ? 1 : 0;
}
inline unsigned int __activemask() { return 0xffffffffu; }

inline int __popc(unsigned int x) { return (int)sycl::popcount(x); }
inline int __popcll(unsigned long long x) { return (int)sycl::popcount(x); }
inline int __clz(int x) { return (int)sycl::clz((unsigned int)x); }
inline int __ffs(int x) { return x == 0 ? 0 : (int)sycl::ctz((unsigned int)x) + 1; }
inline float __uint_as_float(unsigned int u) { return sycl::bit_cast<float>(u); }
inline unsigned int __float_as_uint(float f) { return sycl::bit_cast<unsigned int>(f); }
inline float __int_as_float(int u) { return sycl::bit_cast<float>(u); }
inline int __float_as_int(float f) { return sycl::bit_cast<int>(f); }
template <typename T>
inline T __ldg(const T* p) { return *p; }

inline float __fmaf_rn(float a, float b, float c) { return sycl::fma(a, b, c); }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fsqrt_rn(float a) { return sycl::sqrt(a); }
inline float __expf(float x) { return sycl::exp(x); }
inline float __logf(float x) { return sycl::log(x); }
inline float __fdividef(float a, float b) { return a / b; }
inline float rsqrtf(float x) { return sycl::rsqrt(x); }
inline void sincosf(float x, float* s, float* c) { *s = sycl::sin(x); *c = sycl::cos(x); }
inline unsigned int __cvta_generic_to_shared(const void*) { return 0; }
inline int __float2int_rn(float x) { return (int)sycl::rint(x); }
inline int __float2int_rz(float x) { return (int)sycl::trunc(x); }
inline int __float2int_rd(float x) { return (int)sycl::floor(x); }
inline int __float2int_ru(float x) { return (int)sycl::ceil(x); }
inline unsigned int __float2uint_rn(float x) { return (unsigned int)sycl::rint(x); }
inline unsigned int __float2uint_rz(float x) { return (unsigned int)sycl::trunc(x); }
inline float __int2float_rn(int x) { return (float)x; }
inline float __uint2float_rn(unsigned int x) { return (float)x; }

inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }
inline unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }
inline long long min(long long a, long long b) { return a < b ? a : b; }
inline long long max(long long a, long long b) { return a > b ? a : b; }
inline size_t min(size_t a, size_t b) { return a < b ? a : b; }
inline size_t max(size_t a, size_t b) { return a > b ? a : b; }
inline float min(float a, float b) { return sycl::fmin(a, b); }
inline float max(float a, float b) { return sycl::fmax(a, b); }

template <typename T>
inline T atomicAdd(T* addr, T val) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::generic_space>(*addr).fetch_add(val);
}
template <typename T>
inline T atomicSub(T* addr, T val) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::generic_space>(*addr).fetch_sub(val);
}
template <typename T>
inline T atomicMax(T* addr, T val) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::generic_space>(*addr).fetch_max(val);
}
template <typename T>
inline T atomicMin(T* addr, T val) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::generic_space>(*addr).fetch_min(val);
}
template <typename T>
inline T atomicExch(T* addr, T val) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::generic_space>(*addr).exchange(val);
}
template <typename T>
inline T atomicCAS(T* addr, T expected, T desired) {
    sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::generic_space>(*addr).compare_exchange_strong(expected, desired);
    return expected;
}
template <typename T>
inline T atomicOr(T* addr, T val) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::generic_space>(*addr).fetch_or(val);
}
template <typename T>
inline T atomicAnd(T* addr, T val) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::generic_space>(*addr).fetch_and(val);
}
template <typename T>
inline T atomicXor(T* addr, T val) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::generic_space>(*addr).fetch_xor(val);
}

#define STRATA_SMEM(TYPE, NAME) \
    auto& NAME = *sycl::ext::oneapi::group_local_memory_for_overwrite<TYPE>( \
        sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group())

#define STRATA_SYCL_LAUNCH(STREAM, GRID_D, BLOCK_D, SMEM_B, ...) do { \
    ::dim3 _sg(GRID_D); ::dim3 _sb(BLOCK_D); \
    const size_t _sm = (size_t)(SMEM_B); \
    auto& _sq = *::strata::q_of(STREAM); \
    const sycl::nd_range<3> _snr(sycl::range<3>(_sg.z * _sb.z, _sg.y * _sb.y, _sg.x * _sb.x), \
                                 sycl::range<3>(_sb.z, _sb.y, _sb.x)); \
    if (_sm == 0) { \
        ::strata::kprof::kp(&_sq, __FILE__, __func__, __LINE__)->parallel_for( \
            _snr, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { \
                uint8_t* dpct_local = nullptr; \
                (void)dpct_local; \
                __VA_ARGS__; \
            }); \
    } else { \
        ::strata::kprof::kp(&_sq, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& _sh) { \
            sycl::local_accessor<uint8_t, 1> _slacc(sycl::range<1>(_sm), _sh); \
            _sh.parallel_for( \
                _snr, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { \
                    uint8_t* dpct_local = _slacc.get_multi_ptr<sycl::access::decorated::no>().get(); \
                    (void)dpct_local; \
                    __VA_ARGS__; \
                }); \
        }); \
    } \
} while (0)
