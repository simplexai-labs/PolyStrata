#pragma once
// src/poly/attn_flash_dec512_q8.hpp - Opt-in (STRATA_POLY_CUDA_FLASH_DEC512_Q8=1 /
// STRATA_POLY_CUDA_FLASH_DEC256_Q8=1) CUDA SM80+ Split-K cp.async raw int8+scale Q8_0
// Flash-Decode for head_dim == 512 (G == 8) and SWA ring head_dim == 256 (G == 2).
//
// Default OFF (matches attn_flash_dec128_q8). Unconditionally disabled (inline false stubs)
// on Metal, SYCL, and HIP, and runtime-gated on CUDA to SM80+ devices with SM80+ PTX/SASS.
// Reads every K and V byte ONCE across up to 6 query rows (48 queries/CTA), uses <= 46.8 KiB
// static SMEM (fits default 48 KiB, zero register spill), full FP32 MMA accumulation, and is
// 100% CUDA Graph capture safe.

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly::attn_flash_dec512_q8 {

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)

inline bool enabled() noexcept { return false; }
inline void set_override_for_test(int mode) noexcept { (void) mode; }
inline bool device_supported() noexcept { return false; }
inline bool try_launch(const float* q, float* score, size_t score_floats, float* out,
                       int rows, int dim, int n_head, int kv_heads, int64_t pos, float scale,
                       int window, int ring, bool whole, const long long* at, int room,
                       const int8_t* kcodes, const uint16_t* kscales, size_t krs, size_t kss,
                       const int8_t* vcodes, const uint16_t* vscales, size_t vrs, size_t vss,
                       void* stream) noexcept {
    (void) q; (void) score; (void) score_floats; (void) out;
    (void) rows; (void) dim; (void) n_head; (void) kv_heads; (void) pos; (void) scale;
    (void) window; (void) ring; (void) whole; (void) at; (void) room;
    (void) kcodes; (void) kscales; (void) krs; (void) kss;
    (void) vcodes; (void) vscales; (void) vrs; (void) vss;
    (void) stream;
    return false;
}

#else

bool enabled() noexcept;
void set_override_for_test(int mode) noexcept;
bool device_supported() noexcept;
bool try_launch(const float* q, float* score, size_t score_floats, float* out,
                int rows, int dim, int n_head, int kv_heads, int64_t pos, float scale,
                int window, int ring, bool whole, const long long* at, int room,
                const int8_t* kcodes, const uint16_t* kscales, size_t krs, size_t kss,
                const int8_t* vcodes, const uint16_t* vscales, size_t vrs, size_t vss,
                void* stream) noexcept;

#endif

}  // namespace strata::poly::attn_flash_dec512_q8

namespace strata::poly::attn_flash_dec256_q8 {

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)

inline bool enabled() noexcept { return false; }
inline void set_override_for_test(int mode) noexcept { (void) mode; }
inline bool device_supported() noexcept { return false; }
inline bool try_launch(const float* q, float* score, size_t score_floats, float* out,
                       int rows, int dim, int n_head, int kv_heads, int64_t pos, float scale,
                       int window, int ring, bool whole, const long long* at, int room,
                       const int8_t* kcodes, const uint16_t* kscales, size_t krs, size_t kss,
                       const int8_t* vcodes, const uint16_t* vscales, size_t vrs, size_t vss,
                       void* stream) noexcept {
    (void) q; (void) score; (void) score_floats; (void) out;
    (void) rows; (void) dim; (void) n_head; (void) kv_heads; (void) pos; (void) scale;
    (void) window; (void) ring; (void) whole; (void) at; (void) room;
    (void) kcodes; (void) kscales; (void) krs; (void) kss;
    (void) vcodes; (void) vscales; (void) vrs; (void) vss;
    (void) stream;
    return false;
}

#else

bool enabled() noexcept;
void set_override_for_test(int mode) noexcept;
bool device_supported() noexcept;
bool try_launch(const float* q, float* score, size_t score_floats, float* out,
                int rows, int dim, int n_head, int kv_heads, int64_t pos, float scale,
                int window, int ring, bool whole, const long long* at, int room,
                const int8_t* kcodes, const uint16_t* kscales, size_t krs, size_t kss,
                const int8_t* vcodes, const uint16_t* vscales, size_t vrs, size_t vss,
                void* stream) noexcept;

#endif

}  // namespace strata::poly::attn_flash_dec256_q8

namespace strata::poly {

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
void attend_int8_with_cap(const float* q, KvInt8 q8, KvInt8 k, KvInt8 v, int64_t pos, int rows, float* score, int chunk,
                          float* out, int dim, int n_head, int kv_heads, float scale, void* stream, int window,
                          int ring, bool whole, const long long* at, int room, size_t score_floats);
#else
inline void attend_int8_with_cap(const float* q, KvInt8 q8, KvInt8 k, KvInt8 v, int64_t pos, int rows, float* score,
                                 int chunk, float* out, int dim, int n_head, int kv_heads, float scale, void* stream,
                                 int window, int ring, bool whole, const long long* at, int room, size_t) {
    attend_int8(q, q8, k, v, pos, rows, score, chunk, out, dim, n_head, kv_heads, scale, stream, window, ring, whole,
                at, room);
}
#endif

}  // namespace strata::poly
