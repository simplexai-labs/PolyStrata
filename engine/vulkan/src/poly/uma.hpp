// UMA helpers for Vulkan poly kernels.  Device pointers are mapped host addresses.
#pragma once

#include "cuda_fp16.h"
#include "cuda_runtime.h"
#include "vk/launch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::vk::uma {

inline void sync() { cudaDeviceSynchronize(); }

inline float f16(uint16_t h) { return strata_f16_bits_to_f32(h); }
inline uint16_t f16_bits(float f) { return strata_f32_to_f16_bits(f); }
inline float bf16(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }
inline float softplus(float x) { return x > 20.0f ? x : std::log(1.0f + std::exp(x)); }
inline float q8_1_finite(float v) { return std::fabs(v) > 65504.0f ? std::copysign(65504.0f, v) : v; }

inline uint8_t u8(const void* p, size_t i) { return static_cast<const uint8_t*>(p)[i]; }
inline int8_t i8(const void* p, size_t i) { return static_cast<const int8_t*>(p)[i]; }
inline uint16_t u16(const void* p, size_t i) {
    uint16_t v;
    std::memcpy(&v, static_cast<const uint8_t*>(p) + i * 2, 2);
    return v;
}

inline int iq4nl(uint32_t idx) {
    static const int t[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return t[idx & 15u];
}

inline void scale_min_k4(const uint8_t* scales, int j, uint32_t& d, uint32_t& m) {
    if (j < 4) {
        d = scales[j] & 63u;
        m = scales[j + 4] & 63u;
    } else {
        d = (scales[j + 4] & 15u) | ((scales[j - 4] >> 6) << 4);
        m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}

inline size_t row_bytes(int type, int n_in) {
    if (type == 0) return size_t(n_in) * 4;
    if (type == 1 || type == 30) return size_t(n_in) * 2;
    if (type == 8) return size_t(n_in / 32) * 34;
    if (type == 2 || type == 20) return size_t(n_in / 32) * 18;
    if (type == 6) return size_t(n_in / 32) * 22;
    if (type == 12) return size_t(n_in / 256) * 144;
    if (type == 13) return size_t(n_in / 256) * 176;
    if (type == 14) return size_t(n_in / 256) * 210;
    if (type == 10) return size_t(n_in / 256) * 84;
    if (type == 11) return size_t(n_in / 256) * 110;
    if (type == 23) return size_t(n_in / 256) * 136;
    return 0;
}

inline int block_elems(int type) {
    switch (type) {
        case 2:
        case 6:
        case 8:
        case 20: return 32;
        case 10:
        case 11:
        case 12:
        case 13:
        case 14:
        case 23: return 256;
        default: return 0;
    }
}

inline float dequant_at(const void* row, int type, int n_in, int i) {
    const auto* W = static_cast<const uint8_t*>(row);
    if (type == 0) return reinterpret_cast<const float*>(W)[i];
    if (type == 1) return f16(u16(W, size_t(i)));
    if (type == 30) return bf16(u16(W, size_t(i)));
    if (type == 8) {
        const int nb = i / 32, j = i - nb * 32;
        const uint8_t* b = W + nb * 34;
        return f16(u16(b, 0)) * float(i8(b, 2 + j));
    }
    if (type == 2) {
        const int nb = i / 32, j = i - nb * 32;
        const uint8_t* b = W + nb * 18;
        const uint8_t qs = b[2 + (j & 15)];
        const int q = (j < 16) ? int(qs & 15) - 8 : int(qs >> 4) - 8;
        return f16(u16(b, 0)) * float(q);
    }
    if (type == 6) {
        const int nb = i / 32, j = i - nb * 32;
        const uint8_t* b = W + nb * 22;
        uint32_t qh;
        std::memcpy(&qh, b + 2, 4);
        const uint8_t qs = b[6 + (j & 15)];
        int q;
        if (j < 16) q = int((qs & 15) | (((qh >> j) << 4) & 16)) - 16;
        else q = int((qs >> 4) | ((qh >> (j + 12)) & 16)) - 16;
        return f16(u16(b, 0)) * float(q);
    }
    if (type == 20) {
        const int nb = i / 32, j = i - nb * 32;
        const uint8_t* b = W + nb * 18;
        const uint8_t qs = b[2 + (j & 15)];
        const int q = (j < 16) ? iq4nl(qs & 15) : iq4nl(qs >> 4);
        return f16(u16(b, 0)) * float(q);
    }
    if (type == 12) {
        const int nb = i / 256, j = i - nb * 256;
        const uint8_t* b = W + nb * 144;
        const float d = f16(u16(b, 0)), dmin = f16(u16(b, 1));
        uint32_t sc, m;
        scale_min_k4(b + 4, j / 32, sc, m);
        const int within = j - (j / 64) * 64;
        const uint8_t qs = b[16 + (j / 64) * 32 + (within & 31)];
        const int q = (within < 32) ? int(qs & 15) : int(qs >> 4);
        return d * float(sc) * float(q) - dmin * float(m);
    }
    if (type == 13) {
        const int nb = i / 256, j = i - nb * 256;
        const uint8_t* b = W + nb * 176;
        const float d = f16(u16(b, 0)), dmin = f16(u16(b, 1));
        uint32_t sc, m;
        scale_min_k4(b + 4, j / 32, sc, m);
        const int chunk = j / 64;
        const int within = j - chunk * 64;
        const uint8_t ql = b[48 + chunk * 32 + (within & 31)];
        const uint8_t qh = b[16 + (within & 31)];
        const uint32_t u1 = 1u << (chunk * 2), u2 = 2u << (chunk * 2);
        int q;
        if (within < 32) q = int(ql & 15) + ((qh & u1) ? 16 : 0);
        else q = int(ql >> 4) + ((qh & u2) ? 16 : 0);
        return d * float(sc) * float(q) - dmin * float(m);
    }
    if (type == 14) {
        const int nb = i / 256, j = i - nb * 256;
        const uint8_t* b = W + nb * 210;
        const float d = f16(u16(b + 208, 0));
        const int n128 = j / 128, l = j - n128 * 128;
        const uint8_t* ql = b + n128 * 64;
        const uint8_t* qh = b + 128 + n128 * 32;
        const int8_t* scp = reinterpret_cast<const int8_t*>(b + 192 + n128 * 8);
        const int lane = l & 31, which = l / 32, is = lane / 16;
        int q;
        if (which == 0) q = int((ql[lane] & 15) | (((qh[lane] >> 0) & 3) << 4)) - 32;
        else if (which == 1) q = int((ql[lane + 32] & 15) | (((qh[lane] >> 2) & 3) << 4)) - 32;
        else if (which == 2) q = int((ql[lane] >> 4) | (((qh[lane] >> 4) & 3) << 4)) - 32;
        else q = int((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3) << 4)) - 32;
        return d * float(scp[is + which * 2]) * float(q);
    }
    if (type == 10) {
        const int nb = i / 256, j = i - nb * 256;
        const uint8_t* b = W + nb * 84;
        const float d = f16(u16(b + 80, 0)), dmin = f16(u16(b + 82, 0));
        const int n128 = j / 128, rem = j - n128 * 128;
        const int grp = rem / 32, sub = (rem % 32) / 16, l = rem % 16;
        const int is = n128 * 8 + grp * 2 + sub;
        const uint8_t sc = b[is];
        const float dl = d * float(sc & 15), ml = dmin * float(sc >> 4);
        const uint8_t q = b[16 + n128 * 32 + sub * 16 + l];
        return dl * float((q >> (grp * 2)) & 3) - ml;
    }
    if (type == 11) {
        const int nb = i / 256, j = i - nb * 256;
        const uint8_t* b = W + nb * 110;
        const float d = f16(u16(b + 108, 0));
        uint32_t aux0, aux1, tmp;
        std::memcpy(&aux0, b + 96, 4);
        std::memcpy(&aux1, b + 100, 4);
        std::memcpy(&tmp, b + 104, 4);
        const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
        const uint32_t a2 = ((aux0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        const uint32_t a3 = ((aux1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        const uint32_t a0 = (aux0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
        const uint32_t a1 = (aux1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int is = j / 16;
        const uint32_t scw = is < 4 ? a0 : is < 8 ? a1 : is < 12 ? a2 : a3;
        const int sc = int((scw >> (8 * (is & 3))) & 255u) - 32;
        const int n128 = j / 128, rem = j - n128 * 128;
        const int shift = (rem / 32) * 2, l = rem & 31;
        const int q2 = int((b[32 + n128 * 32 + l] >> shift) & 3);
        const int q = q2 - ((b[l] & (1u << (n128 * 4 + rem / 32))) ? 0 : 4);
        return d * float(sc) * float(q);
    }
    if (type == 23) {
        const int nb = i / 256, j = i - nb * 256;
        const uint8_t* b = W + nb * 136;
        const float d = f16(u16(b, 0));
        const uint16_t scales_h = u16(b + 2, 0);
        const int ib = j / 32;
        const uint8_t sl = b[4 + ib / 2];
        const int ls = int((sl >> (4 * (ib % 2))) & 15) | int(((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * float(ls - 32);
        const int jj = j - ib * 32;
        const uint8_t qs = b[8 + ib * 16 + (jj & 15)];
        const int q = (jj < 16) ? iq4nl(qs & 15) : iq4nl(qs >> 4);
        return dl * float(q);
    }
    (void) n_in;
    return 0.0f;
}

inline float q8_1_value(const void* x, int i) {
    const int nb = i / 32, j = i - nb * 32;
    const uint8_t* b = static_cast<const uint8_t*>(x) + nb * 36;
    return f16(u16(b, 0)) * float(i8(b, 4 + j));
}

inline void quantize_q8_1_block(const float* x, void* y) {
    float amax = 0.0f, sum = 0.0f;
    for (int i = 0; i < 32; ++i) {
        amax = std::max(amax, std::fabs(x[i]));
        sum += x[i];
    }
    const float d = q8_1_finite(amax / 127.0f);
    auto* b = static_cast<uint8_t*>(y);
    const uint16_t dh = f16_bits(q8_1_finite(d));
    const uint16_t sh = f16_bits(q8_1_finite(sum));
    std::memcpy(b, &dh, 2);
    std::memcpy(b + 2, &sh, 2);
    for (int i = 0; i < 32; ++i) {
        int q = 0;
        if (amax != 0.0f) {
            const float r = std::round(x[i] / d);
            q = int(r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
        }
        b[4 + i] = uint8_t(int8_t(q));
    }
}

inline void quantize_q8_1_row(const float* x, void* y, int n) {
    auto* dst = static_cast<uint8_t*>(y);
    for (int i = 0; i < n; i += 32) quantize_q8_1_block(x + i, dst + (i / 32) * 36);
}

inline float rms_inv(const float* x, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    return 1.0f / std::sqrt(float(ss / double(n)) + eps);
}

inline void gemv_typed(int type, const void* w, const float* x, float* y, int n_in, int n_out, int rows_per_x,
                       int rows) {
    const int rpx = rows_per_x > 0 ? rows_per_x : n_out;
    const size_t rb = row_bytes(type, n_in);
    const int xin = n_in * n_out / rpx;
    const auto* W = static_cast<const uint8_t*>(w);
    for (int t = 0; t < rows; ++t) {
        for (int o = 0; o < n_out; ++o) {
            const float* xv = x + t * xin + (o / rpx) * n_in;
            const void* wr = W + size_t(o) * rb;
            float acc = 0.0f;
            for (int i = 0; i < n_in; ++i) acc += dequant_at(wr, type, n_in, i) * xv[i];
            y[t * n_out + o] = acc;
        }
    }
}

}  // namespace strata::vk::uma
