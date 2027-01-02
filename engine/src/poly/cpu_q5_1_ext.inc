// src/poly/cpu_q5_1_ext.inc - Bit-exact AVX2 / AVX-VNNI multi-row (dot_x4) and multi-activation
// (dot_rows, up to 6 rows) kernels for Q5_1 x Q8_1 and AVX-VNNI Q8_0 x Q8_0 dot_x4.
// Included by cpu_q5_1_avx2.cpp and cpu_q5_1_avxvnni.cpp. Matches quant::dot_q5_1_q8_1 /
// quant::dot_q8_0_q8_0 bit-for-bit (0 ULP, verified by cpu_x4_test).

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#if defined(_MSC_VER)
#define STRATA_Q51_RESTRICT __restrict
#else
#define STRATA_Q51_RESTRICT __restrict__
#endif

namespace strata::poly::detail {
namespace {

inline float q51_h2f(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline float q51_hsum_float_8(__m256 x) {
    __m128 sum = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    return _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehdup_ps(sum)));
}

inline __m256i q51_bytes_from_bits_32(const uint8_t* x) {
    uint32_t x32;
    std::memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(
        0x0303030303030303LL, 0x0202020202020202LL,
        0x0101010101010101LL, 0x0000000000000000LL);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(x32)), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeLL);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}

inline __m256i q51_bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rsi));
    const __m256i bytes = _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp);
    return _mm256_and_si256(_mm256_set1_epi8(0xF), bytes);
}

inline __m256 q51_mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
#if defined(STRATA_POLY_Q51_VNNI) && defined(__AVXVNNI__)
    return _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ax, sy));
#else
    const __m256i dot = _mm256_maddubs_epi16(ax, sy);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_set1_epi16(1), dot));
#endif
}

inline __m256 q51_mul_sum_i8_pairs_float(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return q51_mul_sum_us8_pairs_float(ax, sy);
}

inline void q51_dot_1(int n, float* STRATA_Q51_RESTRICT s, const void* STRATA_Q51_RESTRICT vx,
                      const void* STRATA_Q51_RESTRICT vy) {
    assert(n % QK5_1 == 0);
    const int nb = n / QK5_1;
    const auto* STRATA_Q51_RESTRICT x = static_cast<const block_q5_1*>(vx);
    const auto* STRATA_Q51_RESTRICT y = static_cast<const block_q8_1*>(vy);
    const __m256i m10 = _mm256_set1_epi8(0x10);
    __m256 acc = _mm256_setzero_ps();
    float summs = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const __m256 dx = _mm256_set1_ps(q51_h2f(x[ib].d));
        const __m256 dy = _mm256_set1_ps(q51_h2f(y[ib].d));
        summs += q51_h2f(x[ib].m) * q51_h2f(y[ib].s);
        __m256i qx = q51_bytes_from_nibbles_32(x[ib].qs);
        const __m256i bxhi = _mm256_and_si256(q51_bytes_from_bits_32(x[ib].qh), m10);
        qx = _mm256_or_si256(qx, bxhi);
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[ib].qs));
        const __m256 q = q51_mul_sum_us8_pairs_float(qx, qy);
        acc = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc);
    }
    *s = q51_hsum_float_8(acc) + summs;
}

template <int R>
void q51_rows_impl(int n, float* STRATA_Q51_RESTRICT s, const void* STRATA_Q51_RESTRICT vx, const void* const* vy) {
    assert(n % QK5_1 == 0);
    const int nb = n / QK5_1;
    const auto* STRATA_Q51_RESTRICT x = static_cast<const block_q5_1*>(vx);
    const block_q8_1* y[R];
    for (int r = 0; r < R; ++r) y[r] = static_cast<const block_q8_1*>(vy[r]);

    const __m256i m10 = _mm256_set1_epi8(0x10);
    __m256 acc[R];
    float summs[R];
    for (int r = 0; r < R; ++r) {
        acc[r] = _mm256_setzero_ps();
        summs[r] = 0.0f;
    }

    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) _mm_prefetch(reinterpret_cast<const char*>(&x[ib + 4]), _MM_HINT_T0);
        const __m256 dx = _mm256_set1_ps(q51_h2f(x[ib].d));
        const float xm = q51_h2f(x[ib].m);
        __m256i qx = q51_bytes_from_nibbles_32(x[ib].qs);
        const __m256i bxhi = _mm256_and_si256(q51_bytes_from_bits_32(x[ib].qh), m10);
        qx = _mm256_or_si256(qx, bxhi);
        for (int r = 0; r < R; ++r) {
            const block_q8_1& by = y[r][ib];
            summs[r] += xm * q51_h2f(by.s);
            const __m256 dy = _mm256_set1_ps(q51_h2f(by.d));
            const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(by.qs));
            const __m256 q = q51_mul_sum_us8_pairs_float(qx, qy);
            acc[r] = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = q51_hsum_float_8(acc[r]) + summs[r];
}

}  // namespace

void STRATA_POLY_Q51_X4_FN(int n, float out[4], const void* STRATA_Q51_RESTRICT w_base, size_t row_bytes,
                           const void* STRATA_Q51_RESTRICT vy) {
    assert(n % QK5_1 == 0);
    const int nb = n / QK5_1;
    const auto* wb = static_cast<const uint8_t*>(w_base);
    const block_q5_1* rows[4] = {
        reinterpret_cast<const block_q5_1*>(wb + 0 * row_bytes),
        reinterpret_cast<const block_q5_1*>(wb + 1 * row_bytes),
        reinterpret_cast<const block_q5_1*>(wb + 2 * row_bytes),
        reinterpret_cast<const block_q5_1*>(wb + 3 * row_bytes),
    };
    const auto* STRATA_Q51_RESTRICT y = static_cast<const block_q8_1*>(vy);

    const __m256i m10 = _mm256_set1_epi8(0x10);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    float summs[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rows[r][ib + 4]), _MM_HINT_T0);
        }
        const float ys = q51_h2f(y[ib].s);
        const __m256 dy = _mm256_set1_ps(q51_h2f(y[ib].d));
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[ib].qs));
        for (int r = 0; r < 4; ++r) {
            const block_q5_1& bx = rows[r][ib];
            const __m256 dx = _mm256_set1_ps(q51_h2f(bx.d));
            summs[r] += q51_h2f(bx.m) * ys;
            __m256i qx = q51_bytes_from_nibbles_32(bx.qs);
            const __m256i bxhi = _mm256_and_si256(q51_bytes_from_bits_32(bx.qh), m10);
            qx = _mm256_or_si256(qx, bxhi);
            const __m256 q = q51_mul_sum_us8_pairs_float(qx, qy);
            acc[r] = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = q51_hsum_float_8(acc[r]) + summs[r];
}

void STRATA_POLY_Q51_ROWS_FN(int n, int rows, float* s, const void* w, const void* const* a) {
    for (; rows >= 6; rows -= 6, s += 6, a += 6) q51_rows_impl<6>(n, s, w, a);
    switch (rows) {
        case 5: q51_rows_impl<5>(n, s, w, a); break;
        case 4: q51_rows_impl<4>(n, s, w, a); break;
        case 3: q51_rows_impl<3>(n, s, w, a); break;
        case 2: q51_rows_impl<2>(n, s, w, a); break;
        case 1: q51_dot_1(n, s, w, a[0]); break;
        default: break;
    }
}

#ifdef STRATA_POLY_Q80_X4_FN
void STRATA_POLY_Q80_X4_FN(int n, float out[4], const void* STRATA_Q51_RESTRICT w_base, size_t row_bytes,
                           const void* STRATA_Q51_RESTRICT vy) {
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const auto* wb = static_cast<const uint8_t*>(w_base);
    const block_q8_0* rows[4] = {
        reinterpret_cast<const block_q8_0*>(wb + 0 * row_bytes),
        reinterpret_cast<const block_q8_0*>(wb + 1 * row_bytes),
        reinterpret_cast<const block_q8_0*>(wb + 2 * row_bytes),
        reinterpret_cast<const block_q8_0*>(wb + 3 * row_bytes),
    };
    const auto* STRATA_Q51_RESTRICT y = static_cast<const block_q8_0*>(vy);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};

    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) {
            for (int r = 0; r < 4; ++r) _mm_prefetch(reinterpret_cast<const char*>(&rows[r][ib + 4]), _MM_HINT_T0);
        }
        const float dy = q51_h2f(y[ib].d);
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[ib].qs));
        for (int r = 0; r < 4; ++r) {
            const __m256 d = _mm256_set1_ps(q51_h2f(rows[r][ib].d) * dy);
            const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][ib].qs));
            const __m256 q = q51_mul_sum_i8_pairs_float(qx, qy);
            acc[r] = _mm256_fmadd_ps(d, q, acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = q51_hsum_float_8(acc[r]);
}
#endif

}  // namespace strata::poly::detail

#undef STRATA_Q51_RESTRICT
