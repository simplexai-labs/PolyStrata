// src/poly/cpu_seq.cpp - see cpu_seq.hpp.  Compiled for AVX2 + FMA + F16C; cpu_seq() gives nothing out on a CPU without them.
#include "cpu_seq.hpp"

#include "poly_env.hpp"
#include "strata/quant/dot.hpp"

#if defined(__AVX2__)
#include <immintrin.h>

#include <cstring>

namespace strata::poly {
namespace {

constexpr int kQ8Bytes = 34;   // a Q8_0 block: a half (its scale) and 32 codes
inline const uint8_t* block(const void* q8_0, int i) { return (const uint8_t*) q8_0 + (size_t) i * kQ8Bytes; }
inline __m256i codes(const void* q8_0, int i) { return _mm256_loadu_si256((const __m256i*) (block(q8_0, i) + 2)); }
inline float half(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
inline float sum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)));
}

// ---- Q4_0: blocks of 32 values, a half and 16 bytes of codes (0-15, less 8).
struct Q4Act {   // a block of the activations: its codes, 8 times their sums in fours, its scale
    __m256i y, y8;
    float d, pad[7];
};
size_t q4_bytes(int n) { return (size_t) (n / 32) * sizeof(Q4Act); }
void q4_prepare(int n, const void* q8_0, void* to) {
    Q4Act* const P = (Q4Act*) to;
    const __m256i b1 = _mm256_set1_epi8(1), w1 = _mm256_set1_epi16(1);
    for (int i = 0; i < n / 32; ++i) {
        P[i].y = codes(q8_0, i);
        P[i].y8 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(b1, P[i].y), w1), 3);
        P[i].d = half(block(q8_0, i));
    }
}
void q4_rows(int n, int nr, const uint8_t* w, size_t row_bytes, const void* prepared, float* out, size_t step) {
    const Q4Act* const P = (const Q4Act*) prepared;
    const int nb = n / 32;
    const __m256i m4 = _mm256_set1_epi8(15), w1 = _mm256_set1_epi16(1), to = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);   // low nibbles: values 0-15
    for (int r = 0; r < nr; ++r, w += row_bytes) {
        __m256 a[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        const auto add = [&](const uint8_t* p, const Q4Act& q, __m256& acc) {
            uint16_t h;
            std::memcpy(&h, p, 2);
            const __m256i u = _mm256_and_si256(_mm256_srlv_epi32(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (p + 2))), to), m4);
            const __m256i s = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(u, q.y), w1), q.y8);
            const __m256 d = _mm256_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128(h)), _mm_load_ss(&q.d)));
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc);
        };
        const uint8_t* p = w;
        int i = 0;
        for (; i + 4 <= nb; i += 4, p += 72) {
            add(p, P[i], a[0]);
            add(p + 18, P[i + 1], a[1]);
            add(p + 36, P[i + 2], a[2]);
            add(p + 54, P[i + 3], a[3]);
        }
        for (; i < nb; ++i, p += 18) add(p, P[i], a[0]);
        out[(size_t) r * step] = sum8(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
    }
}

// ---- NVFP4: blocks of 64 values in four sub-blocks of 16; four scales of a byte (unsigned, 4 bits of exponent, 3 of mantissa),
// then each sub-block's 8 bytes, the low nibbles its first 8 values.  A code is a sign and one of 0 .5 1 1.5 2 3 4 6.
struct NvAct {   // two blocks of the activations, in the order the nibbles come: the low ones' 32 values, the high ones'
    __m256i lo, hi, y12;   // y12: 12 times what each lane sums of the two
    __m256 d;              // the two scales, times 2^119
};
size_t nv_bytes(int n) { return (size_t) (n / 64) * sizeof(NvAct); }
void nv_prepare(int n, const void* q8_0, void* to) {
    NvAct* const P = (NvAct*) to;
    const __m256i b1 = _mm256_set1_epi8(1), w12 = _mm256_set1_epi16(12);
    // a scale's byte << 20, taken for a float, is its value times 2^-120; the table's values are doubled, so half of it
    const float k = 6.646139978924579e35f;
    for (int i = 0; i < n / 64; ++i) {
        const __m256i a = _mm256_permute4x64_epi64(codes(q8_0, 2 * i), 0xd8), b = _mm256_permute4x64_epi64(codes(q8_0, 2 * i + 1), 0xd8);
        P[i].lo = _mm256_permute2x128_si256(a, b, 0x20);
        P[i].hi = _mm256_permute2x128_si256(a, b, 0x31);
        P[i].y12 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(b1, P[i].lo), _mm256_maddubs_epi16(b1, P[i].hi)), w12);
        P[i].d = _mm256_set_m128(_mm_set1_ps(half(block(q8_0, 2 * i + 1)) * k), _mm_set1_ps(half(block(q8_0, 2 * i)) * k));
    }
}
void nv_rows(int n, int nr, const uint8_t* w, size_t row_bytes, const void* prepared, float* out, size_t step) {
    const NvAct* const P = (const NvAct*) prepared;
    const int nb = n / 64;
    const __m256i value = _mm256_broadcastsi128_si256(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));   // twice the value, plus 12
    const __m256i m4 = _mm256_set1_epi8(15), w1 = _mm256_set1_epi16(1);
    const __m128i e7f = _mm_set1_epi8(0x7f);
    constexpr char z = (char) 0x80;
    const __m256i at16 = _mm256_setr_epi8(z, z, 0, z, z, z, 0, z, z, z, 1, z, z, z, 1, z, z, z, 2, z, z, z, 2, z, z, z, 3, z, z, z, 3, z);   // scale s to lanes 2s, 2s + 1
    for (int r = 0; r < nr; ++r, w += row_bytes) {
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        const auto add = [&](const uint8_t* p, const NvAct& q, __m256 acc) {
            const __m256i b = _mm256_loadu_si256((const __m256i*) (p + 4));
            const __m256i l = _mm256_maddubs_epi16(_mm256_shuffle_epi8(value, _mm256_and_si256(b, m4)), q.lo);
            const __m256i h = _mm256_maddubs_epi16(_mm256_shuffle_epi8(value, _mm256_and_si256(_mm256_srli_epi16(b, 4), m4)), q.hi);
            const __m256i s = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_add_epi16(l, h), w1), q.y12);   // (at most 4 * 24 * 127 in 16 bits)
            int32_t d;
            std::memcpy(&d, p, 4);
            __m128i e = _mm_cvtsi32_si128(d);
            e = _mm_and_si128(_mm_andnot_si128(_mm_cmpeq_epi8(e, e7f), e), e7f);   // 0x7f is no scale but 0, and the top bit means nothing
            const __m256 scale = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(e), at16), 4)), q.d);
            return _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(s), acc);
        };
        const uint8_t* p = w;
        int i = 0;
        for (; i + 2 <= nb; i += 2, p += 72) {
            a0 = add(p, P[i], a0);
            a1 = add(p + 36, P[i + 1], a1);
        }
        if (i < nb) a0 = add(p, P[i], a0);
        out[(size_t) r * step] = sum8(_mm256_add_ps(a0, a1));
    }
}

// ---- Q4_K: blocks of 256 values in 8 groups of 32, each with a scale and a minimum of 6 bits; activations as Q8_K blocks.
struct Q4kAct {   // a block of the activations: its codes, their sums in 32s, its scale
    __m256i y[8];
    __m128i sums;
    float d, pad[3];
};
constexpr int kQ8kBytes = 292;   // a float (the scale), 256 codes, 16 sums of 16 codes
size_t q4k_bytes(int n) { return (size_t) (n / 256) * sizeof(Q4kAct); }
void q4k_prepare(int n, const void* q8_k, void* to) {
    Q4kAct* const P = (Q4kAct*) to;
    for (int i = 0; i < n / 256; ++i) {
        const uint8_t* const b = (const uint8_t*) q8_k + (size_t) i * kQ8kBytes;
        std::memcpy(&P[i].d, b, 4);
        for (int j = 0; j < 8; ++j) P[i].y[j] = _mm256_loadu_si256((const __m256i*) (b + 4 + 32 * j));
        P[i].sums = _mm_hadd_epi16(_mm_loadu_si128((const __m128i*) (b + 260)), _mm_loadu_si128((const __m128i*) (b + 276)));
    }
}
void q4k_rows(int n, int nr, const uint8_t* w, size_t row_bytes, const void* prepared, float* out, size_t step) {
    const Q4kAct* const P = (const Q4kAct*) prepared;
    const int nb = n / 256;
    const __m256i m4 = _mm256_set1_epi8(15);
    for (int r = 0; r < nr; ++r, w += row_bytes) {
        __m256 acc = _mm256_setzero_ps();
        __m128 low = _mm_setzero_ps();
        const uint8_t* p = w;
        for (int i = 0; i < nb; ++i, p += 144) {
            const Q4kAct& q = P[i];
            uint32_t a[3];   // 6 bits each: 4 scales in the low bits of the first word, 4 minimums in the second's, the rest in the third and the top bits
            std::memcpy(a, p + 4, 12);
            const __m128i sm = _mm_set_epi32((int) (((a[2] >> 4) & 0x0f0f0f0fu) | ((a[1] >> 2) & 0x30303030u)), (int) (a[1] & 0x3f3f3f3fu),
                                             (int) ((a[2] & 0x0f0f0f0fu) | ((a[0] >> 2) & 0x30303030u)), (int) (a[0] & 0x3f3f3f3fu));
            const __m256i both = _mm256_cvtepu8_epi16(sm);   // 8 scales, 8 minimums
            const __m128i mins = _mm_madd_epi16(_mm256_extracti128_si256(both, 1), q.sums);
            __m256i sum = _mm256_setzero_si256();
            const __m256i sc = _mm256_permute4x64_epi64(both, 0x44);
            const auto two = [&](int j, __m256i s0, __m256i s1) {
                const __m256i b = _mm256_loadu_si256((const __m256i*) (p + 16 + 32 * j));
                const __m256i l = _mm256_maddubs_epi16(_mm256_and_si256(b, m4), q.y[2 * j]);
                const __m256i h = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(b, 4), m4), q.y[2 * j + 1]);
                sum = _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_madd_epi16(l, s0), _mm256_madd_epi16(h, s1)));
            };
            const auto at = [](int k) { return _mm256_set1_epi16((short) ((2 * k + 1) << 8 | 2 * k)); };
            two(0, _mm256_shuffle_epi8(sc, at(0)), _mm256_shuffle_epi8(sc, at(1)));
            two(1, _mm256_shuffle_epi8(sc, at(2)), _mm256_shuffle_epi8(sc, at(3)));
            two(2, _mm256_shuffle_epi8(sc, at(4)), _mm256_shuffle_epi8(sc, at(5)));
            two(3, _mm256_shuffle_epi8(sc, at(6)), _mm256_shuffle_epi8(sc, at(7)));
            uint32_t h;
            std::memcpy(&h, p, 4);
            const __m128 d = _mm_mul_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)), _mm_load1_ps(&q.d));   // the scale of the scales, of the minimums
            acc = _mm256_fmadd_ps(_mm256_broadcastss_ps(d), _mm256_cvtepi32_ps(sum), acc);
            low = _mm_fmadd_ps(_mm_shuffle_ps(d, d, 0x55), _mm_cvtepi32_ps(mins), low);
        }
        const __m128 m = _mm_add_ps(low, _mm_movehl_ps(low, low));
        out[(size_t) r * step] = sum8(acc) - _mm_cvtss_f32(_mm_add_ss(m, _mm_movehdup_ps(m)));
    }
}

// ---- IQ4_XS: blocks of 256 values in 8 groups of 32; a code is one of 16 values, a group has a scale of 6 bits (less 32);
// activations as Q4_K's.  The values' sizes meet the activations, which take the values' signs.
void iq4_rows(int n, int nr, const uint8_t* w, size_t row_bytes, const void* prepared, float* out, size_t step) {
    const Q4kAct* const P = (const Q4kAct*) prepared;
    const int nb = n / 256;
    const __m256i m4 = _mm256_set1_epi8(15), to = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);   // low nibbles: values 0-15
    const __m256i size = _mm256_broadcastsi128_si256(_mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113));
    const __m256i sign = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1));
    const __m128i top2 = _mm_setr_epi16(1 << 14, 1 << 12, 1 << 10, 1 << 8, 1 << 6, 1 << 4, 1 << 2, 1), m30 = _mm_set1_epi16(0x30), m4s = _mm_set1_epi8(15), less = _mm_set1_epi16(32);
    for (int r = 0; r < nr; ++r, w += row_bytes) {
        __m256 acc = _mm256_setzero_ps();
        const uint8_t* p = w;
        for (int i = 0; i < nb; ++i, p += 136) {
            const Q4kAct& q = P[i];
            uint32_t l;
            uint16_t h, hd;
            std::memcpy(&hd, p, 2);
            std::memcpy(&h, p + 2, 2);
            std::memcpy(&l, p + 4, 4);
            const __m128i lo = _mm_cvtsi32_si128((int) l);   // the scales' low 4 bits, two a byte; their top 2 bits lie in h, the first at the bottom
            const __m128i low4 = _mm_cvtepu8_epi16(_mm_unpacklo_epi8(_mm_and_si128(lo, m4s), _mm_and_si128(_mm_srli_epi16(lo, 4), m4s)));
            const __m128i hi2 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(_mm_set1_epi16((short) h), top2), 10), m30);
            const __m256i sc = _mm256_broadcastsi128_si256(_mm_sub_epi16(_mm_or_si128(low4, hi2), less));
            __m256i sum = _mm256_setzero_si256();
            const auto one = [&](int j, __m256i at) {
                const __m256i c = _mm256_and_si256(_mm256_srlv_epi32(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (p + 8 + 16 * j))), to), m4);
                const __m256i m = _mm256_maddubs_epi16(_mm256_shuffle_epi8(size, c), _mm256_sign_epi8(q.y[j], _mm256_shuffle_epi8(sign, c)));
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(m, _mm256_shuffle_epi8(sc, at)));
            };
            const auto at = [](int g) { return _mm256_set1_epi16((short) ((2 * g + 1) << 8 | 2 * g)); };
            one(0, at(0)); one(1, at(1)); one(2, at(2)); one(3, at(3));
            one(4, at(4)); one(5, at(5)); one(6, at(6)); one(7, at(7));
            const __m256 d = _mm256_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128(hd)), _mm_load_ss(&q.d)));
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum), acc);
        }
        out[(size_t) r * step] = sum8(acc);
    }
}

}  // namespace

CpuSeq cpu_seq(int type) noexcept {
    static const bool on = env::env_flag_default("STRATA_POLY_CPU_SEQ", false) && quant::isa_ok(quant::Isa::Avx2) && !quant::isa_ok(quant::Isa::Avx512);
    if (!on) return {};
    if (type == 2) return {q4_bytes, q4_prepare, q4_rows};
    if (type == 12) return {q4k_bytes, q4k_prepare, q4k_rows};
    if (type == 23) return {q4k_bytes, q4k_prepare, iq4_rows};
    if (type == 40) return {nv_bytes, nv_prepare, nv_rows};
    return {};
}

}  // namespace strata::poly
#else
namespace strata::poly {
CpuSeq cpu_seq(int) noexcept { return {}; }
}  // namespace strata::poly
#endif
