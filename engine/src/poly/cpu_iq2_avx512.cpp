// src/poly/cpu_iq2_avx512.cpp - AVX-512 VNNI+VBMI four-row, one-activation kernels for IQ2_XXS, IQ2_XS and IQ2_S.
//
// The codebooks hold only the levels 8, 25 and 43, so an entry of eight weights fits in 16 bits as 2-bit codes, and all
// 32 lookups of a 256-weight block are word permutes on tables in registers. The integer sums are those of the AVX2
// kernels, folded to eight lanes before the float step: the results have the same bits (poly_cpu_nemo_test).
#include "cpu_nemo_avx2.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <immintrin.h>

#include <cstring>

namespace strata::poly::detail {
namespace {

struct Codes {
    alignas(64) uint16_t xxs[256], xs[512], s[1024];
    static void fill(const uint64_t* grid, uint16_t* out, int n) noexcept {
        for (int i = 0; i < n; ++i) {
            out[i] = 0;
            for (int j = 0; j < 8; ++j) out[i] |= static_cast<uint16_t>((grid[i] >> (8 * j + 4) & 3u) << (2 * j));
        }
    }
    Codes() noexcept { fill(iq2xxs_grid, xxs, 256), fill(iq2xs_grid, xs, 512), fill(iq2s_grid, s, 1024); }
};

// t[ix] for 32 words; the bits of ix above N are ignored.
template <int N>
inline __m512i look_up(const uint16_t* t, __m512i ix) noexcept {
    if constexpr (N == 64) return _mm512_permutex2var_epi16(_mm512_load_si512(t), ix, _mm512_load_si512(t + 32));
    else return _mm512_mask_blend_epi16(_mm512_test_epi16_mask(ix, _mm512_set1_epi16(N / 2)),
                                        look_up<N / 2>(t, ix), look_up<N / 2>(t + N / 2, ix));
}

// Seven sign bits a byte; the eighth makes their count even.
inline __m256i even_signs(__m256i x) noexcept {
    __m256i p = _mm256_xor_si256(x, _mm256_srli_epi64(x, 4));
    p = _mm256_xor_si256(p, _mm256_srli_epi64(p, 2));
    p = _mm256_xor_si256(p, _mm256_srli_epi64(p, 1));
    return _mm256_or_si256(x, _mm256_slli_epi64(_mm256_and_si256(p, _mm256_set1_epi8(1)), 7));
}

// Adds weights 64Q..64Q+63 times their activations. scales: 2s+1 for each 16 weights of the block, a byte each.
template <int Q>
inline __m512i add_quarter(__m512i acc, __m512i codes, const int8_t* act, const uint64_t* neg,
                           __m128i scales) noexcept {
    const __m512i word = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32(codes, Q));
    const __m512i code = _mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x0e0c0a0806040200), word),
                                          _mm512_set1_epi8(3));
    const __m512i level = _mm512_shuffle_epi8(_mm512_set1_epi32(0x002b1908), code);
    const __m512i a = _mm512_loadu_si512(act + 64 * Q);
    const __m512i x = _mm512_mask_sub_epi8(a, neg[Q], _mm512_setzero_si512(), a);
    const __m512i lane = _mm512_set_epi64(0x8003800380038003, 0x8003800380038003, 0x8002800280028002, 0x8002800280028002,
                                          0x8001800180018001, 0x8001800180018001, 0x8000800080008000, 0x8000800080008000);
    const __m512i pick = _mm512_add_epi16(lane, _mm512_set1_epi16(4 * Q));   // scale 4Q+k, as words, in 128-bit lane k
    const __m512i scale = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(scales), pick);
    return _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(level, x), scale);
}

template <int TYPE>
inline __m256i block_sum(const Codes& t, const uint8_t* b, const int8_t* act) noexcept {
    __m512i codes;
    __m256i neg;
    __m128i s;   // the sixteen 4-bit scales, a byte each
    const auto nibbles = [](const uint8_t* p) {
        const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
        return _mm_and_si128(_mm_unpacklo_epi8(v, _mm_srli_epi16(v, 4)), _mm_set1_epi8(15));
    };
    if constexpr (TYPE == 22) {   // IQ2_S: 32 low index bytes, 32 sign bytes, 2 high index bits an entry, scales
        uint64_t high;
        std::memcpy(&high, b + 66, 8);
        __m512i ix = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 2)));
        const __m512i h = _mm512_movm_epi8(high);   // bits 2i and 2i+1 of high fill the two bytes of word i
        ix = _mm512_or_si512(ix, _mm512_and_si512(h, _mm512_set1_epi16(512)));
        ix = _mm512_or_si512(ix, _mm512_and_si512(_mm512_slli_epi16(h, 8), _mm512_set1_epi16(256)));
        codes = look_up<1024>(t.s, ix);
        neg = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 34));
        s = nibbles(b + 74);
    } else if constexpr (TYPE == 17) {   // IQ2_XS: a 16-bit word an entry: 9 index bits, 7 sign bits
        const __m512i v = _mm512_loadu_si512(b + 2);
        codes = look_up<512>(t.xs, v);
        neg = even_signs(_mm512_cvtepi16_epi8(_mm512_srli_epi16(v, 9)));
        s = nibbles(b + 66);
    } else {   // IQ2_XXS: 8 bytes a group: 4 index bytes, 4 x 7 sign bits, a 4-bit scale
        const __m512i v = _mm512_loadu_si512(b + 2);
        codes = look_up<256>(t.xxs, _mm512_cvtepu8_epi16(_mm512_cvtepi64_epi32(v)));
        const __m256i sign = _mm512_cvtepi64_epi32(_mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x352e2720), v));
        neg = even_signs(_mm256_and_si256(sign, _mm256_set1_epi8(127)));
        s = _mm512_cvtepi64_epi8(_mm512_srli_epi64(v, 60));
        s = _mm_unpacklo_epi8(s, s);
    }
    alignas(32) uint64_t n[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(n), neg);
    s = _mm_add_epi8(_mm_add_epi8(s, s), _mm_set1_epi8(1));
    __m512i acc = add_quarter<0>(_mm512_setzero_si512(), codes, act, n, s);
    acc = add_quarter<3>(add_quarter<2>(add_quarter<1>(acc, codes, act, n, s), codes, act, n, s), codes, act, n, s);
    return _mm256_add_epi32(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64(acc, 1));
}

template <int TYPE, size_t BYTES>
bool dot_x4(int n, float* out, const void* w, size_t row_bytes, const void* act, const ActSparseMask* mask) noexcept {
    static const Codes t;
    const auto* y = static_cast<const block_q8_K*>(act);
    const bool sparse = mask != nullptr && mask->valid;
    const int n_iter = sparse ? mask->nb_nz : n / QK_K;
    __m256 acc[4] = {};
    for (int bi = 0; bi < n_iter; ++bi) {
        const size_t i = sparse ? static_cast<size_t>(mask->nz_blk[bi]) : static_cast<size_t>(bi);
        for (size_t r = 0; r < 4; ++r) {
            const uint8_t* b = static_cast<const uint8_t*>(w) + r * row_bytes + i * BYTES;
            _mm_prefetch(reinterpret_cast<const char*>(b + 2 * BYTES), _MM_HINT_T0);
            const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_loadu_si16(b))) * y[i].d;
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(block_sum<TYPE>(t, b, y[i].qs)), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) {   // the order of hsum8() in cpu_nemo_avx2.inc
        __m128 s = _mm_add_ps(_mm256_extractf128_ps(acc[r], 1), _mm256_castps256_ps128(acc[r]));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        out[r] = 0.125f * _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
    }
    return true;
}

}  // namespace

bool cpu_iq2_dot_x4_avx512(int type, int n, float* out4, const void* w_base, size_t row_bytes, const void* act,
                            const ActSparseMask* mask) noexcept {
    return type == 16 ? dot_x4<16, 66>(n, out4, w_base, row_bytes, act, mask)
         : type == 17 ? dot_x4<17, 74>(n, out4, w_base, row_bytes, act, mask)
         : type == 22 && dot_x4<22, 82>(n, out4, w_base, row_bytes, act, mask);
}

}  // namespace strata::poly::detail
