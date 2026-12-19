// src/poly/sampler_test.cpp - Regression tests for non-finite (NaN/Inf) logit sanitization in Sampler (#734).
#include "sampler.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace strata::poly {
int most_likely(const float* logits, int n) { return most_likely_finite(logits, n); }
}  // namespace strata::poly

namespace {

int failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failures;
    }
}

void test_single_nan_in_early_window() {
    using namespace strata::poly;
    constexpr int kVocab = 248320;
    constexpr int32_t kEos = 248046;
    std::vector<float> logits((size_t) kVocab, -20.0f);
    logits[3] = std::numeric_limits<float>::quiet_NaN();
    logits[(size_t) kEos] = 18.0f;

    Sampling s;
    s.temperature = 0.7f;
    s.top_k = 20;
    s.top_p = 0.95f;
    s.min_p = 0.05f;

    Sampler sampler;
    sampler.reset_diagnostics();
    std::mt19937_64 rng(42);
    for (int step = 0; step < 32; ++step) {
        const int tok = sampler.pick(logits.data(), kVocab, s, {}, rng);
        check(tok == kEos, "single NaN in vocab 0..19 must not suppress valid EOS peak");
    }
    check(sampler.nonfinite_steps() == 32 && sampler.nonfinite_values() == 32 && sampler.first_nonfinite_step() == 0,
          "diagnostics record nonfinite steps, values, and first step");

    // Greedy pick must also ignore the NaN at index 3 and pick kEos.
    Sampling sg;
    sg.temperature = 0.f;
    check(sampler.pick(logits.data(), kVocab, sg, {}, rng) == kEos, "greedy pick skips NaN and picks EOS");
}

void test_all_nan_vocab() {
    using namespace strata::poly;
    constexpr int kVocab = 256;
    std::vector<float> logits((size_t) kVocab, std::numeric_limits<float>::quiet_NaN());

    Sampler sampler;
    sampler.reset_diagnostics();
    std::mt19937_64 rng(123);

    Sampling s_topk;
    s_topk.temperature = 0.8f;
    s_topk.top_k = 20;
    s_topk.top_p = 0.95f;
    for (int i = 0; i < 32; ++i) {
        const int tok = sampler.pick(logits.data(), kVocab, s_topk, {}, rng);
        check(tok >= 0 && tok < kVocab, "all-NaN top-k pick stays in range");
    }

    Sampling s_full = s_topk;
    s_full.top_k = 0;
    for (int i = 0; i < 16; ++i) {
        const int tok = sampler.pick(logits.data(), kVocab, s_full, {}, rng);
        check(tok >= 0 && tok < kVocab, "all-NaN full-vocab sort stays in range");
    }

    Sampling s_greedy;
    s_greedy.temperature = 0.f;
    check(sampler.pick(logits.data(), kVocab, s_greedy, {}, rng) == 0, "all-NaN greedy returns index 0");

    int32_t out_tok = -1;
    const bool acc = sampler.verify_leviathan(logits.data(), kVocab, s_topk, {}, rng, 5, nullptr, nullptr, 0, out_tok);
    (void) acc;
    check(out_tok >= 0 && out_tok < kVocab, "all-NaN verify_leviathan returns valid token");
    check(sampler.nonfinite_steps() == 50 && sampler.nonfinite_values() == 50ULL * (uint64_t) kVocab,
          "all-NaN diagnostic counters match total calls");
}

void test_positive_inf_dominates() {
    using namespace strata::poly;
    constexpr int kVocab = 128;
    std::vector<float> logits((size_t) kVocab, 1.0f);
    logits[77] = std::numeric_limits<float>::infinity();
    logits[5] = -std::numeric_limits<float>::infinity();

    Sampling s;
    s.temperature = 0.4f;
    s.top_k = 20;
    s.top_p = 1.0f;

    Sampler sampler;
    sampler.reset_diagnostics();
    std::mt19937_64 rng(99);
    for (int i = 0; i < 32; ++i) {
        const int tok = sampler.pick(logits.data(), kVocab, s, {}, rng);
        check(tok == 77, "+Inf dominates finite logits cleanly under T < 1.0");
    }
    check(!sampler.last_probs().empty() && sampler.last_probs()[0] > 0.999999,
          "+Inf candidate gets probability ~1.0 rather than uniform fallback");
    check(sampler.nonfinite_steps() == 32 && sampler.nonfinite_values() == 64,
          "+Inf and -Inf counted in nonfinite_values");
}

void test_logit_bias_exclusion_with_zero_repeat_penalty() {
    using namespace strata::poly;
    constexpr int kVocab = 64;
    std::vector<float> logits((size_t) kVocab, 0.0f);
    logits[10] = 5.0f;
    logits[11] = 20.0f;

    Sampling s;
    s.temperature = 0.7f;
    s.top_k = 10;
    s.penalty_last_n = 16;
    s.penalty_repeat = 0.0f;
    s.logit_bias.push_back({11, -100.0f});   // sets logits[11] = -INFINITY intentionally

    Sampler sampler;
    sampler.reset_diagnostics();
    std::mt19937_64 rng(7);
    const std::vector<int32_t> history = {11, 11};
    for (int i = 0; i < 32; ++i) {
        const int tok = sampler.pick(logits.data(), kVocab, s, history, rng);
        check(tok != 11, "logit_bias <= -100 excluded token must not turn into NaN under penalty_repeat=0");
    }
    check(sampler.nonfinite_steps() == 0 && sampler.nonfinite_values() == 0,
          "valid logit_bias exclusion does not trigger non-finite logit diagnostics");
}

void test_most_likely_finite_edges() {
    using namespace strata::poly;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float a[] = {nan, -inf, -5.0f, 3.0f, nan};
    check(most_likely_finite(a, 5) == 3, "most_likely_finite picks finite max over NaN and -Inf");
    const float b[] = {nan, inf, 100.0f, inf};
    check(most_likely_finite(b, 4) == 1, "most_likely_finite picks lowest index +Inf");
    const float c[] = {nan, nan};
    check(most_likely_finite(c, 2) == 0, "most_likely_finite all-NaN returns 0");
    check(most_likely_finite(nullptr, 0) == 0, "most_likely_finite empty returns 0");
}

void test_grammar_mask_with_nonfinite_logits() {
    using namespace strata::poly;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Sampler sampler;
    std::mt19937_64 rng(99);
    std::vector<int32_t> history;
    // Token 0 is forbidden, tokens {3, 5} are allowed (bitmask word0 = (1<<3)|(1<<5)).
    const int32_t mask[1] = {(1 << 3) | (1 << 5)};
    std::vector<float> logits(32, nan);
    logits[5] = 2.0f;

    Sampling sg;
    sg.temperature = 0.f;
    check(sampler.pick(logits.data(), 32, sg, history, rng, mask) == 5,
          "grammar_mask greedy selects finite allowed token across NaNs");

    logits[5] = nan;
    check(sampler.pick(logits.data(), 32, sg, history, rng, mask) == 3,
          "grammar_mask greedy falls back to first_allowed when allowed tokens are NaN");

    logits[5] = 1.0f;
    Sampling ss;
    ss.temperature = 0.8f;
    ss.top_k = 10;
    for (int i = 0; i < 16; ++i) {
        const int tok = sampler.pick(logits.data(), 32, ss, history, rng, mask);
        check(tok == 3 || tok == 5, "grammar_mask stochastic picks only allowed tokens under NaN sanitization");
    }
}

}  // namespace

int main() {
    test_single_nan_in_early_window();
    test_all_nan_vocab();
    test_positive_inf_dominates();
    test_logit_bias_exclusion_with_zero_repeat_penalty();
    test_most_likely_finite_edges();
    test_grammar_mask_with_nonfinite_logits();
    if (failures) {
        std::fprintf(stderr, "poly_sampler_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok poly_sampler_test\n");
    return 0;
}
