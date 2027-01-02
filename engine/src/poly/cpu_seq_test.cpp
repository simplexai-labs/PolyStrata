// src/poly/cpu_seq_test.cpp - the row-after-row products (cpu_seq.hpp) against the one-row ones of strata_quant: random weight
// rows, activations of several sizes.  The float additions come in another order, so a sum may differ by rounding: at
// most 2e-6 of the sum of its terms' sizes.  Exit 0 = pass, or no kernels here (run with STRATA_POLY_CPU_SEQ=1).
#include "cpu_seq.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    namespace Q = strata::quant;
    constexpr int kRows = 7;
    int bad = 0;
    for (const Q::Type t : {Q::Type::Q4_0, Q::Type::NVFP4, Q::Type::Q4_K, Q::Type::IQ4_XS}) {
        const strata::poly::CpuSeq k = strata::poly::cpu_seq((int) t);
        if (!k) {
            std::printf("cpu_seq_test: type %d: no kernel here\n", (int) t);
            continue;
        }
        const Q::DotKernel* one = Q::dot_kernel(t, Q::default_arith());
        const bool big = t == Q::Type::Q4_K || t == Q::Type::IQ4_XS;   // blocks of 256 values
        const Q::Type at8 = big ? Q::Type::Q8_K : Q::Type::Q8_0;
        const Q::ActKernel* act = Q::act_kernel(at8, Q::default_arith());
        std::mt19937 rng(11);
        std::normal_distribution<float> nd;
        double worst = 0;
        int differ = 0, values = 0;
        for (const int n : big ? std::vector<int>{256, 512, 1024, 2048, 2816} : std::vector<int>{64, 192, 704, 1152, 2304, 2816})
            for (int trial = 0; trial < 60; ++trial) {
                const size_t row = Q::row_bytes((int) t, n);
                std::vector<uint8_t> w(row * kRows), a(Q::row_bytes((int) at8, n)), room(k.bytes(n) + 64);
                for (uint8_t& b : w) b = (uint8_t) rng();
                if (t == Q::Type::Q4_0)   // finite scales
                    for (size_t at = 0; at < w.size(); at += 18) w[at + 1] = (uint8_t) ((rng() & 0x80u) | (0x20u + rng() % 0x20u));
                if (big)
                    for (size_t b0 = 0, b = row / (size_t) (n / 256); b0 < w.size(); b0 += b)
                        for (const size_t h : {size_t(1), size_t(3)})
                            if (h == 1 || t == Q::Type::Q4_K) w[b0 + h] = (uint8_t) (0x20u + rng() % 0x1cu);
                std::vector<float> x((size_t) n), wf((size_t) n);
                const float size = trial % 3 == 0 ? 1.f : trial % 3 == 1 ? 1e-5f : 300.f;
                for (float& v : x) v = trial % 5 == 4 && rng() % 4 ? 0.f : nd(rng) * size;
                act->fn(x.data(), a.data(), n);
                void* const p = (void*) (((uintptr_t) room.data() + 63) & ~(uintptr_t) 63);
                k.prepare(n, a.data(), p);
                float out[kRows * 2];
                k.rows(n, kRows, w.data(), row, p, out, 2);
                for (int r = 0; r < kRows; ++r, ++values) {
                    float want;
                    one->fn(n, &want, w.data() + (size_t) r * row, a.data());
                    Q::dequant_row(t, w.data() + (size_t) r * row, wf.data(), n);
                    double terms = 1e-30;
                    for (int i = 0; i < n; ++i) terms += std::fabs((double) wf[(size_t) i] * x[(size_t) i]);
                    const double d = std::fabs((double) want - out[r * 2]) / terms;
                    worst = std::max(worst, d);
                    differ += !(d <= 2e-6);
                }
            }
        std::printf("cpu_seq_test: type %d: %d of %d sums differ by more than rounding, the most %.1e\n", (int) t, differ, values, worst);
        bad += differ;
    }
    return bad != 0;
}
