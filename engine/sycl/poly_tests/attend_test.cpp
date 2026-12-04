// engine/sycl/poly_tests/attend_test.cpp - attend() on SYCL against the host: random queries and an fp16 cache, Qwen3.6's heads (16 of
// 256 values, groups of 8), one run of keys (score null) and several (a score buffer), 1 and 3 tokens, with and
// without a window.  Fails past an error of 1e-4 of the values' magnitude.
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const int dim = 256, n_head = 16, kv = 2, per = n_head / kv, rows_max = 3;
    const long long pos = 3000;
    const int keys = int(pos) + rows_max;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> kc(size_t(keys) * kv * dim), vc(kc.size());
    std::vector<float> kf(kc.size()), vf(kc.size());
    for (size_t i = 0; i < kc.size(); ++i) {
        sycl::half a(nd(rng)), b(nd(rng));
        kc[i] = sycl::bit_cast<uint16_t>(a), vc[i] = sycl::bit_cast<uint16_t>(b);
        kf[i] = float(a), vf[i] = float(b);
    }
    std::vector<float> qh(size_t(rows_max) * n_head * dim);
    for (auto& v : qh) v = nd(rng);
    auto* dk = sycl::malloc_device<uint16_t>(kc.size(), q);
    auto* dv = sycl::malloc_device<uint16_t>(vc.size(), q);
    auto* dq = sycl::malloc_device<float>(qh.size(), q);
    auto* dout = sycl::malloc_device<float>(qh.size(), q);
    const size_t score_n = size_t(rows_max) * n_head * keys;
    auto* dscore = sycl::malloc_device<float>(score_n, q);
    q.memcpy(dk, kc.data(), kc.size() * 2).wait();
    q.memcpy(dv, vc.data(), vc.size() * 2).wait();
    q.memcpy(dq, qh.data(), qh.size() * 4).wait();
    const float scale = 1.0f / 16.0f;
    int bad = 0;
    for (int rows : {1, 3})
        for (int window : {0, 700})
            for (bool split : {false, true}) {
                strata::poly::attend(dq, dk, dv, pos, rows, split ? dscore : nullptr, rows, dout, dim, n_head, kv, scale,
                                     nullptr, window);
                std::vector<float> out(size_t(rows) * n_head * dim);
                q.memcpy(out.data(), dout, out.size() * 4).wait();
                double worst = 0;
                for (int t = 0; t < rows; ++t)
                    for (int h = 0; h < n_head; ++h) {
                        const long long p = pos + t, lo = window > 0 && p >= window ? p - window + 1 : 0;
                        std::vector<double> s;
                        double mx = -1e300;
                        for (long long k = lo; k <= p; ++k) {
                            double d = 0;
                            for (int i = 0; i < dim; ++i)
                                d += double(qh[(size_t(t) * n_head + h) * dim + i]) * kf[(size_t(k) * kv + h / per) * dim + i];
                            s.push_back(d * scale);
                            mx = std::max(mx, d * scale);
                        }
                        double sum = 0;
                        for (double& v : s) sum += v = std::exp(v - mx);
                        for (int i = 0; i < dim; ++i) {
                            double o = 0;
                            for (size_t j = 0; j < s.size(); ++j) o += s[j] * vf[(size_t(lo + j) * kv + h / per) * dim + i];
                            worst = std::max(worst, std::fabs(o / sum - out[(size_t(t) * n_head + h) * dim + i]));
                        }
                    }
                const bool ok = worst < 1e-4;
                bad += !ok;
                std::printf("rows %d window %4d %-6s: worst error %.2e %s\n", rows, window, split ? "split" : "one", worst, ok ? "ok" : "FAIL");
            }
    return bad ? 1 : 0;
}
