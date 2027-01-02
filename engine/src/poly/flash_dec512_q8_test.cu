// src/poly/flash_dec512_q8_test.cu - Accuracy, ring-wrap, alignment, fail-closed, and CUDA Graph
// capture regression test for SM80+ Split-K Q8_0 Flash-Decode (dim=512 G=8 and SWA ring dim=256 G=2).
#include "strata/poly/kernels.hpp"
#include "attn_flash_dec512_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

float h2f(uint16_t h) {
    __half hh = *reinterpret_cast<const __half*>(&h);
    return __half2float(hh);
}

uint16_t f2h(float f) {
    __half hh = __float2half(f);
    return *reinterpret_cast<const uint16_t*>(&hh);
}

bool test_dim512(int keys, int rows, bool use_at, int room_pad, float scale = 1.f, size_t cap_override = 0) {
    const int dim = 512, n_head = 16, kv_heads = 2, pd = dim / 32;
    const int total_rows = keys + rows;
    const size_t q_n = static_cast<size_t>(rows) * n_head * dim;
    const size_t kv_n = static_cast<size_t>(total_rows) * kv_heads * dim;
    const size_t kvd_n = static_cast<size_t>(total_rows) * kv_heads * pd;
    const size_t alloc_score_floats = size_t(16) << 20;
    const size_t score_floats = cap_override ? cap_override : alloc_score_floats;
    const int chunk = std::max(1, std::min(rows, static_cast<int>(alloc_score_floats / (static_cast<size_t>(n_head) * (total_rows + room_pad + 64)))));

    std::mt19937 rng(12345 + keys * 7 + rows * 13);
    std::uniform_real_distribution<float> uq(-0.35f, 0.35f);
    std::uniform_int_distribution<int> uc(-120, 120);
    std::uniform_real_distribution<float> ud(0.002f, 0.025f);

    std::vector<float> hq(q_n);
    for (float& v : hq) v = uq(rng);
    std::vector<int8_t> hkc(kv_n), hvc(kv_n);
    for (int8_t& v : hkc) v = static_cast<int8_t>(uc(rng));
    for (int8_t& v : hvc) v = static_cast<int8_t>(uc(rng));
    std::vector<uint16_t> hkd(kvd_n), hvd(kvd_n);
    for (uint16_t& v : hkd) v = f2h(ud(rng));
    for (uint16_t& v : hvd) v = f2h(ud(rng));

    float *dq = nullptr, *dout_new = nullptr, *dscore = nullptr;
    int8_t *dq8c = nullptr, *dkc = nullptr, *dvc = nullptr;
    uint16_t *dq8d = nullptr, *dkd = nullptr, *dvd = nullptr;
    long long* dat = nullptr;
    ck(cudaMalloc(&dq, q_n * sizeof(float)), "dq");
    ck(cudaMalloc(&dout_new, q_n * sizeof(float)), "dout_new");
    ck(cudaMalloc(&dscore, alloc_score_floats * sizeof(float)), "dscore");
    ck(cudaMalloc(&dq8c, q_n), "dq8c");
    ck(cudaMalloc(&dq8d, static_cast<size_t>(rows) * n_head * pd * sizeof(uint16_t)), "dq8d");
    ck(cudaMalloc(&dkc, kv_n), "dkc");
    ck(cudaMalloc(&dkd, kvd_n * sizeof(uint16_t)), "dkd");
    ck(cudaMalloc(&dvc, kv_n), "dvc");
    ck(cudaMalloc(&dvd, kvd_n * sizeof(uint16_t)), "dvd");
    ck(cudaMemcpy(dq, hq.data(), q_n * sizeof(float), cudaMemcpyHostToDevice), "cp q");
    ck(cudaMemcpy(dkc, hkc.data(), kv_n, cudaMemcpyHostToDevice), "cp kc");
    ck(cudaMemcpy(dkd, hkd.data(), kvd_n * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp kd");
    ck(cudaMemcpy(dvc, hvc.data(), kv_n, cudaMemcpyHostToDevice), "cp vc");
    ck(cudaMemcpy(dvd, hvd.data(), kvd_n * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp vd");

    const long long pos_val = keys;
    const int room = use_at ? (keys + rows + room_pad) : 0;
    if (use_at) {
        ck(cudaMalloc(&dat, sizeof(long long)), "dat");
        ck(cudaMemcpy(dat, &pos_val, sizeof(long long), cudaMemcpyHostToDevice), "cp at");
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    attn_flash_dec512_q8::set_override_for_test(1);
    (void) attn_flash_dec512_q8::device_supported();
    ck(cudaMemsetAsync(dout_new, 0, q_n * sizeof(float), st), "zero");

    // Verify try_launch directly fires for every valid test case (no silent fallback).
    bool launched = false;
    if (use_at) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin_cap");
        launched = attn_flash_dec512_q8::try_launch(
            dq, dscore, score_floats, dout_new, rows, dim, n_head, kv_heads, 0, scale,
            0, 0, false, dat, room, dkc, dkd, 0, 0, dvc, dvd, 0, 0, st);
        ck(cudaStreamEndCapture(st, &graph), "end_cap");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "inst");
        ck(cudaGraphLaunch(exec, st), "launch");
        ck(cudaStreamSynchronize(st), "sync");
        ck(cudaGraphExecDestroy(exec), "exec_destroy");
        ck(cudaGraphDestroy(graph), "graph_destroy");
    } else {
        launched = attn_flash_dec512_q8::try_launch(
            dq, dscore, score_floats, dout_new, rows, dim, n_head, kv_heads, keys, scale,
            0, 0, false, nullptr, 0, dkc, dkd, 0, 0, dvc, dvd, 0, 0, st);
        ck(cudaStreamSynchronize(st), "sync");
    }
    if (!launched) {
        std::fprintf(stderr, "dim512 try_launch unexpectedly returned false (keys=%d rows=%d)\n", keys, rows);
        return false;
    }

    std::vector<float> got(q_n);
    ck(cudaMemcpy(got.data(), dout_new, q_n * sizeof(float), cudaMemcpyDeviceToHost), "cp got");

    int nan_cnt = 0;
    for (size_t i = 0; i < q_n; ++i) {
        if (!std::isfinite(got[i])) ++nan_cnt;
    }

    // Exact FP64 reference across multiple rows (first and last) and both KV groups.
    double max_vs_fp64 = 0.0;
    const int check_rows[2] = {0, rows - 1};
    const int n_check_rows = (rows > 1) ? 2 : 1;
    const int check_heads[2] = {0, n_head - 1};
    for (int ri = 0; ri < n_check_rows; ++ri) {
        const int t = check_rows[ri];
        const int nkeys_t = keys + t + 1;
        std::vector<double> sc(static_cast<size_t>(nkeys_t));
        for (int hi = 0; hi < 2; ++hi) {
            const int h = check_heads[hi];
            const int g = h / 8;
            double mx = -1e300;
            for (int k = 0; k < nkeys_t; ++k) {
                double dot = 0.0;
                for (int d = 0; d < dim; ++d) {
                    const double qv = hq[(static_cast<size_t>(t) * n_head + h) * dim + d];
                    const double kv = static_cast<double>(hkc[(static_cast<size_t>(k) * kv_heads + g) * dim + d]) *
                                      static_cast<double>(h2f(hkd[(static_cast<size_t>(k) * kv_heads + g) * pd + (d >> 5)]));
                    dot += qv * kv;
                }
                dot *= static_cast<double>(scale);
                sc[static_cast<size_t>(k)] = dot;
                mx = std::max(mx, dot);
            }
            double denom = 0.0;
            for (int k = 0; k < nkeys_t; ++k) {
                sc[static_cast<size_t>(k)] = std::exp(sc[static_cast<size_t>(k)] - mx);
                denom += sc[static_cast<size_t>(k)];
            }
            for (int d = 0; d < dim; ++d) {
                double out64 = 0.0;
                for (int k = 0; k < nkeys_t; ++k) {
                    const double vv = static_cast<double>(hvc[(static_cast<size_t>(k) * kv_heads + g) * dim + d]) *
                                      static_cast<double>(h2f(hvd[(static_cast<size_t>(k) * kv_heads + g) * pd + (d >> 5)]));
                    out64 += (sc[static_cast<size_t>(k)] / denom) * vv;
                }
                const size_t idx = (static_cast<size_t>(t) * n_head + h) * dim + d;
                max_vs_fp64 = std::max(max_vs_fp64, std::abs(out64 - static_cast<double>(got[idx])));
            }
        }
    }

    const bool ok = (nan_cnt == 0) && (max_vs_fp64 < 8e-3);
    std::printf("dim512 keys=%5d rows=%d graph=%d scale=%.3f cap=%zu | fp64_err=%.2e nan=%d %s\n",
                keys, rows, use_at ? 1 : 0, scale, score_floats, max_vs_fp64, nan_cnt, ok ? "PASS" : "FAIL");

    attn_flash_dec512_q8::set_override_for_test(-1);
    (void) chunk;
    ck(cudaStreamDestroy(st), "destroy st");
    if (dat) ck(cudaFree(dat), "free dat");
    ck(cudaFree(dq), "free dq"); ck(cudaFree(dout_new), "free dout"); ck(cudaFree(dscore), "free dscore");
    ck(cudaFree(dq8c), "free dq8c"); ck(cudaFree(dq8d), "free dq8d");
    ck(cudaFree(dkc), "free dkc"); ck(cudaFree(dkd), "free dkd");
    ck(cudaFree(dvc), "free dvc"); ck(cudaFree(dvd), "free dvd");
    return ok;
}

bool test_dim256_swa(int64_t pos, int rows, int window, int ring, bool use_at, float scale = 1.f, size_t cap_override = 0) {
    const int dim = 256, n_head = 16, kv_heads = 8, pd = dim / 32;
    const size_t q_n = static_cast<size_t>(rows) * n_head * dim;
    const size_t kv_n = static_cast<size_t>(ring) * kv_heads * dim;
    const size_t kvd_n = static_cast<size_t>(ring) * kv_heads * pd;
    const size_t alloc_score_floats = size_t(16) << 20;
    const size_t score_floats = cap_override ? cap_override : alloc_score_floats;
    const int room = use_at ? (window + rows - 1) : 0;

    std::mt19937 rng(777 + static_cast<int>(pos) * 11 + rows * 17);
    std::uniform_real_distribution<float> uq(-0.35f, 0.35f);
    std::uniform_int_distribution<int> uc(-120, 120);
    std::uniform_real_distribution<float> ud(0.002f, 0.025f);

    std::vector<float> hq(q_n);
    for (float& v : hq) v = uq(rng);
    std::vector<int8_t> hkc(kv_n), hvc(kv_n);
    for (int8_t& v : hkc) v = static_cast<int8_t>(uc(rng));
    for (int8_t& v : hvc) v = static_cast<int8_t>(uc(rng));
    std::vector<uint16_t> hkd(kvd_n), hvd(kvd_n);
    for (uint16_t& v : hkd) v = f2h(ud(rng));
    for (uint16_t& v : hvd) v = f2h(ud(rng));

    float *dq = nullptr, *dout_new = nullptr, *dscore = nullptr;
    int8_t *dkc = nullptr, *dvc = nullptr;
    uint16_t *dkd = nullptr, *dvd = nullptr;
    long long* dat = nullptr;
    ck(cudaMalloc(&dq, q_n * sizeof(float)), "dq");
    ck(cudaMalloc(&dout_new, q_n * sizeof(float)), "dout");
    ck(cudaMalloc(&dscore, alloc_score_floats * sizeof(float)), "dscore");
    ck(cudaMalloc(&dkc, kv_n), "dkc");
    ck(cudaMalloc(&dkd, kvd_n * sizeof(uint16_t)), "dkd");
    ck(cudaMalloc(&dvc, kv_n), "dvc");
    ck(cudaMalloc(&dvd, kvd_n * sizeof(uint16_t)), "dvd");
    ck(cudaMemcpy(dq, hq.data(), q_n * sizeof(float), cudaMemcpyHostToDevice), "cp q");
    ck(cudaMemcpy(dkc, hkc.data(), kv_n, cudaMemcpyHostToDevice), "cp kc");
    ck(cudaMemcpy(dkd, hkd.data(), kvd_n * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp kd");
    ck(cudaMemcpy(dvc, hvc.data(), kv_n, cudaMemcpyHostToDevice), "cp vc");
    ck(cudaMemcpy(dvd, hvd.data(), kvd_n * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp vd");

    const long long pos_val = pos;
    if (use_at) {
        ck(cudaMalloc(&dat, sizeof(long long)), "dat");
        ck(cudaMemcpy(dat, &pos_val, sizeof(long long), cudaMemcpyHostToDevice), "cp at");
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    attn_flash_dec256_q8::set_override_for_test(1);
    (void) attn_flash_dec256_q8::device_supported();
    ck(cudaMemsetAsync(dout_new, 0, q_n * sizeof(float), st), "zero");

    bool launched = false;
    if (use_at) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin_cap");
        launched = attn_flash_dec256_q8::try_launch(
            dq, dscore, score_floats, dout_new, rows, dim, n_head, kv_heads, 0, scale,
            window, ring, false, dat, room, dkc, dkd, 0, 0, dvc, dvd, 0, 0, st);
        ck(cudaStreamEndCapture(st, &graph), "end_cap");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "inst");
        ck(cudaGraphLaunch(exec, st), "launch");
        ck(cudaStreamSynchronize(st), "sync");
        ck(cudaGraphExecDestroy(exec), "exec_destroy");
        ck(cudaGraphDestroy(graph), "graph_destroy");
    } else {
        launched = attn_flash_dec256_q8::try_launch(
            dq, dscore, score_floats, dout_new, rows, dim, n_head, kv_heads, pos, scale,
            window, ring, false, nullptr, 0, dkc, dkd, 0, 0, dvc, dvd, 0, 0, st);
        ck(cudaStreamSynchronize(st), "sync");
    }
    if (!launched) {
        std::fprintf(stderr, "dim256 try_launch unexpectedly returned false (pos=%lld rows=%d)\n",
                     static_cast<long long>(pos), rows);
        return false;
    }

    std::vector<float> got(q_n);
    ck(cudaMemcpy(got.data(), dout_new, q_n * sizeof(float), cudaMemcpyDeviceToHost), "cp got");

    double max_err = 0.0;
    int nans = 0;
    for (int t = 0; t < rows; ++t) {
        const int64_t p = pos + t;
        const int64_t lo = (p >= window) ? (p - window + 1) : 0;
        const int nkeys = static_cast<int>(p - lo + 1);
        for (int h = 0; h < n_head; ++h) {
            const int g = h / 2;
            std::vector<double> sc(static_cast<size_t>(nkeys));
            double mx = -1e300;
            for (int i = 0; i < nkeys; ++i) {
                const int64_t r = (lo + i) % ring;
                double dot = 0.0;
                for (int d = 0; d < dim; ++d) {
                    const double qv = hq[(static_cast<size_t>(t) * n_head + h) * dim + d];
                    const double kv = static_cast<double>(hkc[(static_cast<size_t>(r) * kv_heads + g) * dim + d]) *
                                      static_cast<double>(h2f(hkd[(static_cast<size_t>(r) * kv_heads + g) * pd + (d >> 5)]));
                    dot += qv * kv;
                }
                dot *= static_cast<double>(scale);
                sc[static_cast<size_t>(i)] = dot;
                mx = std::max(mx, dot);
            }
            double denom = 0.0;
            for (int i = 0; i < nkeys; ++i) {
                sc[static_cast<size_t>(i)] = std::exp(sc[static_cast<size_t>(i)] - mx);
                denom += sc[static_cast<size_t>(i)];
            }
            for (int d = 0; d < dim; ++d) {
                double out64 = 0.0;
                for (int i = 0; i < nkeys; ++i) {
                    const int64_t r = (lo + i) % ring;
                    const double vv = static_cast<double>(hvc[(static_cast<size_t>(r) * kv_heads + g) * dim + d]) *
                                      static_cast<double>(h2f(hvd[(static_cast<size_t>(r) * kv_heads + g) * pd + (d >> 5)]));
                    out64 += (sc[static_cast<size_t>(i)] / denom) * vv;
                }
                const float gv = got[(static_cast<size_t>(t) * n_head + h) * dim + d];
                if (!std::isfinite(gv)) ++nans;
                else max_err = std::max(max_err, std::abs(out64 - static_cast<double>(gv)));
            }
        }
    }

    const bool ok = (nans == 0) && (max_err < 8e-3);
    std::printf("dim256 SWA pos=%5lld rows=%d graph=%d scale=%.3f cap=%zu | fp64_err=%.2e nan=%d %s\n",
                static_cast<long long>(pos), rows, use_at ? 1 : 0, scale, score_floats, max_err, nans, ok ? "PASS" : "FAIL");

    attn_flash_dec256_q8::set_override_for_test(-1);
    ck(cudaStreamDestroy(st), "destroy st");
    if (dat) ck(cudaFree(dat), "free dat");
    ck(cudaFree(dq), "free dq"); ck(cudaFree(dout_new), "free dout"); ck(cudaFree(dscore), "free dscore");
    ck(cudaFree(dkc), "free dkc"); ck(cudaFree(dkd), "free dkd");
    ck(cudaFree(dvc), "free dvc"); ck(cudaFree(dvd), "free dvd");
    return ok;
}

bool test_gate_rejections() {
    float *dq = nullptr, *dout = nullptr, *dscore = nullptr;
    int8_t *dkc = nullptr, *dvc = nullptr;
    uint16_t *dkd = nullptr, *dvd = nullptr;
    long long* dat = nullptr;
    ck(cudaMalloc(&dq, 16384), "dq");
    ck(cudaMalloc(&dout, 16384), "dout");
    ck(cudaMalloc(&dscore, 16384), "dscore");
    ck(cudaMalloc(&dkc, 65536), "dkc");
    ck(cudaMalloc(&dvc, 65536), "dvc");
    ck(cudaMalloc(&dkd, 8192), "dkd");
    ck(cudaMalloc(&dvd, 8192), "dvd");
    ck(cudaMalloc(&dat, 64), "dat");

    attn_flash_dec512_q8::set_override_for_test(1);
    attn_flash_dec256_q8::set_override_for_test(1);

    bool ok = true;
    // 1. whole=true must reject
    ok &= !attn_flash_dec512_q8::try_launch(dq, dscore, 4096, dout, 2, 512, 16, 2, 16, 1.f,
                                            0, 0, true, nullptr, 0, dkc, dkd, 0, 0, dvc, dvd, 0, 0, nullptr);
    ok &= !attn_flash_dec256_q8::try_launch(dq, dscore, 4096, dout, 2, 256, 16, 8, 16, 1.f,
                                            1024, 1536, true, nullptr, 0, dkc, dkd, 0, 0, dvc, dvd, 0, 0, nullptr);
    // 2. 4-byte misaligned score or at must reject
    float* unaligned_score = dscore + 1;
    const long long* unaligned_at = reinterpret_cast<const long long*>(reinterpret_cast<const char*>(dat) + 4);
    ok &= !attn_flash_dec512_q8::try_launch(dq, unaligned_score, 4096, dout, 1, 512, 16, 2, 16, 1.f,
                                            0, 0, false, nullptr, 0, dkc, dkd, 0, 0, dvc, dvd, 0, 0, nullptr);
    ok &= !attn_flash_dec512_q8::try_launch(dq, dscore, 4096, dout, 1, 512, 16, 2, 0, 1.f,
                                            0, 0, false, unaligned_at, 16, dkc, dkd, 0, 0, dvc, dvd, 0, 0, nullptr);
    ok &= !attn_flash_dec256_q8::try_launch(dq, unaligned_score, 4096, dout, 1, 256, 16, 8, 16, 1.f,
                                            1024, 1536, false, nullptr, 0, dkc, dkd, 0, 0, dvc, dvd, 0, 0, nullptr);
    ok &= !attn_flash_dec256_q8::try_launch(dq, dscore, 4096, dout, 1, 256, 16, 8, 0, 1.f,
                                            1024, 1536, false, unaligned_at, 16, dkc, dkd, 0, 0, dvc, dvd, 0, 0, nullptr);
    // 3. room < rows with at != nullptr must reject
    ok &= !attn_flash_dec512_q8::try_launch(dq, dscore, 4096, dout, 4, 512, 16, 2, 0, 1.f,
                                            0, 0, false, dat, 3, dkc, dkd, 0, 0, dvc, dvd, 0, 0, nullptr);
    ok &= !attn_flash_dec256_q8::try_launch(dq, dscore, 4096, dout, 4, 256, 16, 8, 0, 1.f,
                                            1024, 1536, false, dat, 3, dkc, dkd, 0, 0, dvc, dvd, 0, 0, nullptr);
    // 4. Wrong G / dim must reject
    ok &= !attn_flash_dec512_q8::try_launch(dq, dscore, 4096, dout, 1, 512, 8, 2, 16, 1.f,
                                            0, 0, false, nullptr, 0, dkc, dkd, 0, 0, dvc, dvd, 0, 0, nullptr);
    ok &= !attn_flash_dec256_q8::try_launch(dq, dscore, 4096, dout, 1, 256, 16, 4, 16, 1.f,
                                            1024, 1536, false, nullptr, 0, dkc, dkd, 0, 0, dvc, dvd, 0, 0, nullptr);

    attn_flash_dec512_q8::set_override_for_test(-1);
    attn_flash_dec256_q8::set_override_for_test(-1);
    ck(cudaFree(dq), "dq"); ck(cudaFree(dout), "dout"); ck(cudaFree(dscore), "dscore");
    ck(cudaFree(dkc), "dkc"); ck(cudaFree(dvc), "dvc");
    ck(cudaFree(dkd), "dkd"); ck(cudaFree(dvd), "dvd"); ck(cudaFree(dat), "dat");
    std::printf("gate_rejections: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("poly_flash_dec512_q8_test: SKIP (no CUDA device)\n");
        return 77;
    }
    if (!attn_flash_dec512_q8::device_supported() || !attn_flash_dec256_q8::device_supported()) {
        std::printf("poly_flash_dec512_q8_test: SKIP (device < SM80 or unsupported)\n");
        return 77;
    }

    // Verify opt-in default-OFF and WordBool false-word parsing (unset/0/off/false/no -> disabled).
    auto is_false_word = [](const char* v) {
        return !v || !v[0] || !std::strcmp(v, "0") || !std::strcmp(v, "off") ||
               !std::strcmp(v, "false") || !std::strcmp(v, "no");
    };
    attn_flash_dec512_q8::set_override_for_test(-1);
    attn_flash_dec256_q8::set_override_for_test(-1);
    if (is_false_word(std::getenv("STRATA_POLY_CUDA_FLASH_DEC512_Q8")) && attn_flash_dec512_q8::enabled()) {
        std::fprintf(stderr, "dec512 must be disabled when STRATA_POLY_CUDA_FLASH_DEC512_Q8 is unset/0/off/false/no\n");
        return 1;
    }
    if (is_false_word(std::getenv("STRATA_POLY_CUDA_FLASH_DEC256_Q8")) && attn_flash_dec256_q8::enabled()) {
        std::fprintf(stderr, "dec256 must be disabled when STRATA_POLY_CUDA_FLASH_DEC256_Q8 is unset/0/off/false/no\n");
        return 1;
    }

    bool ok = true;
    ok &= test_gate_rejections();

    // Exercise ALL row regimes for dim=512: rows=1,2 (qgroups=1 8w), rows=3,4 (qgroups=2), rows=5,6 (qgroups=3),
    // non-1.0 scale, small scratch (max_splits=1 direct write to out), and Split-K CUDA Graph capture.
    ok &= test_dim512(1, 1, false, 0);
    ok &= test_dim512(15, 2, false, 0);
    ok &= test_dim512(16, 3, false, 0);
    ok &= test_dim512(17, 4, true, 15);
    ok &= test_dim512(1024, 1, false, 0, 1.f, 64);               // small scratch -> max_splits=1 direct-to-out
    ok &= test_dim512(1024, 3, true, 64, 1.f / std::sqrt(512.f)); // non-1.0 scale + qgroups=2 + graph
    ok &= test_dim512(1024, 5, true, 64);
    ok &= test_dim512(1024, 6, true, 64);
    ok &= test_dim512(11060, 5, true, 200);
    ok &= test_dim512(28902, 6, true, 500);

    // Exercise ALL row regimes for dim=256 SWA ring: rows=1,2,3,4,5,6, wrapped ring boundary, non-1.0 scale, small scratch.
    ok &= test_dim256_swa(0, 1, 1024, 1536, false);
    ok &= test_dim256_swa(15, 2, 1024, 1536, true);
    ok &= test_dim256_swa(15, 3, 1024, 1536, true, 0.125f);
    ok &= test_dim256_swa(1024, 4, 1024, 1536, true, 1.f, 64);   // small scratch -> max_splits=1 direct-to-out
    ok &= test_dim256_swa(1024, 6, 1024, 1536, true);
    ok &= test_dim256_swa(1534, 5, 1024, 1536, true);            // wraps right across ring boundary 1536
    ok &= test_dim256_swa(56532, 5, 1024, 1536, true);

    std::printf("poly_flash_dec512_q8_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
