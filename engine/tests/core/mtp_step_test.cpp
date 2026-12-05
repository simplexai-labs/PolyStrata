// The MTP draft layer's step record (MtpDrafter::fill_step) against the QSA selection's contract.
//
// `qsa_block_topk` reads the per-query width from step[kStepWidth] and takes `n_kv <= width` as
// "everything is selected": it then writes n_kv ids, ascending, and returns.  The ids buffer is
// `cap = qsa_selection_width(kTopkMaxCells, s)` per query, so a width of n_kv is only legal while
// n_kv <= cap.  The draft layer's dense/window path fills n_kv and `window_ids` overwrites it with
// the window's own count; the indexer path has no such overwrite, so it must fill the selection's
// width itself (qsa_step_fill's rule) or the kernel writes past the buffer.
//
// Measured on an RTX 3080 Ti before the fix: the drafter's acceptance was 0.715 at a 32K prompt and
// 0.217 at 64K (twice, greedy, matched expert cache), while the same runtime with the indexer off
// kept 0.76-0.89.  The overflow grows with the context, which is why the short runs looked healthy.
//
// Part 1 needs no device (the arithmetic).  Part 2 runs the real selection over a guarded ids
// buffer and exits 77 without a device.
#include "strata/core/mtp.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace k = strata::kernels;
using strata::core::MtpDrafter;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

namespace {
// the contexts the defect was measured at, plus one below and one far above the selection width
const int64_t kCells[] = {1023, 2050, 32801, 40994, 65569, 131106};
constexpr int64_t kMaxCells = 133120;
constexpr int32_t kSentinel = 0x5A5A5A5A;
constexpr int64_t kGuard = 140000;   // ids past cap: enough for the longest context's identity write

void arithmetic(const k::QsaShapes& s) {
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    for (int64_t cell : kCells) {
        int32_t st[k::kStepCount] = {0, 0, 0, 0};
        MtpDrafter::fill_step(st, cell, s, /*indexer=*/true);
        const int64_t n_kv = cell + 1;
        CHECK(st[k::kStepPos] == (int32_t) cell);
        CHECK(st[k::kStepNKv] == (int32_t) n_kv);
        CHECK(st[k::kStepNBid] == (int32_t) (n_kv / s.idx_block));
        // the contract: the indexer's width is the selection's, never the whole context
        CHECK(st[k::kStepWidth] == (int32_t) k::qsa_selection_width(n_kv, s));
        CHECK(st[k::kStepWidth] <= cap);
        // the dense/window path is unchanged: n_kv, for window_ids to overwrite
        int32_t dense[k::kStepCount] = {0, 0, 0, 0};
        MtpDrafter::fill_step(dense, cell, s, /*indexer=*/false);
        CHECK(dense[k::kStepWidth] == (int32_t) n_kv);
        CHECK(dense[k::kStepPos] == st[k::kStepPos]);
        CHECK(dense[k::kStepNKv] == st[k::kStepNKv]);
        CHECK(dense[k::kStepNBid] == st[k::kStepNBid]);
    }
}

bool selection(const k::QsaShapes& s) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        (void) cudaGetLastError();
        std::printf("mtp_step_test: no device, the selection part skipped\n");
        return false;
    }
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t max_blocks = kMaxCells / s.idx_block + 2;
    const int64_t nq = 1;
    std::vector<float> scores((size_t) (nq * max_blocks));
    for (int64_t b = 0; b < max_blocks; ++b)
        scores[(size_t) b] = (float) ((b * 2654435761u) % 1000) / 1000.0f - 0.5f;
    float* d_scores = nullptr;
    int32_t* d_steps = nullptr;
    int32_t* d_ids = nullptr;   // cap ids, then the guard
    const int64_t ids_ints = cap + kGuard;
    if (cudaMalloc(&d_scores, scores.size() * 4) != cudaSuccess ||
        cudaMalloc(&d_steps, (size_t) (nq * k::kStepCount) * 4) != cudaSuccess ||
        cudaMalloc(&d_ids, (size_t) ids_ints * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        std::printf("mtp_step_test: no room for the selection buffers, skipped\n");
        cudaFree(d_scores); cudaFree(d_steps); cudaFree(d_ids);
        return false;
    }
    cudaMemcpy(d_scores, scores.data(), scores.size() * 4, cudaMemcpyHostToDevice);
    std::vector<int32_t> back((size_t) ids_ints);
    for (int64_t cell : kCells) {
        int32_t st[k::kStepCount] = {0, 0, 0, 0};
        MtpDrafter::fill_step(st, cell, s, /*indexer=*/true);
        const int64_t n_kv = cell + 1, width = st[k::kStepWidth];
        // the tail block scores the dead key far above the rest when it holds cells, as the scorer leaves it
        std::vector<float> sc = scores;
        if (n_kv % s.idx_block != 0) sc[(size_t) st[k::kStepNBid]] += 1e9f;
        cudaMemcpy(d_scores, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_steps, st, sizeof st, cudaMemcpyHostToDevice);
        cudaMemset(d_ids, 0x5A, (size_t) ids_ints * 4);
        k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "FAIL cell %lld: the selection launch: %s\n", (long long) cell,
                         cudaGetErrorString(cudaGetLastError()));
            ++failed;
            continue;
        }
        cudaMemcpy(back.data(), d_ids, back.size() * 4, cudaMemcpyDeviceToHost);
        int64_t over = 0;
        for (int64_t i = cap; i < ids_ints; ++i) if (back[(size_t) i] != kSentinel) ++over;
        CHECK(over == 0);   // nothing written past the ids buffer
        if (over != 0)
            std::fprintf(stderr, "  cell %lld (n_kv %lld, width %lld, cap %lld): %lld ids past the buffer\n",
                         (long long) cell, (long long) n_kv, (long long) width, (long long) cap, (long long) over);
        // exactly `width` cells, ascending, inside the sequence
        int64_t written = 0;
        bool ascending = true, in_range = true;
        for (int64_t i = 0; i < cap; ++i) {
            const int32_t v = back[(size_t) i];
            if (v == kSentinel) break;
            ++written;
            if (written > 1 && v <= back[(size_t) (i - 1)]) ascending = false;
            if (v < 0 || v >= n_kv) in_range = false;
        }
        CHECK(written == width);
        CHECK(ascending);
        CHECK(in_range);
    }
    cudaFree(d_scores); cudaFree(d_steps); cudaFree(d_ids);
    return true;
}
}  // namespace

int main() {
    const k::QsaShapes s = k::qsa_real_shapes();
    arithmetic(s);
    const bool ran = selection(s);
    if (failed) { std::fprintf(stderr, "mtp_step_test: %d failed\n", failed); return 1; }
    std::printf("mtp_step_test: ok%s\n", ran ? "" : " (arithmetic only)");
    return 0;
}