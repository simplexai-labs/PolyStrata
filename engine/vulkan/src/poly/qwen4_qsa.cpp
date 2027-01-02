// Qwen4 QSA indexer and sparse attention on Vulkan.
#include "uma.hpp"

#include "poly/qwen4_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {
using namespace strata::vk::uma;
using strata::vk::Push;
constexpr int kIdxRawRing = 32;
}  // namespace

void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool, int idx_dim,
                       int idx_block, int n_rot, float theta_scale, int sections, int64_t pos, int64_t turn0, int rows,
                       float eps, void* stream, const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim > 256) throw std::invalid_argument("q4_idx_store_pool: idx_dim must be <= 256");
    if (at && rows > kIdxRawRing - idx_block)
        throw std::invalid_argument("q4_idx_store_pool: device `at` is only for small decode/window rows");
    Push p;
    p.i(idx_dim);
    p.i(idx_block);
    p.i(n_rot);
    p.i(sections);
    p.i(rows);
    p.i(at ? 1 : 0);
    p.i(block_axes ? 1 : 0);
    p.i(int(pos));
    p.i(int(turn0));
    p.f(theta_scale);
    p.f(eps);
    strata::vk::run("qsa_store", 1, 1, 1, {idx_kraw, w_k_norm, idx_raw_ring, idx_pool, at, block_axes}, p, stream);
}

void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs, const long long* at,
                            int idx_dim, int idx_block, int n_rot, float theta_scale, int sections, int rows, float eps,
                            void* stream) {
    for (int r = 0; r < rows; ++r) {
        q4_idx_store_pool(idx_kraw + size_t(r) * idx_dim, w_k_norm, seqs.raw_ring[r], seqs.pool[r], idx_dim, idx_block,
                          n_rot, theta_scale, sections, 0, 0, 1, eps, stream, at ? at + 2 * r : nullptr, nullptr);
    }
}

void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride, int max_blocks,
                  int idx_heads, int idx_dim, int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
    Push p;
    p.i(score_stride);
    p.i(max_blocks);
    p.i(idx_heads);
    p.i(idx_dim);
    p.i(idx_block);
    p.i(rows);
    p.i(at ? 1 : 0);
    p.i(int(pos));
    strata::vk::run_n("qsa_score", uint32_t(rows) * uint32_t(max_blocks), {idx_q, idx_pool, score, at}, p, stream);
}

void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count, int top_blocks,
                 int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0) return;
    if (top_blocks > 1024) throw std::invalid_argument("q4_qsa_topk: top_blocks must be <= 1024");
    Push p;
    p.i(score_stride);
    p.i(sel_cap);
    p.i(top_blocks);
    p.i(idx_block);
    p.i(rows);
    p.i(at ? 1 : 0);
    p.i(int(pos));
    strata::vk::run_n("qsa_topk", uint32_t(rows), {score, sel_ids, sel_count, at}, p, stream);
}

void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8, const int32_t* sel_ids,
                   int sel_cap, const int32_t* sel_count, float* out, float* part_buf, size_t part_floats, int dim,
                   int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
    if (dim <= 0 || dim > 256) throw std::invalid_argument("q4_qsa_attend: dim must be 1..256");
    constexpr int kQsaChunk = 64;
    const int n_runs = sel_cap > 0 ? (sel_cap + kQsaChunk - 1) / kQsaChunk : 1;
    const size_t need = size_t(rows) * size_t(n_head) * size_t(n_runs) * size_t(dim + 2);
    if (rows <= 16 && part_buf && part_floats >= need && n_runs > 1) {
        Push pp;
        pp.i(sel_cap);
        pp.i(dim);
        pp.i(n_head);
        pp.i(n_kv);
        pp.i(rows);
        pp.i(ring);
        pp.i(kq8.codes ? 1 : 0);
        pp.i(vq8.codes ? 1 : 0);
        pp.f(scale);
        pp.i(int(kq8.rs));
        pp.i(int(kq8.ss));
        pp.i(int(vq8.rs));
        pp.i(int(vq8.ss));
        pp.i(kQsaChunk);
        pp.i(n_runs);
        strata::vk::run_n("qsa_part", uint32_t(rows) * uint32_t(n_head) * uint32_t(n_runs),
                          {q, keys, vals, sel_ids, sel_count, part_buf, kq8.codes, kq8.scales, vq8.codes, vq8.scales},
                          pp, stream);
        Push jp;
        jp.i(dim);
        jp.i(n_head);
        jp.i(rows);
        jp.i(n_runs);
        strata::vk::run_n("qsa_join", uint32_t(rows) * uint32_t(n_head), {part_buf, out}, jp, stream);
        return;
    }
    Push p;
    p.i(sel_cap);
    p.i(dim);
    p.i(n_head);
    p.i(n_kv);
    p.i(rows);
    p.i(ring);
    p.i(kq8.codes ? 1 : 0);
    p.i(vq8.codes ? 1 : 0);
    p.f(scale);
    p.i(int(kq8.rs));
    p.i(int(kq8.ss));
    p.i(int(vq8.rs));
    p.i(int(vq8.ss));
    strata::vk::run_n("qsa_attend", uint32_t(rows) * uint32_t(n_head),
                      {q, keys, vals, sel_ids, sel_count, out, kq8.codes, kq8.scales, vq8.codes, vq8.scales}, p,
                      stream);
}

void q4_qsa_attend_g8(bool) {}
void q4_qsa_score_tiled(bool) {}

}  // namespace strata::poly
