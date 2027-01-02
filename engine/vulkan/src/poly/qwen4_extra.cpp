// Qwen4 extra switches and the MTP top-16 sampler on Vulkan UMA.
#include "uma.hpp"
#include "vk/runtime_internal.hpp"

#include "poly/qwen4_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strata::poly {
namespace {
constexpr int kMtpTopK = 16;

bool better_cand(float va, int ia, float vb, int ib) { return (va > vb) || (va == vb && ia < ib); }

float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = uint32_t(counter), c1 = uint32_t(counter >> 32), c2 = 0x4D545051u, c3 = 0u;
    uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = uint64_t(c0) * 0xD2511F53ull;
        const uint64_t p1 = uint64_t(c2) * 0xCD9E8D57ull;
        const uint32_t lo0 = uint32_t(p0), hi0 = uint32_t(p0 >> 32);
        const uint32_t lo1 = uint32_t(p1), hi1 = uint32_t(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return float(c0 >> 8) * (1.0f / 16777216.0f);
}
}  // namespace

bool q4_batch_kv_f16_enabled() { return false; }

void q4_loop_entry_prep(const float* anchor, const float* s_prev, const float* w_norm_s, const float* w_norm_a,
                        float* cat_in, float* stats, int n_embd, int hc, int rows, float eps, bool s_hat_mul_ref_rms,
                        void* stream) {
    if (rows <= 0) return;
    strata::vk::Push p;
    p.i(n_embd);
    p.i(hc);
    p.i(rows);
    p.i(s_hat_mul_ref_rms ? 1 : 0);
    p.f(eps);
    strata::vk::run_n("loop_prep", uint32_t(rows) * uint32_t(hc), {anchor, s_prev, w_norm_s, w_norm_a, cat_in, stats}, p,
                      stream);
}

void q4_loop_entry_combine(const float* anchor, const float* cat_in, const float* delta, const float* stats,
                           const float* gs_tanh, const float* gm_eff, float* out, int n_embd, int hc, int rows,
                           float eps, bool delta_rms_match, void* stream) {
    if (rows <= 0) return;
    strata::vk::Push p;
    p.i(n_embd);
    p.i(hc);
    p.i(rows);
    p.i(delta_rms_match ? 1 : 0);
    p.f(eps);
    strata::vk::run_n("loop_combine", uint32_t(rows) * uint32_t(hc),
                      {anchor, cat_in, delta, stats, gs_tanh, gm_eff, out}, p, stream);
}

void q4_loop_mixer_combine(float* x_io, const float* delta, const float* one_plus_dk_eff, const float* gamma_eff,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream) {
    if (rows <= 0) return;
    strata::vk::Push p;
    p.i(n_embd);
    p.i(hc);
    p.i(rows);
    p.i(delta_rms_match ? 1 : 0);
    p.f(eps);
    strata::vk::run_n("loop_mixer", uint32_t(rows) * uint32_t(hc), {x_io, delta, one_plus_dk_eff, gamma_eff}, p, stream);
}

void q4_loop_cd_hidden(float* s_final, const float* s_ref, float omega, int n_embd, int hc, int rows, bool per_stream,
                       float eps, void* stream) {
    if (rows <= 0 || omega == 0.0f) return;
    const int groups = per_stream ? (rows * hc) : rows;
    const int group_w = per_stream ? n_embd : (hc * n_embd);
    strata::vk::Push p;
    p.i(group_w);
    p.i(groups);
    p.f(omega);
    p.f(eps);
    strata::vk::run_n("loop_cd", uint32_t(groups), {s_final, s_ref}, p, stream);
}

size_t q4_head2_bytes(int64_t n_rows) {
    if (n_rows <= 0) return 0;
    return size_t(n_rows) * size_t(2048 / 4 + 2 * (2048 / 32));
}

size_t q4_head2_scratch_bytes(int64_t n_rows, int) {
    if (n_rows <= 0) return 64;
    const size_t nb = size_t((n_rows + 255) / 256);
    return nb * 4 * (sizeof(float) + sizeof(int32_t)) + nb * 8 + 64;
}

namespace {
constexpr int kH2In = 2048;
constexpr int kH2RowCodes = kH2In / 4;
constexpr int kH2RowScales = kH2In / 32;
constexpr int kH2Keep = 4;
constexpr int kH2Cand = 64;
constexpr float kH2Delta = 5.0f;

float h2_q6k(const uint8_t* b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    const float d = strata::vk::uma::f16(uint16_t(b[208] | (uint16_t(b[209]) << 8)));
    const int half = i >> 7, r = i & 127, quad = r >> 5, l = r & 31;
    ql += half * 64;
    qh += half * 32;
    sc += half * 8;
    const int lo = (quad & 1) ? ql[l + 32] : ql[l];
    const int q = ((quad & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * quad)) & 3) << 4);
    return d * float(sc[(l >> 4) + 2 * quad]) * float(q - 32);
}

int h2_level(float w, float s) {
    int lv = int(std::floor(w / s + 2.0f));
    if (lv < 0) lv = 0;
    if (lv > 3) lv = 3;
    return lv;
}

float h2_copy_score(const uint8_t* codes, const uint16_t* scales, int64_t row, const float* x) {
    const uint8_t* c = codes + size_t(row) * size_t(kH2RowCodes);
    const uint16_t* s = scales + size_t(row) * size_t(kH2RowScales);
    float acc = 0.0f;
    for (int g = 0; g < kH2RowScales; ++g) {
        const float sc = strata::vk::uma::f16(s[g]);
        float a = 0.0f, gs = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const int bit = (g * 32 + l) * 2;
            const int lv = (c[bit >> 3] >> (bit & 7)) & 3;
            a += float(lv) * x[g * 32 + l];
            gs += x[g * 32 + l];
        }
        acc += sc * (a - 1.5f * gs);
    }
    return acc;
}

float h2_q6k_score(const uint8_t* head, int64_t row, const float* x) {
    const uint8_t* r = head + size_t(row) * size_t(kH2In / 256) * 210;
    float acc = 0.0f;
    for (int i = 0; i < kH2In; ++i) acc += h2_q6k(r + size_t(i >> 8) * 210, i & 255) * x[i];
    return acc;
}
}  // namespace

void q4_head2_pack(const void* head_q6k, int n_in, int64_t n_rows, void* copy, void*) {
    if (n_in != kH2In) throw std::logic_error("q4_head2_pack: rows of 2,048");
    if (!head_q6k || !copy || n_rows <= 0) return;
    strata::vk::uma::sync();
    auto* codes = static_cast<uint8_t*>(copy);
    auto* scales = reinterpret_cast<uint16_t*>(codes + size_t(n_rows) * size_t(kH2RowCodes));
    const auto* head = static_cast<const uint8_t*>(head_q6k);
    std::memset(codes, 0, size_t(n_rows) * size_t(kH2RowCodes));
    for (int64_t row = 0; row < n_rows; ++row) {
        const uint8_t* base = head + size_t(row) * size_t(kH2In / 256) * 210;
        for (int g = 0; g < kH2RowScales; ++g) {
            float w[32];
            float amax = 1e-9f;
            const uint8_t* blk = base + size_t(g >> 3) * 210;
            for (int l = 0; l < 32; ++l) {
                w[l] = h2_q6k(blk, (g & 7) * 32 + l);
                amax = std::max(amax, std::fabs(w[l]));
            }
            float best_s = amax / 1.5f, best_e = std::numeric_limits<float>::infinity();
            for (int t = 0; t < 6; ++t) {
                const float sc = strata::vk::uma::f16(strata::vk::uma::f16_bits(amax / 1.5f * (1.0f - 0.1f * float(t))));
                float e = 0.0f;
                for (int l = 0; l < 32; ++l) {
                    const float r = (float(h2_level(w[l], sc)) - 1.5f) * sc - w[l];
                    e += r * r;
                }
                if (e < best_e) best_e = e, best_s = sc;
            }
            const float sh = strata::vk::uma::f16(strata::vk::uma::f16_bits(best_s));
            float ww = 0.0f, wr = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const int lv = h2_level(w[l], sh);
                const float r = (float(lv) - 1.5f) * sh;
                ww += w[l] * w[l];
                wr += w[l] * r;
                const int bit = (g * 32 + l) * 2;
                codes[size_t(row) * size_t(kH2RowCodes) + size_t(bit >> 3)] |= uint8_t(lv << (bit & 7));
            }
            scales[size_t(row) * size_t(kH2RowScales) + size_t(g)] =
                strata::vk::uma::f16_bits(wr > 0.0f ? sh * std::sqrt(ww / wr) : sh);
        }
    }
}

void q4_head2_pick(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, void*, Likeliest* out,
                   void*) {
    if (!copy || !head_q6k || !x || !out || n_rows <= 0) throw std::invalid_argument("q4_head2_pick");
    strata::vk::uma::sync();
    const auto* codes = static_cast<const uint8_t*>(copy);
    const auto* scales = reinterpret_cast<const uint16_t*>(codes + size_t(n_rows) * size_t(kH2RowCodes));
    const auto* head = static_cast<const uint8_t*>(head_q6k);
    std::vector<float> score(static_cast<size_t>(n_rows));
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t row = 0; row < n_rows; ++row) {
        score[size_t(row)] = h2_copy_score(codes, scales, row, x);
        mx = std::max(mx, score[size_t(row)]);
    }
    float sum = 0.0f;
    for (int64_t row = 0; row < n_rows; ++row) sum += std::exp(score[size_t(row)] - mx);
    float thr = mx - kH2Delta;
    std::vector<int> cand;
    for (int tries = 0; tries < 12; ++tries) {
        cand.clear();
        for (int64_t row = 0; row < n_rows; ++row)
            if (score[size_t(row)] >= thr) cand.push_back(int(row));
        if (int(cand.size()) <= kH2Cand) break;
        thr = mx - (mx - thr) * 0.5f;
    }
    if (int(cand.size()) > kH2Cand) {
        std::partial_sort(cand.begin(), cand.begin() + kH2Cand, cand.end(), [&](int a, int b) {
            return better_cand(score[size_t(a)], a, score[size_t(b)], b);
        });
        cand.resize(size_t(kH2Cand));
    }
    int best = cand.empty() ? 0 : cand[0];
    float best_s = -std::numeric_limits<float>::infinity();
    std::vector<float> exact(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        exact[i] = h2_q6k_score(head, cand[i], x);
        if (exact[i] > best_s || (exact[i] == best_s && cand[i] < best)) {
            best_s = exact[i];
            best = cand[i];
        }
    }
    const float Mx = std::max(mx, best_s);
    float Z = sum * std::exp(mx - Mx);
    for (size_t i = 0; i < cand.size(); ++i) Z += std::exp(exact[i] - Mx) - std::exp(score[size_t(cand[i])] - Mx);
    out->token = best;
    out->prob = std::exp(best_s - Mx) / std::max(Z, std::exp(best_s - Mx));
}

void q4_head2_pick_batch(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, int n_batch,
                         void* scratch, Likeliest* out, void* stream) {
    if (n_batch <= 0) return;
    for (int r = 0; r < n_batch; ++r)
        q4_head2_pick(copy, head_q6k, x + size_t(r) * size_t(kH2In), n_rows, scratch, out + r, stream);
}

size_t q4_mtp_logits_topk16_scratch_bytes() { return size_t(64) * kMtpTopK * (sizeof(float) + sizeof(int32_t)); }

void q4_mtp_logits_topk16_sample(const float* logits, const int32_t* idx_map, int64_t n_vocab, float draw_temp,
                                 uint64_t seed, uint64_t counter, void*, Likeliest* out, int32_t* out_q_ids,
                                 float* out_q_p, void* stream) {
    if (!logits || n_vocab <= 0) throw std::invalid_argument("q4_mtp_logits_topk16_sample: invalid args");
    strata::vk::BufRef rr;
    if (strata::vk::lookup(logits, size_t(n_vocab) * 4, &rr)) {
        strata::vk::Push p;
        p.i(int(n_vocab));
        p.i(idx_map ? 1 : 0);
        p.i(out ? 1 : 0);
        p.i(out_q_ids && out_q_p ? 1 : 0);
        p.f(draw_temp);
        p.u(uint32_t(seed));
        p.u(uint32_t(seed >> 32));
        p.u(uint32_t(counter));
        p.u(uint32_t(counter >> 32));
        strata::vk::run("mtp_topk", 1, 1, 1, {logits, idx_map, out, out_q_ids, out_q_p}, p, stream);
        return;
    }
    strata::vk::uma::sync();
    const int n = int(n_vocab);
    std::vector<int> idx(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) idx[size_t(i)] = i;
    const int take = std::min(kMtpTopK, n);
    std::partial_sort(idx.begin(), idx.begin() + take, idx.end(), [&](int a, int b) {
        return better_cand(logits[a], a, logits[b], b);
    });
    float bv = take ? logits[idx[0]] : -std::numeric_limits<float>::infinity();
    int pick = 0;
    float pick_p = 1.0f;
    float probs[kMtpTopK] = {};
    if (draw_temp > 0.0f && take) {
        const float inv_t = 1.0f / draw_temp;
        float zt = 0.0f;
        for (int j = 0; j < take; ++j) {
            probs[j] = (logits[idx[size_t(j)]] == bv) ? 1.0f : std::exp((logits[idx[size_t(j)]] - bv) * inv_t);
            zt += probs[j];
        }
        if (zt > 0.0f) {
            const float u = philox_uniform(seed, counter);
            float cum = 0.0f;
            int chosen = -1, last = 0;
            for (int j = 0; j < take; ++j) {
                probs[j] /= zt;
                if (probs[j] > 0.0f) {
                    last = j;
                    cum += probs[j];
                    if (chosen < 0 && u < cum) chosen = j;
                }
            }
            pick = chosen < 0 ? last : chosen;
            pick_p = probs[pick];
        }
    }
    const int tok = take ? (idx_map ? idx_map[idx[size_t(pick)]] : idx[size_t(pick)]) : 0;
    if (out) {
        out->token = tok;
        out->prob = pick_p;
    }
    if (out_q_ids && out_q_p) {
        for (int j = 0; j < kMtpTopK; ++j) {
            if (j < take) {
                out_q_ids[j] = idx_map ? idx_map[idx[size_t(j)]] : idx[size_t(j)];
                out_q_p[j] = draw_temp > 0.0f ? probs[j] : (j == 0 ? 1.0f : 0.0f);
            } else {
                out_q_ids[j] = -1;
                out_q_p[j] = 0.0f;
            }
        }
    }
}

void q4_mega_accept_df2(const Likeliest* w_pick, Q4MegaTokens cand, int t, int64_t pos0, int32_t epoch, int32_t mask_id,
                        int block_size, int32_t* df2_d_meta, void*) {
    if (!w_pick || !df2_d_meta || t < 1 || t > 8) return;
    (void)block_size;
    strata::vk::uma::sync();
    int right = 0;
    while (right + 1 < t && w_pick[right].token == cand.tok[right + 1]) ++right;
    const int32_t anchor = w_pick[right].token;
    const int32_t next_s = int32_t(pos0 + right + 1);
    for (int i = 0; i < 8; ++i) df2_d_meta[i] = 0;
    for (int i = 0; i < 8; ++i) df2_d_meta[8 + i] = next_s + i;
    df2_d_meta[16] = anchor;
    df2_d_meta[17] = next_s;
    df2_d_meta[18] = epoch;
    for (int i = 19; i <= 23; ++i) df2_d_meta[i] = 0;
    df2_d_meta[24] = anchor;
    for (int i = 1; i < 8; ++i) df2_d_meta[24 + i] = mask_id;
}

}  // namespace strata::poly
