// Draft-head helpers used by optional Qwen4 MTP paths on Vulkan UMA.
#include "poly/draft_head_q4.hpp"
#include "poly/draft_head_screen.hpp"
#include "uma.hpp"
#include "vk/launch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strata::poly {
namespace {
using namespace strata::vk::uma;

size_t align256(size_t n) { return (n + 255u) & ~size_t(255); }

int q4_level(float v, float inv) {
    int q = int(std::floor(v * inv + 8.5f));
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    return q;
}

void pack_q4_block(const float* v, uint8_t* codes, uint16_t& scale) {
    float amax = 0.0f, mx = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(v[i]);
        if (a > amax) {
            amax = a;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    scale = f16_bits(d);
    for (int i = 0; i < 16; ++i) {
        const int q0 = q4_level(v[i], inv);
        const int q1 = q4_level(v[i + 16], inv);
        codes[i] = uint8_t(q0 | (q1 << 4));
    }
}

float q4_block_dot(const uint8_t* codes, uint16_t scale, const float* x) {
    const float d = f16(scale);
    float acc = 0.0f;
    for (int i = 0; i < 16; ++i) {
        acc += d * float(int(codes[i] & 15) - 8) * x[i];
        acc += d * float(int(codes[i] >> 4) - 8) * x[i + 16];
    }
    return acc;
}

int px_level(float w, float sh) {
    if (!(sh > 0.0f)) return 0;
    int lv = int(std::floor(w / sh + 2.0f));
    if (lv < 0) lv = 0;
    if (lv > 3) lv = 3;
    return lv;
}

uint16_t px_fit_group(const float* w, float& sh_out) {
    float amax = 0.0f;
    for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(w[l]));
    if (!(amax > 1e-7f) || !std::isfinite(amax)) {
        sh_out = 0.0f;
        return f16_bits(0.0f);
    }
    float best_s = amax / 1.5f;
    float best_e = std::numeric_limits<float>::infinity();
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * float(t));
        const float sh = f16(f16_bits(s));
        if (!(sh > 0.0f)) continue;
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = (float(px_level(w[l], sh)) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    uint16_t hs = f16_bits(best_s);
    const float sh = f16(hs);
    if (!(sh > 0.0f)) {
        sh_out = 0.0f;
        return f16_bits(0.0f);
    }
    sh_out = sh;
    float ww = 0.0f, wr = 0.0f;
    for (int l = 0; l < 32; ++l) {
        const float r = (float(px_level(w[l], sh)) - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
    }
    if (wr > 0.0f) {
        const float ratio = ww / wr;
        if (std::isfinite(ratio) && ratio > 0.0f) hs = f16_bits(std::min(sh * std::sqrt(ratio), 65504.0f));
    }
    return hs;
}

void px_pack_group(const float* w, int64_t row, int g, int n_in, uint8_t* screen, uint16_t* scales) {
    const int nw4 = n_in / 64;
    float sh = 0.0f;
    const uint16_t hs = px_fit_group(w, sh);
    const int tile = int(row >> 5), lane = int(row & 31), w4 = g >> 1, h = g & 1;
    uint32_t words[2] = {0u, 0u};
    if (sh > 0.0f) {
        for (int c = 0; c < 2; ++c)
            for (int ii = 0; ii < 4; ++ii)
                for (int bb = 0; bb < 4; ++bb)
                    words[c] |= uint32_t(px_level(w[c * 16 + 4 * ii + bb], sh)) << (8 * bb + 2 * ii);
    }
    uint32_t* wd = reinterpret_cast<uint32_t*>(screen) + (((size_t(tile) * size_t(nw4) + size_t(w4)) * 32u + size_t(lane)) * 4u + size_t(2 * h));
    wd[0] = words[0];
    wd[1] = words[1];
    scales[((size_t(tile) * size_t(nw4) + size_t(w4)) * 32u + size_t(lane)) * 2u + size_t(h)] = hs;
}

float px_group_dot(const uint8_t* screen, const uint16_t* scales, int64_t row, int g, int n_in, const float* x) {
    const int nw4 = n_in / 64;
    const int tile = int(row >> 5), lane = int(row & 31), w4 = g >> 1, h = g & 1;
    const uint32_t* wd =
        reinterpret_cast<const uint32_t*>(screen) + (((size_t(tile) * size_t(nw4) + size_t(w4)) * 32u + size_t(lane)) * 4u + size_t(2 * h));
    const float sh = f16(scales[((size_t(tile) * size_t(nw4) + size_t(w4)) * 32u + size_t(lane)) * 2u + size_t(h)]);
    float acc = 0.0f, gs = 0.0f;
    for (int c = 0; c < 2; ++c) {
        for (int ii = 0; ii < 4; ++ii) {
            for (int bb = 0; bb < 4; ++bb) {
                const int lv = int((wd[c] >> (8 * bb + 2 * ii)) & 3u);
                const int i = c * 16 + 4 * ii + bb;
                acc += float(lv) * x[g * 32 + i];
                gs += x[g * 32 + i];
            }
        }
    }
    return sh * (acc - 1.5f * gs);
}

float exact_row_dot(const uint8_t* head, uint32_t type, int n_in, int64_t src_row, const float* x) {
    const size_t rb = row_bytes(int(type), n_in);
    const uint8_t* row = head + size_t(src_row) * rb;
    float acc = 0.0f;
    for (int i = 0; i < n_in; ++i) acc += dequant_at(row, int(type), n_in, i) * x[i];
    return acc;
}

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

bool better_cand(float va, int ia, float vb, int ib) { return (va > vb) || (va == vb && ia < ib); }
}  // namespace

size_t q4_draft_head_bytes(int n_in, int64_t n_rows) {
    if (n_in <= 0 || (n_in % 32) != 0 || n_rows <= 0)
        throw std::invalid_argument("q4_draft_head_bytes: n_in must be a positive multiple of 32 and n_rows > 0");
    const size_t codes_bytes = align256((size_t)n_rows * (size_t)(n_in / 2));
    const size_t scales_bytes = align256((size_t)n_rows * (size_t)(n_in / 32) * sizeof(uint16_t));
    return codes_bytes + scales_bytes;
}

size_t q4_draft_head_act_bytes(int n_in, int max_cols) {
    if (n_in <= 0 || (n_in % 32) != 0 || max_cols <= 0)
        throw std::invalid_argument("q4_draft_head_act_bytes: n_in must be a positive multiple of 32 and max_cols > 0");
    const size_t nb = (size_t)(n_in / 32);
    const size_t xq_bytes = align256((size_t)max_cols * (size_t)n_in);
    const size_t xd_bytes = align256((size_t)max_cols * nb * sizeof(float));
    const size_t xs_bytes = align256((size_t)max_cols * nb * sizeof(int32_t));
    return xq_bytes + xd_bytes + xs_bytes;
}

void q4_draft_head_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows, const int32_t* vocab_dev,
                        int64_t out_rows, void* dst_q4, void*) {
    if (!head_src || !dst_q4 || n_in <= 0 || src_rows <= 0 || out_rows <= 0)
        throw std::invalid_argument("q4_draft_head_pack: invalid pointer or shape");
    if (!q4_draft_head_type_supported(src_type))
        throw std::invalid_argument("q4_draft_head_pack: unsupported GGUF type " + std::to_string(src_type));
    const int align = q4_draft_head_type_align(src_type);
    if ((n_in % align) != 0)
        throw std::invalid_argument("q4_draft_head_pack: n_in alignment");
    if (!vocab_dev && out_rows > src_rows) throw std::invalid_argument("q4_draft_head_pack: out_rows exceeds src_rows");
    sync();
    const int nb = n_in / 32;
    const size_t codes_bytes = align256(size_t(out_rows) * size_t(n_in / 2));
    auto* codes = static_cast<uint8_t*>(dst_q4);
    auto* scales = reinterpret_cast<uint16_t*>(codes + codes_bytes);
    const auto* src = static_cast<const uint8_t*>(head_src);
    const size_t rb = row_bytes(int(src_type), n_in);
    std::memset(dst_q4, 0, q4_draft_head_bytes(n_in, out_rows));
    for (int64_t out_r = 0; out_r < out_rows; ++out_r) {
        const int64_t src_r = vocab_dev ? int64_t(vocab_dev[out_r]) : out_r;
        if (src_r < 0 || src_r >= src_rows) continue;
        const uint8_t* row = src + size_t(src_r) * rb;
        if (src_type == 2u) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + size_t(b) * 18u;
                scales[size_t(out_r) * size_t(nb) + size_t(b)] = uint16_t(blk[0] | (uint16_t(blk[1]) << 8));
                std::memcpy(codes + (size_t(out_r) * size_t(nb) + size_t(b)) * 16u, blk + 2, 16);
            }
            continue;
        }
        for (int b = 0; b < nb; ++b) {
            float v[32];
            for (int i = 0; i < 32; ++i) v[i] = dequant_at(row, int(src_type), n_in, b * 32 + i);
            pack_q4_block(v, codes + (size_t(out_r) * size_t(nb) + size_t(b)) * 16u,
                          scales[size_t(out_r) * size_t(nb) + size_t(b)]);
        }
    }
}

void q4_draft_head_gemv(const void* q4_head, const float* x, void* act_buf, float* y, int n_in, int64_t n_rows, int ncols,
                        float scale, void*) {
    if (!q4_head || !x || !act_buf || !y || n_in <= 0 || (n_in % 32) != 0 || n_rows <= 0 || ncols <= 0)
        throw std::invalid_argument("q4_draft_head_gemv: invalid pointer or shape");
    sync();
    const int nb = n_in / 32;
    const size_t codes_bytes = align256(size_t(n_rows) * size_t(n_in / 2));
    const auto* codes = static_cast<const uint8_t*>(q4_head);
    const auto* scales = reinterpret_cast<const uint16_t*>(codes + codes_bytes);
    for (int c = 0; c < ncols; ++c) {
        const float* xc = x + size_t(c) * size_t(n_in);
        float* yc = y + size_t(c) * size_t(n_rows);
        for (int64_t r = 0; r < n_rows; ++r) {
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                acc += q4_block_dot(codes + (size_t(r) * size_t(nb) + size_t(b)) * 16u,
                                    scales[size_t(r) * size_t(nb) + size_t(b)], xc + b * 32);
            }
            yc[r] = acc * scale;
        }
    }
}

void q4_draft_head_gemv_topk(const void* q4_head, const float* x, void* act_buf, float* cval, int32_t* cidx, int n_in,
                             int64_t n_rows, int ncols, int n_blocks, float scale, void* stream) {
    if (!q4_head || !x || !cval || !cidx || n_in <= 0 || n_rows <= 0 || ncols <= 0 || n_blocks <= 0)
        throw std::invalid_argument("q4_draft_head_gemv_topk: invalid pointer or shape");
    std::vector<float> y(static_cast<size_t>(ncols) * static_cast<size_t>(n_rows));
    q4_draft_head_gemv(q4_head, x, act_buf, y.data(), n_in, n_rows, ncols, scale, stream);
    const int64_t tile = (n_rows + n_blocks - 1) / n_blocks;
    for (int c = 0; c < ncols; ++c) {
        for (int b = 0; b < n_blocks; ++b) {
            std::vector<int> idx;
            const int64_t r0 = int64_t(b) * tile;
            const int64_t r1 = std::min(n_rows, r0 + tile);
            for (int64_t r = r0; r < r1; ++r) idx.push_back(int(r));
            const int take = std::min(16, int(idx.size()));
            std::partial_sort(idx.begin(), idx.begin() + take, idx.end(), [&](int a, int b2) {
                return better_cand(y[size_t(c) * size_t(n_rows) + size_t(a)], a, y[size_t(c) * size_t(n_rows) + size_t(b2)],
                                   b2);
            });
            for (int j = 0; j < 16; ++j) {
                const size_t at = (size_t(c) * size_t(n_blocks) + size_t(b)) * 16u + size_t(j);
                if (j < take) {
                    cidx[at] = idx[size_t(j)];
                    cval[at] = y[size_t(c) * size_t(n_rows) + size_t(idx[size_t(j)])];
                } else {
                    cidx[at] = -1;
                    cval[at] = -std::numeric_limits<float>::infinity();
                }
            }
        }
    }
}

void q4_draft_head_gather_rows(const void* src, int64_t row_bytes_n, const int32_t* vocab_dev, int64_t out_rows, void* dst,
                               void*) {
    if (!src || !vocab_dev || !dst || row_bytes_n <= 0 || out_rows <= 0)
        throw std::invalid_argument("q4_draft_head_gather_rows: invalid pointer or shape");
    sync();
    const auto* s0 = static_cast<const uint8_t*>(src);
    auto* d0 = static_cast<uint8_t*>(dst);
    for (int64_t r = 0; r < out_rows; ++r)
        std::memcpy(d0 + size_t(r) * size_t(row_bytes_n), s0 + size_t(vocab_dev[r]) * size_t(row_bytes_n),
                    size_t(row_bytes_n));
}

void q4_likeliest_remap(const float* logits, int n, const int32_t* vocab_dev, Likeliest* out, void* stream) {
    if (!logits || !out || n <= 0) throw std::invalid_argument("q4_likeliest_remap: invalid pointer or n");
    strata::vk::Push p;
    p.i(n);
    p.i(1);
    p.i(vocab_dev ? 1 : 0);
    strata::vk::run_n("likeliest", 1, {logits, out, vocab_dev}, p, stream);
}

void draft_head_screen_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows, const int32_t* vocab_dev,
                            int64_t out_rows, void* screen_dst, void*) {
    if (!draft_head_screen_supported(src_type, n_in))
        throw std::invalid_argument("draft_head_screen_pack: unsupported type/width");
    if (!head_src || !screen_dst || src_rows <= 0 || out_rows <= 0)
        throw std::invalid_argument("draft_head_screen_pack: invalid pointers or row counts");
    sync();
    const size_t total = draft_head_screen_bytes(n_in, out_rows);
    std::memset(screen_dst, 0, total);
    auto* screen = static_cast<uint8_t*>(screen_dst);
    const int64_t tiles = (out_rows + 31) / 32;
    const int nw4 = n_in / 64;
    auto* scales = reinterpret_cast<uint16_t*>(screen + size_t(tiles) * size_t(nw4) * 32u * 16u);
    const auto* head = static_cast<const uint8_t*>(head_src);
    const size_t rb = row_bytes(int(src_type), n_in);
    const int nb = n_in / 32;
    for (int64_t row = 0; row < out_rows; ++row) {
        int64_t src_row = vocab_dev ? int64_t(vocab_dev[row]) : row;
        if (src_row < 0 || src_row >= src_rows) src_row = 0;
        const uint8_t* rp = head + size_t(src_row) * rb;
        for (int g = 0; g < nb; ++g) {
            float w[32];
            for (int i = 0; i < 32; ++i) w[i] = dequant_at(rp, int(src_type), n_in, g * 32 + i);
            px_pack_group(w, row, g, n_in, screen, scales);
        }
    }
}

void draft_head_screen_topk(const void* screen, const void* head_src, uint32_t src_type, const void*, const float* x_f32,
                            int n_in, int64_t n_rows, int ncols, int k, float head_scale, const int32_t* vocab_dev, void*,
                            float* out_val, int32_t* out_tok, void*) {
    if (ncols <= 0) return;
    if (!draft_head_screen_supported(src_type, n_in))
        throw std::invalid_argument("draft_head_screen_topk: unsupported type/width");
    if (k < 1 || k > kScreenTopCand || n_rows <= 0) throw std::invalid_argument("draft_head_screen_topk: invalid k or n_rows");
    if (!screen || !head_src || !x_f32 || !out_val || !out_tok) throw std::invalid_argument("draft_head_screen_topk");
    sync();
    const auto* packed = static_cast<const uint8_t*>(screen);
    const int64_t tiles = (n_rows + 31) / 32;
    const int nw4 = n_in / 64;
    const auto* scales = reinterpret_cast<const uint16_t*>(packed + size_t(tiles) * size_t(nw4) * 32u * 16u);
    const auto* head = static_cast<const uint8_t*>(head_src);
    const int nb = n_in / 32;
    for (int c = 0; c < ncols; ++c) {
        const float* x = x_f32 + size_t(c) * size_t(n_in);
        std::vector<float> approx(static_cast<size_t>(n_rows));
        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t r = 0; r < n_rows; ++r) {
            float acc = 0.0f;
            for (int g = 0; g < nb; ++g) acc += px_group_dot(packed, scales, r, g, n_in, x);
            approx[size_t(r)] = acc * head_scale;
            mx = std::max(mx, approx[size_t(r)]);
        }
        std::vector<int> cand;
        const float lo = mx - kScreenTopWide;
        for (int64_t r = 0; r < n_rows; ++r)
            if (approx[size_t(r)] >= lo) cand.push_back(int(r));
        if (int(cand.size()) > kScreenTopCand) {
            std::partial_sort(cand.begin(), cand.begin() + kScreenTopCand, cand.end(), [&](int a, int b) {
                return better_cand(approx[size_t(a)], a, approx[size_t(b)], b);
            });
            cand.resize(size_t(kScreenTopCand));
        }
        std::vector<std::pair<float, int>> exact;
        exact.reserve(cand.size());
        for (int r : cand) {
            const int64_t src = vocab_dev ? int64_t(vocab_dev[r]) : int64_t(r);
            exact.push_back({exact_row_dot(head, src_type, n_in, src, x) * head_scale, r});
        }
        std::sort(exact.begin(), exact.end(), [](const auto& a, const auto& b) { return better_cand(a.first, a.second, b.first, b.second); });
        const int take = std::min(k, int(exact.size()));
        for (int j = 0; j < k; ++j) {
            const size_t at = size_t(c) * size_t(k) + size_t(j);
            if (j < take) {
                out_val[at] = exact[size_t(j)].first;
                out_tok[at] = vocab_dev ? vocab_dev[exact[size_t(j)].second] : exact[size_t(j)].second;
            } else {
                out_val[at] = -std::numeric_limits<float>::infinity();
                out_tok[at] = -1;
            }
        }
    }
}

void draft_head_screen_top1(const void* screen, const void* head_src, uint32_t src_type, const void*, const float* x_f32,
                            int n_in, int64_t n_rows, float head_scale, const int32_t* vocab_dev, void*, int32_t* out_id,
                            float* out_logit, float* out_prob, void*) {
    if (!draft_head_screen_supported(src_type, n_in) || n_rows <= 0)
        throw std::invalid_argument("draft_head_screen_top1: unsupported type/width/rows");
    if (!screen || !head_src || !x_f32) throw std::invalid_argument("draft_head_screen_top1");
    sync();
    const auto* packed = static_cast<const uint8_t*>(screen);
    const int64_t tiles = (n_rows + 31) / 32;
    const int nw4 = n_in / 64;
    const auto* scales = reinterpret_cast<const uint16_t*>(packed + size_t(tiles) * size_t(nw4) * 32u * 16u);
    const auto* head = static_cast<const uint8_t*>(head_src);
    const int nb = n_in / 32;
    std::vector<float> approx(static_cast<size_t>(n_rows));
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t r = 0; r < n_rows; ++r) {
        float acc = 0.0f;
        for (int g = 0; g < nb; ++g) acc += px_group_dot(packed, scales, r, g, n_in, x_f32);
        approx[size_t(r)] = acc * head_scale;
        mx = std::max(mx, approx[size_t(r)]);
    }
    std::vector<int> cand;
    const float lo = mx - kScreenTop1Delta;
    for (int64_t r = 0; r < n_rows; ++r)
        if (approx[size_t(r)] >= lo) cand.push_back(int(r));
    if (int(cand.size()) > kScreenTop1Cand) {
        std::partial_sort(cand.begin(), cand.begin() + kScreenTop1Cand, cand.end(), [&](int a, int b) {
            return better_cand(approx[size_t(a)], a, approx[size_t(b)], b);
        });
        cand.resize(size_t(kScreenTop1Cand));
    }
    int best = cand.empty() ? 0 : cand[0];
    float best_s = -std::numeric_limits<float>::infinity();
    std::vector<float> exact(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        const int64_t src = vocab_dev ? int64_t(vocab_dev[cand[i]]) : int64_t(cand[i]);
        exact[i] = exact_row_dot(head, src_type, n_in, src, x_f32) * head_scale;
        if (exact[i] > best_s || (exact[i] == best_s && cand[i] < best)) {
            best_s = exact[i];
            best = cand[i];
        }
    }
    if (out_id) *out_id = vocab_dev ? vocab_dev[best] : best;
    if (out_logit) *out_logit = best_s;
    if (out_prob) {
        float sum = 0.0f;
        for (int64_t r = 0; r < n_rows; ++r) sum += std::exp(approx[size_t(r)] - std::max(mx, best_s));
        const float Mx = std::max(mx, best_s);
        sum = 0.0f;
        for (int64_t r = 0; r < n_rows; ++r) sum += std::exp(approx[size_t(r)] - Mx);
        for (size_t i = 0; i < cand.size(); ++i)
            sum += std::exp(exact[i] - Mx) - std::exp(approx[size_t(cand[i])] - Mx);
        *out_prob = std::exp(best_s - Mx) / std::max(sum, std::exp(best_s - Mx));
    }
}

void draft_head_screen_sample_topk16(const float* top_val, const int32_t* top_tok, int k, float draw_temp, uint64_t seed,
                                     uint64_t counter, int32_t* out_id, float* out_prob, int32_t* out_q_ids,
                                     float* out_q_p, void*) {
    if (k < 1 || k > 16 || !top_val || !top_tok)
        throw std::invalid_argument("draft_head_screen_sample_topk16: invalid k or pointers");
    sync();
    float sv[16];
    int32_t st[16];
    float sp[16] = {};
    const float ninf = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < 16; ++j) {
        const bool ok = j < k && top_tok[j] >= 0 && std::isfinite(top_val[j]);
        sv[j] = ok ? top_val[j] : ninf;
        st[j] = ok ? top_tok[j] : -1;
    }
    int bj = 0;
    float bv = sv[0];
    for (int j = 1; j < 16; ++j) {
        if (sv[j] > bv || (sv[j] == bv && st[j] >= 0 && (st[bj] < 0 || st[j] < st[bj]))) {
            bv = sv[j];
            bj = j;
        }
    }
    int pick = bj;
    float pick_p = 1.0f;
    if (draw_temp > 0.0f && bv > ninf) {
        const float inv_t = 1.0f / draw_temp;
        float zt = 0.0f;
        for (int j = 0; j < 16; ++j) {
            sp[j] = sv[j] > ninf ? ((sv[j] == bv) ? 1.0f : std::exp((sv[j] - bv) * inv_t)) : 0.0f;
            zt += sp[j];
        }
        if (zt > 0.0f) {
            const float u = philox_uniform(seed, counter);
            float cum = 0.0f;
            int chosen = -1, last = bj;
            for (int j = 0; j < 16; ++j) {
                sp[j] /= zt;
                if (sp[j] > 0.0f) {
                    last = j;
                    cum += sp[j];
                    if (chosen < 0 && u < cum) chosen = j;
                }
            }
            pick = chosen < 0 ? last : chosen;
            pick_p = sp[pick];
        } else {
            sp[bj] = 1.0f;
        }
    } else if (bv > ninf) {
        float z = 0.0f;
        for (int j = 0; j < 16; ++j) {
            sp[j] = sv[j] > ninf ? std::exp(sv[j] - bv) : 0.0f;
            z += sp[j];
        }
        const float inv_z = z > 0.0f ? 1.0f / z : 1.0f;
        for (int j = 0; j < 16; ++j) sp[j] *= inv_z;
        pick_p = sp[bj];
    }
    if (out_id) *out_id = st[pick] >= 0 ? st[pick] : 0;
    if (out_prob) *out_prob = pick_p;
    if (out_q_ids && out_q_p) {
        for (int j = 0; j < 16; ++j) {
            out_q_ids[j] = st[j];
            out_q_p[j] = sp[j];
        }
    }
}

}  // namespace strata::poly
