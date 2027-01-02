// Inkling 2 drafter kernels on Vulkan UMA.  Host math matches the SYCL kernels.
#include "uma.hpp"

#include "poly/inkling2_kernels.hpp"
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
using namespace strata::vk::uma;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr int kDsHead = 128;
constexpr int kDsRows = 32;
constexpr int kDsSplits = 64;
constexpr int kDsPart = kDsHead + 2;
constexpr int kD2TopK = 16;
constexpr int kD2MaxRank = 512;
constexpr int kDsDraftsMax = 7;
constexpr int kD2Cand = 96;
constexpr int kScrPer = 4;

long long ds_pos(const DsPos& p, int t) { return p.at ? p.at[2 * t] : p.pos0 + t; }

void ds_span(const DsPos& p, int nb, int window, long long& lo, long long& nk) {
    const long long p0 = ds_pos(p, 0);
    lo = window > 0 ? std::max(0LL, p0 - (long long) window) : 0LL;
    nk = p0 + nb - lo;
}

void norm_rotate(float* row, const float* w, float eps, float theta, long long pos) {
    float ss = 0.0f;
    for (int i = 0; i < kDsHead; ++i) ss += row[i] * row[i];
    const float scale = 1.0f / std::sqrt(ss / float(kDsHead) + eps);
    float y[kDsHead];
    for (int i = 0; i < kDsHead; ++i) y[i] = row[i] * scale * w[i];
    const int half = kDsHead / 2;
    for (int i = 0; i < kDsHead; ++i) {
        const int k = i % half;
        const float freq = std::pow(theta, -2.0f * float(k) / float(kDsHead));
        const float ang = float(pos) * freq;
        const float c = std::cos(ang), s = std::sin(ang);
        row[i] = i < half ? y[i] * c - y[i + half] * s : y[i - half] * s + y[i] * c;
    }
}

void top16_range(const float* row, int lo, int hi, int32_t* out_i, float* out_v) {
    float lv[kD2TopK];
    int li[kD2TopK];
    for (int j = 0; j < kD2TopK; ++j) {
        lv[j] = -kInf;
        li[j] = 0x7fffffff;
    }
    for (int i = lo; i < hi; ++i) {
        float v = row[i];
        int id = i;
        if (!(v > lv[kD2TopK - 1])) continue;
        for (int j = 0; j < kD2TopK; ++j) {
            if (v > lv[j]) {
                const float tv = lv[j];
                const int ti = li[j];
                lv[j] = v;
                li[j] = id;
                v = tv;
                id = ti;
            }
        }
    }
    for (int j = 0; j < kD2TopK; ++j) {
        out_v[j] = lv[j];
        out_i[j] = li[j];
    }
}

void merge_top16(const int32_t* pidx, const float* pval, int n, int32_t* idx, float* val) {
    std::vector<char> used(size_t(n), 0);
    for (int round = 0; round < kD2TopK; ++round) {
        float bv = -kInf;
        int bi = 0x7fffffff, bk = -1;
        for (int k = 0; k < n; ++k) {
            if (used[size_t(k)]) continue;
            if (bk < 0 || pval[k] > bv || (pval[k] == bv && pidx[k] < bi)) {
                bv = pval[k];
                bi = pidx[k];
                bk = k;
            }
        }
        idx[round] = bi;
        val[round] = bv;
        if (bk >= 0) used[size_t(bk)] = 1;
    }
}

int64_t scr_tiles(int64_t n) { return (n + 31) / 32; }
int scr_nw4(int n_in) { return n_in / 64; }
size_t scr_bytes(int64_t n, int n_in) { return size_t(scr_tiles(n)) * size_t(scr_nw4(n_in)) * 32u * (16u + 4u); }
uint16_t* scr_scales(void* copy, int64_t n, int n_in) {
    return reinterpret_cast<uint16_t*>(static_cast<char*>(copy) + size_t(scr_tiles(n)) * size_t(scr_nw4(n_in)) * 32u * 16u);
}
int64_t scr_token(int64_t r, int64_t tiles) { return (r & 31) * tiles + (r >> 5); }
int scr_level(float w, float sh) { return std::min(3, std::max(0, int(std::floor(w / sh + 2.0f)))); }

uint16_t scr_fit(const float* w, float& sh_out) {
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(w[l]));
    float best_s = amax / 1.5f, best_e = kInf;
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * float(t));
        const float sh = f16(f16_bits(s));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = (float(scr_level(w[l], sh)) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    uint16_t hs = f16_bits(best_s);
    const float sh = f16(hs);
    sh_out = sh;
    float ww = 0.0f, wr = 0.0f;
    for (int l = 0; l < 32; ++l) {
        const float r = (float(scr_level(w[l], sh)) - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
    }
    if (wr > 0.0f) hs = f16_bits(sh * std::sqrt(ww / wr));
    return hs;
}

void dequant_head_group(const uint8_t* w_raw, uint32_t type, int n_in, int64_t tok, int g, float* w) {
    const int NB = n_in / 32;
    if (type == 13u || type == 12u) {
        const bool k5 = type == 13u;
        const size_t bb = k5 ? 176u : 144u;
        const int blk_idx = g >> 3, sb = g & 7;
        const uint8_t* blk = w_raw + (size_t(tok) * size_t(n_in / 256) + size_t(blk_idx)) * bb;
        const float d = f16(u16(blk, 0)), dmin = f16(u16(blk, 1));
        uint32_t s0, m0;
        scale_min_k4(blk + 4, sb, s0, m0);
        const float dl = d * float(s0), ml = dmin * float(m0);
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + (k5 ? 48 : 16) + 32 * (sb >> 1);
        const uint8_t ul = uint8_t(1u << sb);
        const int shift = (sb & 1) ? 4 : 0;
        for (int l = 0; l < 32; ++l) {
            const int qv = ((qs[l] >> shift) & 0x0F) + (k5 && (qh[l] & ul) ? 16 : 0);
            w[l] = dl * float(qv) - ml;
        }
    } else {
        const uint8_t* b = w_raw + (size_t(tok) * size_t(NB) + size_t(g)) * 34u;
        const float d = f16(u16(b, 0));
        for (int l = 0; l < 32; ++l) w[l] = d * float(int8_t(b[2 + l]));
    }
}

float exact_head_dot(const uint8_t* head, uint32_t head_type, int64_t tok, const void* hq_row) {
    const int n_in = 2304;
    float acc = 0.0f;
    const size_t rb = row_bytes(int(head_type), n_in);
    const uint8_t* row = head + size_t(tok) * rb;
    for (int i = 0; i < n_in; ++i) acc += dequant_at(row, int(head_type), n_in, i) * q8_1_value(hq_row, i);
    return acc;
}

void embed_one(const uint8_t* tok_embd, uint32_t tok_type, int64_t tok, int n_embd, float* out) {
    const size_t rb = row_bytes(int(tok_type), n_embd);
    if (rb == 0 && tok_type != 0u) {
        for (int i = 0; i < n_embd; ++i) out[i] = 0.0f;
        return;
    }
    const uint8_t* row = tok_embd + size_t(tok) * (tok_type == 0u ? size_t(n_embd) * 4u : rb);
    for (int i = 0; i < n_embd; ++i) out[i] = dequant_at(row, int(tok_type), n_embd, i);
}
}  // namespace

bool ds_screens(int n_embd, int rank) { return n_embd == 2304 && rank == 256; }
size_t ds_screen_bytes(int n_in, int64_t n_rows) { return scr_bytes(n_rows, n_in); }
int64_t ds_screen_rows(int64_t n_rows) { return scr_tiles(n_rows) * 32; }
size_t ds_screen_scratch_bytes(int64_t n_rows) { return size_t(scr_tiles(n_rows)) * size_t(kScrPer + 1) * 2u * sizeof(float); }

void ds_screen_pack(const void* wv, int n_in, int64_t n_rows, void* copy, void*, uint32_t type, const int32_t* shortlist) {
    if (n_in != 2304 && n_in != 256) throw std::logic_error("ds_screen_pack: rows of 2,304 or 256");
    if (type != 8u && type != 12u && type != 13u) throw std::logic_error("ds_screen_pack: Q8_0, Q4_K or Q5_K");
    sync();
    std::memset(copy, 0, scr_bytes(n_rows, n_in));
    const int64_t tiles = scr_tiles(n_rows), NB = n_in / 32, kNw4 = scr_nw4(n_in);
    uint16_t* sc = scr_scales(copy, n_rows, n_in);
    auto* wq = static_cast<uint32_t*>(copy);
    const uint8_t* w_raw = static_cast<const uint8_t*>(wv);
    for (int64_t row = 0; row < tiles * 32; ++row) {
        const int64_t slot = scr_token(row, tiles);
        if (slot >= n_rows) continue;
        const int64_t tok = shortlist ? int64_t(shortlist[slot]) : slot;
        for (int g = 0; g < int(NB); ++g) {
            float w[32];
            dequant_head_group(w_raw, type, n_in, tok, g, w);
            float sh;
            const uint16_t hs = scr_fit(w, sh);
            const int64_t tile = row >> 5;
            const int lane = int(row & 31), w4 = g / 2, h = g & 1;
            uint32_t words[2] = {0u, 0u};
            for (int c = 0; c < 2; ++c)
                for (int ii = 0; ii < 4; ++ii)
                    for (int bb = 0; bb < 4; ++bb)
                        words[c] |= uint32_t(scr_level(w[c * 16 + 4 * ii + bb], sh)) << (8 * bb + 2 * ii);
            uint32_t* wd = wq + ((size_t(tile) * size_t(kNw4) + size_t(w4)) * 32u + size_t(lane)) * 4u + size_t(2 * h);
            wd[0] = words[0];
            wd[1] = words[1];
            sc[((size_t(tile) * size_t(kNw4) + size_t(w4)) * 32u + size_t(lane)) * 2u + size_t(h)] = hs;
        }
    }
}

void ds_screen_order(const float* by_token, int64_t n_rows, float* by_row, void*) {
    sync();
    const int64_t n = ds_screen_rows(n_rows), tiles = scr_tiles(n_rows);
    for (int64_t r = 0; r < n; ++r) {
        const int64_t tok = scr_token(r, tiles);
        by_row[r] = tok < n_rows ? by_token[tok] : 0.0f;
    }
}

void ds_head_base(const DsScreen& hs, const void* hq, int rows, float* approx, void*) {
    if (rows < 1 || rows > kDsDraftsMax) throw std::logic_error("ds_head_base: 1 to 7 rows");
    sync();
    constexpr int N_IN = 2304, NB = N_IN / 32, kNw4 = N_IN / 64;
    const int64_t n_tiles = scr_tiles(hs.n_rows), n_pad = ds_screen_rows(hs.n_rows);
    const auto* wq = static_cast<const uint32_t*>(hs.head_sc);
    const uint16_t* sc = scr_scales(const_cast<void*>(hs.head_sc), hs.n_rows, N_IN);
    const auto* x = static_cast<const uint8_t*>(hq);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* xr = x + size_t(r) * size_t(NB) * 36u;
        for (int64_t tile = 0; tile < n_tiles; ++tile) {
            for (int lane = 0; lane < 32; ++lane) {
                float acc = 0.0f;
                for (int g = 0; g < NB; ++g) {
                    const int w4 = g / 2, hh = g & 1;
                    const uint32_t* ww = wq + ((size_t(tile) * size_t(kNw4) + size_t(w4)) * 32u + size_t(lane)) * 4u;
                    const uint8_t* blk = xr + size_t(g) * 36u;
                    const float d8 = f16(u16(blk, 0));
                    int sumi = 0, codesum = 0;
                    for (int i = 0; i < 32; ++i) {
                        const int c = i / 16, within = i % 16, ii = within / 4, bb = within % 4;
                        const int level = int((ww[hh * 2 + c] >> (8 * bb + 2 * ii)) & 3u);
                        const int xv = int(int8_t(blk[4 + i]));
                        sumi += level * xv;
                        codesum += xv;
                    }
                    const float sg =
                        f16(sc[((size_t(tile) * size_t(kNw4) + size_t(w4)) * 32u + size_t(lane)) * 2u + size_t(hh)]);
                    acc += sg * (d8 * float(sumi) - 1.5f * (d8 * float(codesum)));
                }
                approx[size_t(r) * size_t(n_pad) + size_t(tile * 32 + lane)] = acc;
            }
        }
    }
}

void ds_rope(float* x, int heads, int rows, const float* w, float eps, float theta, const DsPos& p, uint16_t* cache,
             int64_t cap, const float* v, uint16_t* vcache, void*, long long* tags) {
    if (rows <= 0) return;
    sync();
    for (int t = 0; t < rows; ++t) {
        const long long pos = ds_pos(p, t);
        for (int hh = 0; hh < heads; ++hh) {
            float* row = x + (size_t(t) * size_t(heads) + size_t(hh)) * size_t(kDsHead);
            norm_rotate(row, w, eps, theta, pos);
            if (!cache) continue;
            const size_t cell = size_t(pos % cap) * size_t(heads) * size_t(kDsHead) + size_t(hh) * size_t(kDsHead);
            for (int i = 0; i < kDsHead; ++i) cache[cell + size_t(i)] = f16_bits(row[i]);
            if (v) {
                const float* vr = v + (size_t(t) * size_t(heads) + size_t(hh)) * size_t(kDsHead);
                for (int i = 0; i < kDsHead; ++i) vcache[cell + size_t(i)] = f16_bits(vr[i]);
            }
            if (tags && hh == 0) tags[pos % cap] = pos;
        }
    }
}

void ds_rope_qkv(float* q, float* k, const float* v, int heads, int kv_heads, int rows, const float* qw, const float* kw,
                 float eps, float theta, const DsPos& p, uint16_t* kcache, uint16_t* vcache, int64_t cap, long long* tags,
                 void*) {
    if (rows <= 0) return;
    sync();
    for (int t = 0; t < rows; ++t) {
        const long long pos = ds_pos(p, t);
        for (int hh = 0; hh < heads; ++hh)
            norm_rotate(q + (size_t(t) * size_t(heads) + size_t(hh)) * size_t(kDsHead), qw, eps, theta, pos);
        for (int hh = 0; hh < kv_heads; ++hh) {
            float* row = k + (size_t(t) * size_t(kv_heads) + size_t(hh)) * size_t(kDsHead);
            norm_rotate(row, kw, eps, theta, pos);
            const size_t cell = size_t(pos % cap) * size_t(kv_heads) * size_t(kDsHead) + size_t(hh) * size_t(kDsHead);
            for (int i = 0; i < kDsHead; ++i) kcache[cell + size_t(i)] = f16_bits(row[i]);
            if (v) {
                const float* vr = v + (size_t(t) * size_t(kv_heads) + size_t(hh)) * size_t(kDsHead);
                for (int i = 0; i < kDsHead; ++i) vcache[cell + size_t(i)] = f16_bits(vr[i]);
            }
            if (tags && hh == 0) tags[pos % cap] = pos;
        }
    }
}

size_t ds_attend_floats(int kv_heads) { return size_t(kv_heads) * size_t(kDsSplits) * size_t(kDsRows) * size_t(kDsPart); }

void ds_attend(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, int64_t cap,
               const DsPos& p, int window, int rows, int heads, int kv_heads, float scale, float*, float* out, void*,
               void* q8) {
    const int grp = heads / kv_heads, R = rows * grp;
    if (heads % kv_heads || R < 1 || R > kDsRows)
        throw std::logic_error("ds_attend: more query rows a kv head than it holds");
    sync();
    long long lo, nk;
    ds_span(p, rows, window, lo, nk);
    for (int t = 0; t < rows; ++t) {
        for (int hh = 0; hh < heads; ++hh) {
            const int g = hh / grp;
            const float* qr = q + (size_t(t) * size_t(heads) + size_t(hh)) * size_t(kDsHead);
            float m = -kInf, l = 0.0f, acc[kDsHead];
            for (int d = 0; d < kDsHead; ++d) acc[d] = 0.0f;
            for (long long j = 0; j < nk; ++j) {
                const long long au = lo + j;
                const long long cell = au % cap;
                if (tags && tags[cell] != au) continue;
                const uint16_t* kh = keys + size_t(cell) * size_t(kv_heads) * size_t(kDsHead) + size_t(g) * size_t(kDsHead);
                const uint16_t* vh = vals + size_t(cell) * size_t(kv_heads) * size_t(kDsHead) + size_t(g) * size_t(kDsHead);
                float dot = 0.0f;
                for (int d = 0; d < kDsHead; ++d) dot += qr[d] * scale * f16(kh[d]);
                const float mn = std::max(m, dot);
                const float corr = m == -kInf ? 0.0f : std::exp(m - mn);
                const float w = std::exp(dot - mn);
                l = l * corr + w;
                for (int d = 0; d < kDsHead; ++d) acc[d] = acc[d] * corr + w * f16(vh[d]);
                m = mn;
            }
            float* dst = out + (size_t(t) * size_t(heads) + size_t(hh)) * size_t(kDsHead);
            for (int d = 0; d < kDsHead; ++d) dst[d] = l > 0.0f ? acc[d] / l : 0.0f;
            if (q8)
                quantize_q8_1_row(dst, static_cast<uint8_t*>(q8) + (size_t(t) * size_t(heads) + size_t(hh)) * size_t(kDsHead / 32) * 36u,
                                 kDsHead);
        }
    }
}

void ds_swiglu(float* g, const float* u, size_t n, void*) {
    sync();
    for (size_t i = 0; i < n; ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
}

void ds2_cat(const float* tap, size_t stride, int n, int rows, float* out, void*) {
    if (rows <= 0) return;
    sync();
    for (int t = 0; t < rows; ++t)
        for (int k = 0; k < 4; ++k)
            for (int i = 0; i < n; ++i) out[(size_t(t) * 4u + size_t(k)) * size_t(n) + size_t(i)] =
                tap[size_t(k) * stride + size_t(t) * size_t(n) + size_t(i)];
}

void ds2_block_in(float* x, const float* mask, int n, int rows, void*) {
    sync();
    for (int t = 1; t < rows; ++t)
        for (int i = 0; i < n; ++i) x[size_t(t) * size_t(n) + size_t(i)] = mask[i];
}

void ds2_conv(const float* hidden, const float* dyn, int dyn_row, const float* base, int side, int taps, int group, int n,
              int rows, const float* acc, float* out, void*) {
    sync();
    const int gs = n / group;
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < n; ++c) {
            const int g = c / group;
            float sum = acc ? acc[size_t(t) * size_t(n) + size_t(c)] : 0.0f;
            for (int j = 0; j < taps && j <= t; ++j) {
                const float w = base[(size_t(side) * size_t(taps) + size_t(j)) * size_t(n) + size_t(c)] +
                                dyn[size_t(t) * size_t(dyn_row) + size_t(side * taps + j) * size_t(gs) + size_t(g)];
                sum = std::fma(w, hidden[size_t(t - j) * size_t(n) + size_t(c)], sum);
            }
            out[size_t(t) * size_t(n) + size_t(c)] = sum;
        }
    }
}

void ds2_topk(const float* logits, size_t stride, int n_valid, int rows, int32_t* idx, float* val, int32_t* pidx,
              float* pval, void*) {
    sync();
    const int chunk = (n_valid + kDs2TopKSplits - 1) / kDs2TopKSplits;
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < kDs2TopKSplits; ++s) {
            const int lo = std::min(s * chunk, n_valid), hi = std::min(lo + chunk, n_valid);
            const size_t slot = (size_t(r) * size_t(kDs2TopKSplits) + size_t(s)) * size_t(kD2TopK);
            top16_range(logits + size_t(r) * stride, lo, hi, pidx + slot, pval + slot);
        }
        merge_top16(pidx + size_t(r) * size_t(kDs2TopKSplits) * size_t(kD2TopK),
                    pval + size_t(r) * size_t(kDs2TopKSplits) * size_t(kD2TopK), kDs2TopKSplits * kD2TopK,
                    idx + size_t(r) * size_t(kD2TopK), val + size_t(r) * size_t(kD2TopK));
    }
}

void ds2_screen_topk(const float* approx, int64_t n_pad, int64_t n_tok, int rows, const void* hq, const void* head_v,
                     int32_t* idx, float* val, int32_t* pidx, float* pval, void*, uint32_t head_type,
                     const int32_t* shortlist) {
    if (rows < 1 || rows > kDsDraftsMax) throw std::logic_error("ds2_screen_topk: 1 to 7 rows");
    if (head_type != 8u && head_type != 12u && head_type != 13u)
        throw std::logic_error("ds2_screen_topk: Q8_0, Q4_K or Q5_K");
    sync();
    const int64_t tiles = scr_tiles(n_tok);
    const int ntok = int(n_tok);
    const int N = kDs2TopKSplits * kD2TopK;
    const int chunk = (int(n_pad) + kDs2TopKSplits - 1) / kDs2TopKSplits;
    const auto* hqb = static_cast<const uint8_t*>(hq);
    const auto* head = static_cast<const uint8_t*>(head_v);
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < kDs2TopKSplits; ++s) {
            const int lo = std::min(s * chunk, int(n_pad)), hi = std::min(lo + chunk, int(n_pad));
            const size_t slot = (size_t(r) * size_t(kDs2TopKSplits) + size_t(s)) * size_t(kD2TopK);
            top16_range(approx + size_t(r) * size_t(n_pad), lo, hi, pidx + slot, pval + slot);
        }
        float cv[kDs2TopKSplits * kD2TopK];
        int ct[kDs2TopKSplits * kD2TopK];
        char used[kDs2TopKSplits * kD2TopK];
        for (int k = 0; k < N; ++k) {
            const int row = pidx[size_t(r) * size_t(N) + size_t(k)];
            const float v = pval[size_t(r) * size_t(N) + size_t(k)];
            const int64_t slot = row == 0x7fffffff ? -1 : scr_token(row, tiles);
            const bool ok = slot >= 0 && slot < ntok;
            cv[k] = ok ? v : -kInf;
            ct[k] = ok ? (shortlist ? shortlist[slot] : int(slot)) : -1;
            used[k] = 0;
        }
        int cand[kD2Cand];
        float ev[kD2Cand];
        char taken[kD2Cand];
        for (int round = 0; round < kD2Cand; ++round) {
            float bv = -kInf;
            int bk = -1;
            for (int k = 0; k < N; ++k) {
                if (used[k] || ct[k] < 0) continue;
                if (bk < 0 || cv[k] > bv || (cv[k] == bv && k < bk)) {
                    bv = cv[k];
                    bk = k;
                }
            }
            cand[round] = bk >= 0 ? ct[bk] : -1;
            if (bk >= 0) used[bk] = 1;
            taken[round] = 0;
        }
        const uint8_t* xq = hqb + size_t(r) * size_t(2304 / 32) * 36u;
        for (int c = 0; c < kD2Cand; ++c) {
            ev[c] = cand[c] >= 0 ? exact_head_dot(head, head_type, cand[c], xq) : -kInf;
        }
        for (int round = 0; round < kD2TopK; ++round) {
            float bv = -kInf;
            int bt = 0x7fffffff, bc = -1;
            for (int c = 0; c < kD2Cand; ++c) {
                if (taken[c] || cand[c] < 0) continue;
                if (bc < 0 || ev[c] > bv || (ev[c] == bv && cand[c] < bt)) {
                    bv = ev[c];
                    bt = cand[c];
                    bc = c;
                }
            }
            idx[size_t(r) * size_t(kD2TopK) + size_t(round)] = bc >= 0 ? bt : 0x7fffffff;
            val[size_t(r) * size_t(kD2TopK) + size_t(round)] = bv;
            if (bc >= 0) taken[bc] = 1;
        }
    }
}

void ds2_select(const int32_t* idx, const float* val, const float* gate, int rank, const uint16_t* prev_cb,
                const uint16_t* succ_cb, int steps, const long long* anchor, float cap, int n_tok, Likeliest* out,
                void*) {
    if (rank > kD2MaxRank) throw std::logic_error("ds2_select: the selector's rank is more than it holds");
    sync();
    int prev = int(*anchor);
    std::vector<float> pred(static_cast<size_t>(rank));
    for (int s = 0; s < steps; ++s) {
        for (int r = 0; r < rank; ++r) pred[size_t(r)] = bf16(prev_cb[size_t(prev) * size_t(rank) + size_t(r)]) * gate[size_t(s) * size_t(rank) + size_t(r)];
        float score[kD2TopK];
        for (int k = 0; k < kD2TopK; ++k) {
            const int cand = idx[s * kD2TopK + k];
            const bool real = cand >= 0 && cand < n_tok;
            float dot = 0.0f;
            if (real)
                for (int r = 0; r < rank; ++r)
                    dot = std::fma(pred[size_t(r)], bf16(succ_cb[size_t(cand) * size_t(rank) + size_t(r)]), dot);
            const float x = val[s * kD2TopK + k] + dot;
            score[k] = !real ? -kInf : cap > 0.0f ? cap * std::tanh(x / cap) : x;
        }
        int best = 0;
        for (int k = 1; k < kD2TopK; ++k)
            if (score[k] > score[best] || (score[k] == score[best] && idx[s * kD2TopK + k] < idx[s * kD2TopK + best]))
                best = k;
        if (!(score[best] > -kInf)) {
            out[s].token = prev;
            out[s].prob = 0.0f;
        } else {
            float z = 0.0f;
            for (int k = 0; k < kD2TopK; ++k) z += std::exp(score[k] - score[best]);
            out[s].token = idx[s * kD2TopK + best];
            out[s].prob = 1.0f / z;
            prev = out[s].token;
        }
    }
}

void ds_accept_embed(const Likeliest* picks, const int32_t* win_tok, int t, int64_t pos0, int max_rows, long long* ds_at,
                     const void* tok_embd_v, uint32_t tok_type, int n_embd, int n_vocab, float* out_y, void*) {
    sync();
    int right = 0;
    while (right < t - 1 && picks[right].token == win_tok[right + 1]) ++right;
    int a = picks[right].token;
    if (a < 0 || a >= n_vocab) a = 0;
    const long long next_pos = pos0 + right + 1;
    for (int j = 0; j < max_rows; ++j) ds_at[2 * j] = next_pos + j;
    ds_at[2 * max_rows] = a;
    embed_one(static_cast<const uint8_t*>(tok_embd_v), tok_type, a, n_embd, out_y);
}

}  // namespace strata::poly
