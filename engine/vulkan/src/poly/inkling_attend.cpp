// Inkling 2 attention-side kernels on Vulkan UMA.  Host math matches the SYCL kernels.
#include "uma.hpp"

#include "poly/inkling2_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
namespace {
using namespace strata::vk::uma;

constexpr float kInf = std::numeric_limits<float>::infinity();

[[noreturn]] void no_cache(const char* what) {
    throw std::invalid_argument(std::string(what) + ": only an fp16 attention cache on Vulkan (no --kv fp8, q8_0 or q4_0 yet)");
}

float conv_value(const float* x, const float* state, const float* w, const float* dyn, int channels, int heads, int taps,
                 int t, int c, float norm) {
    float past[8];
    for (int k = 0; k < taps; ++k) {
        const int u = t - k;
        past[k] = u >= 0 ? x[size_t(u) * size_t(channels) + size_t(c)]
                         : state[size_t(taps - 1 + u) * size_t(channels) + size_t(c)];
    }
    float acc = 0.0f;
    for (int j = 0; j < taps; ++j) acc += past[taps - 1 - j] * w[size_t(c) * size_t(taps) + size_t(j)];
    if (dyn) {
        const int head = c / (channels / heads);
        const float* d = dyn + (size_t(t) * size_t(heads) + size_t(head)) * size_t(taps);
        for (int lag = 0; lag < taps; ++lag) acc += past[lag] * d[lag];
    }
    return (past[0] + acc) * norm;
}

void conv_state_at(const float* x, float* state, int channels, int taps, int rows, int c) {
    const int keep = taps - 1;
    float tmp[8];
    for (int k = 0; k < keep; ++k) {
        const int u = rows - keep + k;
        tmp[k] = u >= 0 ? x[size_t(u) * size_t(channels) + size_t(c)]
                        : state[size_t(keep + u) * size_t(channels) + size_t(c)];
    }
    for (int k = 0; k < keep; ++k) state[size_t(k) * size_t(channels) + size_t(c)] = tmp[k];
}

void conv_state_into(const float* x, const float* state, float* out, int channels, int taps, int rows, int c) {
    const int keep = taps - 1;
    for (int k = 0; k < keep; ++k) {
        const int u = rows - keep + k;
        out[size_t(k) * size_t(channels) + size_t(c)] =
            u >= 0 ? x[size_t(u) * size_t(channels) + size_t(c)]
                   : state[size_t(keep + u) * size_t(channels) + size_t(c)];
    }
}

int ffs1(unsigned b) {
    int n = 1;
    while (b && (b & 1u) == 0u) {
        b >>= 1;
        ++n;
    }
    return n;
}

void clip_head(float* v, const float* sc, float thr, int dim, float alpha, float floor_, long long p) {
    float ss = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float y = sc ? v[i] * sc[i] : v[i];
        ss += y * y;
    }
    float f = std::min(thr / (std::sqrt(ss) + 1e-6f), 1.0f);
    if (alpha > 0.0f) f *= 1.0f + alpha * std::log(std::max(1.0f, float(p + 1) / floor_));
    for (int i = 0; i < dim; ++i) v[i] = (sc ? v[i] * sc[i] : v[i]) * f;
}

void rms_head(float* v, int dim, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < dim; ++i) ss += v[i] * v[i];
    const float f = 1.0f / std::sqrt(ss / float(dim) + eps);
    for (int i = 0; i < dim; ++i) v[i] *= f;
}

float conv_norm(const float* dyn, int taps) { return 1.0f / std::sqrt(float((dyn ? 2 : 1) * taps + 1)); }

void qkv_check(const InkQkv& a, const char* what) {
    if (a.dim > 128 || a.n_rel > 128 || a.taps < 2 || a.taps > 8 || a.n_kv < 1)
        throw std::invalid_argument(std::string(what) + ": heads of up to 128 values, 2 to 8 taps");
    if (a.kv8 || a.kvq8 || a.kvq4) no_cache(what);
}

void qkv_one(const InkQkv& a, long long p) {
    const float kn = conv_norm(a.kdyn, a.taps), vn = conv_norm(a.vdyn, a.taps);
    const int channels = a.n_kv * a.dim;
    for (int h = 0; h < a.n_head; ++h)
        clip_head(a.q + size_t(h) * size_t(a.dim), a.q_scale ? a.q_scale + size_t(h) * size_t(a.dim) : nullptr, a.qk_thr,
                  a.dim, a.alpha, a.floor, p);
    for (int h = 0; h < a.n_kv; ++h) {
        for (int i = 0; i < a.dim; ++i) {
            const int c = h * a.dim + i;
            a.k[c] = conv_value(a.kraw, a.kstate, a.kw, a.kdyn, channels, a.n_kv, a.taps, 0, c, kn);
            a.v[c] = conv_value(a.vraw, a.vstate, a.vw, a.vdyn, channels, a.n_kv, a.taps, 0, c, vn);
        }
        clip_head(a.k + size_t(h) * size_t(a.dim), nullptr, a.qk_thr, a.dim, 0.0f, 1.0f, p);
        rms_head(a.v + size_t(h) * size_t(a.dim), a.dim, a.eps);
        const long long row = a.ring > 0 ? p % a.ring : p;
        for (int i = 0; i < a.dim; ++i) {
            a.keys[size_t(row) * size_t(channels) + size_t(h) * size_t(a.dim) + size_t(i)] =
                f16_bits(a.k[h * a.dim + i]);
            a.vals[size_t(row) * size_t(channels) + size_t(h) * size_t(a.dim) + size_t(i)] =
                f16_bits(a.v[h * a.dim + i]);
        }
    }
    for (int c = 0; c < channels; ++c) {
        conv_state_at(a.kraw, a.kstate, channels, a.taps, 1, c);
        conv_state_at(a.vraw, a.vstate, channels, a.taps, 1, c);
    }
    for (int h = 0; h < a.n_head; ++h)
        clip_head(a.r + size_t(h) * size_t(a.n_rel), a.r_scale ? a.r_scale + size_t(h) * size_t(a.n_rel) : nullptr,
                  a.rel_thr, a.n_rel, a.alpha, a.floor, p);
}

long long pos_of(const InkAttn& a, int t) { return a.at ? a.at[2 * t] : a.pos + t; }
long long lo_of(const InkAttn& a, long long p) {
    return a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
}

void attend_token(const InkAttn& a, const uint16_t* keys, const uint16_t* vals, int t) {
    const long long p = pos_of(a, t);
    const long long lo = lo_of(a, p);
    const int nk = int(p - lo + 1);
    const int per = a.n_head / a.n_kv;
    std::vector<float> scores(static_cast<size_t>(nk));
    for (int h = 0; h < a.n_head; ++h) {
        const int g = h / per;
        const float* q = a.q + (size_t(t) * size_t(a.n_head) + size_t(h)) * size_t(a.dim);
        const float* r = a.r + (size_t(t) * size_t(a.n_head) + size_t(h)) * size_t(a.n_rel);
        const float sink = a.sink[size_t(t) * size_t(a.n_head) + size_t(h)];
        float mx = 0.0f;
        for (int j = 0; j < nk; ++j) {
            const long long key_pos = lo + j;
            const long long row = a.ring > 0 ? key_pos % a.ring : key_pos;
            const uint16_t* kh = keys + (size_t(row) * size_t(a.n_kv) + size_t(g)) * size_t(a.dim);
            float d = 0.0f;
            for (int i = 0; i < a.dim; ++i) d += q[i] * a.scale * f16(kh[i]);
            const long long dist = p - key_pos;
            if (dist < a.extent) {
                const float* tb = a.rel_bias + size_t(dist) * size_t(a.n_rel);
                for (int i = 0; i < a.n_rel; ++i) d += r[i] * tb[i];
            }
            scores[size_t(j)] = d - sink;
            mx = std::max(mx, scores[size_t(j)]);
        }
        mx = std::max(mx, 0.0f);
        float sum = 0.0f;
        for (int j = 0; j < nk; ++j) {
            scores[size_t(j)] = std::exp(scores[size_t(j)] - mx);
            sum += scores[size_t(j)];
        }
        const float inv = 1.0f / (sum + std::exp(-mx));
        float* out = a.out + (size_t(t) * size_t(a.n_head) + size_t(h)) * size_t(a.dim);
        for (int i = 0; i < a.dim; ++i) {
            float acc = 0.0f;
            for (int j = 0; j < nk; ++j) {
                const long long key_pos = lo + j;
                const long long row = a.ring > 0 ? key_pos % a.ring : key_pos;
                const uint16_t* vh = vals + (size_t(row) * size_t(a.n_kv) + size_t(g)) * size_t(a.dim);
                acc += scores[size_t(j)] * f16(vh[i]);
            }
            float v = acc * inv;
            if (a.gate) v *= sigmoid(a.gate[(size_t(t) * size_t(a.n_head) + size_t(h)) * size_t(a.dim) + size_t(i)]);
            out[i] = v;
        }
        if (a.q8 && a.rows == 1)
            quantize_q8_1_row(out, static_cast<uint8_t*>(a.q8) + size_t(h) * size_t(a.dim / 32) * 36u, a.dim);
    }
}

void attend(const InkAttn& a, const InkAttnRows* rows) {
    if (a.rows <= 0) return;
    if (a.n_kv < 1 || a.n_head % a.n_kv != 0 || a.n_head / a.n_kv > 4 || (a.dim != 64 && a.dim != 128) || a.n_rel < 1 ||
        a.n_rel > 32)
        throw std::invalid_argument("ink_attend: heads of 64 or 128 values, up to 4 on a key head, up to 32 relative values");
    if (a.kv8 || a.kvq8 || a.kvq4) no_cache("ink_attend");
    if (a.at && a.room < 1) throw std::invalid_argument("ink_attend: positions on the card need the rows to size for");
    const int64_t last = a.at ? a.room : a.pos + a.rows;
    const int nk_max = int(a.window > 0 ? std::min<int64_t>(a.window, last) : last);
    const size_t per = ink_attend_floats(a.n_head, a.n_kv, a.dim, nk_max);
    if (a.score_n < per) throw std::logic_error("ink_attend: the scores of one token do not fit the scratch");
    sync();
    for (int t = 0; t < a.rows; ++t) {
        const uint16_t* keys = rows ? rows->keys[t] : a.keys;
        const uint16_t* vals = rows ? rows->vals[t] : a.vals;
        attend_token(a, keys, vals, t);
    }
}
}  // namespace

void ink_qkv(const InkQkv& a, void*) {
    qkv_check(a, "ink_qkv");
    sync();
    qkv_one(a, a.at ? a.at[0] : a.pos);
}

void ink_qkv_rows(const InkQkv& a, const InkQkvRows& r, int rows, void*) {
    qkv_check(a, "ink_qkv_rows");
    if (rows < 1 || rows > kInkRows || !a.at)
        throw std::invalid_argument("ink_qkv_rows: 1 to kInkRows tokens, positions on the card");
    sync();
    const size_t kv = size_t(a.n_kv) * size_t(a.dim), dyn = size_t(a.taps) * size_t(a.n_kv);
    for (int t = 0; t < rows; ++t) {
        InkQkv b = a;
        b.q += size_t(t) * size_t(b.n_head) * size_t(b.dim);
        b.r += size_t(t) * size_t(b.n_head) * size_t(b.n_rel);
        b.kraw += size_t(t) * kv;
        b.vraw += size_t(t) * kv;
        if (b.kdyn) b.kdyn += size_t(t) * dyn;
        if (b.vdyn) b.vdyn += size_t(t) * dyn;
        b.k += size_t(t) * kv;
        b.v += size_t(t) * kv;
        b.kstate = r.kstate[t];
        b.vstate = r.vstate[t];
        b.keys = r.keys[t];
        b.vals = r.vals[t];
        b.at = a.at + 2 * t;
        qkv_one(b, b.at[0]);
    }
}

void ink_qkv_win(const InkQkv& a, int rows, float* ksnap, float* vsnap, size_t snap_stride, unsigned snap_bits, void*) {
    if (a.dim > 128 || a.n_rel > 128 || a.taps < 2 || a.taps > 8 || a.n_kv < 1 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_qkv_win: heads of up to 128 values, 2 to 8 taps, 1 to 8 rows");
    if (a.kv8 || a.kvq8 || a.kvq4) no_cache("ink_qkv_win");
    sync();
    const float kn = conv_norm(a.kdyn, a.taps), vn = conv_norm(a.vdyn, a.taps);
    const int channels = a.n_kv * a.dim;
    for (int t = 0; t < rows; ++t) {
        const long long p = a.at ? a.at[2 * t] : a.pos + t;
        for (int h = 0; h < a.n_head; ++h)
            clip_head(a.q + (size_t(t) * size_t(a.n_head) + size_t(h)) * size_t(a.dim),
                      a.q_scale ? a.q_scale + size_t(h) * size_t(a.dim) : nullptr, a.qk_thr, a.dim, a.alpha, a.floor, p);
    }
    for (int h = 0; h < a.n_kv; ++h) {
        for (int t = 0; t < rows; ++t) {
            for (int i = 0; i < a.dim; ++i) {
                const int c = h * a.dim + i;
                a.k[size_t(t) * size_t(channels) + size_t(c)] =
                    conv_value(a.kraw, a.kstate, a.kw, a.kdyn, channels, a.n_kv, a.taps, t, c, kn);
                a.v[size_t(t) * size_t(channels) + size_t(c)] =
                    conv_value(a.vraw, a.vstate, a.vw, a.vdyn, channels, a.n_kv, a.taps, t, c, vn);
            }
            float* kh = a.k + (size_t(t) * size_t(a.n_kv) + size_t(h)) * size_t(a.dim);
            float* vh = a.v + (size_t(t) * size_t(a.n_kv) + size_t(h)) * size_t(a.dim);
            const long long pt = a.at ? a.at[2 * t] : a.pos + t;
            clip_head(kh, nullptr, a.qk_thr, a.dim, 0.0f, 1.0f, pt);
            rms_head(vh, a.dim, a.eps);
            long long cell = (a.at ? a.at[0] : a.pos) + t;
            if (a.ring > 0) cell %= a.ring;
            for (int i = 0; i < a.dim; ++i) {
                a.keys[size_t(cell) * size_t(channels) + size_t(h) * size_t(a.dim) + size_t(i)] = f16_bits(kh[i]);
                a.vals[size_t(cell) * size_t(channels) + size_t(h) * size_t(a.dim) + size_t(i)] = f16_bits(vh[i]);
            }
        }
        for (int i = 0; i < a.dim; ++i) {
            const int c = h * a.dim + i;
            if (ksnap && snap_bits) {
                int k = 0;
                for (unsigned sb = snap_bits; sb; sb &= sb - 1, ++k)
                    conv_state_into(a.kraw, a.kstate, ksnap + size_t(k) * snap_stride, channels, a.taps, ffs1(sb), c);
            }
            if (vsnap && snap_bits) {
                int k = 0;
                for (unsigned sb = snap_bits; sb; sb &= sb - 1, ++k)
                    conv_state_into(a.vraw, a.vstate, vsnap + size_t(k) * snap_stride, channels, a.taps, ffs1(sb), c);
            }
            conv_state_at(a.kraw, a.kstate, channels, a.taps, rows, c);
            conv_state_at(a.vraw, a.vstate, channels, a.taps, rows, c);
        }
    }
    for (int t = 0; t < rows; ++t) {
        const long long p = a.at ? a.at[2 * t] : a.pos + t;
        for (int h = 0; h < a.n_head; ++h)
            clip_head(a.r + (size_t(t) * size_t(a.n_head) + size_t(h)) * size_t(a.n_rel),
                      a.r_scale ? a.r_scale + size_t(h) * size_t(a.n_rel) : nullptr, a.rel_thr, a.n_rel, a.alpha, a.floor,
                      p);
    }
}

void ink_clip(float* x, const float* scale, float thr, int dim, int heads, int rows, int64_t pos, float alpha,
              float floor, void*, const long long* at) {
    if (rows <= 0) return;
    sync();
    for (int row = 0; row < rows; ++row) {
        const long long p = at ? at[2 * row] : pos + row;
        for (int h = 0; h < heads; ++h)
            clip_head(x + (size_t(row) * size_t(heads) + size_t(h)) * size_t(dim),
                      scale ? scale + size_t(h) * size_t(dim) : nullptr, thr, dim, alpha, floor, p);
    }
}

void ink_clips(const InkClips& c, void*) {
    if (c.rows <= 0) return;
    if (c.kv8 || c.kvq8 || c.kvq4) no_cache("ink_clips");
    sync();
    for (int j = 0; j < 4; ++j) {
        if (c.heads[j] <= 0) continue;
        if (c.dim[j] > 128) throw std::invalid_argument("ink_clips: heads of up to 128");
        for (int row = 0; row < c.rows; ++row) {
            const long long p = c.at ? c.at[2 * row] : c.pos + row;
            for (int h = 0; h < c.heads[j]; ++h) {
                float* v = c.x[j] + (size_t(row) * size_t(c.heads[j]) + size_t(h)) * size_t(c.dim[j]);
                if (c.rms[j]) rms_head(v, c.dim[j], c.eps);
                else
                    clip_head(v, c.scale[j] ? c.scale[j] + size_t(h) * size_t(c.dim[j]) : nullptr, c.thr[j], c.dim[j],
                              c.alpha[j], c.floor[j], p);
                if (!c.cache[j]) continue;
                long long cell = (c.at ? c.at[0] : c.pos) + row;
                if (c.ring > 0) cell %= c.ring;
                uint16_t* to = c.cache[j] + size_t(cell) * size_t(c.heads[j]) * size_t(c.dim[j]) + size_t(h) * size_t(c.dim[j]);
                for (int i = 0; i < c.dim[j]; ++i) to[i] = f16_bits(v[i]);
            }
        }
    }
}

void ink_head_rms(float* x, int dim, int heads, int rows, float eps, void*) {
    if (rows <= 0) return;
    sync();
    for (int i = 0; i < rows * heads; ++i) rms_head(x + size_t(i) * size_t(dim), dim, eps);
}

void ink_store_ring(const float* x, uint16_t* cache, int n, int64_t pos, int rows, int ring, void*) {
    if (rows <= 0) return;
    sync();
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < n; ++i) cache[size_t((pos + t) % ring) * size_t(n) + size_t(i)] = f16_bits(x[size_t(t) * size_t(n) + size_t(i)]);
}

int value_warps(int n_head, int n_kv, int dim) {
    constexpr size_t kValueShared = size_t(48) << 10;
    const int per = n_kv > 0 ? n_head / n_kv : 1;
    return int(std::min<size_t>(32, kValueShared / (size_t(per) * size_t(dim) * sizeof(float))));
}

size_t ink_attend_floats(int n_head, int n_kv, int dim, int64_t keys) {
    const int64_t block = int64_t(value_warps(n_head, n_kv, dim)) * 8;
    return size_t(n_head) * (size_t(keys) + 1 + size_t((keys + block - 1) / block) * size_t(dim));
}

int ink_attend_parts(int n_head, int n_kv, int dim, int window, int64_t last) {
    const int nk_max = int(window > 0 ? std::min<int64_t>(window, last) : last);
    const int warps = value_warps(n_head, n_kv, dim);
    return (nk_max + warps * 8 - 1) / (warps * 8);
}

void ink_attend(const InkAttn& a, void*) { attend(a, nullptr); }

void ink_attend_rows(const InkAttn& a, const InkAttnRows& c, void*) {
    if (a.rows > kInkRows || !a.at || a.q8)
        throw std::invalid_argument("ink_attend_rows: 1 to kInkRows tokens, positions on the card, no q8");
    for (int t = 0; t < a.rows; ++t)
        if (c.parts[t] < 1 || c.parts[t] > ink_attend_parts(a.n_head, a.n_kv, a.dim, a.window, a.room))
            throw std::invalid_argument("ink_attend_rows: a token's parts are more than the launch's");
    attend(a, &c);
}

bool ink_attend_batch(const InkAttn& a, void*) {
    if (a.kv8 || a.kvq4) return false;
    attend(a, nullptr);
    return true;
}

bool ink_attend_batch_rows(const InkAttn& a, void* stream, int) { return ink_attend_batch(a, stream); }
int ink_flash_tokens(const InkAttn&) { return 0; }
bool ink_kv8_ok() { return false; }

}  // namespace strata::poly
