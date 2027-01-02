// Inkling 2 kernels other than attention, on Vulkan UMA.  Host math matches the SYCL kernels.
#include "uma.hpp"

#include "poly/inkling2_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strata::poly {
namespace {
using namespace strata::vk::uma;

int ffs1(unsigned b) {
    int n = 1;
    while (b && (b & 1u) == 0u) {
        b >>= 1;
        ++n;
    }
    return n;
}

float gate_value(float c, float msg, float gain, float forget) {
    return c - std::tanh(forget) * c + std::tanh(gain) * msg;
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

void conv_snaps(const float* x, const float* state, float* snap, size_t stride, unsigned bits, int channels, int taps,
                int c) {
    int j = 0;
    for (unsigned b = bits; b; b &= b - 1, ++j)
        conv_state_into(x, state, snap + size_t(j) * stride, channels, taps, ffs1(b), c);
}

void conv_add_at(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode,
                 int channels, int taps, float norm, int c) {
    const float y = conv_value(x, state, w, nullptr, channels, 1, taps, 0, c, norm);
    out[c] = y;
    conv_state_at(x, state, channels, taps, 1, c);
    if (mode == 0) {
        acc[c] = acc[c] + y * a;
    } else {
        if (mode == 1) keep[c] = acc[c];
        acc[c] = y;
    }
}

float moe_sum_at(const float* x, const float* w, const float* scale, const int* ids, int n_used, int base, int channels,
                 int i) {
    float s = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        const float wk = scale ? w[base + k] * scale[ids[base + k]] : w[base + k];
        s += wk * x[size_t(base + k) * size_t(channels) + size_t(i)];
    }
    return 0.0f + s;
}

void mix_row(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int row) {
    float inv[InkStates::kMax];
    float coef[InkStates::kMax][4];
    const float sc = 1.0f / std::sqrt(float(n_embd));
    const size_t off = size_t(row) * size_t(n_embd);
    for (int s = 0; s < states.n; ++s) {
        float ss = 0.0f;
        for (int i = 0; i < n_embd; ++i) {
            const float v = states.p[s][off + size_t(i)];
            ss += v * v;
        }
        inv[s] = 1.0f / std::sqrt(ss / float(n_embd) + 1e-6f);
    }
    for (int j = 0; j < n_query; ++j) {
        float v[InkStates::kMax];
        float m = -1e30f;
        for (int s = 0; s < states.n; ++s) {
            float dot = 0.0f;
            for (int i = 0; i < n_embd; ++i) dot += states.p[s][off + size_t(i)] * query[size_t(j) * size_t(n_embd) + size_t(i)];
            v[s] = dot * inv[s] * sc;
            m = std::max(m, v[s]);
        }
        float total = 0.0f;
        for (int s = 0; s < states.n; ++s) {
            v[s] = std::exp(v[s] - m);
            total += v[s];
        }
        for (int s = 0; s < states.n; ++s) coef[s][j] = v[s] / total * inv[s];
    }
    for (int j = 0; j < n_query; ++j) {
        float* dst = out[j] + off;
        for (int i = 0; i < n_embd; ++i) {
            float acc = 0.0f;
            for (int s = 0; s < states.n; ++s) acc += coef[s][j] * states.p[s][off + size_t(i)];
            dst[i] = acc;
        }
    }
}

void rms_into(const float* x, const float* w, float* y, int n, float eps) {
    const float scale = rms_inv(x, n, eps);
    for (int i = 0; i < n; ++i) y[i] = w ? x[i] * scale * w[i] : x[i] * scale;
}

float w_at(const void* w, bool is_bf16, size_t i) {
    return is_bf16 ? bf16(static_cast<const uint16_t*>(w)[i]) : static_cast<const float*>(w)[i];
}
}  // namespace

void ink_mix_norm(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
                  const float* norm_w, float* norm_out, float eps, void*, void* q8, bool ffn) {
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > 4)
        throw std::invalid_argument("ink_mix: 1 to 6 states and 1 to 4 queries");
    if (rows <= 0) return;
    if ((q8 || ffn) && (!norm_out || n_embd % 32 != 0 || (ffn && (!q8 || !norm_w))))
        throw std::invalid_argument("ink_mix_norm: quantized norm needs norm_out and multiple-of-32 width");
    sync();
    for (int r = 0; r < rows; ++r) mix_row(states, query, n_query, out, n_embd, r);
    if (!norm_out) return;
    for (int r = 0; r < rows; ++r) {
        const float* src = out[0] + size_t(r) * size_t(n_embd);
        float* dst = norm_out + size_t(r) * size_t(n_embd);
        if (ffn) {
            for (int i = 0; i < n_embd; ++i) dst[i] = src[i] * norm_w[i] * rms_inv(src, n_embd, eps);
        } else {
            rms_into(src, norm_w, dst, n_embd, eps);
        }
        if (q8) quantize_q8_1_row(dst, static_cast<uint8_t*>(q8) + size_t(r) * size_t(n_embd / 32) * 36u, n_embd);
    }
}

void ink_mix_many(const InkStates& states, const float* const* query, int n_query, float* const* out, int jobs,
                  int n_embd, void* stream, int rows) {
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > 4 || jobs < 1 || jobs > 12)
        throw std::invalid_argument("ink_mix_many: 1 to 6 states, 1 to 4 queries, 1 to 12 jobs");
    if (rows <= 0) return;
    for (int k = 0; k < jobs; ++k)
        ink_mix_norm(states, query[k], n_query, out + k * n_query, n_embd, rows, nullptr, nullptr, 0.f, stream);
}

void ink_mix(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
             void* stream) {
    ink_mix_norm(states, query, n_query, out, n_embd, rows, nullptr, nullptr, 0.f, stream);
}

void ink_norm_many_q8_rows(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count,
                           int n, int rows, float eps, void*) {
    if (count < 1 || count > 3 || n % 32 != 0) throw std::invalid_argument("ink_norm_many_q8: 1 to 3 rows of 32k");
    if (rows <= 0) return;
    sync();
    for (int j = 0; j < count; ++j) {
        for (int r = 0; r < rows; ++r) {
            const float* xr = x[j] + size_t(r) * size_t(n);
            float* yr = y[j] + size_t(r) * size_t(n);
            rms_into(xr, w[j], yr, n, eps);
            if (q8 && q8[j])
                quantize_q8_1_row(yr, static_cast<uint8_t*>(q8[j]) + size_t(r) * size_t(n / 32) * 36u, n);
        }
    }
}

void ink_norm_many_q8(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count, int n,
                      float eps, void* stream) {
    ink_norm_many_q8_rows(x, w, y, q8, count, n, 1, eps, stream);
}

void ink_gate_norm_q8_rows(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                           const float* w, float* y, void* q8, int n, int rows, float eps, void*) {
    if (n % 32 != 0) throw std::invalid_argument("ink_gate_norm_q8: not add_rms_norm_q8_1's block");
    if (rows <= 0) return;
    sync();
    for (int r = 0; r < rows; ++r) {
        const size_t off = size_t(r) * size_t(n);
        for (int i = 0; i < n; ++i) out[off + size_t(i)] = gate_value(cur[off + size_t(i)], msg[off + size_t(i)],
                                                                      gain[off + size_t(i)], forget[off + size_t(i)]);
        const float scale = rms_inv(out + off, n, eps);
        for (int i = 0; i < n; ++i) y[off + size_t(i)] = out[off + size_t(i)] * w[i] * scale;
        if (q8) quantize_q8_1_row(y + off, static_cast<uint8_t*>(q8) + size_t(r) * size_t(n / 32) * 36u, n);
    }
}

void ink_gate_norm_q8(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                      const float* w, float* y, void* q8, int n, float eps, void* stream) {
    ink_gate_norm_q8_rows(cur, msg, gain, forget, out, w, y, q8, n, 1, eps, stream);
}

void ink_cat_norm_set(const float* const* cur, const float* const* msg, float* const* out, int count, int n_embd,
                      int rows, void*) {
    if (count < 1 || count > 3) throw std::invalid_argument("ink_cat_norm_set: 1 to 3 pairs");
    if (rows <= 0) return;
    sync();
    for (int j = 0; j < count; ++j) {
        for (int r = 0; r < rows; ++r) {
            const float* cr = cur[j] + size_t(r) * size_t(n_embd);
            const float* mr = msg[j] + size_t(r) * size_t(n_embd);
            float* o = out[j] + size_t(r) * size_t(2 * n_embd);
            float a = 0.0f, b = 0.0f;
            for (int i = 0; i < n_embd; ++i) {
                a += cr[i] * cr[i];
                b += mr[i] * mr[i];
            }
            const float ia = 1.0f / std::sqrt(a / float(n_embd) + 1e-6f);
            const float ib = 1.0f / std::sqrt(b / float(n_embd) + 1e-6f);
            for (int i = 0; i < n_embd; ++i) {
                o[i] = cr[i] * ia;
                o[n_embd + i] = mr[i] * ib;
            }
        }
    }
}

void ink_cat_norm(const float* cur, const float* msg, float* out, int n_embd, int rows, void* stream) {
    ink_cat_norm_set(&cur, &msg, &out, 1, n_embd, rows, stream);
}

void ink_set_fast_ctrl(bool) {}

bool ink_ctrl_down(const float* const* cur, const float* const* msg, const void* const* down, float* const* ch,
                   int count, int n_embd, int rank, int rows, void* stream, bool bf16) {
    if (count < 1 || count > 3) throw std::invalid_argument("ink_ctrl_down: 1 to 3 controllers");
    if (sum_threads(2 * n_embd) != 1024) return false;
    if (rows <= 0) return true;
    std::vector<float> cat(size_t(rows) * size_t(2 * n_embd));
    for (int j = 0; j < count; ++j) {
        float* out = cat.data();
        ink_cat_norm(cur[j], msg[j], out, n_embd, rows, stream);
        if (bf16) gemv_bf16(static_cast<const uint16_t*>(down[j]), cat.data(), ch[j], 2 * n_embd, rank, rank, rows, stream);
        else gemv_f32(static_cast<const float*>(down[j]), cat.data(), ch[j], 2 * n_embd, rank, rank, rows, stream);
    }
    return true;
}

bool ink_ctrl_up_gate(const float*, const float*, const float*, const void*, const void*, float*, int, int, int, void*,
                      bool) {
    return false;
}

void ink_gate_set(const float* const* cur, const float* const* msg, const float* const* gain,
                  const float* const* forget, float* const* out, int count, size_t n, void*) {
    if (count < 1 || count > 3) throw std::invalid_argument("ink_gate_set: 1 to 3 controllers");
    if (n == 0) return;
    sync();
    std::vector<float> held(size_t(count) * n);
    for (int j = 0; j < count; ++j)
        for (size_t i = 0; i < n; ++i) held[size_t(j) * n + i] = cur[j][i];
    for (int j = 0; j < count; ++j)
        for (size_t i = 0; i < n; ++i)
            out[j][i] = gate_value(held[size_t(j) * n + i], msg[j][i], gain[j][i], forget[j][i]);
}

void ink_gate(const float* cur, const float* msg, const float* gain, const float* forget, float* out, size_t n,
              void* stream) {
    ink_gate_set(&cur, &msg, &gain, &forget, &out, 1, n, stream);
}

void ink_control3_gate_rows(const float* const* cur, const float* const* msg, const float* const* ch,
                            const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank,
                            int rows, void*, int count, bool bf16) {
    if (rank >= 128) throw std::invalid_argument("ink_control3_gate: gemv_set() takes products this wide otherwise");
    if (count < 1 || count > 3) throw std::invalid_argument("ink_control3_gate: 1 to 3 controllers");
    if (rows <= 0) return;
    sync();
    std::vector<float> held(size_t(count) * size_t(rows) * size_t(n));
    for (int j = 0; j < count; ++j)
        for (int t = 0; t < rows; ++t)
            for (int i = 0; i < n; ++i)
                held[(size_t(j) * size_t(rows) + size_t(t)) * size_t(n) + size_t(i)] =
                    cur[j][size_t(t) * size_t(n) + size_t(i)];
    for (int t = 0; t < rows; ++t) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < count; ++j) {
                float g = 0.0f, f = 0.0f;
                const float* chr = ch[j] + size_t(t) * size_t(rank);
                for (int k = 0; k < rank; ++k) {
                    g += w_at(gain_w[j], bf16, size_t(i) * size_t(rank) + size_t(k)) * chr[k];
                    f += w_at(forget_w[j], bf16, size_t(i) * size_t(rank) + size_t(k)) * chr[k];
                }
                const size_t at = (size_t(j) * size_t(rows) + size_t(t)) * size_t(n) + size_t(i);
                out[j][size_t(t) * size_t(n) + size_t(i)] =
                    gate_value(held[at], msg[j][size_t(t) * size_t(n) + size_t(i)], g, f);
            }
        }
    }
}

void ink_control3_gate(const float* const* cur, const float* const* msg, const float* const* ch,
                       const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank,
                       void* stream, int count, bool bf16) {
    ink_control3_gate_rows(cur, msg, ch, gain_w, forget_w, out, n, rank, 1, stream, count, bf16);
}

void ink_conv_few(const InkConv& a, const InkConv& b, int channels, int heads, int taps, int rows, void*,
                  size_t snap_stride, unsigned snap_bits) {
    if (taps < 2 || taps > 8 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_conv_few: 2 to 8 taps, 1 to 8 rows");
    sync();
    const InkConv* jobs[2] = {&a, b.x ? &b : nullptr};
    for (int ji = 0; ji < 2; ++ji) {
        const InkConv* j = jobs[ji];
        if (!j) continue;
        const float norm = 1.0f / std::sqrt(float((j->dyn ? 2 : 1) * taps + 1));
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < channels; ++c) {
                const size_t i = size_t(t) * size_t(channels) + size_t(c);
                const float y = conv_value(j->x, j->state, j->w, j->dyn, channels, heads, taps, t, c, norm);
                j->out[i] = y;
                if (!j->acc) continue;
                if (j->mode == 0) j->acc[i] = j->acc[i] + y * j->a;
                else {
                    if (j->mode == 1) j->keep[i] = j->acc[i];
                    j->acc[i] = y;
                }
            }
        }
        for (int c = 0; c < channels; ++c) {
            if (j->snap && snap_bits) conv_snaps(j->x, j->state, j->snap, snap_stride, snap_bits, channels, taps, c);
            conv_state_at(j->x, j->state, channels, taps, rows, c);
        }
    }
}

void ink_conv(const float* x, float* state, const float* w, const float* dyn, float* out, int channels, int heads,
              int taps, int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_conv: 2 to 8 taps");
    if (rows <= 0) return;
    if (rows <= kConvFew) {
        InkConv j;
        j.x = x;
        j.state = state;
        j.w = w;
        j.dyn = dyn;
        j.out = out;
        j.snap = snap_bits ? snap : nullptr;
        ink_conv_few(j, InkConv{}, channels, heads, taps, rows, stream, snap_stride, snap_bits);
        return;
    }
    sync();
    const float norm = 1.0f / std::sqrt(float((dyn ? 2 : 1) * taps + 1));
    for (int t = 0; t < rows; ++t)
        for (int c = 0; c < channels; ++c)
            out[size_t(t) * size_t(channels) + size_t(c)] =
                conv_value(x, state, w, dyn, channels, heads, taps, t, c, norm);
    for (int c = 0; c < channels; ++c) {
        if (snap && snap_bits) conv_snaps(x, state, snap, snap_stride, snap_bits, channels, taps, c);
        conv_state_at(x, state, channels, taps, rows, c);
    }
}

void ink_conv_add(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode,
                  int channels, int taps, void*) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_conv_add: 2 to 8 taps");
    sync();
    const float norm = 1.0f / std::sqrt(float(taps + 1));
    for (int c = 0; c < channels; ++c) conv_add_at(x, state, w, out, acc, keep, a, mode, channels, taps, norm, c);
}

void ink_conv_add_rows(const float* x, const InkStateRows& state, const float* w, float* out, float* acc, float* keep,
                       float a, int mode, int channels, int taps, int rows, void*) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_conv_add_rows: 2 to 8 taps");
    if (rows < 1 || rows > kInkRows) throw std::invalid_argument("ink_conv_add_rows: 1 to kInkRows tokens");
    sync();
    const float norm = 1.0f / std::sqrt(float(taps + 1));
    for (int r = 0; r < rows; ++r) {
        const size_t t = size_t(r) * size_t(channels);
        for (int c = 0; c < channels; ++c)
            conv_add_at(x + t, state.p[r], w, out + t, acc + t, keep ? keep + t : nullptr, a, mode, channels, taps, norm,
                        c);
    }
}

void ink_moe_conv_add(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      float* state, const float* cw, float* out, float* acc, float a, int channels, int taps, void*) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_moe_conv_add: 2 to 8 taps");
    sync();
    const float norm = 1.0f / std::sqrt(float(taps + 1));
    for (int i = 0; i < channels; ++i) fo[i] = moe_sum_at(x, w, scale, ids, n_used, 0, channels, i);
    for (int i = 0; i < channels; ++i) {
        const float y = conv_value(fo, state, cw, nullptr, channels, 1, taps, 0, i, norm);
        out[i] = y;
        acc[i] = acc[i] + y * a;
    }
    for (int i = 0; i < channels; ++i) conv_state_at(fo, state, channels, taps, 1, i);
}

void ink_moe_conv_add_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                           float* state, const float* cw, float* out, float* acc, float a, int channels, int taps,
                           int rows, void*, float* snap, size_t snap_stride, unsigned snap_bits) {
    if (taps < 2 || taps > 8 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_moe_conv_add_rows: 2 to 8 taps, 1 to 8 rows");
    sync();
    const float norm = 1.0f / std::sqrt(float(taps + 1));
    for (int t = 0; t < rows; ++t) {
        for (int i = 0; i < channels; ++i) {
            const size_t idx = size_t(t) * size_t(channels) + size_t(i);
            fo[idx] = moe_sum_at(x, w, scale, ids, n_used, t * n_used, channels, i);
            const float y = conv_value(fo, state, cw, nullptr, channels, 1, taps, t, i, norm);
            out[idx] = y;
            acc[idx] = acc[idx] + y * a;
        }
    }
    for (int i = 0; i < channels; ++i) {
        if (snap && snap_bits) conv_snaps(fo, state, snap, snap_stride, snap_bits, channels, taps, i);
        conv_state_at(fo, state, channels, taps, rows, i);
    }
}

void ink_moe_sum_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      int channels, int rows, void*) {
    if (rows <= 0) return;
    sync();
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < channels; ++i)
            fo[size_t(t) * size_t(channels) + size_t(i)] = moe_sum_at(x, w, scale, ids, n_used, t * n_used, channels, i);
}

void ink_conv_state_update(const float* x, float* state, int channels, int taps, int rows, float* snap,
                           size_t snap_stride, unsigned snap_bits, void*) {
    if (taps < 2 || taps > 8 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_conv_state_update: 2 to 8 taps, 1 to 8 rows");
    sync();
    for (int c = 0; c < channels; ++c) {
        if (snap && snap_bits) conv_snaps(x, state, snap, snap_stride, snap_bits, channels, taps, c);
        conv_state_at(x, state, channels, taps, rows, c);
    }
}

void ink_conv_state_update2(const float* x0, float* state0, float* snap0, int rows0, const float* x1, float* state1,
                            float* snap1, int rows1, int channels, int taps, size_t snap_stride, unsigned snap_bits,
                            void* stream) {
    ink_conv_state_update(x0, state0, channels, taps, rows0, snap0, snap_stride, snap_bits, stream);
    ink_conv_state_update(x1, state1, channels, taps, rows1, snap1, snap_stride, snap_bits, stream);
}

void ink_conv_mix(const float* x, float* state, const float* w, float* ao, float* acc, float* keep, float a, int mode,
                  int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd,
                  const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) {
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > 4 || taps < 2 || taps > 8)
        throw std::invalid_argument("ink_conv_mix: unsupported shape");
    ink_conv_add(x, state, w, ao, acc, keep, a, mode, n_embd, taps, stream);
    ink_mix_norm(states, query, n_query, out, n_embd, 1, norm_w, norm_out, eps, stream, q8, ffn);
}

void ink_conv_mix_rows(const float* x, const float* state, const float* w, float* ao, float* acc, float* keep, float a,
                       int mode, int taps, const InkStates& states, const float* query, int n_query, float* const* out,
                       int n_embd, int rows, const float* norm_w, float* norm_out, float eps, void* stream, void* q8,
                       bool ffn) {
    if (rows <= 0) return;
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > 4 || taps < 2 || taps > 8 ||
        rows > kConvFew)
        throw std::invalid_argument("ink_conv_mix_rows: unsupported shape");
    sync();
    const float norm = 1.0f / std::sqrt(float(taps + 1));
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < n_embd; ++c) {
            const float y = conv_value(x, state, w, nullptr, n_embd, 1, taps, t, c, norm);
            const size_t i = size_t(t) * size_t(n_embd) + size_t(c);
            ao[i] = y;
            if (mode == 0) acc[i] = acc[i] + y * a;
            else {
                if (mode == 1) keep[i] = acc[i];
                acc[i] = y;
            }
        }
    }
    ink_mix_norm(states, query, n_query, out, n_embd, rows, norm_w, norm_out, eps, stream, q8, ffn);
}

void ink_moe_conv_mix(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      float* state, const float* cw, float* fc, float* acc, float a, int taps, const InkStates& states,
                      const float* query, int n_query, float* const* out, int n_embd, const float* norm_w,
                      float* norm_out, float eps, void* stream, void* q8) {
    ink_moe_conv_add(x, w, scale, ids, n_used, fo, state, cw, fc, acc, a, n_embd, taps, stream);
    ink_mix_norm(states, query, n_query, out, n_embd, 1, norm_w, norm_out, eps, stream, q8, false);
}

void ink_mul_sigmoid(float* x, const float* gate, size_t n, void*) {
    if (n == 0) return;
    sync();
    for (size_t i = 0; i < n; ++i) x[i] *= 1.0f / (1.0f + std::exp(-gate[i]));
}

void ink_softcap(float* logits, int n_keep, int n_all, int rows, float cap, void*) {
    if (rows <= 0) return;
    sync();
    for (int r = 0; r < rows; ++r) {
        float* row = logits + size_t(r) * size_t(n_all);
        for (int i = 0; i < n_all; ++i)
            row[i] = i < n_keep ? cap * std::tanh(row[i] / cap) : -std::numeric_limits<float>::infinity();
    }
}

void ink_loopcd_extrap(float* dst, const float* ref, float omega, size_t n, void*) {
    if (n == 0 || omega == 0.0f) return;
    sync();
    for (size_t i = 0; i < n; ++i) {
        const float v = dst[i];
        dst[i] = v + omega * (v - ref[i]);
    }
}

void ink_defer_add(const float* def, float* dst, const float* prev_w, float* prev_state, float* prev_snap,
                   size_t snap_stride, unsigned snap_bits, int channels, int taps, int rows, void*) {
    if (rows < 1 || rows > kConvFew || taps < 2 || taps > 8)
        throw std::invalid_argument("ink_defer_add: 2 to 8 taps, 1 to 8 rows");
    sync();
    const float norm = 1.0f / std::sqrt(float(taps + 1));
    for (int c = 0; c < channels; ++c) {
        if (!prev_w) {
            for (int t = 0; t < rows; ++t) dst[size_t(t) * size_t(channels) + size_t(c)] +=
                def[size_t(t) * size_t(channels) + size_t(c)];
            continue;
        }
        float w_c[8], d_t[8];
        for (int j = 0; j < taps; ++j) w_c[j] = prev_w[size_t(c) * size_t(taps) + size_t(j)];
        for (int t = 0; t < rows; ++t) d_t[t] = def[size_t(t) * size_t(channels) + size_t(c)];
        for (int t = 0; t < rows; ++t) {
            float acc = 0.0f;
            for (int k = 0; k < taps && k <= t; ++k) acc += d_t[t - k] * w_c[taps - 1 - k];
            dst[size_t(t) * size_t(channels) + size_t(c)] += (d_t[t] + acc) * norm;
        }
        const int keep = taps - 1;
        if (prev_state) {
            for (int k = 0; k < keep; ++k) {
                const int u = rows - keep + k;
                if (u >= 0) prev_state[size_t(k) * size_t(channels) + size_t(c)] += d_t[u];
            }
        }
        if (prev_snap && snap_bits) {
            int sidx = 0;
            for (unsigned b = snap_bits; b; b &= b - 1, ++sidx) {
                const int r_snap = ffs1(b);
                float* sp = prev_snap + size_t(sidx) * snap_stride;
                for (int k = 0; k < keep; ++k) {
                    const int u = r_snap - keep + k;
                    if (u >= 0) sp[size_t(k) * size_t(channels) + size_t(c)] += d_t[u];
                }
            }
        }
    }
}

void ink_defer_add_rows(const float* def, float* dst, const float* prev_w, const InkStateRows& prev_state, int channels,
                        int taps, int rows, void*) {
    if (rows < 1 || rows > kInkRows || taps < 2 || taps > 8)
        throw std::invalid_argument("ink_defer_add_rows: 2 to 8 taps, 1 to kInkRows rows");
    sync();
    const float norm = 1.0f / std::sqrt(float(taps + 1));
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < channels; ++c) {
            const size_t idx = size_t(t) * size_t(channels) + size_t(c);
            const float d = def[idx];
            if (!prev_w) {
                dst[idx] += d;
                continue;
            }
            dst[idx] += d * (1.0f + prev_w[size_t(c) * size_t(taps) + size_t(taps - 1)]) * norm;
            if (float* pt = prev_state.p[t]) pt[size_t(taps - 2) * size_t(channels) + size_t(c)] += d;
        }
    }
}

}  // namespace strata::poly
