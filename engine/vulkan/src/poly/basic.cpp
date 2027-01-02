// Vulkan float kernels of include/strata/poly/kernels.hpp.  Compute shaders cover products, norms,
// routing, attention, KV stores and the gated delta net.
#include "uma.hpp"
#include "vk/runtime_internal.hpp"

#include "poly/mmq.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strata::poly {
namespace {

using strata::vk::Push;
using namespace strata::vk::uma;

void gemv_launch(int type, const void* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows,
                 void* stream) {
    if (rows <= 0 || n_in <= 0 || n_out <= 0) return;
    Push p;
    p.i(type);
    p.i(n_in);
    p.i(n_out);
    p.i(rows_per_x > 0 ? rows_per_x : n_out);
    p.i(rows);
    strata::vk::run_n("gemv", uint32_t(rows) * uint32_t(n_out), {w, x, y}, p, stream);
}

void elem(int op, const void* a, const void* b, const void* c, const void* d, int n, int rows, int n_used, int g_stride,
          int one_gate, int add, int y_stride, float p0, uint32_t groups, void* stream) {
    Push p;
    p.i(op);
    p.i(n);
    p.i(rows);
    p.i(n_used);
    p.i(g_stride);
    p.i(one_gate);
    p.i(add);
    p.i(y_stride);
    p.f(p0);
    p.f(0.0f);
    p.f(0.0f);
    strata::vk::run_n("elem", groups, {a, b, c, d}, p, stream);
}

uint32_t groups256(size_t n) { return uint32_t((n + 255) / 256); }

float kv_k(const uint16_t* kcache, Kvq8 kq8, int64_t row, int kvh, int n_kv, int dim, int d) {
    if (kq8.codes) {
        const size_t cs = kq8.rs ? kq8.rs : size_t(n_kv) * dim;
        const size_t ss = kq8.ss ? kq8.ss : (cs >> 5);
        const int8_t code = kq8.codes[size_t(row) * cs + size_t(kvh) * dim + d];
        return float(code) * f16(kq8.scales[size_t(row) * ss + size_t(kvh) * (dim >> 5) + (d >> 5)]);
    }
    return f16(kcache[size_t(row) * n_kv * dim + size_t(kvh) * dim + d]);
}
float kv_v(const uint16_t* vcache, Kvq8 vq8, int64_t row, int kvh, int n_kv, int dim, int d) {
    if (vq8.codes) {
        const size_t cs = vq8.rs ? vq8.rs : size_t(n_kv) * dim;
        const size_t ss = vq8.ss ? vq8.ss : (cs >> 5);
        const int8_t code = vq8.codes[size_t(row) * cs + size_t(kvh) * dim + d];
        return float(code) * f16(vq8.scales[size_t(row) * ss + size_t(kvh) * (dim >> 5) + (d >> 5)]);
    }
    return f16(vcache[size_t(row) * n_kv * dim + size_t(kvh) * dim + d]);
}

void attend_host(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows, float* out,
                 int dim, int n_head, int kv_heads, float scale, int window, int ring, bool whole, const long long* at,
                 Kvq8 kq8, Kvq8 vq8, const float* sinks) {
    sync();
    const int G = n_head / kv_heads;
    const long long p0 = at ? *at : (long long) pos;
    std::vector<float> scores;
    for (int t = 0; t < rows; ++t) {
        const long long last = whole ? (p0 + rows - 1) : (p0 + t);
        long long lo = 0;
        if (window > 0) lo = std::max(0LL, last - window + 1);
        const int nk = int(last - lo + 1);
        scores.resize(size_t(nk));
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qh = q + (size_t(t) * n_head + h) * dim;
            float mx = sinks ? sinks[h] : -std::numeric_limits<float>::infinity();
            for (int k = 0; k < nk; ++k) {
                const long long logical = lo + k;
                const long long row = ring > 0 ? logical % ring : logical;
                float s = 0.0f;
                for (int d = 0; d < dim; ++d) s += qh[d] * kv_k(kcache, kq8, row, kvh, kv_heads, dim, d);
                scores[size_t(k)] = s * scale;
                mx = std::max(mx, scores[size_t(k)]);
            }
            float sum = 0.0f;
            for (int k = 0; k < nk; ++k) {
                scores[size_t(k)] = std::exp(scores[size_t(k)] - mx);
                sum += scores[size_t(k)];
            }
            if (sinks) sum += std::exp(sinks[h] - mx);
            const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            float* oh = out + (size_t(t) * n_head + h) * dim;
            for (int d = 0; d < dim; ++d) {
                float acc = 0.0f;
                for (int k = 0; k < nk; ++k) {
                    const long long logical = lo + k;
                    const long long row = ring > 0 ? logical % ring : logical;
                    acc += scores[size_t(k)] * inv * kv_v(vcache, vq8, row, kvh, kv_heads, dim, d);
                }
                oh[d] = acc;
            }
        }
    }
}

void gdn_state_host(const float* qkv, const float* decay, const float* share, float* s, float* out, int dim, int n_head,
                    int k_heads, int rows, float* snap, size_t stride, unsigned snaps) {
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
    for (int h = 0; h < n_head; ++h) {
        const int hk = h % k_heads;
        for (int j = 0; j < dim; ++j) {
            float* col = s + (size_t(h) * dim + j) * dim;
            for (int row = 0; row < rows; ++row) {
                const float* x = qkv + size_t(row) * rn;
                const float* q = x + size_t(hk) * dim;
                const float* k = x + keys + size_t(hk) * dim;
                const float v = x[2 * keys + size_t(h) * dim + j];
                const float da = decay[size_t(row) * n_head + h];
                const float sa = share[size_t(row) * n_head + h];
                float sk = 0.0f;
                for (int i = 0; i < dim; ++i) sk += da * col[i] * k[i];
                const float delta = (v - sk) * sa;
                float o = 0.0f;
                for (int i = 0; i < dim; ++i) {
                    col[i] = da * col[i] + k[i] * delta;
                    o += col[i] * q[i];
                }
                out[size_t(row) * d_inner + size_t(h) * dim + j] = o;
                if (snap && row < 32 && (snaps & (1u << row))) {
                    unsigned bit = 0;
                    for (int r = 0; r < row; ++r)
                        if (snaps & (1u << r)) ++bit;
                    float* m = snap + size_t(bit) * stride + (size_t(h) * dim + j) * dim;
                    std::memcpy(m, col, size_t(dim) * sizeof(float));
                }
            }
        }
    }
}

}  // namespace

int sum_threads(int n) {
    int threads = 128;
    while (threads < 1024 && threads * 4 < n) threads *= 2;
    return threads;
}

void* blas_create(void* stream) { return stream ? stream : reinterpret_cast<void*>(uintptr_t(1)); }
void blas_destroy(void*) {}

void gemv_f32(const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    gemv_launch(0, w, x, y, n_in, n_out, rows_per_x, rows, stream);
}
void gemv_bf16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows,
               void* stream) {
    gemv_launch(30, w, x, y, n_in, n_out, rows_per_x, rows, stream);
}
void gemv_pair(int type, const void* w1, const void* w2, const float* x, float* y1, float* y2, int n_in, int n_out1,
               int n_out2, int rows, void* stream) {
    if (type == 0) {
        gemv_f32(static_cast<const float*>(w1), x, y1, n_in, n_out1, n_out1, rows, stream);
        gemv_f32(static_cast<const float*>(w2), x, y2, n_in, n_out2, n_out2, rows, stream);
    } else {
        gemv_bf16(static_cast<const uint16_t*>(w1), x, y1, n_in, n_out1, n_out1, rows, stream);
        gemv_bf16(static_cast<const uint16_t*>(w2), x, y2, n_in, n_out2, n_out2, rows, stream);
    }
}
void gemv_set(const float* const* w, const float* const* x, float* const* y, const int* n_out, int count, int n_in,
              int rows, void* stream) {
    for (int i = 0; i < count; ++i) gemv_f32(w[i], x[i], y[i], n_in, n_out[i], n_out[i], rows, stream);
}

void gemm_f32(void*, const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows) {
    if (rows <= 0) return;
    Push p;
    p.i(0);
    p.i(n_in);
    p.i(n_out);
    p.i(rows_per_x > 0 ? rows_per_x : n_out);
    p.i(rows);
    const uint32_t gx = uint32_t((n_out + 7) / 8);
    const uint32_t gy = uint32_t((rows + 7) / 8);
    strata::vk::run("gemm", gx, gy, 1, {w, x, y}, p, nullptr);
}

void bf16_to_f32(const uint16_t* w, float* out, size_t n, void* stream) {
    if (!n) return;
    elem(7, nullptr, nullptr, out, w, int(n), 1, 0, 0, 0, 0, 0, 0.0f, groups256(n), stream);
}
void f16_to_f32(const uint16_t* w, float* out, size_t n, void* stream) {
    if (!n) return;
    elem(6, nullptr, nullptr, out, w, int(n), 1, 0, 0, 0, 0, 0, 0.0f, groups256(n), stream);
}

void rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, void* stream, int y_stride) {
    if (rows <= 0 || n <= 0) return;
    Push p;
    p.i(n);
    p.i(rows);
    p.i(y_stride);
    p.i(w ? 1 : 0);
    p.f(eps);
    strata::vk::run_n("rms_norm", uint32_t(rows), {x, w, y}, p, stream);
}
void rms_norm_many(const float* const* x, const float* const* w, float* const* y, int count, int n, int rows, float eps,
                   void* stream) {
    for (int k = 0; k < count; ++k) rms_norm(x[k], w[k], y[k], n, rows, eps, stream, 0);
}

void axpy(const float* x, float a, float* acc, int n, bool add, void* stream) {
    if (n <= 0) return;
    elem(0, x, nullptr, acc, nullptr, n, 1, 0, 0, 0, add ? 1 : 0, 0, a, groups256(size_t(n)), stream);
}
void copy_f32(const void* x, void* y, int n, void* stream) {
    if (n <= 0) return;
    vk::BufRef rx, ry;
    if (strata::vk::lookup(x, size_t(n) * 4, &rx) && strata::vk::lookup(y, size_t(n) * 4, &ry)) {
        Push p;
        p.i(10);
        p.i(n);
        p.i(1);
        p.i(0);
        p.i(0);
        p.i(0);
        p.i(0);
        p.i(0);
        p.f(0.0f);
        p.f(0.0f);
        p.f(0.0f);
        strata::vk::run_n("elem", groups256(size_t(n)), {x, nullptr, y, nullptr}, p, stream);
        return;
    }
    sync();
    std::memcpy(y, x, size_t(n) * 4);
}
void copy2(const void* x0, void* y0, int n0, const void* x1, void* y1, int n1, void* stream) {
    copy_f32(x0, y0, n0, stream);
    copy_f32(x1, y1, n1, stream);
}
void swiglu_clamp(const float* gate, const float* up, float* out, int n, float limit, void* stream) {
    if (n <= 0) return;
    elem(1, gate, up, out, nullptr, n, 1, 0, 0, 0, 0, 0, limit, groups256(size_t(n)), stream);
}
void swiglu_clamp_q8_rows(const float* gate_up, void* q8, int n, int rows, float limit, void* stream,
                          const ExpertScales* scales) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("swiglu_clamp_q8_rows: requires n % 32 == 0");
    Push p;
    p.i(n);
    p.i(rows);
    p.i(scales && scales->ids ? 1 : 0);
    p.i(scales && scales->gate ? 1 : 0);
    p.i(scales && scales->up ? 1 : 0);
    p.i(1);
    p.f(limit);
    const int32_t* ids = scales ? scales->ids : nullptr;
    strata::vk::run_n("swiglu_q8", uint32_t(rows) * uint32_t(n / 32),
                      {gate_up, nullptr, q8, ids, scales ? scales->gate : nullptr, scales ? scales->up : nullptr}, p,
                      stream);
}

void swiglu_clamp_rows(const float* gate_up, float* out, int n, int rows, float limit, void* stream,
                       const ExpertScales* scales) {
    if (rows <= 0 || n <= 0) return;
    if (scales && (scales->gate || scales->up || scales->ids)) {
        const int32_t* ids = scales->ids;
        static int32_t* e_ids = nullptr;
        if (!ids) {
            if (!e_ids && strata::gpu::malloc_device(reinterpret_cast<void**>(&e_ids), 32 * sizeof(int32_t)) !=
                              strata::gpu::kSuccess)
                throw std::runtime_error("swiglu_clamp_rows: expert ids");
            strata::gpu::memcpy_sync(e_ids, scales->e, size_t(rows) * sizeof(int32_t), strata::gpu::kHostToDevice);
            ids = e_ids;
        }
        Push p;
        p.i(n);
        p.i(rows);
        p.i(1);
        p.i(scales->gate ? 1 : 0);
        p.i(scales->up ? 1 : 0);
        p.f(limit);
        strata::vk::run_n("swiglu_rows", groups256(size_t(rows) * size_t(n)),
                          {gate_up, out, ids, scales->gate, scales->up}, p, stream);
        return;
    }
    elem(9, gate_up, nullptr, out, nullptr, n, rows, 0, 0, 0, 0, 0, limit, groups256(size_t(rows) * n), stream);
}
void swiglu_clamp_i8_rows(const float* gate_up, void* xq, int n, int rows, float limit, void* stream,
                          const ExpertScales* scales) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("swiglu_clamp_i8_rows: requires n % 32 == 0");
    static float* scratch = nullptr;
    static size_t cap = 0;
    const size_t need = size_t(rows) * size_t(n);
    if (need > cap) {
        if (scratch && !strata::gpu::stream_capturing(nullptr)) strata::gpu::free_device(scratch);
        scratch = nullptr;
        if (strata::gpu::malloc_device(reinterpret_cast<void**>(&scratch), need * 4) != strata::gpu::kSuccess)
            throw std::runtime_error("swiglu_clamp_i8_rows scratch");
        cap = need;
    }
    swiglu_clamp_rows(gate_up, scratch, n, rows, limit, stream, scales);
    Mmq::quantize(scratch, nullptr, xq, 0, n, n, rows, stream);
}
void add_bias(const float* b, float* acc, int n, int rows, void* stream) {
    if (rows <= 0 || n <= 0) return;
    elem(4, acc, b, nullptr, nullptr, n, rows, 0, 0, 0, 0, 0, 0.0f, groups256(size_t(rows) * n), stream);
}
void mul_sigmoid(float* acc, const float* g, int n, int rows, int g_stride, bool one_gate, void* stream) {
    if (rows <= 0 || n <= 0) return;
    elem(3, acc, g, nullptr, nullptr, n, rows, 0, g_stride, one_gate ? 1 : 0, 0, 0, 0.0f,
         groups256(size_t(rows) * n), stream);
}
void moe_sum(const float* x, const float* w, float* acc, int n, int n_used, int rows, void* stream) {
    if (rows <= 0) return;
    elem(5, x, w, acc, nullptr, n, rows, n_used, 0, 0, 0, 0, 0.0f, groups256(size_t(rows) * n), stream);
}
void moe_sum_half(const void* x, const float* w, float* acc, int n, int n_used, int rows, void* stream) {
    if (rows <= 0) return;
    elem(11, nullptr, w, acc, x, n, rows, n_used, 0, 0, 0, 0, 0.0f, groups256(size_t(rows) * n), stream);
}

void store_f16(const float* x, uint16_t* cache, int n, int64_t pos, int rows, void* stream) {
    if (rows <= 0 || n <= 0) return;
    Push p;
    p.i(0);
    p.i(n);
    p.i(rows);
    p.i(0);
    p.i(0);
    p.i(int(pos));
    p.i(0);
    strata::vk::run_n("kv_store", groups256(size_t(n) * size_t(rows)), {x, cache, nullptr, nullptr}, p, stream);
}
void store_q8_row(const float* x, int8_t* codes, uint16_t* scales, int n) {
    vk::BufRef rx, rc, rscl;
    if (n > 0 && (n % 32) == 0 && strata::vk::lookup(x, size_t(n) * 4, &rx) &&
        strata::vk::lookup(codes, size_t(n), &rc) && strata::vk::lookup(scales, size_t(n / 32) * 2, &rscl)) {
        Push p;
        p.i(1);
        p.i(n);
        p.i(1);
        p.i(0);
        p.i(0);
        p.i(0);
        p.i(0);
        strata::vk::run_n("kv_store", groups256(size_t(n)), {x, codes, scales, nullptr}, p, nullptr);
        return;
    }
    sync();
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f;
        scales[b] = f16_bits(d);
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        for (int j = 0; j < 32; ++j) {
            int q = 0;
            if (amax != 0.0f) {
                const float r = std::round(x[b * 32 + j] * id);
                q = int(r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
            }
            codes[b * 32 + j] = int8_t(q);
        }
    }
}

void store_q8(const float* x, int8_t* codes, uint16_t* scales, int n, int64_t pos, int rows, void* stream, size_t rs) {
    if (rows <= 0) return;
    if (n % 32) throw std::invalid_argument("store_q8: n must be a multiple of 32");
    Push p;
    p.i(1);
    p.i(n);
    p.i(rows);
    p.i(0);
    p.i(0);
    p.i(int(pos));
    p.i(int(rs));
    strata::vk::run_n("kv_store", groups256(size_t(n) * size_t(rows)), {x, codes, scales, nullptr}, p, stream);
}
void store_q8_at(const float* x, int8_t* codes, uint16_t* scales, int n, const long long* at, int rows, int ring,
                 void* stream, size_t rs) {
    if (rows <= 0) return;
    if (n % 32) throw std::invalid_argument("store_q8_at: n must be a multiple of 32");
    Push p;
    p.i(1);
    p.i(n);
    p.i(rows);
    p.i(ring);
    p.i(at ? 1 : 0);
    p.i(0);
    p.i(int(rs));
    strata::vk::run_n("kv_store", groups256(size_t(n) * size_t(rows)), {x, codes, scales, at}, p, stream);
}

void store_f16_at(const float* x, uint16_t* cache, int n, const long long* at, int rows, int ring, void* stream) {
    if (rows <= 0 || n <= 0) return;
    Push p;
    p.i(0);
    p.i(n);
    p.i(rows);
    p.i(ring);
    p.i(at ? 1 : 0);
    p.i(0);
    p.i(0);
    strata::vk::run_n("kv_store", groups256(size_t(n) * size_t(rows)), {x, cache, nullptr, at}, p, stream);
}

void head_norm_rope(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot,
                    float theta_scale, int64_t pos, int rows, float eps, void* stream, const float* freq,
                    const int32_t* axes, int sections, const long long* at) {
    if (rows <= 0) return;
    Push p;
    p.i(x_stride);
    p.i(dim);
    p.i(heads);
    p.i(n_rot);
    p.i(rows);
    p.i(w ? 1 : 0);
    p.i(freq ? 1 : 0);
    p.i(axes ? 1 : 0);
    p.i(sections);
    p.i(at ? 1 : 0);
    p.f(theta_scale);
    p.f(eps);
    p.i(int(pos));
    p.i(int(pos >> 32));
    p.i(0);
    strata::vk::run_n("rope", uint32_t(rows) * uint32_t(heads), {x, w, y, freq, axes, at}, p, stream);
}

void likeliest_rows(const float* logits, int n, int rows, Likeliest* out, void* stream) {
    if (rows <= 0 || n <= 0) return;
    vk::BufRef rr;
    if (strata::vk::lookup(logits, size_t(n) * size_t(rows) * 4, &rr) &&
        strata::vk::lookup(out, size_t(rows) * sizeof(Likeliest), &rr)) {
        Push p;
        p.i(n);
        p.i(rows);
        p.i(0);
        strata::vk::run_n("likeliest", uint32_t(rows), {logits, out, nullptr}, p, stream);
        return;
    }
    sync();
    for (int r = 0; r < rows; ++r) {
        const float* x = logits + size_t(r) * n;
        float m = -std::numeric_limits<float>::infinity();
        int best = n;
        for (int i = 0; i < n; ++i) {
            if (x[i] > m) {
                m = x[i];
                best = i;
            } else if (x[i] == m && i < best) {
                best = i;
            }
        }
        float sum = 0.0f;
        for (int i = 0; i < n; ++i)
            if (x[i] - m > -20.0f) sum += std::exp(x[i] - m);
        out[r].token = best < n ? best : 0;
        out[r].prob = (sum > 0.0f && std::isfinite(sum)) ? (1.0f / sum) : 0.0f;
    }
}
void likeliest(const float* logits, int n, Likeliest* out, void* stream) { likeliest_rows(logits, n, 1, out, stream); }

void route_rows(const float* logits, int n_expert, int n_used, int rows, int gate, float in_scale, const float* bias,
                const float* escale, bool norm, float w_scale, int32_t* ids, float* w, void*, int gpu_route_top,
                float gpu_skip_weight, int, bool, uint32_t*, int bias_from_rank) {
    if (gpu_route_top > 0 || gpu_skip_weight > 0.f)
        throw std::invalid_argument("route_rows: GPU-native pruning is currently supported on Metal only");
    if (rows <= 0) return;
    if (n_expert > 512 || n_used > 32 || bias_from_rank < 0 || bias_from_rank > n_used)
        throw std::invalid_argument("route_rows: more than 512 experts, more than 32 a token, or bad bias_from_rank");
    Push rp;
    rp.i(n_expert);
    rp.i(n_used);
    rp.i(rows);
    rp.i(gate);
    rp.i(bias ? 1 : 0);
    rp.i(escale ? 1 : 0);
    rp.i(norm ? 1 : 0);
    rp.i(bias_from_rank);
    rp.f(in_scale);
    rp.f(w_scale);
    strata::vk::run_n("route", uint32_t(rows), {logits, bias, escale, ids, w}, rp, nullptr);
}

void attend(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows, float* score,
            int chunk, float* out, int dim, int n_head, int kv_heads, float scale, void*, int window, int ring,
            bool whole, const long long* at, int room, size_t score_floats, Kvq8 kq8, Kvq8 vq8, const float* sinks,
            size_t part_floats, float* ml_out) {
    if (rows <= 0) return;
    if (n_head % kv_heads) throw std::invalid_argument("attend: heads in whole groups");
    if (dim <= 0 || dim > 256) throw std::invalid_argument("attend: dim must be 1..256");
    const long long keys = at ? (room > 0 ? (long long) room : pos + rows) : pos + rows;
    size_t cap = score_floats ? score_floats : part_floats;
    if (!cap && score && chunk > 0)
        cap = size_t(std::max(chunk, 1)) * size_t(n_head) * size_t(std::max(keys, 1LL));
    long long span = 256;
    while (keys > 0 && (keys + span - 1) / span > 64) span *= 2;
    const int n_runs = keys > 0 ? int((keys + span - 1) / span) : 1;
    const size_t per_row = size_t(n_head) * size_t(n_runs) * size_t(dim + 2);
    if (score && cap >= per_row && n_runs > 1) {
        const int piece = int(std::min<size_t>(size_t(rows), cap / per_row));
        for (int first = 0; first < rows; first += piece) {
            const int c = std::min(piece, rows - first);
            const float* qp = q + size_t(first) * size_t(n_head) * size_t(dim);
            float* op = out + size_t(first) * size_t(n_head) * size_t(dim);
            float* mp = ml_out ? ml_out + 2 * size_t(first) * size_t(n_head) : nullptr;
            Push pp;
            pp.i(dim);
            pp.i(n_head);
            pp.i(kv_heads);
            pp.i(c);
            pp.i(window);
            pp.i(ring);
            pp.i(whole ? 1 : 0);
            pp.i(at ? 1 : 0);
            pp.i(kq8.codes ? 1 : 0);
            pp.i(vq8.codes ? 1 : 0);
            pp.i(sinks ? 1 : 0);
            pp.f(scale);
            pp.i(int(pos));
            pp.i(int(pos >> 32));
            pp.i(int(kq8.rs));
            pp.i(int(kq8.ss));
            pp.i(int(vq8.rs));
            pp.i(int(vq8.ss));
            pp.i(int(span));
            pp.i(n_runs);
            pp.i(first);
            pp.i(rows);
            strata::vk::run_n("attend_part", uint32_t(c) * uint32_t(n_head) * uint32_t(n_runs),
                              {qp, kcache, vcache, score, at, kq8.codes, kq8.scales, vq8.codes, vq8.scales, sinks}, pp,
                              nullptr);
            Push jp;
            jp.i(dim);
            jp.i(n_head);
            jp.i(c);
            jp.i(n_runs);
            jp.i(sinks ? 1 : 0);
            jp.i(mp ? 1 : 0);
            strata::vk::run_n("attend_join", uint32_t(c) * uint32_t(n_head), {score, op, sinks, mp}, jp, nullptr);
        }
        return;
    }
    Push p;
    p.i(dim);
    p.i(n_head);
    p.i(kv_heads);
    p.i(rows);
    p.i(window);
    p.i(ring);
    p.i(whole ? 1 : 0);
    p.i(at ? 1 : 0);
    p.i(kq8.codes ? 1 : 0);
    p.i(vq8.codes ? 1 : 0);
    p.i(sinks ? 1 : 0);
    p.i(ml_out ? 1 : 0);
    p.f(scale);
    p.i(int(pos));
    p.i(int(pos >> 32));
    p.i(int(kq8.rs));
    p.i(int(kq8.ss));
    p.i(int(vq8.rs));
    p.i(int(vq8.ss));
    strata::vk::run_n("attend", uint32_t(rows) * uint32_t(n_head),
                      {q, kcache, vcache, out, at, kq8.codes, kq8.scales, vq8.codes, vq8.scales, sinks, ml_out}, p,
                      nullptr);
}
void attend_batch(void*, const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows,
                  float* score, size_t score_floats, float*, float* out, int dim, int n_head, int kv_heads, float scale,
                  void* stream, int window, int ring, bool whole, Kvq8 kq8, Kvq8 vq8, uint16_t*, uint16_t*, size_t,
                  const float* sinks, float* ml_out, const AttnBias* bias) {
    if (bias && bias->table) throw std::runtime_error("attend_batch: no learned position bias on Vulkan yet");
    attend(q, kcache, vcache, pos, rows, score, rows, out, dim, n_head, kv_heads, scale, stream, window, ring, whole,
           nullptr, 0, score_floats, kq8, vq8, sinks, score_floats, ml_out);
}
size_t attend_split_floats(int chunk, int n_head, int max_rows, int dim) {
    if (chunk <= 0 || n_head <= 0 || max_rows <= 0 || dim <= 0) return 0;
    long long span = 256;
    while ((static_cast<long long>(max_rows) + span - 1) / span > 64) span *= 2;
    const int n_runs = static_cast<int>((static_cast<long long>(max_rows) + span - 1) / span);
    return size_t(chunk) * size_t(n_head) * size_t(n_runs) * size_t(dim + 2);
}

void conv4_silu(const float* x, float* state, const float* w, float* out, int channels, int rows, void*, void* snap_v,
                size_t stride, unsigned snaps, int snap_fmt, uint32_t*) {
    if (snap_v && snap_fmt != kSnapF32) throw std::invalid_argument("conv4_silu: F32 snapshots only on Vulkan");
    float* snap = static_cast<float*>(snap_v);
    if (rows <= 0) return;
    Push p;
    p.i(channels);
    p.i(rows);
    p.i(snap ? 1 : 0);
    p.i(int(stride));
    p.i(int(snaps));
    strata::vk::run_n("conv4", uint32_t(channels), {x, state, w, out, snap}, p, nullptr);
}

void conv4_silu_seqs(const float* x, const SeqStates& seqs, const float* w, float* out, int channels, void* stream) {
    for (int k = 0; k < seqs.n; ++k) {
        const size_t off = size_t(seqs.first[k]) * channels;
        conv4_silu(x + off, seqs.state[k], w, out + off, channels, seqs.rows[k], stream,
                   seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u, seqs.snap_fmt, seqs.snap_ovf);
    }
}

static void gdn_step_impl(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s, const float* z,
                   const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows, float norm_eps,
                   void* snap_v, size_t stride, unsigned snaps, int snap_fmt, bool silu_gate, const char* snap_what) {
    if (dim % 32 != 0 || dim > 256) throw std::invalid_argument("gdn_step: a head of 32 to 256 values, in 32s");
    if (snap_v && snap_fmt != kSnapF32) throw std::invalid_argument(snap_what);
    if (rows <= 0) return;
    if (dim == 128) {
        const int conv_dim = (2 * k_heads + n_head) * dim;
        Push pn;
        pn.i(conv_dim);
        pn.i(dim);
        pn.i(k_heads);
        pn.i(rows);
        pn.f(norm_eps);
        strata::vk::run_n("gdn_qknorm", uint32_t(rows) * uint32_t(2 * k_heads), {qkv}, pn, nullptr);
        Push pg;
        pg.i(n_head);
        pg.i(rows);
        pg.i(0);
        strata::vk::run_n("gdn_gates", groups256(size_t(rows) * size_t(n_head)), {nullptr, dt, a, alpha, beta}, pg,
                          nullptr);
        Push ps;
        ps.i(dim);
        ps.i(n_head);
        ps.i(k_heads);
        ps.i(rows);
        ps.i(0);
        ps.i(snap_v ? 1 : 0);
        ps.i(int(stride));
        ps.i(int(snaps));
        strata::vk::run_n("gdn_state", uint32_t(n_head) * uint32_t(dim), {qkv, alpha, beta, s, out, snap_v}, ps,
                          nullptr);
        Push po;
        po.i(dim);
        po.i(n_head);
        po.i(conv_dim);
        po.i(rows);
        po.i(0);
        po.f(norm_eps);
        po.i(silu_gate ? 1 : 0);
        strata::vk::run_n("gdn_out", uint32_t(rows) * uint32_t(n_head), {nullptr, o_norm, out, z}, po, nullptr);
        return;
    }
    sync();
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim;
    for (int t = 0; t < rows; ++t) {
        float* x = qkv + size_t(t) * row_n;
        for (int hk = 0; hk < k_heads; ++hk) {
            float* qp = x + size_t(hk) * dim;
            float* kp = x + size_t(dim) * k_heads + size_t(hk) * dim;
            float qs = 0.0f, ks = 0.0f;
            for (int j = 0; j < dim; ++j) {
                qs += qp[j] * qp[j];
                ks += kp[j] * kp[j];
            }
            const float qn = 1.0f / std::sqrt(qs + norm_eps) * (1.0f / std::sqrt(float(dim)));
            const float kn = 1.0f / std::sqrt(ks + norm_eps);
            for (int j = 0; j < dim; ++j) {
                qp[j] *= qn;
                kp[j] *= kn;
            }
        }
        for (int h = 0; h < n_head; ++h) {
            const int at = t * n_head + h;
            const float g = alpha[at] + dt[h];
            alpha[at] = std::exp(softplus(g) * a[h]);
            beta[at] = sigmoid(beta[at]);
        }
    }
    gdn_state_host(qkv, alpha, beta, s, out, dim, n_head, k_heads, rows, static_cast<float*>(snap_v), stride,
                   snap_v ? snaps : 0u);
    for (int t = 0; t < rows; ++t) {
        for (int h = 0; h < n_head; ++h) {
            float* o = out + (size_t(t) * n_head + h) * dim;
            float ss = 0.0f;
            for (int d = 0; d < dim; ++d) ss += o[d] * o[d];
            const float inv = 1.0f / std::sqrt(ss / float(dim) + norm_eps);
            const float* zz = z + (size_t(t) * n_head + h) * dim;
            for (int d = 0; d < dim; ++d)
                o[d] = o[d] * inv * o_norm[d] * (silu_gate ? silu(zz[d]) : sigmoid(zz[d]));
        }
    }
}

void gdn_step(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s, const float* z,
              const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows, float norm_eps, void*,
              void* snap_v, size_t stride, unsigned snaps, int snap_fmt, uint32_t*) {
    gdn_step_impl(qkv, alpha, beta, dt, a, s, z, o_norm, out, dim, n_head, k_heads, rows, norm_eps, snap_v, stride, snaps,
                  snap_fmt, true, "gdn_step: F32 snapshots only on Vulkan");
}

void gdn_step_sigmoid(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s, const float* z,
                      const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows, float norm_eps,
                      void*, void* snap_v, size_t stride, unsigned snaps, int snap_fmt, uint32_t*) {
    gdn_step_impl(qkv, alpha, beta, dt, a, s, z, o_norm, out, dim, n_head, k_heads, rows, norm_eps, snap_v, stride, snaps,
                  snap_fmt, false, "gdn_step_sigmoid: F32 snapshots only on Vulkan");
}

void gdn_step_seqs_sigmoid(float* qkv, float* alpha, float* beta, const float* dt, const float* a, const SeqStates& seqs,
                           const float* z, const float* o_norm, float* out, int dim, int n_head, int k_heads, int,
                           float norm_eps, void* stream) {
    const size_t qn = (2 * size_t(k_heads) + n_head) * dim;
    const size_t zn = size_t(n_head) * dim;
    for (int k = 0; k < seqs.n; ++k) {
        const int first = seqs.first[k], m = seqs.rows[k];
        gdn_step_sigmoid(qkv + size_t(first) * qn, alpha + size_t(first) * n_head, beta + size_t(first) * n_head, dt, a,
                         seqs.state[k], z + size_t(first) * zn, o_norm, out + size_t(first) * zn, dim, n_head, k_heads,
                         m, norm_eps, stream, seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u, seqs.snap_fmt, seqs.snap_ovf);
    }
}

void copy3(const void* x0, void* y0, int n0, const void* x1, void* y1, int n1, const void* x2, void* y2, int n2,
           void* stream) {
    copy2(x0, y0, n0, x1, y1, n1, stream);
    copy2(x2, y2, n2, nullptr, nullptr, 0, stream);
}

void gather_pieces(const GatherPiece* pieces, int n, void* stream) {
    if (n <= 0) return;
    for (int i = 0; i < n; ++i) {
        if (!pieces[i].bytes) continue;
        const size_t bytes = (size_t) pieces[i].bytes;
        if ((bytes % 4) == 0) {
            copy_f32(pieces[i].src, pieces[i].dst, int(bytes / 4), stream);
        } else {
            sync();
            std::memcpy(pieces[i].dst, pieces[i].src, bytes);
        }
    }
}

void add_scaled(const ScaledRows& rows, int count, int n, void* stream) {
    if (count < 1 || count > 32) throw std::invalid_argument("add_scaled: 1 to 32 vectors");
    if (n <= 0) return;
    for (int k = 0; k < count; ++k) axpy(rows.x[k], rows.w[k], rows.acc[k], n, true, stream);
}

void expert_weights(float* w, const float* scale, const int32_t* ids, int rows, void* stream) {
    if (rows <= 0) return;
    if (!scale) return;
    Push p;
    p.i(12);
    p.i(rows);
    p.i(1);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(0);
    p.f(0.0f);
    p.f(0.0f);
    p.f(0.0f);
    strata::vk::run_n("elem", groups256(size_t(rows)), {nullptr, scale, w, ids}, p, stream);
}

void guard_half_sums(float* x, int64_t ld, int width, int rows, float* factor, void* stream) {
    if (rows <= 0 || width <= 0) return;
    Push p;
    p.i(int(ld));
    p.i(width);
    p.i(rows);
    strata::vk::run_n("guard_half", uint32_t(rows), {x, factor}, p, stream);
}

void scale_rows(float* y, int64_t ld, int width, int rows, const int32_t* place, const float* factor, bool divide,
                void* stream) {
    if (rows <= 0 || width <= 0) return;
    Push p;
    p.i(int(ld));
    p.i(width);
    p.i(rows);
    p.i(place ? 1 : 0);
    p.i(divide ? 1 : 0);
    strata::vk::run_n("scale_rows", groups256(size_t(rows) * size_t(width)), {y, place, factor}, p, stream);
}

void head_norm_rope_rows(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot,
                         float theta_scale, int rows, float eps, void* stream, int sections, const long long* turns) {
    if (rows <= 0 || heads <= 0 || dim <= 0) return;
    Push p;
    p.i(x_stride);
    p.i(dim);
    p.i(heads);
    p.i(n_rot);
    p.i(rows);
    p.i(w ? 1 : 0);
    p.i(0);
    p.i(0);
    p.i(sections);
    p.i(turns ? 1 : 0);
    p.f(theta_scale);
    p.f(eps);
    p.i(0);
    p.i(0);
    p.i(2);
    strata::vk::run_n("rope", uint32_t(rows) * uint32_t(heads), {x, w, y, nullptr, nullptr, turns}, p, stream);
}

void merge_attn_piece(float* acc_out, float* acc_ml, const float* piece_out, const float* piece_ml, int rows, int n_head,
                      int dim, void* stream) {
    if (rows <= 0 || n_head <= 0 || dim <= 0) return;
    Push p;
    p.i(dim);
    strata::vk::run_n("merge_attn", uint32_t(rows) * uint32_t(n_head), {acc_out, acc_ml, piece_out, piece_ml}, p,
                      stream);
}

bool fdec_xor_enabled() { return false; }
void fdec_xor_override(int) {}
void fdec_xor_warmup(int) {}
size_t fdec_xor_ring_scratch_floats(int, int, int) { return 0; }

void route_rows_consensus(const float* logits, const void* const* slots, int n_expert, int n_used, int rows,
                          float in_scale, float vram_bias, float consensus_bias, int bias_from_rank, bool norm,
                          float w_scale, int32_t* ids, float* w, void* stream) {
    if (rows <= 0) return;
    if (n_expert < 1 || n_expert > 512 || n_used < 1 || n_used > 32 || n_used > n_expert || bias_from_rank < 0 ||
        bias_from_rank > n_used)
        throw std::invalid_argument("route_rows_consensus: invalid expert routing shape");
    constexpr int chunk = 16;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
        const int m = std::min(chunk, rows - r0);
        Push p;
        p.i(n_expert);
        p.i(n_used);
        p.i(m);
        p.i(slots ? 1 : 0);
        p.i(bias_from_rank);
        p.i(norm ? 1 : 0);
        p.f(in_scale);
        p.f(vram_bias);
        p.f(consensus_bias);
        p.f(w_scale);
        strata::vk::run("route_consensus", 1, 1, 1,
                        {logits + size_t(r0) * size_t(n_expert), slots, ids + size_t(r0) * size_t(n_used),
                         w + size_t(r0) * size_t(n_used)},
                        p, stream);
    }
}

void count_picks(const int32_t* ids, int rr, int n_expert, int32_t* uses, void* stream) {
    if (rr <= 0 || n_expert <= 0 || !ids || !uses) return;
    Push p;
    p.i(rr);
    p.i(n_expert);
    strata::vk::run_n("count_picks", groups256(size_t(rr)), {ids, uses}, p, stream);
}

namespace {
uint64_t* g_far_bda = nullptr;
int g_far_bda_n = 0;
uint64_t* g_fetch_bda = nullptr;
int g_fetch_bda_n = 0;

uint64_t* grow_u64(uint64_t*& ptr, int& cap, int n) {
    if (n <= cap && ptr) return ptr;
    if (ptr) strata::gpu::free_device(ptr);
    ptr = nullptr;
    cap = 0;
    if (strata::gpu::malloc_device(reinterpret_cast<void**>(&ptr), size_t(n) * sizeof(uint64_t)) !=
        strata::gpu::kSuccess)
        throw std::runtime_error("vulkan far table");
    cap = n;
    return ptr;
}
}  // namespace

void far_plan(const void* const* slots, const void* const* far, const int32_t* ids, int rr, int n_expert,
              uint8_t* stage, size_t stride, void** tab, FarFetch* fetch, int* count, void* stream) {
    if (n_expert <= 0) return;
    uint64_t* far_bda = grow_u64(g_far_bda, g_far_bda_n, n_expert);
    const int fetch_n = std::max(rr, 1);
    uint64_t* fetch_bda = grow_u64(g_fetch_bda, g_fetch_bda_n, fetch_n * 2);
    if (!strata::gpu::stream_capturing(nullptr)) strata::gpu::device_synchronize();
    for (int e = 0; e < n_expert; ++e) {
        uint64_t addr = 0;
        if (far && far[e]) strata::vk::device_address(far[e], &addr);
        far_bda[e] = addr;
    }
    uint64_t stage_host = reinterpret_cast<uint64_t>(stage);
    uint64_t stage_bda = 0;
    if (stage) strata::vk::device_address(stage, &stage_bda);
    Push p;
    p.i(rr);
    p.i(n_expert);
    p.i64(int64_t(stride));
    p.i64(int64_t(stage_host));
    p.i64(int64_t(stage_bda));
    strata::vk::run("far_plan", 1, 1, 1, {slots, far, ids, tab, fetch, count, far_bda, fetch_bda}, p, stream);
}

void far_pull(const FarFetch*, const int* count, int most, size_t bytes, void* stream) {
    if (most <= 0 || bytes < 16 || !count || !g_fetch_bda) return;
    if ((bytes % 16) != 0) throw std::invalid_argument("far_pull: bytes must be a multiple of 16");
    Push p;
    p.i(int(bytes / 16));
    strata::vk::run("far_pull", 16, uint32_t(most), 1, {g_fetch_bda, count}, p, stream);
}

namespace {
void quant_q4_block(const float* x, block_q4_0& b) {
    float amax = 0.0f, mx = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float v = x[i];
        const float a = std::fabs(v);
        if (a > amax || (a == amax && v > mx)) {
            amax = a;
            mx = v;
        }
    }
    const float d = mx / -8.0f;
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    b.d = f16_bits(d);
    for (int i = 0; i < 16; ++i) {
        int q0 = int(x[i] * inv + 8.5f);
        int q1 = int(x[i + 16] * inv + 8.5f);
        q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
        q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
        b.qs[i] = uint8_t(q0 | (q1 << 4));
    }
}

void store_q4_row(const float* x, block_q4_0* out, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) quant_q4_block(x + b * 32, out[b]);
}

void dequant_q4_row(const block_q4_0* in, int8_t* codes, uint16_t* scales, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        scales[b] = in[b].d;
        for (int j = 0; j < 16; ++j) {
            codes[b * 32 + j] = int8_t(int(in[b].qs[j] & 15) - 8);
            codes[b * 32 + j + 16] = int8_t(int(in[b].qs[j] >> 4) - 8);
        }
    }
}
}  // namespace

void store_q4(const float* x, block_q4_0* out, int n, int64_t pos, int rows, void*) {
    if (rows <= 0) return;
    if (n % 32) throw std::invalid_argument("store_q4: n must be a multiple of 32");
    sync();
    const int nb = n / 32;
    for (int r = 0; r < rows; ++r) store_q4_row(x + size_t(r) * size_t(n), out + (size_t(pos) + size_t(r)) * size_t(nb), n);
}

void store_q4_at(const float* x, block_q4_0* out, int n, const long long* at, int rows, int ring, void*) {
    if (rows <= 0) return;
    if (n % 32) throw std::invalid_argument("store_q4_at: n must be a multiple of 32");
    if (!at) throw std::invalid_argument("store_q4_at: null at");
    sync();
    const int nb = n / 32;
    const int64_t base = *at;
    for (int r = 0; r < rows; ++r) {
        int64_t pos = base + r;
        if (ring > 0) pos %= ring;
        store_q4_row(x + size_t(r) * size_t(n), out + size_t(pos) * size_t(nb), n);
    }
}

void dequant_q4_to_q8(const block_q4_0* in, int8_t* codes, uint16_t* scales, int n, int rows, void*,
                      const long long* at) {
    if (rows <= 0) return;
    if (n % 32) throw std::invalid_argument("dequant_q4_to_q8: n must be a multiple of 32");
    sync();
    const int nb = n / 32;
    const int64_t base = at ? *at : 0;
    for (int r = 0; r < rows; ++r) {
        const int64_t row = base + r;
        dequant_q4_row(in + size_t(row) * size_t(nb), codes + size_t(row) * size_t(n), scales + size_t(row) * size_t(nb),
                       n);
    }
}

namespace {
float gelu_tanh(float x) {
    constexpr float c = 0.7978845608028654f, a = 0.044715f;
    return 0.5f * x * (1.0f + std::tanh(c * x * (1.0f + a * x * x)));
}
}  // namespace

void geglu(const float* gate, const float* up, float* out, int n, void*) {
    if (n <= 0) return;
    sync();
    for (int i = 0; i < n; ++i) out[i] = gelu_tanh(gate[i]) * up[i];
}

void geglu_rows(const float* gate_up, float* out, int n, int rows, void*, const ExpertScales* scales) {
    if (n <= 0 || rows <= 0) return;
    sync();
    const ExpertScales s = scales ? *scales : ExpertScales{};
    for (int r = 0; r < rows; ++r) {
        const float* row = gate_up + size_t(r) * size_t(2 * n);
        float sg = 1.0f, su = 1.0f;
        if (s.gate || s.up) {
            const int e = s.ids ? s.ids[r] : s.e[r];
            sg = s.gate ? s.gate[e] : 1.0f;
            su = s.up ? s.up[e] : 1.0f;
        }
        float* dst = out + size_t(r) * size_t(n);
        for (int i = 0; i < n; ++i) dst[i] = gelu_tanh(row[i] * sg) * (row[n + i] * su);
    }
}

void situ_rows(const float* gate_up, float* out, int n, int rows, float beta, float lb, void* stream, void* q8,
               const ExpertScales* scales) {
    if (rows <= 0) return;
    if (q8 && n % 32 != 0) throw std::invalid_argument("situ_rows: quantized rows of a multiple of 32");
    sync();
    const ExpertScales s = scales ? *scales : ExpertScales{};
    for (int r = 0; r < rows; ++r) {
        const float* row = gate_up + size_t(r) * size_t(2 * n);
        float sg = 1.0f, su = 1.0f;
        if (s.gate || s.up) {
            const int e = s.ids ? s.ids[r] : s.e[r];
            sg = s.gate ? s.gate[e] : 1.0f;
            su = s.up ? s.up[e] : 1.0f;
        }
        float* dst = out + size_t(r) * size_t(n);
        for (int i = 0; i < n; ++i) {
            const float g = row[i] * sg;
            float u = row[n + i] * su;
            if (lb > 0.0f) u = lb * std::tanh(u / lb);
            dst[i] = beta * std::tanh(g / beta) / (1.0f + std::exp(-g)) * u;
        }
    }
    if (q8) strata::kernels::native_quantize_q8_1(out, q8, n, rows, stream);
}

}  // namespace strata::poly
