// Qwen4 fused GDN decode and B6 MMVQ mode storage.
#include "uma.hpp"
#include "vk/runtime_internal.hpp"

#include "poly/qwen4_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::poly {
namespace {
using namespace strata::vk::uma;
using strata::vk::Push;

uint32_t groups256(size_t n) { return uint32_t((n + 255) / 256); }

void gdn_state_host(const float* qkv, const float* decay, const float* share, float* s, float* out, int dim, int n_head,
                    int k_heads, int rows, bool read_only) {
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
    std::vector<float> local;
    for (int h = 0; h < n_head; ++h) {
        const int hk = h % k_heads;
        for (int j = 0; j < dim; ++j) {
            float* col = s + (size_t(h) * dim + j) * dim;
            float* work = col;
            if (read_only) {
                local.assign(col, col + dim);
                work = local.data();
            }
            for (int row = 0; row < rows; ++row) {
                const float* x = qkv + size_t(row) * rn;
                const float* q = x + size_t(hk) * dim;
                const float* k = x + keys + size_t(hk) * dim;
                const float v = x[2 * keys + size_t(h) * dim + j];
                const float da = decay[size_t(row) * n_head + h];
                const float sa = share[size_t(row) * n_head + h];
                float sk = 0.0f;
                for (int i = 0; i < dim; ++i) sk += da * work[i] * k[i];
                const float delta = (v - sk) * sa;
                float o = 0.0f;
                for (int i = 0; i < dim; ++i) {
                    work[i] = da * work[i] + k[i] * delta;
                    o += work[i] * q[i];
                }
                out[size_t(row) * d_inner + size_t(h) * dim + j] = o;
            }
        }
    }
}

void fused_gpu(const float* qkv_gate, const float* beta_alpha, const float* conv_w, float* past, float* qkv_tmp,
               float* alpha_tmp, float* beta_tmp, const float* dt, const float* a, float* state, const float* o_norm,
               float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows, float eps, bool read_only,
               float* ro_raw, void* stream, float* snap_past = nullptr, float* snap_state = nullptr, size_t stride = 0,
               unsigned snaps = 0) {
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const int qg_stride = conv_dim + d_inner;
    Push pg;
    pg.i(v_heads);
    pg.i(rows);
    pg.i(1);
    strata::vk::run_n("gdn_gates", groups256(size_t(rows) * size_t(v_heads)), {beta_alpha, dt, a, alpha_tmp, beta_tmp},
                      pg, stream);
    Push pc;
    pc.i(conv_dim);
    pc.i(rows);
    pc.i(qg_stride);
    pc.i(read_only ? 1 : 0);
    pc.i(ro_raw ? 1 : 0);
    pc.i(snap_past ? 1 : 0);
    pc.i(int(stride));
    pc.i(int(snaps));
    strata::vk::run_n("gdn_conv", groups256(size_t(conv_dim)), {qkv_gate, conv_w, past, qkv_tmp, ro_raw, snap_past}, pc,
                      stream);
    Push pn;
    pn.i(conv_dim);
    pn.i(s_dim);
    pn.i(k_heads);
    pn.i(rows);
    pn.f(eps);
    strata::vk::run_n("gdn_qknorm", uint32_t(rows) * uint32_t(2 * k_heads), {qkv_tmp}, pn, stream);
    Push ps;
    ps.i(s_dim);
    ps.i(v_heads);
    ps.i(k_heads);
    ps.i(rows);
    ps.i(read_only ? 1 : 0);
    ps.i(snap_state ? 1 : 0);
    ps.i(int(stride));
    ps.i(int(snaps));
    strata::vk::run_n("gdn_state", uint32_t(v_heads) * uint32_t(s_dim),
                      {qkv_tmp, alpha_tmp, beta_tmp, state, out, snap_state}, ps, stream);
    Push po;
    po.i(s_dim);
    po.i(v_heads);
    po.i(conv_dim);
    po.i(rows);
    po.i(1);
    po.f(eps);
    strata::vk::run_n("gdn_out", uint32_t(rows) * uint32_t(v_heads), {qkv_gate, o_norm, out, nullptr}, po, stream);
    if (out_xq) strata::kernels::native_quantize_q8_1(out, out_xq, d_inner, rows, stream);
}

void fused_conv_gates_host(const float* qkv_gate, const float* beta_alpha, const float* conv_w, float* past,
                           float* qkv_tmp, float* alpha_tmp, float* beta_tmp, const float* dt, const float* a,
                           int s_dim, int v_heads, int k_heads, int rows, float eps, bool read_only, float* ro_raw) {
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = size_t(conv_dim + d_inner);
    const float q_scale = 1.0f / std::sqrt(float(s_dim));
    for (int t = 0; t < rows; ++t)
        for (int h = 0; h < v_heads; ++h) {
            const float* ba = beta_alpha + size_t(t) * size_t(2 * v_heads);
            const float g = ba[v_heads + h] + dt[h];
            alpha_tmp[t * v_heads + h] = std::exp(softplus(g) * a[h]);
            beta_tmp[t * v_heads + h] = sigmoid(ba[h]);
        }
    std::vector<float> y(static_cast<size_t>(s_dim));
    for (int b = 0; b < conv_heads; ++b) {
        const bool is_q = b < k_heads;
        const bool is_qk = b < 2 * k_heads;
        for (int d = 0; d < s_dim; ++d) {
            const int ch = b * s_dim + d;
            const float* wc = conv_w + size_t(ch) * 4;
            float* st = past + size_t(ch) * 3;
            float s0 = st[0], s1 = st[1], s2 = st[2];
            for (int t = 0; t < rows; ++t) {
                const float v = qkv_gate[size_t(t) * qg_stride + ch];
                if (ro_raw) ro_raw[size_t(t) * conv_dim + ch] = v;
                const float sum = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v * wc[3];
                s0 = s1;
                s1 = s2;
                s2 = v;
                y[size_t(d)] = silu(sum);
                qkv_tmp[size_t(t) * conv_dim + ch] = y[size_t(d)];
            }
            if (!read_only) {
                st[0] = s0;
                st[1] = s1;
                st[2] = s2;
            }
        }
        if (is_qk) {
            for (int t = 0; t < rows; ++t) {
                float ss = 0.0f;
                for (int d = 0; d < s_dim; ++d) {
                    const float v = qkv_tmp[size_t(t) * conv_dim + b * s_dim + d];
                    ss += v * v;
                }
                const float inv = 1.0f / std::sqrt(ss + eps);
                for (int d = 0; d < s_dim; ++d) {
                    float v = qkv_tmp[size_t(t) * conv_dim + b * s_dim + d] * inv;
                    if (is_q) v *= q_scale;
                    qkv_tmp[size_t(t) * conv_dim + b * s_dim + d] = v;
                }
            }
        }
    }
}

void fused_out_host(const float* qkv_gate, const float* o_norm, float* out, void* out_xq, int s_dim, int v_heads,
                    int k_heads, int rows, float eps) {
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = size_t(conv_dim + d_inner);
    std::vector<float> row(static_cast<size_t>(d_inner));
    for (int t = 0; t < rows; ++t) {
        for (int h = 0; h < v_heads; ++h) {
            float* o = out + (size_t(t) * v_heads + h) * s_dim;
            float ss = 0.0f;
            for (int d = 0; d < s_dim; ++d) ss += o[d] * o[d];
            const float inv = 1.0f / std::sqrt(ss / float(s_dim) + eps);
            for (int d = 0; d < s_dim; ++d) {
                const float zz = qkv_gate[size_t(t) * qg_stride + conv_dim + h * s_dim + d];
                o[d] = o[d] * inv * o_norm[d] * sigmoid(zz);
                row[size_t(h * s_dim + d)] = o[d];
            }
        }
        if (out_xq) quantize_q8_1_row(row.data(), static_cast<uint8_t*>(out_xq) + size_t(t) * (d_inner / 32) * 36, d_inner);
    }
}

}  // namespace

void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w, float* past, float* qkv_tmp,
                         float* alpha_tmp, float* beta_tmp, const float* dt, const float* a, float* state,
                         const float* o_norm, float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, void* snap_past, void* snap_state, size_t stride, unsigned snaps,
                         int snap_fmt, uint32_t*) {
    if ((snap_past || snap_state) && snap_fmt != kSnapF32 && snap_fmt != 0)
        throw std::invalid_argument("q4_gdn_decode_fused: F32 snapshots only");
    if (rows <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_decode_fused: requires s_dim == 128");
    fused_gpu(qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a, state, o_norm, out, out_xq, s_dim,
              v_heads, k_heads, rows, eps, false, nullptr, stream, static_cast<float*>(snap_past),
              static_cast<float*>(snap_state), stride, snaps);
}

void q4_gdn_decode_fused_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w, const float* past,
                            float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta, const float* dt,
                            const float* a, const float* state, const float* o_norm, float* out, void* out_xq,
                            int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_decode_fused_ro: requires s_dim == 128");
    fused_gpu(qkv_gate, beta_alpha, conv_w, const_cast<float*>(past), ro_qkv, ro_alpha, ro_beta, dt, a,
              const_cast<float*>(state), o_norm, out, out_xq, s_dim, v_heads, k_heads, rows, eps, true, ro_raw_qkv,
              stream);
}

void pack_path(Push& p, const Q4CommitPath* path, int n_keep) {
    p.i(path ? 1 : 0);
    for (int i = 0; i < 16; ++i) p.i(path && i < n_keep ? int(path->idx[i]) : i);
}

void q4_gdn_commit_all_layers(const Q4GdnRoLayer* layers, int n_layers, int s_dim, int v_heads, int k_heads, int n_keep,
                              const Q4CommitPath* path, void* stream) {
    if (n_keep <= 0 || n_layers <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_commit_all_layers: requires s_dim == 128");
    if (n_keep > 16) throw std::invalid_argument("q4_gdn_commit_all_layers: n_keep must be <= 16");
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    for (int il = 0; il < n_layers; ++il) {
        const Q4GdnRoLayer& L = layers[il];
        Push pp;
        pp.i(conv_dim);
        pp.i(n_keep);
        pack_path(pp, path, n_keep);
        strata::vk::run_n("gdn_commit_past", groups256(size_t(conv_dim)), {L.past, L.raw_qkv}, pp, stream);
        Push ps;
        ps.i(s_dim);
        ps.i(v_heads);
        ps.i(k_heads);
        ps.i(n_keep);
        pack_path(ps, path, n_keep);
        strata::vk::run_n("gdn_commit_state", uint32_t(v_heads) * uint32_t(s_dim), {L.qkv, L.alpha, L.beta, L.state}, ps,
                          stream);
    }
}

void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const SeqStates& seqs_conv, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a, const SeqStates& seqs_gdn, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows, float eps,
                              void* stream) {
    if (rows <= 0 || seqs_conv.n <= 0) return;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = size_t(conv_dim + d_inner);
    for (int k = 0; k < seqs_conv.n; ++k) {
        const int first = seqs_conv.first[k];
        const int n = seqs_conv.rows[k];
        void* xq = nullptr;
        if (out_xq) xq = static_cast<uint8_t*>(out_xq) + size_t(first) * size_t(d_inner / 32) * 36;
        q4_gdn_decode_fused(qkv_gate + size_t(first) * qg_stride, beta_alpha + size_t(first) * size_t(2 * v_heads),
                            conv_w, seqs_conv.state[k], qkv_tmp + size_t(first) * conv_dim,
                            alpha_tmp + size_t(first) * v_heads, beta_tmp + size_t(first) * v_heads, dt, a,
                            seqs_gdn.state[k], o_norm, out + size_t(first) * d_inner, xq, s_dim, v_heads, k_heads, n,
                            eps, stream, seqs_conv.snap[k], seqs_gdn.snap[k], 0, seqs_conv.snap[k] ? 1u : 0u,
                            seqs_conv.snap_fmt, seqs_conv.snap_ovf);
    }
}

}  // namespace strata::poly
