// Qwen4 hyper-connections, PLE, MTP concat and fused helpers on Vulkan.
#include "uma.hpp"
#include "vk/runtime_internal.hpp"

#include "poly/qwen4_kernels.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::poly {
namespace {
using namespace strata::vk::uma;
using strata::vk::Push;

uint32_t groups256(size_t n) { return uint32_t((n + 255) / 256); }

float* scratch_f32(size_t n) {
    static float* p = nullptr;
    static size_t cap = 0;
    if (n > cap) {
        if (p && !strata::gpu::stream_capturing(nullptr)) strata::gpu::free_device(p);
        p = nullptr;
        if (strata::gpu::malloc_device(reinterpret_cast<void**>(&p), n * 4) != strata::gpu::kSuccess)
            throw std::runtime_error("qwen4 vulkan scratch");
        cap = n;
    }
    return p;
}

constexpr int kTypeQ8_0_Id = 8;
constexpr int kTypeQ6_K_Id = 14;
constexpr int kTypeBF16_Id = 30;
std::atomic<int> g_gr_fast_override{-1};

bool gr_fast_active() {
    const int ov = g_gr_fast_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_GR_FAST");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return env_on;
}

bool gr_quant_type(int w_type, int n_in) {
    if (w_type == kTypeQ8_0_Id) return n_in % 32 == 0;
    if (w_type == kTypeQ6_K_Id) return n_in % 256 == 0;
    return gr_fast_active() && (w_type == 12 || w_type == 13) && n_in % 256 == 0;
}

float* gr_scratch(size_t floats, size_t first, int slot) {
    static float* p[2] = {nullptr, nullptr};
    static size_t have[2] = {0, 0};
    if (floats > have[slot]) {
        const size_t n = std::max(floats, first);
        if (strata::gpu::malloc_device(reinterpret_cast<void**>(&p[slot]), n * 4) != strata::gpu::kSuccess)
            throw std::runtime_error("the composed GR kernels: no memory for their rows");
        have[slot] = n;
    }
    return p[slot];
}

void launch_gr_norm(float* r, const float* block_out, const float* prev_inject, const float* w_norm, float* xn,
                    uint16_t* xh, float* inv, int n_embd, int hc, int rows, float eps, bool write_prev) {
    Push p;
    p.i(0);
    p.i(n_embd);
    p.i(hc);
    p.i(rows);
    p.i(0);
    p.i(0);
    p.i(write_prev ? 1 : 0);
    p.i(xn && !inv ? 1 : 0);
    p.i(0);
    p.i(xh ? 1 : 0);
    p.i(inv ? 1 : 0);
    p.f(eps);
    p.i(0);
    strata::vk::run_n("q4_ops", uint32_t(rows) * uint32_t(hc),
                      {r, w_norm, xn, block_out, prev_inject, inv, xh, nullptr}, p, nullptr);
}

void launch_elem(int op, const void* a, const void* b, const void* c, const void* d, const void* e, const void* f,
                 const void* g, const void* ids, const void* tap, const void* ro, int n_embd, int hc, int rows,
                 int n_used, int has_scale, int has_tap, int tap_stride, uint32_t groups, const void* snap = nullptr,
                 int has_snap = 0, int snap_stride = 0, int snaps = 0) {
    Push p;
    p.i(op);
    p.i(n_embd);
    p.i(hc);
    p.i(rows);
    p.i(n_used);
    p.i(has_scale);
    p.i(has_tap);
    p.i(tap_stride);
    p.i(has_snap);
    p.i(snap_stride);
    p.i(snaps);
    strata::vk::run_n("q4_elem", groups, {a, b, c, d, e, f, g, ids, tap, ro, snap}, p, nullptr);
}

}  // namespace

size_t mmq_halves_at(int64_t rows, int64_t cols) {
    const int64_t c = (cols + 31) / 32 * 32;
    const size_t q8 = size_t(rows) * size_t(c / 32) * 36;
    return (q8 + 255) / 256 * 256;
}

void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq, int n_embd, int hc, int rows, float eps,
                      void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0)) throw std::invalid_argument("q4_gr_norm_quant: quantized path requires n_embd % 32 == 0");
    launch_gr_norm(const_cast<float*>(r), nullptr, nullptr, w_norm, xn, nullptr, nullptr, n_embd, hc, rows, eps, false);
    if (xq) strata::kernels::native_quantize_q8_1(xn, xq, n_embd, rows * hc, stream);
}

void q4_gr_norm_half(const float* r, const float* w_norm, float* xn, void* mq, int n_embd, int hc, int rows, float eps,
                     void*, float* inv) {
    if (rows <= 0) return;
    auto* xh = mq ? reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(mq) + mmq_halves_at(rows, int64_t(hc) * n_embd))
                  : nullptr;
    launch_gr_norm(const_cast<float*>(r), nullptr, nullptr, w_norm, xn, xh, inv, n_embd, hc, rows, eps, false);
}

void q4_gr_write_norm_half(float* r, const float* block_out, const float* prev_inject, const float* w_norm, float* xn,
                           void* mq, int n_embd, int hc, int rows, float eps, void*, float* inv) {
    if (rows <= 0) return;
    auto* xh = mq ? reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(mq) + mmq_halves_at(rows, int64_t(hc) * n_embd))
                  : nullptr;
    launch_gr_norm(r, block_out, prev_inject, w_norm, xn, xh, inv, n_embd, hc, rows, eps, true);
}

void q4_gr_gate_mean_r(const float* r, const float* inv, const float* w_norm, const float* gate, float* mixed,
                       void* mixed_xq, int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (hc != 4 || (mixed_xq && n_embd % 32 != 0)) throw std::invalid_argument("q4_gr_gate_mean_r: 4 streams, n_embd % 32");
    Push p;
    p.i(2);
    p.i(n_embd);
    p.i(hc);
    p.i(rows);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(1);
    p.f(0.0f);
    p.i(0);
    strata::vk::run_n("q4_ops", uint32_t(rows), {r, gate, mixed, inv, w_norm, nullptr, nullptr, nullptr}, p, nullptr);
    if (mixed_xq) strata::kernels::native_quantize_q8_1(mixed, mixed_xq, n_embd, rows, stream);
}

void q4_gr_write(float* r, const float* block_out, const float* inject, int n_embd, int hc, int rows, void*) {
    if (rows <= 0) return;
    launch_elem(1, r, block_out, inject, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, n_embd, hc, rows,
                0, 0, 0, 0, groups256(size_t(rows) * size_t(hc) * size_t(n_embd)));
}

void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject, const float* w_norm, float* xn,
                            void* xq, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_write_norm_quant: quantized path requires n_embd % 32 == 0");
    launch_gr_norm(r, block_out, prev_inject, w_norm, xn, nullptr, nullptr, n_embd, hc, rows, eps, true);
    if (xq) strata::kernels::native_quantize_q8_1(xn, xq, n_embd, rows * hc, stream);
}

void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject, int hc_lr, int hc, int rows,
                            void* stream, uint16_t* lo_bf16) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_split_silu_quant: quantized path requires hc_lr % 32 == 0");
    Push p;
    p.i(3);
    p.i(0);
    p.i(hc);
    p.i(rows);
    p.i(0);
    p.i(hc_lr);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(lo_bf16 ? 1 : 0);
    p.i(inject ? 1 : 0);
    p.f(0.0f);
    p.i(0);
    strata::vk::run_n("q4_ops", uint32_t(rows), {lo_inj, lo, inject, nullptr, nullptr, nullptr, lo_bf16, nullptr}, p,
                      nullptr);
    if (lo_xq) strata::kernels::native_quantize_q8_1(lo, lo_xq, hc_lr, rows, stream);
}

void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0)) throw std::invalid_argument("q4_gr_silu_quant: quantized path requires hc_lr % 32 == 0");
    Push p;
    p.i(4);
    p.i(0);
    p.i(hc);
    p.i(rows);
    p.i(0);
    p.i(hc_lr);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(lo_bf16 ? 1 : 0);
    p.i(0);
    p.f(0.0f);
    p.i(0);
    strata::vk::run_n("q4_ops", uint32_t(rows), {lo, nullptr, nullptr, nullptr, nullptr, nullptr, lo_bf16, nullptr}, p,
                      nullptr);
    if (lo_xq) strata::kernels::native_quantize_q8_1(lo, lo_xq, hc_lr, rows, stream);
}

void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq, int n_embd, int hc,
                           int rows, void* stream) {
    if (rows <= 0) return;
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_quant: quantized path requires n_embd % 32 == 0");
    Push p;
    p.i(2);
    p.i(n_embd);
    p.i(hc);
    p.i(rows);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(0);
    p.f(0.0f);
    p.i(0);
    strata::vk::run_n("q4_ops", uint32_t(rows), {xn, gate, mixed, nullptr, nullptr, nullptr, nullptr, nullptr}, p,
                      nullptr);
    if (mixed_xq) strata::kernels::native_quantize_q8_1(mixed, mixed_xq, n_embd, rows, stream);
}

void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden, const float* w_norm_key,
                      const float* w_norm_query, const float* w_norm_conv, float* gated, float* conv_in, int n_embd,
                      int hc, int rows, float eps, void*) {
    if (rows <= 0) return;
    Push p;
    p.i(n_embd);
    p.i(hc);
    p.i(rows);
    p.f(eps);
    strata::vk::run_n("ple_gate", uint32_t(rows) * uint32_t(hc),
                      {ple_k, ple_v, hidden, w_norm_key, w_norm_query, w_norm_conv, gated, conv_in}, p, nullptr);
}

void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv, float* hist, float* hidden,
                     int channels, int conv_k, int dil, int rows, void*, void* snap_v, size_t stride, unsigned snaps,
                     int snap_fmt, uint32_t*) {
    if (snap_v && snap_fmt != kSnapF32) throw std::invalid_argument("q4_ple_conv_res: F32 snapshots only on Vulkan");
    float* snap = static_cast<float*>(snap_v);
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res: hist_len must be 1..16");
    launch_elem(10, conv_in, gated, w_conv, hist, hidden, nullptr, nullptr, nullptr, nullptr, nullptr, channels, conv_k,
                rows, dil, 0, 0, 0, groups256(size_t(channels)), snap, snap ? 1 : 0, int(stride), int(snaps));
}

void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv, const SeqStates& seqs,
                          float* hidden, int channels, int conv_k, int dil, void* stream) {
    for (int k = 0; k < seqs.n; ++k) {
        const size_t off = size_t(seqs.first[k]) * channels;
        q4_ple_conv_res(conv_in + off, gated + off, w_conv, seqs.state[k], hidden + off, channels, conv_k, dil,
                        seqs.rows[k], stream, seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u, seqs.snap_fmt, seqs.snap_ovf);
    }
}

void q4_ple_conv_res_ro(const float* conv_in, const float* gated, const float* w_conv, const float* hist, float* ro_in,
                        float* hidden, int channels, int conv_k, int dil, int rows, void*) {
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_ro: hist_len must be 1..16");
    launch_elem(10, conv_in, gated, w_conv, hist, hidden, nullptr, nullptr, nullptr, nullptr, ro_in, channels, conv_k,
                rows, dil, 0, 1, 0, groups256(size_t(channels)));
}

void q4_ple_hist_commit(const float* ro_in, float* hist, int channels, int conv_k, int dil, int n_keep,
                        const Q4CommitPath* path, void*) {
    if (n_keep <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_hist_commit: hist_len must be 1..16");
    if (!path) {
        launch_elem(11, ro_in, nullptr, nullptr, hist, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, channels,
                    conv_k, 1, n_keep, 0, 0, dil, groups256(size_t(channels)));
        return;
    }
    static int32_t* path_ids = nullptr;
    static int32_t h_path[16];
    if (!path_ids) {
        if (strata::gpu::malloc_device(reinterpret_cast<void**>(&path_ids), 16 * sizeof(int32_t)) !=
            strata::gpu::kSuccess)
            throw std::runtime_error("q4_ple_hist_commit: path ids");
    }
    for (int i = 0; i < 16; ++i) h_path[i] = i < n_keep ? int(path->idx[i]) : 0;
    strata::gpu::memcpy_async(path_ids, h_path, 16 * sizeof(int32_t), strata::gpu::kHostToDevice, nullptr);
    launch_elem(11, ro_in, nullptr, nullptr, hist, nullptr, nullptr, nullptr, path_ids, nullptr, nullptr, channels,
                conv_k, 1, n_keep, 1, 0, dil, groups256(size_t(channels)));
}

void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm, float* eh_in,
                      int n_embd, int hc, int rows, float eps, void*) {
    if (rows <= 0) return;
    Push p;
    p.i(n_embd);
    p.i(hc);
    p.i(rows);
    p.f(eps);
    strata::vk::run_n("mtp_concat", uint32_t(rows) * uint32_t(hc), {e, h, w_enorm, w_hnorm, eh_in}, p, nullptr);
}

void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void*) {
    if (rows <= 0) return;
    launch_elem(7, in, out_a, out_b, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, na, nb, rows, 0, 0, 0,
                0, groups256(size_t(rows) * size_t(na + nb)));
}

void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int n, int rows, float limit, void* stream) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("q4_swiglu_clamp_q8_1: requires n % 32 == 0");
    Push p;
    p.i(n);
    p.i(rows);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(0);
    p.f(limit);
    strata::vk::run_n("swiglu_q8", uint32_t(rows) * uint32_t(n / 32), {gate, up, q8, nullptr, nullptr, nullptr}, p,
                      stream);
}

void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream) {
    if (rows <= 0) return;
    const int d_inner = n_head * head_dim;
    if (d_inner % 32 != 0) throw std::invalid_argument("q4_mul_sigmoid_q8_1: requires n_head * head_dim % 32 == 0");
    float* tmp = scratch_f32(size_t(rows) * size_t(d_inner));
    launch_elem(8, att, qg, tmp, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, head_dim, n_head, rows, 0,
                0, 0, 0, groups256(size_t(rows) * size_t(d_inner)));
    strata::kernels::native_quantize_q8_1(tmp, q8, d_inner, rows, stream);
}

void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d, const float* w,
                             const float* down_scale, const int32_t* ids, const float* inject, float* tap_out,
                             int64_t tap_stride, int n_embd, int n_used, int hc, int rows, void*) {
    if (rows <= 0) return;
    launch_elem(5, r, fo, sg, d, w, down_scale, inject, ids, tap_out, nullptr, n_embd, hc, rows, n_used,
                down_scale ? 1 : 0, tap_out ? 1 : 0, int(tap_stride), groups256(size_t(rows) * size_t(n_embd)));
}

void q4_gr_fast_override(int mode) { g_gr_fast_override.store(mode, std::memory_order_relaxed); }

bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32, float* lo, void* lo_xq,
                           float* inject, unsigned* q8_cnt, int hc_dim, int hc_lr, int hc, bool has_inject, int rows,
                           void* stream) {
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || hc_lr <= 0 || (hc_lr % 32) != 0) return false;
    if (lo_xq != nullptr && ((q8_cnt == nullptr && !gr_fast_active()) || lo_xq == xn_xq)) return false;
    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    const bool quant = w_type != kTypeBF16_Id;
    if (quant ? (!xn_xq || !gr_quant_type(w_type, hc_dim))
              : (w_type != kTypeBF16_Id || !xn_f32 || (hc_dim % 8) != 0))
        return false;
    float* y = has_inject ? gr_scratch(size_t(rows) * size_t(n_out), size_t(8) * size_t(n_out), 0) : lo;
    if (quant)
        strata::kernels::native_mmvq(w_type, w, xn_xq, y, hc_dim, n_out, rows, stream);
    else
        gemv_bf16(static_cast<const uint16_t*>(w), xn_f32, y, hc_dim, n_out, n_out, rows, stream);
    if (has_inject) q4_gr_split_silu_quant(y, lo, lo_xq, inject, hc_lr, hc, rows, stream);
    else q4_gr_silu_quant(lo, lo_xq, hc_lr, hc, rows, stream);
    return true;
}

bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32, const float* xn,
                              float* mixed, void* mixed_xq, unsigned*, int n_embd, int hc, int hc_lr, int rows,
                              void* stream) {
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || n_embd <= 0 || hc_lr <= 0) return false;
    if (mixed_xq != nullptr && (n_embd % 32) != 0) return false;
    const int hc_dim = n_embd * hc;
    const bool quant = w_type != kTypeBF16_Id;
    if (quant ? (!lo_xq || !gr_quant_type(w_type, hc_lr))
              : (w_type != kTypeBF16_Id || !lo_f32 || (hc_lr % 8) != 0))
        return false;
    float* gate = gr_scratch(size_t(rows) * size_t(hc_dim), size_t(8) * size_t(hc_dim), 1);
    if (quant)
        strata::kernels::native_mmvq(w_type, w_up, lo_xq, gate, hc_lr, hc_dim, rows, stream);
    else
        gemv_bf16(static_cast<const uint16_t*>(w_up), lo_f32, gate, hc_lr, hc_dim, hc_dim, rows, stream);
    q4_gr_gate_mean_quant(xn, gate, mixed, mixed_xq, n_embd, hc, rows, stream);
    return true;
}

namespace {
void k8v4_v_scale(const float* xr, float& d_out, float& id_out) {
    float amax = 0.0f, mval = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float val = xr[j];
        if (!std::isfinite(val)) continue;
        const float a = std::fabs(val);
        if (a > amax || (a == amax && val > mval)) {
            amax = a;
            mval = val;
        }
    }
    float d = mval / -8.0f;
    float id = 0.0f;
    if (!std::isfinite(d)) {
        d = 0.0f;
    } else {
        if (std::fabs(d) > 65504.0f) d = d > 0.0f ? 65504.0f : -65504.0f;
        if (d != 0.0f) {
            const float inv = 1.0f / d;
            if (std::isfinite(inv)) id = inv;
            else d = 0.0f;
        }
    }
    d_out = d;
    id_out = id;
}

int8_t k8v4_v_code(float val, float id) {
    if (!std::isfinite(val)) return 0;
    float s = val * id + 8.5f;
    if (s < 0.0f) s = 0.0f;
    if (s > 15.0f) s = 15.0f;
    return int8_t(int(s) - 8);
}

void store_q4_to_q8_rows(const float* x, int8_t* codes, uint16_t* scales, int n, int64_t base, int rows, int ring) {
    const int nb = n / 32;
    for (int r = 0; r < rows; ++r) {
        int64_t row = base + r;
        if (ring > 0) row %= ring;
        const float* xr = x + size_t(r) * size_t(n);
        int8_t* cr = codes + size_t(row) * size_t(n);
        uint16_t* sr = scales + size_t(row) * size_t(nb);
        for (int b = 0; b < nb; ++b) {
            float d = 0.0f, id = 0.0f;
            k8v4_v_scale(xr + b * 32, d, id);
            sr[b] = strata::vk::uma::f16_bits(d);
            for (int j = 0; j < 32; ++j) cr[b * 32 + j] = k8v4_v_code(xr[b * 32 + j], id);
        }
    }
}
}  // namespace

void q4_store_q4_to_q8(const float* x, int8_t* codes, uint16_t* scales, int n, int64_t pos, int rows, void*) {
    if (rows <= 0 || n <= 0) return;
    if (n % 32) throw std::invalid_argument("q4_store_q4_to_q8: n must be a multiple of 32");
    if (!x || !codes || !scales) throw std::invalid_argument("q4_store_q4_to_q8: null pointer");
    sync();
    store_q4_to_q8_rows(x, codes, scales, n, pos, rows, 0);
}

void q4_store_q4_to_q8_at(const float* x, int8_t* codes, uint16_t* scales, int n, const long long* at, int rows,
                          int ring, void*) {
    if (rows <= 0 || n <= 0) return;
    if (n % 32) throw std::invalid_argument("q4_store_q4_to_q8_at: n must be a multiple of 32");
    if (!x || !codes || !scales || !at) throw std::invalid_argument("q4_store_q4_to_q8_at: null pointer");
    sync();
    store_q4_to_q8_rows(x, codes, scales, n, *at, rows, ring);
}

bool q4_gr_fast_enabled() noexcept {
    const int ov = g_gr_fast_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* v = std::getenv("STRATA_POLY_GR_FAST");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

}  // namespace strata::poly
