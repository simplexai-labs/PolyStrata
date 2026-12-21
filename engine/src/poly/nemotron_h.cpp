// src/poly/nemotron_h.cpp - NVIDIA Nemotron-H MoE ("nemotron_h_moe") implementation for PolyStrata.
// Reference math: llama.cpp src/models/nemotron-h.cpp & src/models/mamba-base.cpp.
#include "nemotron_h.hpp"

#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr size_t kScoreFloats = size_t(16) << 20;
constexpr size_t kQ8WorkRows = 2048;

}  // namespace

void NemotronH::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_mamba_ = n_attn_ = 0;
}

void NemotronH::load_geometry() {
    check_tu_abi("nemotron_h");
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported nemotron_h_moe model: ") + what);
    };

    n_head_ = shape_i("attention.head_count");
    head_dim_ = shape_i("attention.key_length");
    need(n_head_ > 0 && head_dim_ > 0 && head_dim_ <= 256, "bad attention.head_count/key_length");

    d_conv_ = shape_i("ssm.conv_kernel");
    d_inner_ = shape_i("ssm.inner_size");
    d_state_ = shape_i("ssm.state_size");
    n_ssm_head_ = shape_i("ssm.time_step_rank");
    n_group_ = shape_i("ssm.group_count");
    need(d_conv_ == 4, "ssm.conv_kernel must be 4");
    need(d_state_ == 128, "ssm.state_size must be 128");
    need(d_inner_ > 0 && n_ssm_head_ > 0 && n_group_ > 0 && d_inner_ % n_ssm_head_ == 0 && d_inner_ % n_group_ == 0,
         "bad ssm geometry");
    d_xbc_ = d_inner_ + 2 * n_group_ * d_state_;
    d_in_proj_ = 2 * d_inner_ + 2 * n_group_ * d_state_ + n_ssm_head_;

    const MetaValue* kv = find("attention.head_count_kv");
    const MetaValue* ff = find("feed_forward_length");
    need(kv && kv->type == MetaType::ARRAY && (int) kv->items.size() >= n_layer_,
         "attention.head_count_kv array missing");
    need(ff && ff->type == MetaType::ARRAY && (int) ff->items.size() >= n_layer_,
         "feed_forward_length array missing");

    kinds_.assign((size_t) n_layer_, Kind::kMamba2);
    for (int il = 0; il < n_layer_; ++il) {
        const int h_kv = (int) kv->items[(size_t) il].u;
        const int f_len = (int) ff->items[(size_t) il].u;
        if (h_kv > 0) {
            need(n_head_ % h_kv == 0, "kv heads must divide q heads");
            need(n_kv_ == 0 || h_kv == n_kv_, "attention layers have mismatched kv heads");
            n_kv_ = h_kv;
            kinds_[(size_t) il] = Kind::kAttn;
        } else if (f_len > 0) {
            kinds_[(size_t) il] = Kind::kMoe;
        } else {
            kinds_[(size_t) il] = Kind::kMamba2;
        }
    }
    need(n_kv_ > 0, "no attention layers found");
    need(!q8() || (n_kv_ * head_dim_) % 32 == 0, "--kv q8_0 needs n_kv * head_dim % 32 == 0");

    const MetaValue* norm = find("expert_weights_norm");
    w_norm_ = norm ? norm->u != 0 : true;
    const MetaValue* scale = find("expert_weights_scale");
    w_scale_ = scale ? (float) scale->num() : 1.f;

    // Sentinel situ_beta_ < 0 activates ReLU^2 (no gate projection) across GPU/CPU MoE paths.
    situ_beta_ = -1.f;
    situ_lb_ = 0.f;
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
}

void NemotronH::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    B.kind = kinds_[(size_t) il];
    L.fixed = true;

    if (B.kind == Kind::kMamba2) {
        B.ssm_in = mat("ssm_in.weight", n_embd_, d_in_proj_);
        B.ssm_conv1d = f32("ssm_conv1d.weight", d_conv_, d_xbc_);
        if (tensor(il, "ssm_conv1d.bias")) B.ssm_conv1d_b = f32("ssm_conv1d.bias", d_xbc_);
        B.ssm_dt_b = f32("ssm_dt.bias", n_ssm_head_);
        B.ssm_a = f32("ssm_a", 1, n_ssm_head_);
        B.ssm_d = f32("ssm_d", 1, n_ssm_head_);
        if (tensor(il, "ssm_norm.weight")) B.ssm_norm = f32("ssm_norm.weight", d_inner_ / n_group_, n_group_);
        B.ssm_out = mat("ssm_out.weight", d_inner_, n_embd_);
        ++n_mamba_;
    } else if (B.kind == Kind::kAttn) {
        B.wq = mat("attn_q.weight", n_embd_, (int64_t) n_head_ * head_dim_);
        B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wo = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
        ++n_attn_;
    } else {
        load_moe(il, false);
        L.sh_up = mat("ffn_up_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_down = mat("ffn_down_shexp.weight", n_ff_shexp_, n_embd_);
        B.probs_b.assign((size_t) n_expert_, 0.f);
        const TensorInfo* b = tensor(il, "exp_probs_b.bias");
        if (!b || b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
            throw std::runtime_error(blk(il, "exp_probs_b.bias") + " missing or wrong shape");
        home(*b).payload(*b);
        std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
        B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
    }
}

size_t NemotronH::recurrent_floats() const {
    const size_t conv_per = (size_t) (d_conv_ - 1) * d_xbc_;
    const size_t ssm_per = (size_t) d_inner_ * d_state_;
    return (size_t) n_mamba_ * (conv_per + ssm_per);
}

int NemotronH::widest() const {
    return std::max({n_head_ * head_dim_, d_in_proj_, d_inner_, n_ff_shexp_});
}

void NemotronH::alloc_caches() {
    const size_t row = (size_t) n_kv_ * head_dim_;
    const size_t scales = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t conv_per = (size_t) (d_conv_ - 1) * d_xbc_;
    const size_t ssm_per = (size_t) d_inner_ * d_state_;
    if (q8()) std::fprintf(stderr, "strata-poly: nemotron_h q8_0 KV cache: %zu bytes a row\n", row + scales);
    float* st = state_;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.kind == Kind::kAttn) {
            if (q8()) {
                B.k_codes = (int8_t*) kv_alloc(row, 1);
                B.k_scales = (uint16_t*) kv_alloc(scales, 1);
                B.v_codes = (int8_t*) kv_alloc(row, 1);
                B.v_scales = (uint16_t*) kv_alloc(scales, 1);
            } else {
                B.keys = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
                B.vals = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
            }
        } else if (B.kind == Kind::kMamba2) {
            B.conv_state = st;
            st += conv_per;
            B.ssm_state = st;
            st += ssm_per;
        }
    }
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1, (size_t) rows_);
}

void NemotronH::assign_scratch() {
    const size_t n = (size_t) rows_;
    const size_t heads = n * n_head_ * head_dim_;
    const size_t kv = n * n_kv_ * head_dim_;
    zx_ = fbuf(n * d_in_proj_);
    xbc_ = fbuf(n * d_xbc_);
    y_ssm_ = fbuf(n * d_inner_);
    q_ = fbuf(heads);
    k_ = fbuf(kv);
    v_ = fbuf(kv);
    att_ = fbuf(heads);
    score_n_ = std::max<size_t>((size_t) chunk_ * n_head_ * opt_.max_context,
                                (size_t) rows_ * n_head_ * ((opt_.max_context + 127) / 128) * 32);
    score_ = fbuf(score_n_);
    awork_ = fbuf(std::max<size_t>(heads, (size_t) kStageRows * n_head_ * head_dim_));
    if (q8()) {
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * head_dim_;
        q8w_ = fbuf(work_halves_);   // two half arrays = work_halves_ floats
    }
}

void NemotronH::save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.kind != Kind::kMamba2) return;
    const size_t conv_per = (size_t) (d_conv_ - 1) * d_xbc_;
    const size_t ssm_per = (size_t) d_inner_ * d_state_;
    const size_t off = (size_t) (B.conv_state - state_) * sizeof(float);
    ck(cudaMemcpyAsync(dst + off, B.conv_state, (conv_per + ssm_per) * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)), "save nemotron_h state");
}

size_t NemotronH::card_row_bytes() const {
    const size_t row = (size_t) n_kv_ * head_dim_;
    if (q8()) return (size_t) n_attn_ * 2 * (row + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    return (size_t) n_attn_ * 2 * row * sizeof(uint16_t);
}

void NemotronH::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (n <= 0) return;
    const size_t row = (size_t) n_kv_ * head_dim_;
    const size_t sc = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    uint8_t* p = dst;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || B.kind != Kind::kAttn) continue;
        if (q8()) {
            ck(cudaMemcpyAsync(p, B.k_codes + (size_t) first * row, (size_t) n * row, cudaMemcpyDeviceToHost, cs(st_)), "save kv"); p += (size_t) n * row;
            ck(cudaMemcpyAsync(p, B.k_scales + (size_t) first * (sc / 2), (size_t) n * sc, cudaMemcpyDeviceToHost, cs(st_)), "save kv"); p += (size_t) n * sc;
            ck(cudaMemcpyAsync(p, B.v_codes + (size_t) first * row, (size_t) n * row, cudaMemcpyDeviceToHost, cs(st_)), "save kv"); p += (size_t) n * row;
            ck(cudaMemcpyAsync(p, B.v_scales + (size_t) first * (sc / 2), (size_t) n * sc, cudaMemcpyDeviceToHost, cs(st_)), "save kv"); p += (size_t) n * sc;
        } else {
            const size_t rb = row * sizeof(uint16_t);
            ck(cudaMemcpyAsync(p, B.keys + (size_t) first * row, (size_t) n * rb, cudaMemcpyDeviceToHost, cs(st_)), "save kv"); p += (size_t) n * rb;
            ck(cudaMemcpyAsync(p, B.vals + (size_t) first * row, (size_t) n * rb, cudaMemcpyDeviceToHost, cs(st_)), "save kv"); p += (size_t) n * rb;
        }
    }
}

void NemotronH::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (count <= 0) return;
    const size_t row = (size_t) n_kv_ * head_dim_;
    const size_t sc = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const uint8_t* p = src;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il) || B.kind != Kind::kAttn) continue;
        if (q8()) {
            ck(cudaMemcpyAsync(B.k_codes + (size_t) first * row, p + (size_t) from * row, (size_t) count * row, cudaMemcpyHostToDevice, cs(st_)), "load kv"); p += (size_t) n * row;
            ck(cudaMemcpyAsync(B.k_scales + (size_t) first * (sc / 2), p + (size_t) from * sc, (size_t) count * sc, cudaMemcpyHostToDevice, cs(st_)), "load kv"); p += (size_t) n * sc;
            ck(cudaMemcpyAsync(B.v_codes + (size_t) first * row, p + (size_t) from * row, (size_t) count * row, cudaMemcpyHostToDevice, cs(st_)), "load kv"); p += (size_t) n * row;
            ck(cudaMemcpyAsync(B.v_scales + (size_t) first * (sc / 2), p + (size_t) from * sc, (size_t) count * sc, cudaMemcpyHostToDevice, cs(st_)), "load kv"); p += (size_t) n * sc;
        } else {
            const size_t rb = row * sizeof(uint16_t);
            ck(cudaMemcpyAsync(B.keys + (size_t) first * row, p + (size_t) from * rb, (size_t) count * rb, cudaMemcpyHostToDevice, cs(st_)), "load kv"); p += (size_t) n * rb;
            ck(cudaMemcpyAsync(B.vals + (size_t) first * row, p + (size_t) from * rb, (size_t) count * rb, cudaMemcpyHostToDevice, cs(st_)), "load kv"); p += (size_t) n * rb;
        }
    }
}

void NemotronH::mamba2(Block& B, int n) {
    lin(B.ssm_in, xn_, zx_, n, xq_);
    if (rows_of_) {
        for (int i = 0; i < n; ++i) {
            float* cs_ptr = seq_state(rows_of_[i].seq, B.conv_state);
            float* ss_ptr = seq_state(rows_of_[i].seq, B.ssm_state);
            mamba2_conv_silu(zx_ + (size_t) i * d_in_proj_, d_in_proj_, d_inner_, d_xbc_, d_conv_,
                             cs_ptr, fp(B.ssm_conv1d), B.ssm_conv1d_b.p ? fp(B.ssm_conv1d_b) : nullptr,
                             xbc_ + (size_t) i * d_xbc_, 1, st_);
            mamba2_scan_norm_gate(zx_ + (size_t) i * d_in_proj_, d_in_proj_, xbc_ + (size_t) i * d_xbc_,
                                  ss_ptr, fp(B.ssm_dt_b), fp(B.ssm_a), fp(B.ssm_d),
                                  B.ssm_norm.p ? fp(B.ssm_norm) : nullptr,
                                  y_ssm_ + (size_t) i * d_inner_, d_inner_, d_state_, n_ssm_head_, n_group_,
                                  rms_eps_, 1, st_);
        }
    } else {
        float* cs_snap = snap_bits_ ? snap_at_ + (B.conv_state - state_) : nullptr;
        float* ss_snap = snap_bits_ ? snap_at_ + (B.ssm_state - state_) : nullptr;
        mamba2_conv_silu(zx_, d_in_proj_, d_inner_, d_xbc_, d_conv_,
                         B.conv_state, fp(B.ssm_conv1d), B.ssm_conv1d_b.p ? fp(B.ssm_conv1d_b) : nullptr,
                         xbc_, n, st_, cs_snap, rec_n_, snap_bits_);
        mamba2_scan_norm_gate(zx_, d_in_proj_, xbc_,
                              B.ssm_state, fp(B.ssm_dt_b), fp(B.ssm_a), fp(B.ssm_d),
                              B.ssm_norm.p ? fp(B.ssm_norm) : nullptr,
                              y_ssm_, d_inner_, d_state_, n_ssm_head_, n_group_,
                              rms_eps_, n, st_, ss_snap, rec_n_, snap_bits_);
    }
    lin(B.ssm_out, y_ssm_, ao_, n);
}

void NemotronH::attn(Block& B, int64_t pos, int n) {
    if (rows_of_) return attn_rows(B, n);
    const long long* at = recording_ ? at_ : nullptr;
    lin(B.wq, xn_, q_, n, xq_);
    lin(B.wk, xn_, k_, n, xq_);
    lin(B.wv, xn_, v_, n, xq_);
    const bool is_q8 = q8();
    const int width = n_kv_ * head_dim_;
    if (is_q8) {
        if (at) {
            store_q8_at(k_, B.k_codes, B.k_scales, width, at, n, 0, st_);
            store_q8_at(v_, B.v_codes, B.v_scales, width, at, n, 0, st_);
        } else {
            store_q8(k_, B.k_codes, B.k_scales, width, pos, n, st_);
            store_q8(v_, B.v_codes, B.v_scales, width, pos, n, st_);
        }
    } else if (at) {
        store_f16_at(k_, B.keys, width, at, n, 0, st_);
        store_f16_at(v_, B.vals, width, at, n, 0, st_);
    } else {
        store_f16(k_, B.keys, width, pos, n, st_);
        store_f16(v_, B.vals, width, pos, n, st_);
    }
    const float scale = 1.f / std::sqrt((float) head_dim_);
    const Kvq8 kq = is_q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{};
    const Kvq8 vq = is_q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{};
    if (n >= kStageRows) {
        uint16_t* kw = is_q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = is_q8 ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q_, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_,
                     (size_t) chunk_ * n_head_ * opt_.max_context, awork_, att_, head_dim_, n_head_, n_kv_, scale, st_,
                     0, 0, false, kq, vq, kw, vw, is_q8 ? work_halves_ : 0);
    } else {
        attend(q_, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_,
               n_kv_, scale, st_, 0, 0, false, at, at ? room(n) : 0, score_n_, kq, vq);
    }
    lin(B.wo, att_, ao_, n);
}

void NemotronH::attn_rows(Block& B, int n) {
    lin(B.wq, xn_, q_, n, xq_);
    lin(B.wk, xn_, k_, n, xq_);
    lin(B.wv, xn_, v_, n, xq_);
    const float scale = 1.f / std::sqrt((float) head_dim_);
    const size_t kv = (size_t) n_kv_ * head_dim_, hq = (size_t) n_head_ * head_dim_;
    const bool is_q8 = q8();
    for (int i = 0; i < n; ++i) {
        const Row& r = rows_of_[i];
        const long long* ai = at_ + 2 * i;
        Kvq8 kq{}, vq{};
        uint16_t *kc = nullptr, *vc = nullptr;
        if (is_q8) {
            kq = {(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales)};
            vq = {(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales)};
            store_q8_at(k_ + i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, ai, 1, 0, st_);
            store_q8_at(v_ + i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, ai, 1, 0, st_);
        } else {
            kc = (uint16_t*) seq_buf(r.seq, B.keys);
            vc = (uint16_t*) seq_buf(r.seq, B.vals);
            store_f16_at(k_ + i * kv, kc, (int) kv, ai, 1, 0, st_);
            store_f16_at(v_ + i * kv, vc, (int) kv, ai, 1, 0, st_);
        }
        const int64_t keep = pos_;
        pos_ = r.pos;
        const int sized = room(1);
        pos_ = keep;
        attend(q_ + i * hq, kc, vc, r.pos, 1, score_, chunk_, att_ + i * hq, head_dim_, n_head_, n_kv_, scale, st_,
               0, 0, false, ai, sized, score_n_, kq, vq);
    }
    lin(B.wo, att_, ao_, n);
}

int NemotronH::head_key(int il, int n) const {
    return blocks_[(size_t) il].kind == Kind::kAttn ? room_key(n) : 0;
}

void NemotronH::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    const int threads = sum_threads(n_embd_);
    kernels::native_add_rms_norm_q8_1(r_, nullptr, fp(L.attn_norm), xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
    if (B.kind == Kind::kMamba2) {
        mamba2(B, n);
        axpy(ao_, 1.f, r_, n * n_embd_, true, st_);
    } else if (B.kind == Kind::kAttn) {
        attn(B, pos_, n);
        axpy(ao_, 1.f, r_, n * n_embd_, true, st_);
    } else {
        if (!batched(L, n)) moe_router(L, n);
    }
}

void NemotronH::layer_tail(Layer&, int, int n) {
    axpy(fo_, 1.f, r_, n * n_embd_, true, st_);
}

void NemotronH::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void NemotronH::route(int il, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    const std::vector<float>& bias = blocks_[(size_t) il].probs_b;
    float* pick = probs + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        probs[e] = 1.f / (1.f + std::exp(-logits[e]));
        pick[e] = probs[e] + bias[(size_t) e];
    }
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.f) w[k] *= w_scale_;
    }
}

bool NemotronH::route_card(int il, int n, int32_t* ids, float* w) {
    const Block& B = blocks_[(size_t) il];
    route_rows(rl_, n_expert_, n_used_, n, 1, 1.f, fp(B.probs_b_dev), nullptr, w_norm_, w_scale_, ids, w, st_);
    return true;
}

void NemotronH::moe_shared(const Layer& L, int, int n) {
    lin(L.sh_up, xn_, u_, n, xq_);
    relu2_vec(u_, h_, n * n_ff_shexp_, st_);
    lin(L.sh_down, h_, fo_, n);
}

}  // namespace strata::poly
