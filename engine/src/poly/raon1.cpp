// src/poly/raon1.cpp - Raon-1's layers.  The reference for the math is KRAFTON's llama.cpp fork (branch
// raon-1-mini, src/models/raon1.cpp).
#include "raon1.hpp"

#if STRATA_POLY_RAON1

#include "raon1_kernels.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr int kHc = 4, kConv = 4;            // what raon1.cu and kda_conv() are written for; checked at load
constexpr int kMix = 2 * kHc + (kHc - 1) * (kHc - 1);   // a block's mHC mixes: pre, post, the combination's chart
constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum
constexpr size_t kScoreFloats = size_t(32) << 20;  // the MLA scores a pass holds at once: 128 MiB of them

}  // namespace

void Raon1::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_rda_ = n_mla_ = 0;
    gate_rank_ = 0;
}

void Raon1::check_draft_block() {
    throw std::runtime_error("Raon-1 has no block that guesses ahead; --no-draft loads the model");
}

int Raon1::streams() const { return kHc; }

// The FFN's sum (the routed experts', the shared one's and, on the layers that have it, the reasoning-effort
// steering vector times its alpha) goes back into the residual streams.
void Raon1::layer_tail(Layer&, int il, int n) {
    const Block& B = blocks_[(size_t) il];
    if (B.steer.p && effort_alpha_ != 0.f) add_scaled_rows(fp(B.steer), effort_alpha_, fo_, n_embd_, n, st_);
    hc_post(fo_, hcw_, r_, n_embd_, n, st_);
}

// The weights a layer's head mixes the streams with are the ones its tail puts the FFN's sum back with.
void Raon1::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    hcw_ += by * (kHc + kHc * kHc);
}

// The model's output for `rows` tokens from row `first` of the call: the streams' mean, normed.
void Raon1::output_rows(int first, int rows, float* h) {
    hc_mean(r_ + (size_t) first * kHc * n_embd_, cur_, n_embd_, rows, st_);
    rms_norm(cur_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void Raon1::load_geometry() {
    check_tu_abi("raon1");
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error("unsupported model: " + what);
    };

    n_ff_ = shape_i("feed_forward_length");
    n_head_ = shape_i("attention.head_count");
    w_scale_ = shape_f("expert_weights_scale");
    w_norm_ = shape_i("expert_weights_norm") != 0;
    kda_dim_ = shape_i("kda.head_dim");
    const MetaValue* lb = find("kda.gate_lower_bound");
    need(lb != nullptr, "kda.gate_lower_bound is missing (the softplus decay gate has no kernel here)");
    kda_lb_ = (float) lb->num();
    q_rank_ = shape_i("attention.q_lora_rank");
    kv_rank_ = shape_i("attention.kv_lora_rank");
    mla_k_ = shape_i("attention.key_length_mla");
    mla_v_ = shape_i("attention.value_length_mla");
    rope_ = shape_i("rope.dimension_count");
    const MetaValue* lat_eps = find("attention.latent_norm_rms_epsilon");
    lat_eps_ = lat_eps ? (float) lat_eps->num() : 1e-6f;
    hc_eps_ = shape_f("hyper_connection.epsilon");
    hc_mag_ = shape_f("hyper_connection.magnitude");
    situ_beta_ = shape_f("activation.situ_beta");
    situ_lb_ = shape_f("activation.situ_linear_beta");
    d_inner_ = n_head_ * kda_dim_;
    // SiTU bounds its own values: no SwiGLU limit on any layer
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_.assign((size_t) n_layer_ + 1, INFINITY);

    need(shape_i("hyper_connection.count") == kHc, "hyper_connection.count is not 4");
    need(shape_i("ssm.conv_kernel") == kConv, "ssm.conv_kernel is not 4");
    const MetaValue* gating = find("expert_gating_func");
    need(!gating || gating->u == 2, "the expert gate is not a sigmoid");
    need(shape_i("expert_shared_count") == 1, "expert_shared_count is not 1");
    need(kda_dim_ > 0 && kda_dim_ % 32 == 0 && kda_dim_ <= 256, "kda.head_dim is not a multiple of 32 up to 256");
    need(mla_k_ > rope_ && rope_ > 0, "attention.key_length_mla is not longer than the NoPE key dims");
    need(situ_beta_ > 0 && situ_lb_ > 0, "a SiTU beta is not positive");

    // The reasoning effort: STRATA_RAON_EFFORT (one of the file's names, or a number), else the file's default.
    effort_alpha_ = 0.f;
    effort_name_.clear();
    const MetaValue* names = find("reasoning_effort.names");
    const MetaValue* alphas = find("reasoning_effort.alpha");
    const MetaValue* def = find("reasoning_effort.default");
    const char* env = std::getenv("STRATA_RAON_EFFORT");
    std::string want = env && *env ? env : (def ? def->s : std::string());
    if (names && alphas && names->items.size() == alphas->items.size()) {
        for (size_t i = 0; i < names->items.size(); ++i)
            if (names->items[i].s == want) {
                effort_alpha_ = (float) alphas->items[i].num();
                effort_name_ = want;
            }
    }
    if (effort_name_.empty() && !want.empty()) {
        char* end = nullptr;
        const float v = std::strtof(want.c_str(), &end);
        if (end && *end == 0) {
            effort_alpha_ = v;
            effort_name_ = want;
        } else {
            throw std::runtime_error("STRATA_RAON_EFFORT: '" + want + "' is not a reasoning effort of this model");
        }
    }
    if (!effort_name_.empty())
        std::fprintf(stderr, "strata-poly: Raon-1 reasoning effort %s (alpha %g)\n", effort_name_.c_str(),
                     (double) effort_alpha_);
}

void Raon1::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b, Want w = kAnyMat) {
        return upload(tensor(il, n), blk(il, n), a, b, w);
    };
    auto has = [&](const char* n) { return tensor(il, n) != nullptr; };
    auto rank = [&](const char* n) {
        const TensorInfo* t = tensor(il, n);
        if (!t || t->shape.size() < 2) throw std::runtime_error("the GGUF has no matrix " + blk(il, n));
        return (int64_t) t->shape[1];
    };

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    B.hc_attn_fn = f32("hc_attn_fn.weight", kHc * n_embd_, kMix);
    B.hc_attn_scale = f32("hc_attn_scale.weight", 4);
    B.hc_attn_base = f32("hc_attn_base.weight", kMix);
    B.hc_ffn_fn = f32("hc_ffn_fn.weight", kHc * n_embd_, kMix);
    B.hc_ffn_scale = f32("hc_ffn_scale.weight", 4);
    B.hc_ffn_base = f32("hc_ffn_base.weight", kMix);

    B.mla = has("attn_q_a.weight");
    L.fixed = !B.mla;   // the attention's launches take the position
    if (B.mla) {
        const int nope = mla_k_ - rope_;
        B.q_a = mat("attn_q_a.weight", n_embd_, q_rank_);
        B.q_a_norm = f32("attn_q_a_norm.weight", q_rank_);
        B.q_b = mat("attn_q_b.weight", q_rank_, (int64_t) n_head_ * mla_k_);
        B.kv_a = mat("attn_kv_a_mqa.weight", n_embd_, kv_rank_ + rope_);
        B.kv_a_norm = f32("attn_kv_a_norm.weight", kv_rank_);
        B.k_b = mat("attn_k_b.weight", nope, (int64_t) kv_rank_ * n_head_, kFloatMat);
        B.v_b = mat("attn_v_b.weight", kv_rank_, (int64_t) mla_v_ * n_head_, kFloatMat);
        B.gate = mat("attn_gate.weight", n_embd_, (int64_t) n_head_ * mla_v_);
        B.wo = mat("attn_output.weight", (int64_t) n_head_ * mla_v_, n_embd_);
        ++n_mla_;
    } else {
        const int64_t fr = rank("ssm_f_a.weight");
        gate_rank_ = std::max<int64_t>(gate_rank_, fr);
        B.wq = mat("attn_q.weight", n_embd_, d_inner_);
        B.wk = mat("attn_k.weight", n_embd_, d_inner_);
        B.wv = mat("attn_v.weight", n_embd_, d_inner_);
        B.wo = mat("attn_output.weight", d_inner_, n_embd_);
        B.conv_q = f32("ssm_conv1d_q.weight", kConv, d_inner_);
        B.conv_k = f32("ssm_conv1d_k.weight", kConv, d_inner_);
        B.conv_v = f32("ssm_conv1d_v.weight", kConv, d_inner_);
        B.f_a = mat("ssm_f_a.weight", n_embd_, fr);
        B.f_b = mat("ssm_f_b.weight", fr, d_inner_);
        B.dt_b = f32("ssm_dt.bias", d_inner_);
        B.beta = mat("ssm_beta.weight", n_embd_, n_head_);
        B.rda = mat("ssm_rda.weight", n_embd_, n_head_);
        // kda_step() takes -exp(A_log), which is what the converter stores; a positive first value is exp(A_log)
        const TensorInfo* a = tensor(il, "ssm_a");
        float first = -1.f;
        if (a && a->type == kTypeF32 && home(*a).payload(*a) >= sizeof(first))
            std::memcpy(&first, home(*a).data(*a), sizeof(first));
        float (*fix)(float) = nullptr;
        if (first > 0.f) fix = [](float v) { return -v; };
        B.a = upload(a, blk(il, "ssm_a"), n_head_, 1, kF32, fix);
        B.g = mat("ssm_g.weight", n_embd_, d_inner_);
        B.o_norm = f32("ssm_norm.weight", kda_dim_);
        ++n_rda_;
    }

    if (has("ffn_effort_steer.weight")) B.steer = f32("ffn_effort_steer.weight", n_embd_);

    if (!has("ffn_gate_inp.weight")) {
        B.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
        B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
        B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
        return;
    }
    load_moe(il);
    B.probs_b.assign((size_t) n_expert_, 0.f);
    if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
        if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
            throw std::runtime_error(b->name + " is " + shape_of(*b) + ", expected F32 [" +
                                     std::to_string(n_expert_) + "]");
        B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
        home(*b).payload(*b);
        std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
    }
}

// Per-token buffers hold rows_ tokens, row after row.
void Raon1::assign_scratch() {
    const size_t n = (size_t) rows_, d = n * d_inner_;
    const int nope = mla_k_ - rope_, dim = kv_rank_ + rope_;
    mix_ = fbuf(n * (kMix + 1));
    hcw_ = fbuf(n * (kHc + kHc * kHc));

    proj_ = fbuf(4 * d);   // q, k and v, and room past them for one row's (step())
    qkv_ = fbuf(3 * d);
    fa_ = fbuf(n * gate_rank_);
    g1_ = fbuf(d);
    g2_ = fbuf(d);
    beta_ = fbuf(n * n_head_);
    delta_ = fbuf(n * n_head_);
    gated_ = fbuf(d);

    t1_ = fbuf(n * q_rank_);
    qr_ = fbuf(n * q_rank_);
    q_ = fbuf(n * n_head_ * mla_k_);
    qn_ = fbuf(n * n_head_ * nope);
    qabs_ = fbuf(n * n_head_ * kv_rank_);
    qf_ = fbuf(n * n_head_ * dim);
    kv_ = fbuf(n * dim);
    kqv_ = fbuf(n * n_head_ * kv_rank_);
    vout_ = fbuf(n * n_head_ * mla_v_);
    ogate_ = fbuf(n * n_head_ * mla_v_);
}

size_t Raon1::recurrent_floats() const {
    return size_t(n_rda_) * (size_t(3) * d_inner_ * (kConv - 1) + size_t(n_head_) * kda_dim_ * kda_dim_);
}

int Raon1::widest() const {
    return std::max({d_inner_, n_head_ * mla_v_, n_head_ * mla_k_, q_rank_, kv_rank_ + rope_, (int) gate_rank_});
}

// The MLA layers' latent caches, and each RDA layer's convolution and delta-rule state in state_.
void Raon1::alloc_caches() {
    const size_t conv_n = size_t(3) * d_inner_ * (kConv - 1), s_n = size_t(n_head_) * kda_dim_ * kda_dim_;
    float* st = state_;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.mla) {
            B.lat = (uint16_t*) kv_alloc((size_t) (kv_rank_ + rope_) * sizeof(uint16_t), 1);
        } else {
            B.conv = st;
            st += conv_n;
            B.s = st;
            st += s_n;
        }
    }
    score_floats_ = kScoreFloats;
    if (!attn_work_)
        attn_work_ = dmalloc(mla_work_bytes(n_head_, kv_rank_ + rope_, rows_, score_floats_), "the MLA scores");
}

// An RDA layer's convolution and delta-rule state lie one behind the other in state_ (alloc_caches()).
void Raon1::save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.mla) return;   // its rows are the cache's (save_card_rows())
    const size_t n = size_t(3) * d_inner_ * (kConv - 1) + size_t(n_head_) * kda_dim_ * kda_dim_;
    ck(cudaMemcpyAsync(dst + (size_t) (B.conv - state_) * sizeof(float), B.conv, n * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "save state");
}

// A row: each MLA layer's cache row (the normed latent and the NoPE key, fp16).
size_t Raon1::card_row_bytes() const { return (size_t) n_mla_ * (kv_rank_ + rope_) * sizeof(uint16_t); }

void Raon1::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const size_t lat = (size_t) (kv_rank_ + rope_) * sizeof(uint16_t);
    const size_t at = (size_t) first, rows = (size_t) n;
    for (const Block& B : blocks_) {
        if (!B.mla || !B.lat || rows == 0) continue;
        ck(cudaMemcpy(dst, (const uint8_t*) B.lat + at * lat, rows * lat, cudaMemcpyDeviceToHost), "save rows");
        dst += rows * lat;
    }
}

void Raon1::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const size_t lat = (size_t) (kv_rank_ + rope_) * sizeof(uint16_t);
    const size_t at = (size_t) first, rows = (size_t) n, skip = (size_t) (first - from), all = (size_t) count;
    for (const Block& B : blocks_) {
        if (!B.mla || !B.lat || rows == 0) continue;
        ck(cudaMemcpy((uint8_t*) B.lat + at * lat, src + skip * lat, rows * lat, cudaMemcpyHostToDevice), "load rows");
        src += all * lat;
    }
}

// RDA: KDA's delta rule, with V scaled by the write gate over the erase gate (the beta and the delta logits).
void Raon1::rda(Block& B, int n) {
    const size_t d = (size_t) n * d_inner_;
    lin(B.wq, xn_, proj_, n, xq_);
    lin(B.wk, xn_, proj_ + d, n, xq_);
    lin(B.wv, xn_, proj_ + 2 * d, n, xq_);
    lin(B.f_a, xn_, fa_, n, xq_);
    lin(B.f_b, fa_, g1_, n);
    add_bias(fp(B.dt_b), g1_, d_inner_, n, st_);
    lin(B.beta, xn_, beta_, n, xq_);
    lin(B.rda, xn_, delta_, n, xq_);
    lin(B.g, xn_, g2_, n, xq_);
    if (rows_of_) {
        // step(): each row's convolution and step in its own sequence's state.  The kernels take a row's q, k
        // and v side by side, so they are copied together past the rows'.
        float* one = proj_ + 3 * d;
        const size_t row = (size_t) d_inner_;
        for (int i = 0; i < n; ++i) {
            const int s = rows_of_[i].seq;
            for (int p = 0; p < 3; ++p)
                ck(cudaMemcpyAsync(one + p * row, proj_ + p * d + i * row, row * sizeof(float), cudaMemcpyDeviceToDevice,
                                   cs(st_)),
                   "rda rows");
            float* out = qkv_ + 3 * i * row;
            kda_conv(one, seq_state(s, B.conv), fp(B.conv_q), fp(B.conv_k), fp(B.conv_v), out, d_inner_, 1, st_);
            rda_scale_v(out + 2 * row, row, beta_ + (size_t) i * n_head_, delta_ + (size_t) i * n_head_, kda_dim_,
                        n_head_, 1, st_);
            kda_step(out, g1_ + i * row, fp(B.a), beta_ + (size_t) i * n_head_, seq_state(s, B.s), g2_ + i * row,
                     fp(B.o_norm), gated_ + i * row, kda_dim_, n_head_, 1, kda_lb_, rms_eps_, st_);
        }
        lin(B.wo, gated_, ao_, n);
        return;
    }
    kda_conv(proj_, B.conv, fp(B.conv_q), fp(B.conv_k), fp(B.conv_v), qkv_, d_inner_, n, st_,
             snap_bits_ ? snap_at_ + (B.conv - state_) : nullptr, rec_n_, std::popcount(snap_bits_));
    rda_scale_v(qkv_ + 2 * d, (size_t) d_inner_, beta_, delta_, kda_dim_, n_head_, n, st_);
    kda_step(qkv_, g1_, fp(B.a), beta_, B.s, g2_, fp(B.o_norm), gated_, kda_dim_, n_head_, n, kda_lb_, rms_eps_,
             st_, snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_, std::popcount(snap_bits_));
    lin(B.wo, gated_, ao_, n);
}

// The absorbed MLA: queries in the latent space beside their NoPE dims, over the cache of normed latents; the
// heads' values gated by sigmoid(attn_gate . x).
void Raon1::mla(Block& B, int64_t pos, int n) {
    if (rows_of_) {
        // step(): a row at a time, with the row's sequence's cache
        hip_xn_f16_rows_ = 0;
        const Row* rows = std::exchange(rows_of_, nullptr);
        float *const xn = xn_, *const ao = ao_;
        void* const xq = xq_;
        const size_t q8 = kernels::native_q8_1_bytes(n_embd_);
        for (int i = 0; i < n; ++i) {
            const int s = rows[i].seq;
            Block one = B;
            one.lat = (uint16_t*) seq_buf(s, B.lat);
            xn_ = xn + (size_t) i * n_embd_;
            xq_ = (uint8_t*) xq + (size_t) i * q8;
            ao_ = ao + (size_t) i * n_embd_;
            mla(one, rows[i].pos, 1);
        }
        xn_ = xn;
        xq_ = xq;
        ao_ = ao;
        rows_of_ = rows;
        hip_xn_f16_rows_ = 0;
        return;
    }
    const int nope = mla_k_ - rope_, dim = kv_rank_ + rope_;
    lin(B.q_a, xn_, t1_, n, xq_);
    rms_norm(t1_, fp(B.q_a_norm), qr_, q_rank_, n, lat_eps_, st_);
    lin(B.q_b, qr_, q_, n);
    mla_q_nope(q_, qn_, nope, mla_k_, n_head_, n, st_);
    lin(B.k_b, qn_, qabs_, n, nullptr, kv_rank_);   // the key projection, absorbed into the query: per head
    mla_q_full(qabs_, q_, qf_, kv_rank_, nope, mla_k_, n_head_, n, st_);

    lin(B.kv_a, xn_, kv_, n, xq_);
    mla_store(kv_, fp(B.kv_a_norm), B.lat, kv_rank_, rope_, pos, n, lat_eps_, st_);

    mla_attend(blas_, qf_, B.lat, pos, n, kqv_, kv_rank_, dim, n_head_, 1.f / std::sqrt((float) mla_k_), attn_work_,
               score_floats_, st_);
    lin(B.v_b, kqv_, vout_, n, nullptr, mla_v_);
    lin(B.gate, xn_, ogate_, n, xq_);
    mul_sigmoid(ogate_, vout_, (size_t) n * n_head_ * mla_v_, st_);
    lin(B.wo, vout_, ao_, n);
}

void Raon1::dense_ffn(Block& B, int n) {
    lin(B.ffn_gate, xn_, g_, n, xq_);
    lin(B.ffn_up, xn_, u_, n, xq_);
    raon_situ(g_, u_, h_, (size_t) n * n_ff_, situ_beta_, situ_lb_, st_);
    lin(B.ffn_down, h_, fo_, n);
}

// What ggml's MoE graph does for this model: sigmoid gates, the n_used largest of gate + bias, and weights from
// the bare gates.
void Raon1::route(int il, const float* logits, int32_t, int* ids, float* w, float* probs) const {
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

bool Raon1::route_card(int il, int n, int32_t* ids, float* w) {
    const Block& B = blocks_[(size_t) il];
    route_rows_card(n, 1, 1.f, fp(B.probs_b_dev), nullptr, w_norm_, w_scale_, ids, w);
    return true;
}

// The shared expert.  It runs on the GPU while the host routes.
void Raon1::moe_shared(const Layer& L, int, int n) {
    lin(L.sh_gate, xn_, g_, n, xq_);
    lin(L.sh_up, xn_, u_, n, xq_);
    raon_situ(g_, u_, h_, (size_t) n * n_ff_exp_, situ_beta_, situ_lb_, st_);
    lin(L.sh_down, h_, fo_, n);
}

// A layer from its input to its router's copy (a dense layer: to its end).  A prompt batch's MoE (moe_rows) does
// its own routing.
void Raon1::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    raon_hc_pre(r_, fp(B.hc_attn_fn), fp(B.hc_attn_scale), fp(B.hc_attn_base), mix_, hcw_, cur_, n_embd_, n, hc_eps_,
                hc_mag_, st_);
    rms_norm(cur_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    dbg("attn_in", il, xn_, n_embd_);
    if (B.mla) mla(B, pos_, n);
    else rda(B, n);
    dbg("attn", il, ao_, n_embd_);
    hc_post(ao_, hcw_, r_, n_embd_, n, st_);

    raon_hc_pre(r_, fp(B.hc_ffn_fn), fp(B.hc_ffn_scale), fp(B.hc_ffn_base), mix_, hcw_, cur_, n_embd_, n, hc_eps_,
                hc_mag_, st_);
    rms_norm(cur_, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    dbg("ffn_in", il, xn_, n_embd_);
    if (!L.moe) {
        dense_ffn(B, n);
        dbg("ffn", il, fo_, n_embd_);
        hc_post(fo_, hcw_, r_, n_embd_, n, st_);
    } else if (!batched(L, n)) {
        moe_router(L, n);
    }
}

}  // namespace strata::poly
#endif  // STRATA_POLY_RAON1
