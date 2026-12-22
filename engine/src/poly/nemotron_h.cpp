// src/poly/nemotron_h.cpp - NVIDIA Nemotron-H MoE ("nemotron_h_moe") implementation for PolyStrata.
// Reference math: llama.cpp src/models/nemotron-h.cpp & src/models/mamba-base.cpp.
#include "nemotron_h.hpp"

#include "gguf_types.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr size_t kScoreFloats = size_t(16) << 20;
constexpr size_t kQ8WorkRows = 2048;

}  // namespace

NemotronH::~NemotronH() {
    if (df2_ && df2_->rounds > 0) {
        if (df2_->ms_gpu > 0.0) {
            std::fprintf(stderr,
                         "strata-poly: nemotron_h dflash2: %lld rounds, %.2f ms/round wall (%.2f ms GPU), "
                         "%.1f ms total ctx\n",
                         (long long) df2_->rounds, df2_->ms_draft / (double) df2_->rounds,
                         df2_->ms_gpu / (double) df2_->rounds, df2_->ms_ctx);
        } else {
            std::fprintf(stderr, "strata-poly: nemotron_h dflash2: %lld rounds, %.2f ms/round, %.1f ms total ctx\n",
                         (long long) df2_->rounds, df2_->ms_draft / (double) df2_->rounds, df2_->ms_ctx);
        }
    }
    if (ev_df2_tap_) {
        cudaEventDestroy((cudaEvent_t) ev_df2_tap_);
        ev_df2_tap_ = nullptr;
    }
    df2_.reset();
}

void NemotronH::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_mamba_ = n_attn_ = 0;
}

void NemotronH::shift_rows(int64_t by) {
    Engine::shift_rows(by);
    df2_row_off_ += (int) by;
}

void NemotronH::load_block_drafter() {
    if (opt_.draft_model.empty() || !opt_.draft || opt_.window <= 1 || dg_) return;
    if (split_ || next_) {
        std::fprintf(stderr, "strata-poly: nemotron_h DFlash2 drafter disabled (--layer-split is active)\n");
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "nemotron_h dflash2 load sync");

    DFlash2Drafter::LoadOptions opts;
    opts.target_n_layer = n_layer_;
    opts.target_n_embd = n_embd_;
    opts.target_n_vocab = n_vocab_;
    opts.ring_window_fallback = true;
    opts.quant = DFlash2Drafter::WeightQuant::kAuto;

    const char* quant_env = std::getenv("STRATA_POLY_DF2_QUANT");
    const bool has_quant_env = quant_env && *quant_env;
    const char* cb_env = std::getenv("STRATA_POLY_DF2_CB_Q4");
    const bool has_cb_env = cb_env && *cb_env;
    bool tight_gpu = false;
    {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_) == cudaSuccess) {
            tight_gpu = prop.totalGlobalMem > 0 && prop.totalGlobalMem <= (size_t(12) << 30);
        } else {
            (void) cudaGetLastError();
        }
    }
    if (tight_gpu) {
        if (!has_quant_env) opts.quant = DFlash2Drafter::WeightQuant::kQ4_0;
        if (!has_cb_env) opts.codebook_q4 = true;
    }
    if (has_cb_env) opts.codebook_q4 = (cb_env[0] == '1');

    auto d = std::make_unique<DFlash2Drafter>();
    std::string err;
    if (!d->load(opt_.draft_model, device_, err, opts)) {
        throw std::runtime_error("failed to load DFlash2 drafter (" + opt_.draft_model + "): " + err);
    }

    const uint8_t* te = tok_embd_;
    const uint32_t tt = tok_type_;
    const size_t trow = tok_row_;
    const int ne = n_embd_;
    const int nv = n_vocab_;
    if (!d->bind_host_embed(
            [te, tt, trow, ne, nv](int32_t tok, float* out) {
                if (tok < 0 || tok >= nv) {
                    std::memset(out, 0, (size_t) ne * sizeof(float));
                    return;
                }
                const uint8_t* src = te + (size_t) tok * trow;
                if (tt == kTypeF32) std::memcpy(out, src, (size_t) ne * sizeof(float));
                else type_to_floats(tt, src, out, ne);
            },
            err)) {
        throw std::runtime_error("failed to bind DFlash2 embeddings: " + err);
    }

    int64_t bind_rows = n_vocab_;
    if (const char* dv = std::getenv("STRATA_POLY_DF2_VOCAB"); dv && *dv) {
        const int v = std::atoi(dv);
        if (v > 0 && v < n_vocab_) bind_rows = v;
    } else if (opt_.draft_vocab > 0 && opt_.draft_vocab < n_vocab_) {
        bind_rows = opt_.draft_vocab;
    }
    const std::vector<int32_t> no_vocab;
    if (!d->bind_head(output_.p, output_.type, bind_rows, no_vocab, err, output_.scale)) {
        throw std::runtime_error("failed to bind DFlash2 LM head: " + err);
    }

    opt_.window = std::min(opt_.window, d->block_size());
    const int max_d = std::max(1, std::min(d->block_size() - 1, opt_.window - 1));
    d->set_max_drafts(max_d);
    if (!d->prepare(d->landing(), err)) {
        throw std::runtime_error("failed to prepare DFlash2 graphs: " + err);
    }

    df2_tap_slot_.assign((size_t) n_layer_, -1);
    const auto& taps = d->tap_layers();
    // SpecForge / DFlash2 target_layer_ids index into HF output_hidden_states (1-indexed:
    // hidden_states[k] is the residual output of 0-indexed layer k-1; e.g. 20,27,34,43 -> after attn blocks 19,26,33,42).
    for (int s = 0; s < (int) taps.size(); ++s) {
        const int il = taps[(size_t) s] - 1;
        if (il >= 0 && il < n_layer_) df2_tap_slot_[(size_t) il] = s;
    }

    const size_t tap_floats = (size_t) d->n_taps() * (size_t) n_embd_;
    h_df2_ring_ = (float*) hmalloc((size_t) kDf2Ring * tap_floats * sizeof(float), "nemotron_h DFlash2 prompt tap ring");
    d_df2_stage_ = (float*) dmalloc((size_t) kDf2StageRows * tap_floats * sizeof(float), "nemotron_h DFlash2 prompt tap stage");
    cudaEvent_t ev = nullptr;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "nemotron_h ev_df2_tap");
    ev_df2_tap_ = ev;
    df2_pending_pos0_ = 0;
    df2_pending_n_ = 0;
    df2_row_off_ = 0;
    df2_in_replay_ = false;
    df2_ring_dirty_ = false;
    prompt_end_hint_ = -1;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
    df2_owner_seq_ = -1;
    df2_synced_pos_ = -1;
    df2_warm_tokens_ = 0;

    std::fprintf(stderr,
                 "strata-poly: nemotron_h DFlash2 drafter loaded (%s%s, %d layers, block=%d, taps=%d, "
                 "head_vocab=%lld/%d, causal=%d, swa=%d/%d, %.1f MiB VRAM, capture=%.1f ms)\n",
                 d->weight_quant_name(), d->codebook_q4() ? "+cb_q4" : "", d->config().num_layers, d->block_size(),
                 d->n_taps(), (long long) bind_rows, n_vocab_, d->is_causal() ? 1 : 0,
                 d->config().use_sliding_window ? 1 : 0, d->config().sliding_window,
                 (double) d->vram_bytes() / 1048576.0, d->ms_capture);
    df2_ = std::move(d);
}

bool NemotronH::can_record(int n) const {
    if (df2_ && (in_read_ || df2_in_replay_ || n > DFlash2Drafter::kLandingRows)) return false;
    return Engine::can_record(n);
}

void NemotronH::begin_step(const int32_t*, int) {
    df2_row_off_ = 0;
    if (!df2_) return;
    if (df2_pending_n_ > 0 && !df2_in_replay_) {
        if (df2_owner_seq_ == bound_) flush_df2_pending();
        else invalidate_df2(/*reset_to_zero=*/false);
    }
    if (!in_read_ && df2_ring_dirty_) flush_df2_ring();
}

bool NemotronH::prepare_step_host_only(const int32_t* tokens, int n, const void** h_extra, void** d_extra,
                                       int* extra_words) {
    if (h_extra) *h_extra = nullptr;
    if (d_extra) *d_extra = nullptr;
    if (extra_words) *extra_words = 0;
    begin_step(tokens, n);
    return true;
}

void NemotronH::read_begins(const int32_t*, int) {
    if (!df2_) return;
    if (df2_pending_n_ > 0) {
        if (df2_owner_seq_ == bound_) flush_df2_pending();
        else invalidate_df2(/*reset_to_zero=*/false);
    }
    if (df2_ring_dirty_ && df2_owner_seq_ != bound_) {
        invalidate_df2(/*reset_to_zero=*/false);
    }
}

void NemotronH::invalidate_df2(bool reset_to_zero) {
    if (!df2_) return;
    std::string err;
    (void) df2_->early_commit_sync(err);
    (void) df2_->context_wait(err);
    df2_->reset();
    df2_pending_pos0_ = 0;
    df2_pending_n_ = 0;
    df2_ring_dirty_ = false;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
    prompt_end_hint_ = -1;
    df2_warm_tokens_ = 0;
    if (reset_to_zero) {
        df2_owner_seq_ = bound_;
        df2_synced_pos_ = 0;
    } else {
        df2_owner_seq_ = -1;
        df2_synced_pos_ = -1;
    }
}

void NemotronH::ensure_df2_owner_for_pos(int64_t pos0) {
    if (!df2_) return;
    if (df2_owner_seq_ == bound_ && df2_synced_pos_ == pos0) return;
    std::string err;
    (void) df2_->early_commit_sync(err);
    (void) df2_->context_wait(err);
    df2_pending_n_ = 0;
    df2_->reset();
    df2_owner_seq_ = bound_;
    df2_synced_pos_ = pos0;
    df2_warm_tokens_ = 0;
}

bool NemotronH::df2_needs_seed() const {
    if (!df2_) return false;
    return df2_owner_seq_ != bound_ || df2_synced_pos_ != pos_ || df2_warm_tokens_ <= 0;
}

void NemotronH::record_df2_tap(int slot, int n) {
    const int nt = df2_->n_taps();
    if (!in_read_ && !df2_in_replay_ && df2_row_off_ + n <= DFlash2Drafter::kLandingRows) {
        float* dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
        DFlash2Drafter::tap_copy_rows(r_, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, n, st_);
        return;
    }
    if (recording_ || df2_in_replay_) return;

    const int64_t keep = df2_->config().use_sliding_window
                             ? std::min<int64_t>(df2_->config().sliding_window, kDf2Ring)
                             : kDf2Ring;
    const bool skip_early =
        in_read_ && df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos_ + n) <= (prompt_end_hint_ - keep);
    if (skip_early) return;

    const int64_t p0 = pos_;
    int off = 0;
    if (in_read_ && df2_->config().use_sliding_window && prompt_end_hint_ > 0) {
        const int64_t need_from = prompt_end_hint_ - keep;
        if (need_from > p0) off = (int) std::min<int64_t>(n, need_from - p0);
    }
    const int64_t p_start = p0 + off;
    const size_t dpitch = (size_t) nt * (size_t) n_embd_ * sizeof(float);
    const size_t spitch = (size_t) n_embd_ * sizeof(float);
    while (off < n) {
        const int rslot = (int) ((p0 + off) % kDf2Ring);
        const int m = std::min(n - off, kDf2Ring - rslot);
        float* dst = h_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
        const float* src = r_ + (size_t) off * (size_t) n_embd_;
        ck(cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, (size_t) m, cudaMemcpyDeviceToHost, cs(st_)),
           "nemotron_h df2 tap d2h");
        off += m;
    }
    if (p_start < p0 + n) {
        df2_ring_dirty_ = true;
        if (df2_ring_start_ < 0 || p_start < df2_ring_start_) df2_ring_start_ = p_start;
        if (p0 + n > df2_ring_end_) df2_ring_end_ = p0 + n;
    }
}

void NemotronH::flush_df2_pending() {
    if (!df2_ || df2_pending_n_ <= 0) return;
    ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "nemotron_h df2 wait tap");
    std::string err;
    if (!df2_->context(df2_->landing(), df2_pending_n_, df2_pending_pos0_, err)) {
        throw std::runtime_error("nemotron_h DFlash2 context flush failed: " + err);
    }
    df2_pending_n_ = 0;
}

void NemotronH::flush_df2_ring() {
    if (!df2_ || !df2_ring_dirty_) return;
    if (df2_owner_seq_ == bound_) {
        if (df2_ring_start_ >= 0 && df2_ring_end_ > df2_ring_start_) {
            upload_df2_ring(df2_ring_start_, df2_ring_end_ - df2_ring_start_);
        } else {
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        }
    } else {
        invalidate_df2(/*reset_to_zero=*/false);
    }
}

void NemotronH::upload_df2_ring(int64_t pos0, int64_t n) {
    if (!df2_ || n <= 0) return;
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
    const int64_t keep = df2_->config().use_sliding_window ? df2_->config().sliding_window : kDf2Ring;
    const int64_t end = pos0 + n;
    int64_t cur = std::max(pos0, end - keep);
    std::string err;
    ck(cudaStreamSynchronize(cs(st_)), "nemotron_h df2 ring sync");
    while (cur < end) {
        const int rslot = (int) (cur % kDf2Ring);
        const int m = (int) std::min<int64_t>({(int64_t) kDf2StageRows, end - cur, (int64_t) (kDf2Ring - rslot)});
        ck(cudaMemcpy(d_df2_stage_, h_df2_ring_ + (size_t) rslot * tap_floats,
                      (size_t) m * tap_floats * sizeof(float), cudaMemcpyHostToDevice),
           "nemotron_h df2 stage h2d");
        if (!df2_->context(d_df2_stage_, m, cur, err)) {
            throw std::runtime_error("nemotron_h DFlash2 prefill context failed: " + err);
        }
        cur += m;
    }
    df2_ring_dirty_ = false;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
}

void NemotronH::on_read_done(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
    ensure_df2_owner_for_pos(pos0);
    flush_df2_pending();
    const bool defer_df2 = df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos0 + n) < prompt_end_hint_;
    if (!defer_df2 && df2_ring_dirty_) {
        const int64_t p0 = df2_ring_start_ >= 0 ? df2_ring_start_ : pos0;
        const int64_t pe = df2_ring_end_ > p0 ? df2_ring_end_ : (pos0 + n);
        upload_df2_ring(p0, pe - p0);
    }
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void NemotronH::on_end_read() {
    prompt_end_hint_ = -1;
    if (df2_ && df2_ring_dirty_) {
        if (df2_pending_n_ > 0) {
            if (df2_owner_seq_ == bound_) flush_df2_pending();
            else invalidate_df2(/*reset_to_zero=*/false);
        }
        flush_df2_ring();
    }
}

void NemotronH::on_keep_replay(bool active) { df2_in_replay_ = active; }

void NemotronH::on_keep(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
    ensure_df2_owner_for_pos(pos0);
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "nemotron_h ev_df2_tap");
    df2_pending_pos0_ = pos0;
    df2_pending_n_ = n;
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void NemotronH::on_eval_abort() { invalidate_df2(/*reset_to_zero=*/false); }

void NemotronH::on_before_step(const int* seqs, int n) {
    if (!df2_) return;
    for (int i = 0; i < n; ++i) {
        if (seqs[i] == df2_owner_seq_) {
            invalidate_df2(/*reset_to_zero=*/false);
            return;
        }
    }
}

void NemotronH::on_burst_rollback() {
    df2_ring_dirty_ = false;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
}

void NemotronH::on_reset() {
    if (df2_ && (df2_owner_seq_ == bound_ || df2_owner_seq_ < 0)) {
        invalidate_df2(/*reset_to_zero=*/true);
    }
}

void NemotronH::on_copy_seq(int from, int to) {
    if (from == to) return;
    if (df2_ && (df2_owner_seq_ == to || df2_owner_seq_ == from)) {
        invalidate_df2(/*reset_to_zero=*/false);
    }
}

void NemotronH::load_extra(const uint8_t*, int64_t) { invalidate_df2(/*reset_to_zero=*/false); }

void NemotronH::guess_block(int32_t token) {
    block_n_ = 0;
    if (!df2_) return;
    ensure_df2_owner_for_pos(pos_);
    if (df2_ring_dirty_) flush_df2_ring();
    const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - 1);
    const int nd = std::min(room, df2_->block_size() - 1);
    if (nd < 1) return;
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);

    int n_new = 0;
    int64_t pos0 = pos_;
    const float* taps = nullptr;
    if (df2_pending_n_ > 0) {
        if (df2_pending_pos0_ + df2_pending_n_ == pos_) {
            ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "nemotron_h df2 wait tap");
            if (df2_pending_n_ <= DFlash2Drafter::kMaxRows) {
                n_new = df2_pending_n_;
                pos0 = df2_pending_pos0_;
                taps = df2_->landing();
            } else {
                std::string cerr;
                if (!df2_->context_async(df2_->landing(), df2_pending_n_, df2_pending_pos0_, cerr)) {
                    throw std::runtime_error("nemotron_h DFlash2 landing context failed: " + cerr);
                }
            }
        }
        df2_pending_n_ = 0;
    }

    int32_t toks[DFlash2Drafter::kMaxDrafts] = {};
    float probs[DFlash2Drafter::kMaxDrafts] = {};
    std::string err;
    if (!df2_->draft(taps, n_new, pos0, token, toks, probs, err)) {
        throw std::runtime_error("nemotron_h DFlash2 draft failed: " + err);
    }
    for (int i = 0; i < nd; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = nd;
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
        if (df2_ && !rows_of_ && !in_step_ && il < (int) df2_tap_slot_.size()) {
            const int slot = df2_tap_slot_[(size_t) il];
            if (slot >= 0) record_df2_tap(slot, n);
        }
    } else if (B.kind == Kind::kAttn) {
        attn(B, pos_, n);
        axpy(ao_, 1.f, r_, n * n_embd_, true, st_);
        if (df2_ && !rows_of_ && !in_step_ && il < (int) df2_tap_slot_.size()) {
            const int slot = df2_tap_slot_[(size_t) il];
            if (slot >= 0) record_df2_tap(slot, n);
        }
    } else {
        if (!batched(L, n)) moe_router(L, n);
    }
}

void NemotronH::layer_tail(Layer&, int il, int n) {
    axpy(fo_, 1.f, r_, n * n_embd_, true, st_);
    if (df2_ && !rows_of_ && !in_step_ && il < (int) df2_tap_slot_.size()) {
        const int slot = df2_tap_slot_[(size_t) il];
        if (slot >= 0) record_df2_tap(slot, n);
    }
}

void NemotronH::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void NemotronH::route(int il, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    const std::vector<float>& bias = blocks_[(size_t) il].probs_b;
    const Layer& L = layers_[(size_t) il];
    const bool use_cb = opt_.cache_bias > 0.f && !all_cached() && !L.slot.empty();
    const int from_rank = use_cb ? std::clamp(opt_.cache_bias_from_rank, 0, n_used_) : n_used_;
    float* pick = probs + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        probs[e] = 1.f / (1.f + std::exp(-logits[e]));
        pick[e] = probs[e] + bias[(size_t) e];
    }
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        if (use_cb && k == from_rank) {
            const size_t nslot = std::min((size_t) n_expert_, L.slot.size());
            for (size_t e = 0; e < nslot; ++e)
                if (L.slot[e] && pick[e] > -INFINITY) pick[e] += opt_.cache_bias;
        }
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

void NemotronH::slots_moved() {
    if (opt_.cache_bias <= 0.f) return;
    const size_t ne = (size_t) n_expert_;
    const size_t total = layers_.size() * ne;
    if (total == 0) return;
    std::vector<float> b(total, 0.f);
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        const std::vector<float>& pb = blocks_[il].probs_b;
        const size_t nslot = std::min(ne, L.slot.size());
        for (size_t e = 0; e < ne; ++e) {
            float v = e < pb.size() ? pb[e] : 0.f;
            if (e < nslot && L.slot[e]) v += opt_.cache_bias;
            b[il * ne + e] = v;
        }
    }
    if (!cache_b_) cache_b_ = (float*) dmalloc(b.size() * sizeof(float), "nemotron_h cache bias");
    h2d(cache_b_, b.data(), b.size() * sizeof(float));
    sync_st("nemotron_h cache bias");
}

bool NemotronH::route_card(int il, int n, int32_t* ids, float* w) {
    const Block& B = blocks_[(size_t) il];
    const bool is_batched = il >= 0 && (size_t) il < layers_.size() && batched(layers_[(size_t) il], n);
    if (opt_.cache_bias > 0.f && cache_b_ && !all_cached() && !is_batched && n < kStageRows) {
        route_rows_card(n, 1, 1.f, cache_b_ + (size_t) il * n_expert_, nullptr, w_norm_, w_scale_, ids, w,
                        opt_.cache_bias_from_rank);
        return true;
    }
    route_rows_card(n, 1, 1.f, fp(B.probs_b_dev), nullptr, w_norm_, w_scale_, ids, w, 0);
    return true;
}

void NemotronH::moe_shared(const Layer& L, int, int n) {
    lin(L.sh_up, xn_, u_, n, xq_);
    relu2_vec(u_, h_, n * n_ff_shexp_, st_);
    lin(L.sh_down, h_, fo_, n);
}

}  // namespace strata::poly
