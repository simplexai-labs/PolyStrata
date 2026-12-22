// src/poly/nemotron_h.hpp - NVIDIA Nemotron-H MoE (llama.cpp architecture "nemotron_h_moe"):
// e.g. Nemotron-Labs-Cascade-3-30B-A3B / Nemotron-3-Nano-30B-A3B.
//
// Hybrid 52-layer architecture with three single-sublayer block types (each has one attn_norm + residual):
//   - Mamba-2 SSM layers (n_ff == 0 && kv_heads == 0): 1D causal conv + SiLU + SSM scan + D skip + gated RMSNorm.
//   - GQA Attention layers (n_ff == 0 && kv_heads > 0): Q/K/V -> causal attention (no RoPE, no Q/K norm) -> O.
//   - MoE layers (n_ff > 0): sigmoid router + bias, top-k routed ReLU^2 experts (no gate proj) + 1 ReLU^2 shared expert.
#pragma once

#include "dflash2_poly.hpp"
#include "engine.hpp"

#include <memory>
#include <vector>

namespace strata::poly {

// CUDA Mamba-2 & ReLU^2 helper kernels (nemotron_h_mamba2.cu).
void mamba2_conv_silu(const float* zxBCdt, int d_in_proj, int d_inner, int d_xbc, int d_conv,
                      float* conv_state, const float* conv_w, const float* conv_b,
                      float* xbc_out, int n_tokens, void* stream,
                      float* snap = nullptr, size_t snap_stride = 0, unsigned snap_bits = 0);

void mamba2_scan_norm_gate(const float* zxBCdt, int d_in_proj, const float* xbc,
                           float* ssm_state, const float* dt_b, const float* ssm_a,
                           const float* ssm_d, const float* ssm_norm,
                           float* y_out, int d_inner, int d_state, int n_head, int n_group,
                           float rms_eps, int n_tokens, void* stream,
                           float* snap = nullptr, size_t snap_stride = 0, unsigned snap_bits = 0);

void relu2_vec(const float* in, float* out, int n, void* stream);

class NemotronH final : public Engine {
public:
    ~NemotronH() override;
    DFlash2Drafter* dflash2_drafter() noexcept { return df2_.get(); }
    const DFlash2Drafter* dflash2_drafter() const noexcept { return df2_.get(); }
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    bool can_burst_window() const override { return !df2_ && Engine::can_burst_window(); }
    bool card_cache_bias() const override { return true; }
    bool df2_needs_seed() const override;
    int draft_block_cap() const override { return df2_ ? std::min(opt_.window, df2_->block_size()) : opt_.window; }
    void set_prompt_end_hint(int64_t end_pos) override { prompt_end_hint_ = end_pos; }

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void load_block_drafter() override;
    bool own_blocks() const override { return df2_ != nullptr; }
    void begin_pass() override;
    void reset_call() override { df2_row_off_ = 0; }
    void shift_rows(int64_t by) override;
    void begin_step(const int32_t* tokens, int n) override;
    bool prepare_step_host_only(const int32_t* tokens, int n, const void** h_extra, void** d_extra,
                                int* extra_words) override;
    void read_begins(const int32_t* tokens, int n) override;
    void on_read_done(int64_t pos0, int n) override;
    void on_end_read() override;
    void on_keep_replay(bool active) override;
    void on_keep(int64_t pos0, int n) override;
    void on_eval_abort() override;
    void on_before_step(const int* seqs, int n) override;
    void on_burst_rollback() override;
    void on_reset() override;
    void on_copy_seq(int from, int to) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    bool can_record(int n) const override;
    void guess_block(int32_t token) override;
    size_t recurrent_floats() const override;
    bool snaps_spread() const override { return true; }
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void slots_moved() override;
    void moe_shared(const Layer& L, int il, int n) override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }

private:
    enum class Kind { kMamba2, kAttn, kMoe };

    struct Block {
        Kind kind = Kind::kMamba2;
        // Mamba-2 SSM
        Dev ssm_in, ssm_conv1d, ssm_conv1d_b, ssm_dt_b, ssm_a, ssm_d, ssm_norm, ssm_out;
        float* conv_state = nullptr;   ///< (d_conv - 1) * d_xbc
        float* ssm_state = nullptr;    ///< n_ssm_head * ssm_head_dim * d_state
        // Attention
        Dev wq, wk, wv, wo;
        uint16_t* keys = nullptr;
        uint16_t* vals = nullptr;
        int8_t* k_codes = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t* v_codes = nullptr;
        uint16_t* v_scales = nullptr;
        // MoE
        std::vector<float> probs_b;
        Dev probs_b_dev;
    };

    void mamba2(Block& B, int n);
    void attn(Block& B, int64_t pos, int n);
    void attn_rows(Block& B, int n);
    bool q8() const { return opt_.kv_format == KvFmt::kQ8_0; }
    void record_df2_tap(int slot, int n);
    void flush_df2_pending();
    void flush_df2_ring();
    void upload_df2_ring(int64_t pos0, int64_t n);
    void ensure_df2_owner_for_pos(int64_t pos0);
    void invalidate_df2(bool reset_to_zero);

    std::vector<Block> blocks_;
    std::vector<Kind> kinds_;
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0;
    int d_conv_ = 4, d_inner_ = 0, d_state_ = 0, n_ssm_head_ = 0, n_group_ = 0;
    int d_xbc_ = 0, d_in_proj_ = 0;
    bool w_norm_ = true;
    float w_scale_ = 1.f;
    int n_mamba_ = 0, n_attn_ = 0;
    int chunk_ = 1;

    // device scratch
    float* zx_ = nullptr;      ///< n * d_in_proj_
    float* xbc_ = nullptr;     ///< n * d_xbc_
    float* y_ssm_ = nullptr;   ///< n * d_inner_
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr, *score_ = nullptr, *awork_ = nullptr;
    size_t score_n_ = 0;
    float* q8w_ = nullptr;
    size_t work_halves_ = 0;
    float* cache_b_ = nullptr;   ///< per (layer, expert): probs_b + (resident ? cache_bias : 0)

    // Optional external DFlash2 speculative block drafter (--draft-model / --dflash2)
    static constexpr int kDf2Ring = DFlash2Drafter::kRing;
    static constexpr int kDf2StageRows = 128;
    std::unique_ptr<DFlash2Drafter> df2_;
    std::vector<int> df2_tap_slot_;
    float* h_df2_ring_ = nullptr;
    float* d_df2_stage_ = nullptr;
    void* ev_df2_tap_ = nullptr;
    int64_t df2_pending_pos0_ = 0;
    int df2_pending_n_ = 0;
    int df2_row_off_ = 0;
    bool df2_in_replay_ = false;
    bool df2_ring_dirty_ = false;
    int64_t prompt_end_hint_ = -1;
    int64_t df2_ring_start_ = -1;
    int64_t df2_ring_end_ = 0;
    int df2_owner_seq_ = -1;
    int64_t df2_synced_pos_ = -1;
    int64_t df2_warm_tokens_ = 0;
};

}  // namespace strata::poly
