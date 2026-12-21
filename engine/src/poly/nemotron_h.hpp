// src/poly/nemotron_h.hpp - NVIDIA Nemotron-H MoE (llama.cpp architecture "nemotron_h_moe"):
// e.g. Nemotron-Labs-Cascade-3-30B-A3B / Nemotron-3-Nano-30B-A3B.
//
// Hybrid 52-layer architecture with three single-sublayer block types (each has one attn_norm + residual):
//   - Mamba-2 SSM layers (n_ff == 0 && kv_heads == 0): 1D causal conv + SiLU + SSM scan + D skip + gated RMSNorm.
//   - GQA Attention layers (n_ff == 0 && kv_heads > 0): Q/K/V -> causal attention (no RoPE, no Q/K norm) -> O.
//   - MoE layers (n_ff > 0): sigmoid router + bias, top-k routed ReLU^2 experts (no gate proj) + 1 ReLU^2 shared expert.
#pragma once

#include "engine.hpp"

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
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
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
};

}  // namespace strata::poly
