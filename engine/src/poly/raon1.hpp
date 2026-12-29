// src/poly/raon1.hpp - KRAFTON's Raon-1 mini (llama.cpp architecture "raon1", KRAFTON's fork, branch raon-1-mini).
//
// 25 layers with four residual streams joined by hyper-connections (mHC, a Helmert-chart combination).  A layer's
// attention is a recurrent one (RDA: KDA with a write gate apart from its erase gate) or MLA over cached latents
// with NoPE keys and an output gate; 18 RDA layers and 7 MLA ones.  Its FFN is dense in the first layer and 128
// routed experts (6 used) beside a shared one after it, all with the SiTU activation.  Some MoE layers add a
// reasoning-effort steering vector to their output.  No block that guesses ahead.
#pragma once

#include "engine.hpp"

// Its kernels (raon1.cu) are CUDA's only so far.
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#define STRATA_POLY_RAON1 1
#else
#define STRATA_POLY_RAON1 0
#endif

#if STRATA_POLY_RAON1

#include <string>
#include <vector>

namespace strata::poly {

class Raon1 final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void check_draft_block() override;
    size_t recurrent_floats() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override;
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void shift_rows(ptrdiff_t by) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;

private:
    /// A layer's weights beside the ones every architecture has (Layer), and its places in the state and caches.
    struct Block {
        bool mla = false;
        Dev hc_attn_fn, hc_attn_scale, hc_attn_base, hc_ffn_fn, hc_ffn_scale, hc_ffn_base;
        Dev wo;
        // RDA
        Dev wq, wk, wv, conv_q, conv_k, conv_v, f_a, f_b, dt_b, beta, rda, a, g, o_norm;
        float* conv = nullptr;  ///< 3 * d_inner * (d_conv - 1)
        float* s = nullptr;     ///< n_head * head_dim * head_dim
        // MLA
        Dev q_a, q_a_norm, q_b, kv_a, kv_a_norm, k_b, v_b, gate;
        uint16_t* lat = nullptr;  ///< max_context * (kv_rank + rope dims), fp16: the normed latent, then the NoPE key
        // dense FFN
        Dev ffn_gate, ffn_up, ffn_down;
        std::vector<float> probs_b;   ///< what the routing adds to each expert's gate before it picks
        Dev probs_b_dev;              ///< the same on the card
        Dev steer;                    ///< the reasoning-effort steering vector, on the layers that have one
    };

    bool batch_heads() const override { return true; }
    void rda(Block& B, int n);
    void mla(Block& B, int64_t pos, int n);
    void dense_ffn(Block& B, int n);

    std::vector<Block> blocks_;   ///< one a layer of layers_

    int n_head_ = 0, kda_dim_ = 0, d_inner_ = 0, n_rda_ = 0, n_mla_ = 0;
    int q_rank_ = 0, kv_rank_ = 0, mla_k_ = 0, mla_v_ = 0, rope_ = 0;   ///< rope_: the NoPE key's dims
    int64_t gate_rank_ = 0;   ///< the RDA layers' low rank of the decay gate's projection
    float hc_eps_ = 0, hc_mag_ = 0, kda_lb_ = 0, w_scale_ = 1, lat_eps_ = 0;
    bool w_norm_ = false;
    float effort_alpha_ = 0;    ///< alpha of the chosen reasoning effort (STRATA_RAON_EFFORT, else the file's default)
    std::string effort_name_;
    size_t score_floats_ = 0;   ///< scores mla_attend() holds at once

    // device scratch
    float *mix_ = nullptr, *hcw_ = nullptr;
    float *proj_ = nullptr, *qkv_ = nullptr, *fa_ = nullptr, *g1_ = nullptr, *g2_ = nullptr, *beta_ = nullptr,
          *delta_ = nullptr, *gated_ = nullptr;
    float *t1_ = nullptr, *qr_ = nullptr, *q_ = nullptr, *qn_ = nullptr, *qabs_ = nullptr, *qf_ = nullptr,
          *kv_ = nullptr, *kqv_ = nullptr, *vout_ = nullptr, *ogate_ = nullptr;
    void* attn_work_ = nullptr;
};

}  // namespace strata::poly
#endif  // STRATA_POLY_RAON1
