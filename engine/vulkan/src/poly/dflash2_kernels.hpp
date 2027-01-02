// Qwen4 DFlash2 drafter kernels on Vulkan.  Same entry points as the SYCL translations; host UMA math.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::df2k {

struct Seg {
    const void* q;
    const uint16_t* d;
    float* y;
    int n_out;
    int row0;
};
struct Segs {
    Seg s[3];
    int n;
    int total_rows;
};

void bf16_to_f32(unsigned gx, unsigned bx, void* st, const uint16_t* src, float* dst, size_t n, float add);
void add_const_f32(unsigned gx, unsigned bx, void* st, float* dst, size_t n, float add);
void bf16_to_q8_tile(unsigned gx, unsigned bx, void* st, const uint16_t* src, int8_t* qs, uint16_t* dpl, int n_in,
                     int64_t n_blocks);
void bf16_to_q4_tile(unsigned gx, unsigned bx, void* st, const uint16_t* src, uint8_t* qs, uint16_t* dpl, int n_in,
                     int64_t n_blocks);
void bf16_to_q4_rows(unsigned gx, unsigned bx, void* st, const uint16_t* src, uint8_t* dst, int64_t n_blocks);
void gather_rows(unsigned gx, unsigned bx, void* st, const uint8_t* src, int64_t row_bytes, const int32_t* idx,
                 int64_t n_rows, uint8_t* dst);

void embed_gather(unsigned gx, unsigned gy, unsigned bx, void* st, const uint8_t* tok_embd, uint32_t tok_type,
                  int64_t n_vocab, const int32_t* tokens, int n_embd, float* out);
void host_embed_fill(unsigned gx, unsigned bx, void* st, const float* anchor_emb, const float* mask_emb, float* out,
                     int n_embd, int rows);
void copy_i32(unsigned gx, unsigned bx, void* st, int32_t* dst, const int32_t* src, int n);
void iota_pos(unsigned gx, unsigned bx, void* st, int32_t* pos, int32_t pos0, int rows);
void tap_hc_mean(unsigned gx, unsigned gy, unsigned bx, void* st, const float* R, float* out, int64_t out_stride,
                 int n, int hc);
void tap_copy_rows(unsigned gx, unsigned gy, unsigned bx, void* st, const float* src, int64_t src_stride, float* out,
                   int64_t out_stride, int n);

void quant_rows(unsigned gx, unsigned gy, unsigned bx, void* st, const float* x, int K, int8_t* xq, float* xd);
void rms_quant(unsigned gx, unsigned bx, void* st, const float* h, const float* gamma, float* xn, int N, float eps,
               int8_t* xq, float* xd);
void conv_quant(unsigned gx, unsigned gy, unsigned bx, void* st, const float* x, const float* dyn, int dyn_stride,
                const float* base, int H, int group, float* xc, int8_t* xq, float* xd);
void conv_rms_quant(unsigned gx, unsigned bx, void* st, const float* x, const float* dyn, int dyn_stride,
                    const float* base, float* h, const float* gamma, float* xn, int H, int group, float eps,
                    int8_t* xq, float* xd);
void swiglu_quant(unsigned gx, unsigned gy, unsigned bx, void* st, const float* gate, const float* up, int I,
                  float* out, int8_t* xq, float* xd);
void rope_inv(unsigned gx, unsigned bx, void* st, double theta, double* inv);
void rope_table_inv(unsigned gx, unsigned bx, void* st, const int32_t* pos, int rows, const double* inv_tab,
                    float* table);
void norm_rope_qk(unsigned gx, unsigned gy, unsigned bx, void* st, const float* q, const float* k, const float* gq,
                  const float* gk, const float* table, float* qo, float* ko, int q_heads, int k_heads, float eps);
void kv_ring(unsigned gx, unsigned gy, unsigned bx, void* st, const float* kin, const float* vin, const float* gk,
             const int32_t* pos, const float* table, float* kring, float* vring, int slots, int heads, float eps,
             int64_t* tag, const int32_t* epoch_ptr);

void attn_part_f32(unsigned gx, unsigned gy, unsigned bx, void* st, const float* q, const float* kring,
                   const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal,
                   float* part, const int64_t* tag, const int32_t* epoch_ptr);
void attn_part_xmx(bool kv_bf16, unsigned gx, unsigned gy, void* st, const float* q, const void* kring,
                   const void* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos, int ring_slots,
                   int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal, float* part,
                   const int64_t* tag, const int32_t* epoch_ptr, int pair = -1);
void kv_ring_bf16(unsigned gx, unsigned gy, unsigned bx, void* st, const float* kin, const float* vin, const float* gk,
                  const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int heads,
                  float eps, int64_t* tag, const int32_t* epoch_ptr);
bool xmx_bf16(void* st);
void attn_merge(unsigned gx, unsigned bx, void* st, const float* part, const int32_t* anchor_pos, int window,
                int n_heads, int n_kv, int q_tiles, int n_blk, float* ao_out, int8_t* xq, float* xd);

void gemm8_rows(int W, int R, int U, unsigned gx, void* st, const Segs& segs, const int8_t* xq, const float* xd,
                int n_in, int ncols);
void gemm4_rows(int W, int R, int U, unsigned gx, void* st, const Segs& segs, const int8_t* xq, const float* xd,
                int n_in, int ncols);
void gemm_bf16_f32(int W, int R, unsigned gx, void* st, const Segs& segs, const float* x, int n_in, int ncols);
void gemm_xmx(bool q4, bool batch, unsigned gx, unsigned gy, void* st, const Segs& segs, const int8_t* xq,
              const float* xd, int n_in, int ncols);
bool xmx_s8(void* st);

void topk_part(unsigned gx, unsigned gy, unsigned bx, void* st, const float* logits, int n, float* cval,
               int32_t* cidx);
void topk_merge(unsigned gx, unsigned bx, void* st, const float* cval, const int32_t* cidx, const int32_t* idx_map,
                int n_blocks, float* val, int32_t* tok);
void select(bool q4, unsigned gx, unsigned bx, void* st, const float* hp, const float* unary, const int32_t* tok,
            const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows, int64_t vocab_size, float out_mult,
            float softcap, const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, const int32_t* draw_meta,
            int32_t* out_q_ids, float* out_q_p);

}  // namespace strata::poly::df2k
