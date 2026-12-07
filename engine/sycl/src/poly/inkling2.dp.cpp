#include "inkling2_kernels.hpp"
#include "strata/poly/kernels.hpp"
#include <cmath>
#include <stdexcept>
extern "C" {
static float strata_ldexpf_shim(float x, int e) { return (float)std::ldexp((double)x, e); }
float (*__imp_ldexpf)(float, int) = &strata_ldexpf_shim;
}
namespace strata::kernels {
void gemm_iq_i8_turing(bool) {}
void gemm_iq_i8_allow(int, bool) {}
}
namespace strata::poly {
void ink_norm_many_q8_rows(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count, int n, int rows, float eps, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_norm_many_q8(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count, int n, float eps, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_gate_norm_q8_rows(const float* cur, const float* msg, const float* gain, const float* forget, float* out, const float* w, float* y, void* q8, int n, int rows, float eps, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_gate_norm_q8(const float* cur, const float* msg, const float* gain, const float* forget, float* out, const float* w, float* y, void* q8, int n, float eps, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_mix_norm(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows, const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_mix_many(const InkStates& states, const float* const* query, int n_query, float* const* out, int jobs, int n_embd, void* stream, int rows) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_mix(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_cat_norm_set(const float* const* cur, const float* const* msg, float* const* out, int count, int n_embd, int rows, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_cat_norm(const float* cur, const float* msg, float* out, int n_embd, int rows, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_set_fast_ctrl(bool on) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
bool ink_ctrl_down(const float* const* cur, const float* const* msg, const void* const* down, float* const* ch, int count, int n_embd, int rank, int rows, void* stream, bool bf16) { return false; }
void ink_gate_set(const float* const* cur, const float* const* msg, const float* const* gain, const float* const* forget, float* const* out, int count, size_t n, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
bool ink_ctrl_up_gate(const float* cur, const float* msg, const float* ch, const void* gain, const void* forget, float* out, int n_embd, int rank, int rows, void* stream, bool bf16) { return false; }
void ink_gate(const float* cur, const float* msg, const float* gain, const float* forget, float* out, size_t n, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_conv(const float* x, float* state, const float* w, const float* dyn, float* out, int channels, int heads, int taps, int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_conv_few(const InkConv& a, const InkConv& b, int channels, int heads, int taps, int rows, void* stream, size_t snap_stride, unsigned snap_bits) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_conv_add(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode, int channels, int taps, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_conv_add_rows(const float* x, const InkStateRows& state, const float* w, float* out, float* acc, float* keep, float a, int mode, int channels, int taps, int rows, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_moe_conv_add(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo, float* state, const float* cw, float* out, float* acc, float a, int channels, int taps, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_moe_conv_add_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo, float* state, const float* cw, float* out, float* acc, float a, int channels, int taps, int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_moe_sum_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo, int channels, int rows, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_conv_state_update(const float* x, float* state, int channels, int taps, int rows, float* snap, size_t snap_stride, unsigned snap_bits, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_conv_state_update2(const float* x0, float* state0, float* snap0, int rows0, const float* x1, float* state1, float* snap1, int rows1, int channels, int taps, size_t snap_stride, unsigned snap_bits, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_conv_mix(const float* x, float* state, const float* w, float* ao, float* acc, float* keep, float a, int mode, int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_conv_mix_rows(const float* x, const float* state, const float* w, float* ao, float* acc, float* keep, float a, int mode, int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows, const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_moe_conv_mix(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo, float* state, const float* cw, float* fc, float* acc, float a, int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, const float* norm_w, float* norm_out, float eps, void* stream, void* q8) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_qkv(const InkQkv& a, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_qkv_rows(const InkQkv& a, const InkQkvRows& r, int rows, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_qkv_win(const InkQkv& a, int rows, float* ksnap, float* vsnap, size_t snap_stride, unsigned snap_bits, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_clip(float* x, const float* scale, float thr, int dim, int heads, int rows, int64_t pos, float alpha, float floor, void* stream, const long long* at) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_clips(const InkClips& c, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_head_rms(float* x, int dim, int heads, int rows, float eps, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_mul_sigmoid(float* x, const float* gate, size_t n, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_store_ring(const float* x, uint16_t* cache, int n, int64_t pos, int rows, int ring, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_softcap(float* logits, int n_keep, int n_all, int rows, float cap, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_loopcd_extrap(float* dst, const float* ref, float omega, size_t n, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_defer_add(const float* def, float* dst, const float* prev_w, float* prev_state, float* prev_snap, size_t snap_stride, unsigned snap_bits, int channels, int taps, int rows, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_defer_add_rows(const float* def, float* dst, const float* prev_w, const InkStateRows& prev_state, int channels, int taps, int rows, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void bell_add_ink_defer(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* fo, const float* hy_def0, const float* hy_def1, float* def_dst, const float* prev_w, float* prev_state, int channels, int taps, int rows, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
size_t ink_attend_floats(int n_head, int n_kv, int dim, int64_t keys) { return 0; }
int ink_attend_parts(int n_head, int n_kv, int dim, int window, int64_t last) { return 0; }
void ink_attend(const InkAttn& a, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_attend_rows(const InkAttn& a, const InkAttnRows& c, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
bool ink_attend_batch(const InkAttn& a, void* stream) { return false; }
int ink_flash_tokens(const InkAttn& a) { return 0; }
bool ink_attend_batch_rows(const InkAttn& a, void* stream, int tokens) { return false; }
bool ink_kv8_ok() { return false; }
void ink_control3_gate_rows(const float* const* cur, const float* const* msg, const float* const* ch, const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank, int rows, void* stream, int count, bool bf16) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ink_control3_gate(const float* const* cur, const float* const* msg, const float* const* ch, const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank, void* stream, int count, bool bf16) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void situ_rows(const float* gate_up, float* out, int n, int rows, float beta, float lb, void* stream, void* q8, const ExpertScales* scales) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds2_cat(const float* tap, size_t stride, int n, int rows, float* out, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds2_block_in(float* x, const float* mask, int n, int rows, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds2_conv(const float* hidden, const float* dyn, int dyn_row, const float* base, int side, int taps, int group, int n, int rows, const float* acc, float* out, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds2_topk(const float* logits, size_t stride, int n_valid, int rows, int32_t* idx, float* val, int32_t* pidx, float* pval, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds2_screen_topk(const float* approx, int64_t n_pad, int64_t n_tok, int rows, const void* hq, const void* head, int32_t* idx, float* val, int32_t* pidx, float* pval, void* stream, uint32_t head_type, const int32_t* shortlist) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds2_select(const int32_t* idx, const float* val, const float* gate, int rank, const uint16_t* prev_cb, const uint16_t* succ_cb, int steps, const long long* anchor, float cap, int n_tok, Likeliest* out, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_accept_embed(const Likeliest* picks, const int32_t* win_tok, int t, int64_t pos0, int max_rows, long long* ds_at, const void* tok_embd, uint32_t tok_type, int n_embd, int n_vocab, float* out_y, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_mix(const DsMix& m, int n, int rows, float eps, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_rope(float* x, int heads, int rows, const float* w, float eps, float theta, const DsPos& p, uint16_t* cache, int64_t cap, const float* v, uint16_t* vcache, void* stream, long long* tags) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_rope_qkv(float* q, float* k, const float* v, int heads, int kv_heads, int rows, const float* qw, const float* kw, float eps, float theta, const DsPos& p, uint16_t* kcache, uint16_t* vcache, int64_t cap, long long* tags, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
size_t ds_attend_floats(int kv_heads) { return 0; }
void ds_attend(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, int64_t cap, const DsPos& p, int window, int rows, int heads, int kv_heads, float scale, float* part, float* out, void* stream, void* q8) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_swiglu(float* g, const float* u, size_t n, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_block_in(float* x, const float* mask, int n, int rows, const DsPos& p, const long long* token, float* state, int rank, int32_t* prev, const float* ring, int ring_rows, float* ctx, void* stream, bool multi_mask) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_markov_in(const float* state, const uint16_t* w1, const int32_t* prev, float* in, int rank, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_markov_step(const float* ctx_h, const float* ctx_f, const float* bias, const float* sp, float* state, float* latent, int rank, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_markov_fused(const float* state_in, const uint16_t* w1, const int32_t* prev, const uint16_t* wsp, const float* ctx_h, const float* ctx_f, const float* bias, float* state_out, float* latent, void* lat_q8, int rank, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
size_t ds_pick_floats() { return 0; }
void ds_pick(const float* base, const float* fy, const float* fb, int n_keep, float cap, float* scratch, Likeliest* out, int32_t* prev, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_fold_q8(const float* ft, int n_rows, int blocks, int b, void* fold, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
bool ds_screens(int n_embd, int rank) { return false; }
size_t ds_screen_bytes(int n_in, int64_t n_rows) { return 0; }
int64_t ds_screen_rows(int64_t n_rows) { return 0; }
size_t ds_screen_scratch_bytes(int64_t n_rows) { return 0; }
void ds_screen_pack(const void* w, int n_in, int64_t n_rows, void* copy, void* stream, uint32_t type, const int32_t* shortlist) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_screen_order(const float* by_token, int64_t n_rows, float* by_row, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_head_base(const DsScreen& h, const void* hq, int rows, float* approx, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
void ds_head_pick(const DsScreen& h, const void* hq, const void* latq, const float* approx, int i, void* scratch, int32_t* prev, Likeliest* out, void* stream) { throw std::runtime_error("inkling2 SYCL not yet ported"); }
} // namespace strata::poly
