// engine/vulkan/src/poly/unported.cpp - GENERATED: missing kernel entry points stop with their name.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "poly/mmq.hpp"
#include "poly/fattn.hpp"
#include "poly/inkling2_kernels.hpp"
#include "poly/inkling2.hpp"
#include "poly/nvfp4_x2.hpp"
#include "poly/qwen4_kernels.hpp"
#include "poly/qwen4_lm_head_sm120.hpp"
#include "poly/draft_head_q4.hpp"
#include "poly/draft_head_screen.hpp"
#include "poly/swap_accept_accounting.hpp"
#include "vk_host_extra.hpp"

[[noreturn]] static void strata_poly_vulkan_unported(const char* what) {
    std::fprintf(stderr, "strata-poly vulkan: no Vulkan code for %s yet\n", what);
    std::fflush(stderr);
    std::_Exit(3);
}

auto strata::poly::bell_ring(void const * const *,int const *,float *,int,int,int,int,float const *,float *,int,strata::poly::ExpertBell *,unsigned int *,void *,int,bool,float const *) -> void { strata_poly_vulkan_unported("poly::bell_ring"); }
auto strata::poly::bell_add(strata::poly::ExpertBell const *,unsigned int const *,float const *,float *,int,void *) -> void { strata_poly_vulkan_unported("poly::bell_add"); }
auto strata::poly::bell_ring_defer(void const * const *,int const *,float *,int,int,int,int,int,float const *,float *,float *,int,strata::poly::ExpertBell *,unsigned int *,void *,int,bool,float const *) -> void { strata_poly_vulkan_unported("poly::bell_ring_defer"); }
auto strata::poly::bell_add_defer(strata::poly::ExpertBell const *,unsigned int *,float const *,float *,float const *,float const *,float *,int,void *) -> void { strata_poly_vulkan_unported("poly::bell_add_defer"); }
auto strata::kernels::native_mmvq_slots_wide(void) -> bool { return false; }
auto strata::poly::bell_ack(strata::poly::ExpertBell *,unsigned int,void *) -> void { strata_poly_vulkan_unported("poly::bell_ack"); }
auto strata::poly::layer_norm(float const *,float const *,float const *,float *,int,int,float,void *) -> void { strata_poly_vulkan_unported("poly::layer_norm"); }
auto strata::poly::hc_pre(float const *,float const *,float const *,float const *,float *,float *,float *,int,int,float,float,int,void *) -> void { strata_poly_vulkan_unported("poly::hc_pre"); }
auto strata::poly::hc_post(float const *,float const *,float *,int,int,void *) -> void { strata_poly_vulkan_unported("poly::hc_post"); }
auto strata::poly::hc_mean(float const *,float *,int,int,void *) -> void { strata_poly_vulkan_unported("poly::hc_mean"); }
auto strata::poly::kda_conv(float const *,float *,float const *,float const *,float const *,float *,int,int,void *,float *,unsigned __int64,int) -> void { strata_poly_vulkan_unported("poly::kda_conv"); }
auto strata::poly::kda_step(float *,float *,float const *,float const *,float *,float const *,float const *,float *,int,int,int,float,float,void *,float *,unsigned __int64,int) -> void { strata_poly_vulkan_unported("poly::kda_step"); }
auto strata::poly::dsa_attend(void *,float const *,unsigned short const *,int const *,int,int,int,__int64,int,int,float *,float *,int,float *,int,int,float,void *) -> void { strata_poly_vulkan_unported("poly::dsa_attend"); }
auto strata::poly::idx_store(float const *,float const *,float *,int,int,__int64,int,void *) -> void { strata_poly_vulkan_unported("poly::idx_store"); }
auto strata::poly::idx_pool(float const *,int,float *,float const *,int,int,__int64,int,void *) -> void { strata_poly_vulkan_unported("poly::idx_pool"); }
auto strata::poly::idx_score(float const *,float const *,float const *,float *,int,int,int,int,__int64,int,void *) -> void { strata_poly_vulkan_unported("poly::idx_score"); }
auto strata::poly::idx_score_batch(void *,float const *,float const *,float const *,float *,int,int,int,int,__int64,int,float *,unsigned __int64,void *) -> void { strata_poly_vulkan_unported("poly::idx_score_batch"); }
auto strata::poly::idx_select(float const *,int,int *,int,int,int,__int64,int,void *) -> void { strata_poly_vulkan_unported("poly::idx_select"); }
auto strata::poly::store_q8_rows(float const *,strata::poly::RowCaches const &,int,__int64 const *,int,void *) -> void { strata_poly_vulkan_unported("poly::store_q8_rows"); }
auto strata::poly::attend_seqs_plan(strata::poly::AttnSeqs &,float *,unsigned __int64,int,int,int,int) -> bool { strata_poly_vulkan_unported("poly::attend_seqs_plan"); }
auto strata::poly::attend_seqs(strata::poly::AttnSeqs const &,int,int,int,float,void *) -> void { strata_poly_vulkan_unported("poly::attend_seqs"); }
auto strata::poly::gdn_step_seqs(float *,float *,float *,float const *,float const *,strata::poly::SeqStates const &,float const *,float const *,float *,int,int,int,int,float,void *) -> void { strata_poly_vulkan_unported("poly::gdn_step_seqs"); }
auto strata::poly::conv4_block_silu(float const *,float const *,float const *,float const *,float *,int,int,void *) -> void { strata_poly_vulkan_unported("poly::conv4_block_silu"); }
auto strata::poly::gdn_block(float *,float *,float *,float const *,float const *,float const *,float const *,float const *,float const *,float const *,float const *,float *,float *,int,int,int,int,float,void *) -> void { strata_poly_vulkan_unported("poly::gdn_block"); }
auto strata::poly::coreset_mask(float *,int,int,int,float,void *) -> void { strata_poly_vulkan_unported("poly::coreset_mask"); }
auto strata::poly::fattn_fits(int,int,int,int,unsigned __int64) -> bool { return false; }
auto strata::poly::fattn_q8(float const *,strata::poly::Kvq8,strata::poly::Kvq8,__int64,int,float *,int,int,int,float,float *,unsigned __int64,void *) -> bool { strata_poly_vulkan_unported("poly::fattn_q8"); }
auto strata::poly::fattn_f16(float const *,unsigned short const *,unsigned short const *,__int64,int,float *,int,int,int,float,float *,unsigned __int64,void *) -> bool { strata_poly_vulkan_unported("poly::fattn_f16"); }
auto strata::poly::fdec_fits(int,int,int,int,unsigned __int64) -> bool { return false; }
auto strata::poly::fdec_q8(float const *,strata::poly::Kvq8,strata::poly::Kvq8,__int64,int,__int64 const *,int,float *,int,int,int,float,float *,unsigned __int64,void *,bool,float *,unsigned short const *) -> bool { strata_poly_vulkan_unported("poly::fdec_q8"); }
auto strata::poly::fdec_f16(float const *,unsigned short const *,unsigned short const *,__int64,int,__int64 const *,int,float *,int,int,int,float,float *,unsigned __int64,void *,bool,float *,unsigned short const *) -> bool { strata_poly_vulkan_unported("poly::fdec_f16"); }
auto strata::poly::dequant_int8_to_f16(signed char const *,unsigned short const *,unsigned short *,__int64,void *) -> void { strata_poly_vulkan_unported("poly::dequant_int8_to_f16"); }
auto strata::poly::store_int8(float const *,signed char *,unsigned short *,int,int,__int64,int,void *) -> void { strata_poly_vulkan_unported("poly::store_int8"); }
auto strata::poly::store_int8_at(float const *,signed char *,unsigned short *,int,int,int,__int64 const *,int,void *) -> void { strata_poly_vulkan_unported("poly::store_int8_at"); }
auto strata::poly::attend_int8(float const *,strata::poly::KvInt8,strata::poly::KvInt8,strata::poly::KvInt8,__int64,int,float *,int,float *,int,int,int,float,void *,int,int,bool,__int64 const *,int) -> void { strata_poly_vulkan_unported("poly::attend_int8"); }
auto strata::poly::attend_int8_mixed(float const *,strata::poly::KvInt8,strata::poly::KvInt8,unsigned short const *,__int64,int,float *,int,float *,int,int,int,float,void *,int,int,bool,__int64 const *,int) -> void { strata_poly_vulkan_unported("poly::attend_int8_mixed"); }
auto strata::poly::softcap(float *,unsigned __int64,float,void *) -> void { strata_poly_vulkan_unported("poly::softcap"); }
auto strata::poly::hc_head(float const *,float const *,float const *,float const *,float *,float *,int,int,float,float,void *) -> void { strata_poly_vulkan_unported("poly::hc_head"); }
auto strata::poly::dsv4_rope(float const *,float *,int,int,int,int,strata::poly::Rope const &,__int64,int,int,bool,float,bool,void *,__int64 const *) -> void { strata_poly_vulkan_unported("poly::dsv4_rope"); }
auto strata::poly::dsv4_state(float const *,float const *,float const *,float *,float *,int,int,int,__int64,int,void *,__int64 const *) -> void { strata_poly_vulkan_unported("poly::dsv4_state"); }
auto strata::poly::dsv4_squeeze(float const *,float const *,int,int,int,bool,float const *,float,strata::poly::Rope const &,int,__int64,int,unsigned short *,void *,__int64 const *) -> void { strata_poly_vulkan_unported("poly::dsv4_squeeze"); }
auto strata::poly::dsv4_idx_score(float const *,float const *,unsigned short const *,float *,int,int,int,int,__int64,int,float,void *,__int64 const *,int) -> void { strata_poly_vulkan_unported("poly::dsv4_idx_score"); }
auto strata::poly::dsv4_select(float const *,int,int *,int,int,int,__int64,int,void *,__int64 const *) -> void { strata_poly_vulkan_unported("poly::dsv4_select"); }
auto strata::poly::dsv4_attend(float const *,unsigned short const *,int,int,unsigned short const *,int,int const *,int,int,float const *,float *,int,int,float,__int64,int,void *,__int64 const *,int) -> void { strata_poly_vulkan_unported("poly::dsv4_attend"); }
auto strata::poly::permute_groups(float const *,float *,int,int,int,bool,void *) -> void { strata_poly_vulkan_unported("poly::permute_groups"); }
auto strata::poly::shortconv(float const *,float *,float const *,float *,int,int,void *,float *,unsigned __int64,unsigned int) -> void { strata_poly_vulkan_unported("poly::shortconv"); }
auto strata::poly::shortconv_seqs(float const *,strata::poly::SeqStates const &,float const *,float *,int,void *) -> void { strata_poly_vulkan_unported("poly::shortconv_seqs"); }
auto strata::poly::head_norm_rope_yarn(float const *,int,float const *,float *,int,int,int,float,__int64,int,float,void *,strata::poly::RopeYarn const &,__int64 const *) -> void { strata_poly_vulkan_unported("poly::head_norm_rope_yarn"); }
auto strata::poly::mul_softplus(float *,float const *,int,int,int,bool,void *) -> void { strata_poly_vulkan_unported("poly::mul_softplus"); }
auto strata::poly::q4_kv_store_nvfp4(float const *,float const *,unsigned char *,unsigned char *,int,int,__int64,int,void *,int) -> void { strata_poly_vulkan_unported("poly::q4_kv_store_nvfp4"); }
auto strata::poly::q4_kv_store_nvfp4_at(float const *,float const *,unsigned char *,unsigned char *,int,int,__int64 const *,int,int,void *) -> void { strata_poly_vulkan_unported("poly::q4_kv_store_nvfp4_at"); }
auto strata::poly::q4_qsa_attend_nvfp4(float const *,unsigned char const *,unsigned char const *,int const *,int,int const *,float *,float *,unsigned __int64,int,int,int,int,float,int,void *) -> void { strata_poly_vulkan_unported("poly::q4_qsa_attend_nvfp4"); }
auto strata::poly::q4_attend_nvfp4(float const *,unsigned char const *,unsigned char const *,__int64,int,float *,float *,unsigned __int64,int,int,int,float,void *,bool,__int64 const *,int,int,float *) -> void { strata_poly_vulkan_unported("poly::q4_attend_nvfp4"); }
auto strata::poly::q4_kv_append_f16_steps(unsigned short *,unsigned short *,float const *,float const *,int,__int64,int,int,void *,__int64 const *,unsigned short *,unsigned short *) -> void { strata_poly_vulkan_unported("poly::q4_kv_append_f16_steps"); }
auto strata::poly::q4_kv_append_f16_seqs(float const *,float const *,strata::poly::Q4KvF16Seqs const &,__int64 const *,int,int,void *) -> void { strata_poly_vulkan_unported("poly::q4_kv_append_f16_seqs"); }
auto strata::poly::fattn_nvfp4(float const *,unsigned char const *,unsigned char const *,__int64,int,float *,int,int,int,float,float *,unsigned __int64,void *) -> bool { strata_poly_vulkan_unported("poly::fattn_nvfp4"); }
auto strata::poly::fdec_nvfp4(float const *,unsigned char const *,unsigned char const *,__int64,int,__int64 const *,int,float *,int,int,int,float,float *,unsigned __int64,void *,bool,float *,unsigned short const *) -> bool { return false; }
auto strata::poly::bell_add_ink_defer(strata::poly::ExpertBell const *,unsigned int *,float const *,float *,float const *,float const *,float *,float const *,float *,int,int,int,void *) -> void { strata_poly_vulkan_unported("poly::bell_add_ink_defer"); }
auto strata::poly::ink_attend_chunk(strata::poly::InkAttn const &,void *) -> void { strata_poly_vulkan_unported("poly::ink_attend_chunk"); }
auto strata::poly::ds_mix(strata::poly::DsMix const &,int,int,float,void *) -> void { strata_poly_vulkan_unported("poly::ds_mix"); }
auto strata::poly::ds_block_in(float *,float const *,int,int,strata::poly::DsPos const &,__int64 const *,float *,int,int *,float const *,int,float *,void *,bool) -> void { strata_poly_vulkan_unported("poly::ds_block_in"); }
auto strata::poly::ds_markov_in(float const *,unsigned short const *,int const *,float *,int,void *) -> void { strata_poly_vulkan_unported("poly::ds_markov_in"); }
auto strata::poly::ds_markov_step(float const *,float const *,float const *,float const *,float *,float *,int,void *) -> void { strata_poly_vulkan_unported("poly::ds_markov_step"); }
auto strata::poly::ds_markov_fused(float const *,unsigned short const *,int const *,unsigned short const *,float const *,float const *,float const *,float *,float *,void *,int,void *) -> void { strata_poly_vulkan_unported("poly::ds_markov_fused"); }
auto strata::poly::ds_pick(float const *,float const *,float const *,int,float,float *,strata::poly::Likeliest *,int *,void *) -> void { strata_poly_vulkan_unported("poly::ds_pick"); }
auto strata::poly::ds_fold_q8(float const *,int,int,int,void *,void *) -> void { strata_poly_vulkan_unported("poly::ds_fold_q8"); }
auto strata::poly::ds_head_pick(strata::poly::DsScreen const &,void const *,void const *,float const *,int,void *,int *,strata::poly::Likeliest *,void *) -> void { strata_poly_vulkan_unported("poly::ds_head_pick"); }
auto strata::kernels::gemm_iq_i8_allow(int,bool) -> void {}
auto strata::poly::q4_qsa_attend_nvfp4_tc(bool) -> void {}
auto strata::poly::record_window_picks(int const *,int,int *,void *) -> void { strata_poly_vulkan_unported("poly::record_window_picks"); }
auto strata::poly::count_window_picks_accepted(int *,int,int,int,int,strata::poly::WinKeepRows,int *,void *) -> void { strata_poly_vulkan_unported("poly::count_window_picks_accepted"); }
