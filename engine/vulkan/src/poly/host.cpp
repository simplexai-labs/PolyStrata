// Host-side definitions strata-poly links from the CUDA kernel library that are not kernels.
#include "strata/kernels/pdl.hpp"
#include "poly_pdl.hpp"
#include "poly/qwen4_lm_head_sm120.hpp"

namespace strata::kernels {

bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_supported() { return false; }

}  // namespace strata::kernels

namespace strata::poly {

bool& poly_pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool q4_lm_head_sm120_supported() { return false; }
bool q4_lm_head_sm120_enabled() { return false; }
size_t q4_lm_head_sm120_estimate_bytes(int, int, int) { return 0; }
Q4BitplaneHead* q4_lm_head_sm120_create(int, const void*, int, int) { return nullptr; }
void q4_lm_head_sm120_destroy(Q4BitplaneHead*) {}
size_t q4_lm_head_sm120_bytes(const Q4BitplaneHead*) { return 0; }
bool q4_lm_head_sm120_argmax(Q4BitplaneHead*, const void*, int, int32_t*, void*) { return false; }
bool q4_lm_head_sm120_pick_likeliest(Q4BitplaneHead*, const void*, int, Likeliest*, void*) { return false; }

}  // namespace strata::poly
