// Declarations that engine/include keeps behind STRATA_GPU_SYCL.  Vulkan cannot edit those headers.
#pragma once
#if defined(STRATA_GPU_VULKAN)
namespace strata::poly {
void moe_sum_half(const void* x, const float* w, float* acc, int n, int n_used, int rows, void* stream);
}
#endif
