#pragma once
// sycl/include/strata/kernels/pdl.hpp - SYCL no-op PDL header (plain SYCL launches).
#include <cuda_runtime.h>

namespace strata::kernels {

inline bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}
inline bool pdl_supported() { return false; }

#define STRATA_PDL_RESTRICT
inline constexpr bool kPdlPrefetch = false;

inline void pdl_wait() {}
inline void pdl_trigger() {}
inline void launch_pdl() {}

}  // namespace strata::kernels
