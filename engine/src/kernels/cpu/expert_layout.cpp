// src/kernels/cpu/expert_layout.cpp - plan v0.3 P6: the per-layer expert table.  See the header.
//
// The table itself: one compiled instance (strata_layout), so every backend that reads it - the CPU
// pool, the GPU window, strata_core - links the same object and the same singleton instead of a
// second copy.  The load path that fills it (native_experts.txt parsing, native_fmt, hadamard) and
// the row kernels' dispatch live in strata_kernels_cpu (expert_layout_load.cpp), which owns the
// kernel dependency; the probes live in strata_cpu_features.
#include "strata/kernels/cpu/expert_layout.hpp"

#include <utility>

namespace strata::kernels::cpu {
namespace {
ExpertLayout g_layout;
}

const ExpertLayout& expert_layout() { return g_layout; }

void expert_layout_set(ExpertLayout layout) { g_layout = std::move(layout); }

}  // namespace strata::kernels::cpu
