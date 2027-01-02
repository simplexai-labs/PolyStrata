// include/strata/kernels/cpu/cpu_features.hpp - the CPU capability probes and the oracle flag.
//
// Split out of expert_layout.hpp so the layout table (strata_layout) carries no probe or dispatch
// code: this component is pure runtime detection (CPUID / env), with no kernel dependency, and is
// compiled exactly once (strata_cpu_features).  Every backend that asks "does this CPU run the
// AVX-512 / VNNI kernels" links this; the expert kernels themselves stay in strata_kernels_cpu.
#pragma once

#include <string>

namespace strata::kernels::cpu {

/// Whether the pinned x86 Q8_0 activation contract (expert_set_oracle_q8_0) is selected.
/// Defined here with the probes: it is a runtime feature flag, not kernel state.
bool expert_oracle_q8_0_enabled();

/// Runtime CPU feature probe.  Compiled without AVX-512 so asking is safe everywhere.
struct CpuFeatures {
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512vl = false;
    bool avx512_vnni = false;
    bool avx512_vbmi = false;
    bool usable() const { return avx512f && avx512bw && avx512vl && avx512_vnni && avx512_vbmi; }
    /// A one-line description of what is missing, or "ok".
    const char* reason() const;
};
CpuFeatures cpu_features();

/// Exits with a clear message if the CPU cannot run the expert kernel.  Called once at startup.
void cpu_require_expert_support();


/// Select the pinned x86 Q8_0 activation contract at both expert quantization boundaries.
/// Configure before starting worker threads; no allocation occurs in either mode.
void expert_set_oracle_q8_0(bool enabled);

/// Probes for the individual ISA extensions the expert kernels use.
bool cpu_avx512_ok();
bool cpu_vbmi_ok();
bool cpu_vnni_ok();
bool q2_rows_512_ok();
bool cpu_avx512bw_ok();
bool cpu_avx2_ok();
bool cpu_avx1_ok();
bool cpu_sse42_ok();
int cpu_isa_cap();
const char* isa_floor_build();
int iq256_gather_setting();
bool cpu_gather_fast();
bool cpu_gather_fast_here();
bool cpu_avxvnni_ok();
std::string cpu_name();

/// Whether a native expert of this ggml type runs on Strata's own Q2_0 kernels
/// (AVX-512 / AVX2, and the AVX1 rung of q2_rows_any / act_quant_any on a CPU with AVX but no AVX2:
/// Sandy / Ivy Bridge).  Only a CPU without AVX (STRATA_ISA_FLOOR=none) takes ggml-cpu's own Q2_0
/// vec_dot, which on an i7-3770 took 0.98 ms per expert at one token against 0.52 ms for the AVX1
/// rows (0.42 with STRATA_Q2_BITPLANE=1; kq_cpu_bench --pairs q2_0/q2_0).
inline bool q2_native_kernels(int type) { return type == 42 && (cpu_avx2_ok() || cpu_avx1_ok()); }

}  // namespace strata::kernels::cpu
