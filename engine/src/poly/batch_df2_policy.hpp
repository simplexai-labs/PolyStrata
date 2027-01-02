#pragma once

#include "cuda_tier_query.hpp"
#include "poly_env.hpp"

// src/poly/batch_df2_policy.hpp - Pure policy helpers for batch DFlash2 step_windows() gating
// and CUDA opt-in graphed wide batched DFlash2 (STRATA_POLY_CUDA_BATCH_DF2_WIDE).
//
// Zero engine or GPU dependencies so the decision logic can be unit-tested standalone across all backends.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace strata::poly {

/// Truthy parser for batch DFlash2 opt-in environment flags.
/// Matches main.cpp's boolean env convention: "1", "true", "TRUE", "on", "ON", "yes", "YES".
inline bool batch_df2_env_truthy(const char* v) noexcept {
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "ON") == 0 || std::strcmp(v, "yes") == 0 ||
           std::strcmp(v, "YES") == 0;
}

/// Minimum active decode sequence count required to enter the unified batch DFlash2 step_windows() path.
///
/// Guarantees:
/// - Default OFF (allow_single_in_prefill == false): always returns 2 (byte-identical to baseline).
/// - No active prefill (prefill_seq < 0): always returns 2 (solo non-prefill path stays untouched).
/// - Prefill batch DFlash2 disabled (allow_in_prefill == false): always returns 2 (single flag never overrides).
/// - Active prefill with both opt-ins enabled: returns 1 so a single active decode slot uses linear DFlash2
///   speculative verify during chunked prefill pauses instead of falling back to 1-token decode.
inline size_t batch_df2_min_decode_seqs(int prefill_seq, bool allow_in_prefill,
                                        bool allow_single_in_prefill) noexcept {
    return (prefill_seq >= 0 && allow_in_prefill && allow_single_in_prefill) ? 1u : 2u;
}

/// Maximum combined rows supported by batch mini-tree verification.
inline constexpr int kBatchMiniTreeMaxRows = 24;

/// Whether batch mini-tree speculation can fit a full tree_m-node tree per active sequence
/// inside the mini-tree row budget (min(r_cap, 24)) without truncating trees into short linear
/// chains or starving high-concurrency linear batching (e.g. C=8/16 when r_cap > 24).
inline bool batch_mini_tree_can_try(bool tree_mode, int tree_m, size_t n_draft_seqs,
                                    size_t n_act, int r_cap) noexcept {
    if (!tree_mode || tree_m < 4 || tree_m > 6 || n_draft_seqs == 0 || n_act < 2 || n_act > 16) {
        return false;
    }
    const int tree_r_cap = (r_cap < kBatchMiniTreeMaxRows) ? r_cap : kBatchMiniTreeMaxRows;
    return tree_r_cap >= static_cast<int>(n_act) * tree_m;
}

namespace detail {

inline bool batch_df2_ascii_ieq(const char* a, const char* b) noexcept {
    if (!a || !b) return false;
    while (*a && *b) {
        unsigned char ca = static_cast<unsigned char>(*a++);
        unsigned char cb = static_cast<unsigned char>(*b++);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
        if (ca != cb) return false;
    }
    return *a == '\0' && *b == '\0';
}

inline std::atomic<int>& cuda_batch_df2_wide_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

}  // namespace detail

/// Parse STRATA_POLY_CUDA_BATCH_DF2_WIDE:
/// - nullptr / "" / "0" / "off" / "false" / "no" -> 0 (OFF)
/// - "1" / "true" / "on" / "yes"                 -> 16 (16 active slots, 64 RO rows)
/// - strict unsigned decimal integer N > 0       -> std::clamp(N, 8, 64)
/// - any invalid / signed / overflowing token    -> 0 (fail closed)
inline int parse_cuda_batch_df2_wide_env(const char* v) noexcept {
    if (!v || !*v) return 0;
    if (detail::batch_df2_ascii_ieq(v, "off") || detail::batch_df2_ascii_ieq(v, "false") ||
        detail::batch_df2_ascii_ieq(v, "no")) {
        return 0;
    }
    if (detail::batch_df2_ascii_ieq(v, "true") || detail::batch_df2_ascii_ieq(v, "on") ||
        detail::batch_df2_ascii_ieq(v, "yes")) {
        return 16;
    }
    int val = 0;
    for (const char* p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return 0;
        const int digit = *p - '0';
        if (val > (1000000 - digit) / 10) return 0;
        val = val * 10 + digit;
    }
    if (val == 0) return 0;
    if (val == 1) return 16;
    return std::clamp(val, 8, 64);
}

/// Test override for STRATA_POLY_CUDA_BATCH_DF2_WIDE (-1 = read env, 0 = force OFF, >0 = force ON with clamp(slots, 8, 64) on CUDA).
inline void cuda_batch_df2_wide_override(int slots) noexcept {
    const int norm = (slots < 0) ? -1 : ((slots == 0) ? 0 : std::clamp(slots, 8, 64));
    detail::cuda_batch_df2_wide_override_ref().store(norm, std::memory_order_relaxed);
}

/// Effective CUDA wide batch DFlash2 slot cap (0 when OFF or on HIP/Metal/SYCL; 8..64 when ON on CUDA).
/// Priority: unit-test override -> explicit STRATA_POLY_CUDA_BATCH_DF2_WIDE env (=0 disables) ->
/// active CUDA hardware-capability tier default (0 on solo / partial-VRAM / unverified tiers).
inline int cuda_batch_df2_wide_slots() noexcept {
#if !defined(STRATA_GPU_METAL) && (!defined(STRATA_GPU_SYCL) && !defined(STRATA_GPU_VULKAN)) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int ov = detail::cuda_batch_df2_wide_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int env_state = []() noexcept {
        const char* raw = strata::poly::env::env_str("STRATA_POLY_CUDA_BATCH_DF2_WIDE");
        if (!raw || !*raw) return -1;
        return parse_cuda_batch_df2_wide_env(raw);
    }();
    if (env_state >= 0) return env_state;
    if (!cuda_detail::cuda_autotune_enabled()) return 0;
    const int tier_slots = STRATA_CUDA_TIER_INT("cuda_batch_df2_wide_slots", 0);
    if (tier_slots <= 0) return 0;
    return std::clamp(tier_slots, 8, 64);
#else
    return 0;
#endif
}

/// True when opt-in CUDA graphed wide batched DFlash2 is active (default OFF; always false on HIP/Metal/SYCL).
inline bool cuda_batch_df2_wide_enabled() noexcept {
    return cuda_batch_df2_wide_slots() > 0;
}

/// Target RO verify / tap landing row capacity for a given `wide_slots` (31 when OFF; 64..256 when ON).
inline int cuda_batch_df2_wide_ro_rows(int wide_slots) noexcept {
    if (wide_slots <= 0) return 31;
    return std::min(256, std::max(64, wide_slots * 4));
}

/// Whether native multi-sequence batched DFlash2 (`step_batch()`) may run for a given `kv_ring` size.
///
/// Guarantees:
/// - `kv_ring <= 0`: always allowed (standard full-resident KV cache, byte-identical to baseline).
/// - `kv_ring > 0`: allowed strictly when shared batch host-KV (`batch_hostkv_on`) AND batched host-KV
///   segment attention (`batch_hk_seg_on`) are active AND the resident ring has full slack for at least
///   `max_seq_rows` speculative tokens per sequence (`kv_ring >= 2 * hk_slack + max_seq_rows`).
///   Under `STRATA_CUDA_AUTOTUNE=0` (or unverified tiers), `batch_hk_seg_on` is false, rolling back cleanly.
inline bool batch_df2_kv_ring_ok(int kv_ring, bool batch_hostkv_on, bool batch_hk_seg_on,
                                 int hk_slack, int max_seq_rows = 8) noexcept {
    if (kv_ring <= 0) return true;
    return batch_hostkv_on && batch_hk_seg_on && hk_slack > 0 && max_seq_rows >= 2 &&
           max_seq_rows <= hk_slack && kv_ring >= 2 * hk_slack + max_seq_rows;
}

/// Maximum speculative draft tokens per sequence (`W`, so `m = 1 + W` rows/seq) safe for the active KV ring.
/// Under `batch_hostkv_on()` (`kv_ring > 0`), caps `W <= hk_slack - 1` (and `kv_ring - 2 * hk_slack - 1`) so:
/// 1) rejected speculative rows (`rewound <= W < hk_slack`) never fall into `>= ring_lo` on the next step;
/// 2) `q4_idx_store_pool_seg` (`kIdxRawRing=32`, `idx_block<=16`) never wraps onto accepted partial-block rows;
/// 3) indirect graph `ring_ok` (`m <= hk_slack`) always holds, including PromptLookup copy buckets.
inline int batch_df2_max_draft_per_seq_for_ring(int kv_ring, bool batch_hostkv_on, int hk_slack,
                                                int default_cap) noexcept {
    if (default_cap <= 0) return 0;
    if (kv_ring <= 0 || !batch_hostkv_on) return default_cap;
    if (hk_slack <= 1) return 0;
    const int slack_cap = hk_slack - 1;
    const int ring_cap = kv_ring - 2 * hk_slack - 1;
    return std::max(0, std::min({default_cap, slack_cap, ring_cap}));
}

/// Auto per-slot draft depth W(C) policy for Metal MuseGlimmer (block_size=16) bounded by step_windows' 1..8 cap:
///   - explicit_w > 0: explicit override always wins.
///   - C <= 4: W <= 7 on non-Ultra Apple10 when max_r >= 32 and Q4_K wide is active (R <= 32), else W <= 5.
///   - C in 5..8: W <= 3.
///   - C >= 9: W <= min(3, max(1, max_r / C - 1)).
inline int muse_batch_df2_auto_w_policy(int n_active, int max_r, int explicit_w,
                                        bool is_ultra, bool q4k_wide_on) noexcept {
    if (explicit_w > 0) return explicit_w;
    if (n_active <= 4) {
        return (!is_ultra && max_r >= 32 && q4k_wide_on) ? 7 : 5;
    }
    if (n_active <= 8) return 3;
    const int per_slot = (n_active > 0) ? (max_r / n_active - 1) : 1;
    return std::min(3, std::max(1, per_slot));
}

}  // namespace strata::poly
