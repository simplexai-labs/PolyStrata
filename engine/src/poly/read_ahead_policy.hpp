#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::poly {

inline size_t read_ahead_saturating_add(size_t a, size_t b) {
    return std::numeric_limits<size_t>::max() - a < b ? std::numeric_limits<size_t>::max() : a + b;
}

// Windows read-ahead mode: unset keeps the existing default (on), 0/off/false/no turns it off, 1/on/true/yes
// forces it on, and auto enables the per-prefill ReadFile warm-up only when host RAM is not comfortably larger
// than the mapped cold experts, conversation cache, and OS headroom (or while the initial mapping is running).
enum class WindowsReadAheadMode { kOn, kOff, kAuto };

inline WindowsReadAheadMode parse_windows_read_ahead_mode(const char* v) {
    if (!v || !v[0]) return WindowsReadAheadMode::kOn;
    if (v[0] == '0' && v[1] == '\0') return WindowsReadAheadMode::kOff;
    if (std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "no") == 0)
        return WindowsReadAheadMode::kOff;
    if (std::strcmp(v, "auto") == 0) return WindowsReadAheadMode::kAuto;
    return WindowsReadAheadMode::kOn;
}

inline bool win_prefill_read_ahead_enabled(WindowsReadAheadMode mode, bool soft_mmap, bool mapper_done,
                                           bool host_pages_dropped, size_t avail_phys_bytes,
                                           size_t mapped_cold_bytes, size_t conversation_cache_bytes,
                                           size_t headroom_bytes) {
    if (mode == WindowsReadAheadMode::kOff) return false;
    if (mode == WindowsReadAheadMode::kOn) return true;
    // Preserve the cold-start / memory-pressure warm-up: the mapped pages are not all resident yet, the engine
    // already selected its constrained mapped-expert budget, or host pages were dropped under pressure.
    if (!mapper_done || soft_mmap || host_pages_dropped) return true;
    if (avail_phys_bytes == 0) return true;   // cannot tell: keep the existing warm-up
    const size_t need =
        read_ahead_saturating_add(read_ahead_saturating_add(mapped_cold_bytes, conversation_cache_bytes),
                                  headroom_bytes);
    // Only skip the per-prefill ReadFile warm-up when the cold experts plus cache and headroom already fit.
    return avail_phys_bytes <= need;
}

}  // namespace strata::poly
