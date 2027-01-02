// src/poly/cpu_seq.hpp - rows of 4-bit experts times one activation row, a row after the other (AVX2).
//
// What holds the CPU's experts up is memory: a token's experts are in no cache, and a laptop's two channels of DDR5 give 38 GB/s.
// The four-row kernels read four rows at once, each a run of 1.3 KiB, and the prefetchers followed none of them: on a Ryzen 7
// 7435HS the NVFP4 one gave 15 GB/s with 12 threads, the one-row kernel 23, these 33 and a bare read of the same rows 35.
//
// A row's sum is ggml's but for the order of the float additions: the codes stay unsigned (a table's values plus 12, or 0-15),
// what that adds comes off as the activations' own sums, made once an activation row with its scales (prepare()), and NVFP4's low
// and high nibbles meet before the one conversion to float.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

struct CpuSeq {
    /// Bytes prepare() fills for a row of n values, a multiple of 64.
    size_t (*bytes)(int n) = nullptr;
    /// From a row of Q8_0 blocks (Q4_0, NVFP4) or Q8_K blocks (Q4_K, IQ4_XS); `to` is 32-byte aligned.
    void (*prepare)(int n, const void* act, void* to) = nullptr;
    /// out[i * step] = weight row i of nr (row_bytes apart) times the prepared row.
    void (*rows)(int n, int nr, const uint8_t* w, size_t row_bytes, const void* prepared, float* out, size_t step) = nullptr;
    explicit operator bool() const noexcept { return rows != nullptr; }
};

/// The kernels for a GGML type (Q4_0, NVFP4, Q4_K, IQ4_XS), or none: another type, no AVX2, a CPU with AVX-512, or not asked for (STRATA_POLY_CPU_SEQ=1).
CpuSeq cpu_seq(int type) noexcept;

}  // namespace strata::poly
