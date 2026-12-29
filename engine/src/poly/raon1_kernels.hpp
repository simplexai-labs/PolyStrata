// src/poly/raon1_kernels.hpp - the kernels only Raon-1's layers use (raon1.cpp).  CUDA.
//
// The reference for the math is KRAFTON's llama.cpp fork (branch raon-1-mini, src/models/raon1.cpp).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// The mHC read ahead of a block (the four residual streams r, hc * n_embd floats a token).  mix gets the 17 mixes
/// fn . r and the flat sum of squares (18 floats a token).  From them: pre = sigmoid(m * rs * scale[0] + base),
/// post = magnitude * sigmoid(m * rs * scale[1] + base), and the stream combination comb = I + sigmoid(scale[3]) *
/// (phi - I), phi the doubly stochastic matrix of the 9 Helmert coordinates (m * rs * scale[2] + base) on the
/// chart around 0.5 * I + 0.5 / hc.  rs = 1 / sqrt(mean(r^2) + hc_eps).  hcw gets post (4) and comb (16, dst + 4 *
/// src) as hc_post() reads them; cur = sum_h pre[h] * r[h].
void raon_hc_pre(const float* r, const float* fn, const float* scale, const float* base, float* mix, float* hcw,
                 float* cur, int n_embd, int rows, float hc_eps, float magnitude, void* stream);

/// RDA's write gate folded into V: v *= exp(softplus(-beta) - softplus(-(beta + delta))), per head, for `rows` rows
/// of n_head * head_dim values `stride` floats apart.  beta and delta: n_head values a row.
void rda_scale_v(float* v, size_t stride, const float* beta, const float* delta, int head_dim, int n_head, int rows,
                 void* stream);

/// The MLA query's no-RoPE part of every head (q: n_head * dim_k a row, the first nope of each) into qn (nope a
/// head, packed), for the key projection's absorption.
void mla_q_nope(const float* q, float* qn, int nope, int dim_k, int n_head, int rows, void* stream);
/// The absorbed query: qf (n_head * (rank + extra) a row) = the head's qabs (rank) then its q[nope:dim_k] (extra).
void mla_q_full(const float* qabs, const float* q, float* qf, int rank, int nope, int dim_k, int n_head, int rows,
                void* stream);
/// A cache row from kv_a's output (rank + extra a row): rms_norm(the first rank) * w, then the extra values as they
/// are (no rotation), as fp16 from row `pos` of the cache (rank + extra halves a row).
void mla_store(const float* kv, const float* w, uint16_t* cache, int rank, int extra, int64_t pos, int rows, float eps,
               void* stream);

/// The bytes mla_attend() needs beside its output for queries of n_head heads of `dim` values, holding `score_floats`
/// scores at once.
size_t mla_work_bytes(int n_head, int dim, int rows, size_t score_floats);
/// Causal attention of the n tokens from position pos over the cache rows 0 to pos + n - 1, the absorbed MLA way:
/// one key head of `dim` (= rank + extra) values that is also the value (its first rank values).  q: n_head * dim
/// floats a token; out: n_head * rank floats a token.  work: mla_work_bytes() bytes; score_floats is what its
/// scores may take (a chunk of tokens takes their heads times their keys).  blas: blas_create()'s handle.
void mla_attend(void* blas, const float* q, const uint16_t* cache, int64_t pos, int n, float* out, int rank, int dim,
                int n_head, float scale, void* work, size_t score_floats, void* stream);

/// SiTU over separate gate and up rows: out = beta * tanh(g / beta) * sigmoid(g) * lb * tanh(u / lb), n values.
void raon_situ(const float* gate, const float* up, float* out, size_t n, float beta, float lb, void* stream);
/// y[i] *= sigmoid(g[i]) for n values (the MLA heads' output gate).
void mul_sigmoid(const float* g, float* y, size_t n, void* stream);
/// y[r][i] += alpha * v[i] for `rows` rows of n values (the reasoning-effort steering vector).
void add_scaled_rows(const float* v, float alpha, float* y, int n, int rows, void* stream);

}  // namespace strata::poly
