// Qwen4 DFlash2 kernels on Vulkan UMA.  Host math matches the SYCL translations.
#include "dflash2_kernels.hpp"
#include "uma.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strata::poly::df2k {
namespace {
using namespace strata::vk::uma;

constexpr int kHd = 128;
constexpr int kAttnChunk = 64;
constexpr int kMaxAttnChunks = 33;
constexpr int kTopBlocks = 64;
constexpr int kTopK = 16;
constexpr float kInf = std::numeric_limits<float>::infinity();

int f2i_rn(float x) { return int(std::nearbyint(x)); }

void quant_block_host(const float* v, int8_t* qs, float& d) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
    d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    for (int i = 0; i < 32; ++i) qs[i] = int8_t(f2i_rn(v[i] * inv));
}

void quant_row_planar(const float* x, int K, int col, int8_t* xq, float* xd) {
    const int nb = K / 32;
    for (int blk = 0; blk < nb; ++blk) {
        float d;
        quant_block_host(x + size_t(col) * size_t(K) + size_t(blk) * 32u, xq + size_t(col) * size_t(K) + size_t(blk) * 32u,
                         d);
        xd[size_t(col) * size_t(nb) + size_t(blk)] = d;
    }
}

float q4row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + size_t(i >> 5) * 18u;
    const float d = f16(u16(blk, 0));
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return float((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = uint32_t(counter & 0xffffffffull);
    uint32_t c1 = uint32_t(counter >> 32);
    uint32_t c2 = 0x44463251u;
    uint32_t c3 = 0u;
    uint32_t k0 = uint32_t(seed & 0xffffffffull);
    uint32_t k1 = uint32_t(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = uint64_t(c0) * 0xD2511F53ull;
        const uint64_t p1 = uint64_t(c2) * 0xCD9E8D57ull;
        const uint32_t lo0 = uint32_t(p0), hi0 = uint32_t(p0 >> 32);
        const uint32_t lo1 = uint32_t(p1), hi1 = uint32_t(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return float(c0 >> 8) * (1.0f / 16777216.0f);
}

const Seg& pick_seg(const Segs& segs, int row_g) {
    const Seg* sg = &segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = &segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = &segs.s[2];
    return *sg;
}

void q8_tile_at(const int8_t* qs, const uint16_t* dpl, int n_in, int row, int blk, const int8_t*& codes, float& d) {
    const int nb = n_in / 32;
    const int g = row / 8, r = row % 8, st = blk / 16, bi = blk % 16;
    d = f16(dpl[size_t(g) * 8u * size_t(nb) + size_t(st) * 128u + size_t(r) * 16u + size_t(bi)]);
    codes = qs + size_t(g) * 8u * size_t(n_in) + size_t(st) * 4096u + size_t(r) * 512u + size_t(bi) * 32u;
}

void q4_tile_unpack(const uint8_t* qs, const uint16_t* dpl, int n_in, int row, int blk, int* q, float& d) {
    const int nb = n_in / 32;
    const int g = row / 8, r = row % 8, st = blk / 16, bi = blk % 16;
    d = f16(dpl[size_t(g) * 8u * size_t(nb) + size_t(st) * 128u + size_t(r) * 16u + size_t(bi)]);
    const uint8_t* o = qs + size_t(g) * 8u * size_t(n_in / 2) + size_t(st) * 2048u + size_t(r) * 256u + size_t(bi) * 16u;
    for (int half = 0; half < 2; ++half) {
        const int base = half * 16;
        for (int w = 0; w < 2; ++w) {
            for (int p = 0; p < 4; ++p) {
                const uint8_t byte = o[half * 8 + w * 4 + p];
                q[base + w * 8 + p] = int(byte & 15u);
                q[base + w * 8 + 4 + p] = int(byte >> 4);
            }
        }
    }
}

void gemm_q8(const Segs& segs, const int8_t* xq, const float* xd, int n_in, int ncols) {
    const int nb = n_in / 32;
    for (int row_g = 0; row_g < segs.total_rows; ++row_g) {
        const Seg& sg = pick_seg(segs, row_g);
        const int row = row_g - sg.row0;
        for (int c = 0; c < ncols; ++c) {
            float acc = 0.0f;
            for (int blk = 0; blk < nb; ++blk) {
                const int8_t* codes;
                float dw;
                q8_tile_at(static_cast<const int8_t*>(sg.q), sg.d, n_in, row, blk, codes, dw);
                int isum = 0;
                const int8_t* xv = xq + size_t(c) * size_t(n_in) + size_t(blk) * 32u;
                for (int i = 0; i < 32; ++i) isum += int(codes[i]) * int(xv[i]);
                acc = std::fma(dw * xd[size_t(c) * size_t(nb) + size_t(blk)], float(isum), acc);
            }
            sg.y[size_t(c) * size_t(sg.n_out) + size_t(row)] = acc;
        }
    }
}

void gemm_q4(const Segs& segs, const int8_t* xq, const float* xd, int n_in, int ncols) {
    const int nb = n_in / 32;
    for (int row_g = 0; row_g < segs.total_rows; ++row_g) {
        const Seg& sg = pick_seg(segs, row_g);
        const int row = row_g - sg.row0;
        for (int c = 0; c < ncols; ++c) {
            float acc = 0.0f;
            for (int blk = 0; blk < nb; ++blk) {
                int q[32];
                float dw;
                q4_tile_unpack(static_cast<const uint8_t*>(sg.q), sg.d, n_in, row, blk, q, dw);
                int isum = 0, xsum = 0;
                const int8_t* xv = xq + size_t(c) * size_t(n_in) + size_t(blk) * 32u;
                for (int i = 0; i < 32; ++i) {
                    isum += q[i] * int(xv[i]);
                    xsum += int(xv[i]);
                }
                acc = std::fma(dw * xd[size_t(c) * size_t(nb) + size_t(blk)], float(isum - 8 * xsum), acc);
            }
            sg.y[size_t(c) * size_t(sg.n_out) + size_t(row)] = acc;
        }
    }
}

void top16_chunk(const float* row, int lo, int hi, float* cval, int32_t* cidx) {
    float lv[kTopK];
    int li[kTopK];
    for (int j = 0; j < kTopK; ++j) {
        lv[j] = -kInf;
        li[j] = 0x7fffffff;
    }
    for (int i = lo; i < hi; ++i) {
        float v = row[i];
        int id = i;
        if (!(v > lv[kTopK - 1])) continue;
        for (int j = 0; j < kTopK; ++j) {
            if (v > lv[j]) {
                const float tv = lv[j];
                const int ti = li[j];
                lv[j] = v;
                li[j] = id;
                v = tv;
                id = ti;
            }
        }
    }
    for (int j = 0; j < kTopK; ++j) {
        cval[j] = lv[j];
        cidx[j] = lv[j] == -kInf ? -1 : li[j];
    }
}
}  // namespace

void bf16_to_f32(unsigned, unsigned, void*, const uint16_t* src, float* dst, size_t n, float add) {
    sync();
    for (size_t i = 0; i < n; ++i) dst[i] = bf16(src[i]) + add;
}

void add_const_f32(unsigned, unsigned, void*, float* dst, size_t n, float add) {
    sync();
    for (size_t i = 0; i < n; ++i) dst[i] += add;
}

void bf16_to_q8_tile(unsigned, unsigned, void*, const uint16_t* src, int8_t* qs, uint16_t* dpl, int n_in,
                     int64_t n_blocks) {
    sync();
    const int nb = n_in / 32;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t row = b / nb;
        const int blk = int(b % nb);
        const int64_t g = row / 8;
        const int r = int(row % 8), st = blk / 16, bi = blk % 16;
        const uint16_t* s = src + b * 32;
        float v[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            v[i] = bf16(s[i]);
            amax = std::max(amax, std::fabs(v[i]));
        }
        const float d = amax / 127.0f;
        const float inv = d != 0.0f ? 1.0f / d : 0.0f;
        dpl[g * 8 * nb + st * 128 + r * 16 + bi] = f16_bits(d);
        int8_t* o = qs + g * 8 * n_in + st * 4096 + r * 512 + bi * 32;
        for (int i = 0; i < 32; ++i) {
            int q = f2i_rn(v[i] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            o[i] = int8_t(q);
        }
    }
}

void bf16_to_q4_tile(unsigned, unsigned, void*, const uint16_t* src, uint8_t* qs, uint16_t* dpl, int n_in,
                     int64_t n_blocks) {
    sync();
    const int nb = n_in / 32;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t row = b / nb;
        const int blk = int(b % nb);
        const int64_t g = row / 8;
        const int r = int(row % 8), st = blk / 16, bi = blk % 16;
        const uint16_t* s = src + b * 32;
        float v[32], amax = 0.0f, mx = 0.0f;
        for (int i = 0; i < 32; ++i) {
            v[i] = bf16(s[i]);
            const float a = std::fabs(v[i]);
            if (a > amax) {
                amax = a;
                mx = v[i];
            }
        }
        const float d = mx / -8.0f;
        const float inv = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t q[32];
        for (int i = 0; i < 32; ++i) {
            int qi = int(v[i] * inv + 8.5f);
            if (qi < 0) qi = 0;
            if (qi > 15) qi = 15;
            q[i] = uint8_t(qi);
        }
        dpl[g * 8 * nb + st * 128 + r * 16 + bi] = f16_bits(d);
        uint8_t* o = qs + g * 8 * (n_in / 2) + st * 2048 + r * 256 + bi * 16;
        for (int half = 0; half < 2; ++half) {
            const int base = half * 16;
            for (int w = 0; w < 2; ++w) {
                for (int p = 0; p < 4; ++p) {
                    o[half * 8 + w * 4 + p] = uint8_t(q[base + w * 8 + p] | (q[base + w * 8 + 4 + p] << 4));
                }
            }
        }
    }
}

void bf16_to_q4_rows(unsigned, unsigned, void*, const uint16_t* src, uint8_t* dst, int64_t n_blocks) {
    sync();
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint16_t* s = src + b * 32;
        float v[32], amax = 0.0f, mx = 0.0f;
        for (int i = 0; i < 32; ++i) {
            v[i] = bf16(s[i]);
            const float a = std::fabs(v[i]);
            if (a > amax) {
                amax = a;
                mx = v[i];
            }
        }
        const float d = mx / -8.0f;
        const float inv = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* out = dst + b * 18;
        const uint16_t d_bits = f16_bits(d);
        out[0] = uint8_t(d_bits & 0xffu);
        out[1] = uint8_t(d_bits >> 8);
        for (int i = 0; i < 16; ++i) {
            int q0 = int(v[i] * inv + 8.5f);
            int q1 = int(v[i + 16] * inv + 8.5f);
            q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            out[2 + i] = uint8_t(q0 | (q1 << 4));
        }
    }
}

void gather_rows(unsigned, unsigned, void*, const uint8_t* src, int64_t row_bytes, const int32_t* idx, int64_t n_rows,
                 uint8_t* dst) {
    sync();
    for (int64_t r = 0; r < n_rows; ++r)
        std::memcpy(dst + r * row_bytes, src + int64_t(idx[r]) * row_bytes, size_t(row_bytes));
}

void embed_gather(unsigned, unsigned gy, unsigned, void*, const uint8_t* tok_embd, uint32_t tok_type, int64_t n_vocab,
                  const int32_t* tokens, int n_embd, float* out) {
    sync();
    const int rows = int(gy);
    for (int r = 0; r < rows; ++r) {
        int64_t tok = tokens[r];
        if (tok < 0 || tok >= n_vocab) tok = 0;
        const size_t rb = tok_type == 0u ? size_t(n_embd) * 4u : row_bytes(int(tok_type), n_embd);
        const uint8_t* row = tok_embd + size_t(tok) * rb;
        for (int i = 0; i < n_embd; ++i) out[size_t(r) * size_t(n_embd) + size_t(i)] = dequant_at(row, int(tok_type), n_embd, i);
    }
}

void host_embed_fill(unsigned, unsigned, void*, const float* anchor_emb, const float* mask_emb, float* out, int n_embd,
                     int rows) {
    sync();
    for (int i = 0; i < n_embd; ++i) {
        out[i] = anchor_emb[i];
        for (int r = 1; r < rows; ++r) out[size_t(r) * size_t(n_embd) + size_t(i)] = mask_emb[i];
    }
}

void copy_i32(unsigned, unsigned, void*, int32_t* dst, const int32_t* src, int n) {
    sync();
    for (int i = 0; i < n; ++i) dst[i] = src[i];
}

void iota_pos(unsigned, unsigned, void*, int32_t* pos, int32_t pos0, int rows) {
    sync();
    for (int i = 0; i < rows; ++i) pos[i] = pos0 + i;
}

void tap_hc_mean(unsigned, unsigned gy, unsigned, void*, const float* R, float* out, int64_t out_stride, int n, int hc) {
    sync();
    const int rows = int(gy);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < n; ++i) {
            float s = 0.0f;
            for (int c = 0; c < hc; ++c) s += R[(size_t(r) * size_t(hc) + size_t(c)) * size_t(n) + size_t(i)];
            out[size_t(r) * size_t(out_stride) + size_t(i)] = s / float(hc);
        }
    }
}

void tap_copy_rows(unsigned, unsigned gy, unsigned, void*, const float* src, int64_t src_stride, float* out,
                   int64_t out_stride, int n) {
    sync();
    const int rows = int(gy);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < n; ++i) out[size_t(r) * size_t(out_stride) + size_t(i)] = src[size_t(r) * size_t(src_stride) + size_t(i)];
}

void quant_rows(unsigned, unsigned gy, unsigned, void*, const float* x, int K, int8_t* xq, float* xd) {
    sync();
    for (int col = 0; col < int(gy); ++col) quant_row_planar(x, K, col, xq, xd);
}

void rms_quant(unsigned gx, unsigned, void*, const float* h, const float* gamma, float* xn, int N, float eps, int8_t* xq,
               float* xd) {
    sync();
    for (int col = 0; col < int(gx); ++col) {
        const float* src = h + size_t(col) * size_t(N);
        float ss = 0.0f;
        for (int i = 0; i < N; ++i) ss += src[i] * src[i];
        const float scale = 1.0f / std::sqrt(ss / float(N) + eps);
        std::vector<float> y(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) y[size_t(i)] = src[i] * scale * gamma[i];
        if (xn) std::memcpy(xn + size_t(col) * size_t(N), y.data(), size_t(N) * sizeof(float));
        if (xq) quant_row_planar(y.data(), N, 0, xq + size_t(col) * size_t(N), xd + size_t(col) * size_t(N / 32));
    }
}

void conv_quant(unsigned, unsigned gy, unsigned, void*, const float* x, const float* dyn, int dyn_stride, const float* base,
                int H, int group, float* xc, int8_t* xq, float* xd) {
    sync();
    const int groups = H / group;
    for (int b = 0; b < int(gy); ++b) {
        std::vector<float> y(static_cast<size_t>(H));
        for (int c = 0; c < H; ++c) {
            float acc = 0.0f;
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const float k = base[o * H + c] + dyn[size_t(b) * size_t(dyn_stride) + size_t(o) * size_t(groups) + size_t(c / group)];
                acc = std::fma(k, x[size_t(b - o) * size_t(H) + size_t(c)], acc);
            }
            y[size_t(c)] = acc;
        }
        if (xc) std::memcpy(xc + size_t(b) * size_t(H), y.data(), size_t(H) * sizeof(float));
        if (xq) quant_row_planar(y.data(), H, 0, xq + size_t(b) * size_t(H), xd + size_t(b) * size_t(H / 32));
    }
}

void conv_rms_quant(unsigned gx, unsigned, void*, const float* x, const float* dyn, int dyn_stride, const float* base,
                    float* h, const float* gamma, float* xn, int H, int group, float eps, int8_t* xq, float* xd) {
    sync();
    const int groups = H / group;
    for (int b = 0; b < int(gx); ++b) {
        std::vector<float> v(static_cast<size_t>(H));
        float ss = 0.0f;
        for (int c = 0; c < H; ++c) {
            float acc = 0.0f;
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const float k = base[o * H + c] + dyn[size_t(b) * size_t(dyn_stride) + size_t(o) * size_t(groups) + size_t(c / group)];
                acc = std::fma(k, x[size_t(b - o) * size_t(H) + size_t(c)], acc);
            }
            v[size_t(c)] = h[size_t(b) * size_t(H) + size_t(c)] + acc;
            h[size_t(b) * size_t(H) + size_t(c)] = v[size_t(c)];
            ss += v[size_t(c)] * v[size_t(c)];
        }
        const float scale = 1.0f / std::sqrt(ss / float(H) + eps);
        std::vector<float> y(static_cast<size_t>(H));
        for (int c = 0; c < H; ++c) y[size_t(c)] = v[size_t(c)] * scale * gamma[c];
        if (xn) std::memcpy(xn + size_t(b) * size_t(H), y.data(), size_t(H) * sizeof(float));
        if (xq) quant_row_planar(y.data(), H, 0, xq + size_t(b) * size_t(H), xd + size_t(b) * size_t(H / 32));
    }
}

void swiglu_quant(unsigned, unsigned gy, unsigned, void*, const float* gate, const float* up, int I, float* out,
                  int8_t* xq, float* xd) {
    sync();
    for (int b = 0; b < int(gy); ++b) {
        std::vector<float> y(static_cast<size_t>(I));
        for (int i = 0; i < I; ++i) {
            const float g = gate[size_t(b) * size_t(I) + size_t(i)];
            y[size_t(i)] = g / (1.0f + std::exp(-g)) * up[size_t(b) * size_t(I) + size_t(i)];
        }
        if (out) std::memcpy(out + size_t(b) * size_t(I), y.data(), size_t(I) * sizeof(float));
        if (xq) quant_row_planar(y.data(), I, 0, xq + size_t(b) * size_t(I), xd + size_t(b) * size_t(I / 32));
    }
}

void rope_inv(unsigned, unsigned, void*, double theta, double* inv) {
    sync();
    for (int i = 0; i < 64; ++i) inv[i] = std::pow(theta, -double(2 * i) / double(kHd));
}

void rope_table_inv(unsigned gx, unsigned, void*, const int32_t* pos, int rows, const double* inv_tab, float* table) {
    sync();
    const int n = std::min(int(gx), rows);
    const double two_pi = 6.283185307179586476925286766559;
    for (int r = 0; r < n; ++r) {
        for (int i = 0; i < 64; ++i) {
            double ang = double(pos[r]) * inv_tab[i];
            ang -= two_pi * std::nearbyint(ang / two_pi);
            const float a = float(ang);
            table[(r * 2 + 0) * 64 + i] = std::cos(a);
            table[(r * 2 + 1) * 64 + i] = std::sin(a);
        }
    }
}

void norm_rope_one(const float* in, const float* gamma, const float* table, float* out, int r, float eps) {
    float ss = 0.0f;
    for (int d = 0; d < kHd; ++d) ss += in[d] * in[d];
    const float scale = 1.0f / std::sqrt(ss / float(kHd) + eps);
    float y[kHd];
    for (int d = 0; d < kHd; ++d) y[d] = in[d] * scale * gamma[d];
    for (int d = 0; d < kHd; ++d) {
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
        out[d] = d < 64 ? y[d] * c - y[d + 64] * sn : y[d] * c + y[d - 64] * sn;
    }
}

void norm_rope_qk(unsigned gx, unsigned gy, unsigned, void*, const float* q, const float* k, const float* gq,
                  const float* gk, const float* table, float* qo, float* ko, int q_heads, int k_heads, float eps) {
    sync();
    for (int r = 0; r < int(gx); ++r) {
        for (int hh = 0; hh < int(gy); ++hh) {
            const bool isq = hh < q_heads;
            const int h = isq ? hh : hh - q_heads;
            const int heads = isq ? q_heads : k_heads;
            const float* in = (isq ? q : k) + (size_t(r) * size_t(heads) + size_t(h)) * size_t(kHd);
            float* out = (isq ? qo : ko) + (size_t(r) * size_t(heads) + size_t(h)) * size_t(kHd);
            norm_rope_one(in, isq ? gq : gk, table, out, r, eps);
        }
    }
}

void kv_ring(unsigned gx, unsigned gy, unsigned, void*, const float* kin, const float* vin, const float* gk,
             const int32_t* pos, const float* table, float* kring, float* vring, int slots, int heads, float eps,
             int64_t* tag, const int32_t* epoch_ptr) {
    sync();
    for (int r = 0; r < int(gx); ++r) {
        for (int h = 0; h < int(gy); ++h) {
            const float* in = kin + (size_t(r) * size_t(heads) + size_t(h)) * size_t(kHd);
            float rotated[kHd];
            norm_rope_one(in, gk, table, rotated, r, eps);
            const int slot = pos[r] % slots;
            const size_t at = (size_t(h) * size_t(slots) + size_t(slot)) * size_t(kHd);
            for (int d = 0; d < kHd; ++d) {
                kring[at + size_t(d)] = rotated[d];
                vring[at + size_t(d)] = vin[(size_t(r) * size_t(heads) + size_t(h)) * size_t(kHd) + size_t(d)];
            }
            if (tag && h == 0) tag[slot] = (int64_t(*epoch_ptr) << 32) | int64_t(pos[r]);
        }
    }
}

void attn_part_f32(unsigned gx, unsigned gy, unsigned, void*, const float* q, const float* kring, const float* vring,
                   const float* kblk, const float* vblk, const int32_t* anchor_pos, int ring_slots, int window,
                   int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal, float* part, const int64_t* tag,
                   const int32_t* epoch_ptr) {
    sync();
    const int n_tiles = int(gx);
    const int gqa = q_tiles * 4;
    const int s = *anchor_pos;
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + n_blk;
    const int64_t ep = tag ? (int64_t(*epoch_ptr) << 32) : 0;
    const float scale = 1.0f / std::sqrt(float(kHd));
    for (int chunk = 0; chunk < int(gy); ++chunk) {
        const int k_begin = chunk * kAttnChunk;
        if (k_begin >= nkeys) continue;
        const int k_end = std::min(k_begin + kAttnChunk, nkeys);
        for (int tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
            const int kvh = tile_idx / q_tiles;
            const int qt = tile_idx % q_tiles;
            for (int qi = 0; qi < 32; ++qi) {
                float* p = part + ((size_t(chunk) * size_t(n_tiles) + size_t(tile_idx)) * 32u + size_t(qi)) * 130u;
                const int row = qi >> 2, g = qt * 4 + (qi & 3);
                float m = -kInf, l = 0.0f, O[kHd];
                for (int d = 0; d < kHd; ++d) O[d] = 0.0f;
                if (row < n_blk) {
                    const float* qr = q + (size_t(row) * size_t(n_heads) + size_t(kvh * gqa + g)) * size_t(kHd);
                    for (int k = k_begin; k < k_end; ++k) {
                        bool ok = k < nkeys;
                        const float* kh = nullptr;
                        const float* vh = nullptr;
                        float ktmp[kHd], vtmp[kHd];
                        if (k < nctx) {
                            const int slot = (lo + k) % ring_slots;
                            ok = ok && (window <= 0 || (lo + k) > (s + row - window));
                            if (tag) ok = ok && tag[slot] == (ep | int64_t(lo + k));
                            kh = kring + (size_t(kvh) * size_t(ring_slots) + size_t(slot)) * size_t(kHd);
                            vh = vring + (size_t(kvh) * size_t(ring_slots) + size_t(slot)) * size_t(kHd);
                        } else if (k < nkeys) {
                            if (is_causal) ok = ok && (k - nctx) <= row;
                            kh = kblk + (size_t(k - nctx) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
                            vh = vblk + (size_t(k - nctx) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
                        }
                        (void) ktmp;
                        (void) vtmp;
                        if (!ok || !kh) continue;
                        float dot = 0.0f;
                        for (int d = 0; d < kHd; ++d) dot += qr[d] * scale * kh[d];
                        const float mn = std::max(m, dot);
                        const float corr = m == -kInf ? 0.0f : std::exp(m - mn);
                        const float w = std::exp(dot - mn);
                        l = l * corr + w;
                        for (int d = 0; d < kHd; ++d) O[d] = O[d] * corr + w * vh[d];
                        m = mn;
                    }
                }
                p[0] = m;
                p[1] = l;
                for (int d = 0; d < kHd; ++d) p[2 + d] = O[d];
            }
        }
    }
}

void attn_part_xmx(bool, unsigned, unsigned, void*, const float*, const void*, const void*, const float*, const float*,
                   const int32_t*, int, int, int, int, int, int, int, float*, const int64_t*, const int32_t*, int) {
    throw std::runtime_error("dflash2 vulkan: XMX attention is off");
}

void kv_ring_bf16(unsigned gx, unsigned gy, unsigned, void*, const float* kin, const float* vin, const float* gk,
                  const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int heads,
                  float eps, int64_t* tag, const int32_t* epoch_ptr) {
    sync();
    for (int r = 0; r < int(gx); ++r) {
        for (int h = 0; h < int(gy); ++h) {
            const float* in = kin + (size_t(r) * size_t(heads) + size_t(h)) * size_t(kHd);
            float rotated[kHd];
            norm_rope_one(in, gk, table, rotated, r, eps);
            const int slot = pos[r] % slots;
            const size_t at = (size_t(h) * size_t(slots) + size_t(slot)) * size_t(kHd);
            for (int d = 0; d < kHd; ++d) {
                kring[at + size_t(d)] = bf16_bits(rotated[d]);
                vring[at + size_t(d)] = bf16_bits(vin[(size_t(r) * size_t(heads) + size_t(h)) * size_t(kHd) + size_t(d)]);
            }
            if (tag && h == 0) tag[slot] = (int64_t(*epoch_ptr) << 32) | int64_t(pos[r]);
        }
    }
}

bool xmx_bf16(void*) { return false; }

void attn_merge(unsigned gx, unsigned, void*, const float* part, const int32_t* anchor_pos, int window, int n_heads,
                int n_kv, int q_tiles, int n_blk, float* ao_out, int8_t* xq, float* xd) {
    sync();
    const int gqa = q_tiles * 4;
    const int n_tiles = n_kv * q_tiles;
    const int s = *anchor_pos;
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + n_blk;
    int active_chunks = (nkeys + kAttnChunk - 1) / kAttnChunk;
    if (active_chunks < 1) active_chunks = 1;
    if (active_chunks > kMaxAttnChunks) active_chunks = kMaxAttnChunks;
    std::vector<float> ao(size_t(n_blk) * size_t(n_heads) * size_t(kHd), 0.0f);
    for (unsigned a = 0; a < gx; ++a) {
        const int tile_idx = int(a >> 5), qi = int(a & 31);
        const int kvh = tile_idx / q_tiles, qt = tile_idx % q_tiles;
        const int row = qi >> 2, g = qt * 4 + (qi & 3);
        if (row >= n_blk) continue;
        float M = -kInf;
        for (int c = 0; c < active_chunks; ++c)
            M = std::max(M, part[((size_t(c) * size_t(n_tiles) + size_t(tile_idx)) * 32u + size_t(qi)) * 130u]);
        float L = 0.0f;
        float o[kHd];
        for (int d = 0; d < kHd; ++d) o[d] = 0.0f;
        for (int c = 0; c < active_chunks; ++c) {
            const float* p = part + ((size_t(c) * size_t(n_tiles) + size_t(tile_idx)) * 32u + size_t(qi)) * 130u;
            const float mc = p[0];
            const float w = mc == -kInf ? 0.0f : std::exp(mc - M);
            L += p[1] * w;
            for (int d = 0; d < kHd; ++d) o[d] = std::fma(p[2 + d], w, o[d]);
        }
        const int qh = kvh * gqa + g;
        for (int d = 0; d < kHd; ++d) {
            const float val = L > 0.0f ? o[d] / L : 0.0f;
            ao[(size_t(row) * size_t(n_heads) + size_t(qh)) * size_t(kHd) + size_t(d)] = val;
            if (ao_out) ao_out[(size_t(row) * size_t(n_heads) + size_t(qh)) * size_t(kHd) + size_t(d)] = val;
        }
    }
    if (xq) {
        for (int row = 0; row < n_blk; ++row)
            quant_row_planar(ao.data() + size_t(row) * size_t(n_heads) * size_t(kHd), n_heads * kHd, 0,
                             xq + size_t(row) * size_t(n_heads) * size_t(kHd),
                             xd + size_t(row) * size_t(n_heads * kHd / 32));
    }
}

void gemm8_rows(int, int, int, unsigned, void*, const Segs& segs, const int8_t* xq, const float* xd, int n_in, int ncols) {
    sync();
    gemm_q8(segs, xq, xd, n_in, ncols);
}

void gemm4_rows(int, int, int, unsigned, void*, const Segs& segs, const int8_t* xq, const float* xd, int n_in, int ncols) {
    sync();
    gemm_q4(segs, xq, xd, n_in, ncols);
}

void gemm_bf16_f32(int, int, unsigned, void*, const Segs& segs, const float* x, int n_in, int ncols) {
    sync();
    for (int row_g = 0; row_g < segs.total_rows; ++row_g) {
        const Seg& sg = pick_seg(segs, row_g);
        const int row = row_g - sg.row0;
        const uint16_t* wr = static_cast<const uint16_t*>(sg.q) + size_t(row) * size_t(n_in);
        for (int c = 0; c < ncols; ++c) {
            float acc = 0.0f;
            const float* xr = x + size_t(c) * size_t(n_in);
            for (int i = 0; i < n_in; ++i) acc = std::fma(bf16(wr[i]), xr[i], acc);
            sg.y[size_t(c) * size_t(sg.n_out) + size_t(row)] = acc;
        }
    }
}

void gemm_xmx(bool, bool, unsigned, unsigned, void*, const Segs&, const int8_t*, const float*, int, int) {
    throw std::runtime_error("dflash2 vulkan: XMX gemm is off");
}

bool xmx_s8(void*) { return false; }

void topk_part(unsigned gx, unsigned gy, unsigned, void*, const float* logits, int n, float* cval, int32_t* cidx) {
    sync();
    const int rows = int(gx);
    const int blocks = int(gy);
    const int cs = (n + kTopBlocks - 1) / kTopBlocks;
    for (int row = 0; row < rows; ++row) {
        for (int blk = 0; blk < blocks; ++blk) {
            const int c0 = blk * cs, c1 = std::min(c0 + cs, n);
            const size_t o = (size_t(row) * size_t(kTopBlocks) + size_t(blk)) * size_t(kTopK);
            top16_chunk(logits + size_t(row) * size_t(n), c0, c1, cval + o, cidx + o);
        }
    }
}

void topk_merge(unsigned gx, unsigned, void*, const float* cval, const int32_t* cidx, const int32_t* idx_map, int n_blocks,
                float* val, int32_t* tok) {
    sync();
    const int nc = n_blocks * kTopK;
    for (int row = 0; row < int(gx); ++row) {
        std::vector<int32_t> si(cidx + size_t(row) * size_t(nc), cidx + size_t(row + 1) * size_t(nc));
        std::vector<float> sv(cval + size_t(row) * size_t(nc), cval + size_t(row + 1) * size_t(nc));
        for (int k = 0; k < kTopK; ++k) {
            float bv = -kInf;
            int bi = 0x7fffffff, bp = -1;
            for (int i = 0; i < nc; ++i) {
                if (si[size_t(i)] < 0) continue;
                if (sv[size_t(i)] > bv || (sv[size_t(i)] == bv && si[size_t(i)] < bi)) {
                    bv = sv[size_t(i)];
                    bi = si[size_t(i)];
                    bp = i;
                }
            }
            if (bp >= 0) si[size_t(bp)] = -1;
            val[row * kTopK + k] = bv;
            tok[row * kTopK + k] = bp >= 0 ? (idx_map ? idx_map[bi] : bi) : 0;
        }
    }
}

void select(bool q4, unsigned, unsigned, void*, const float* hp, const float* unary, const int32_t* tok,
            const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows, int64_t vocab_size, float out_mult,
            float softcap, const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, const int32_t* draw_meta,
            int32_t* out_q_ids, float* out_q_p) {
    sync();
    int prev = *anchor_tok;
    if (prev < 0 || int64_t(prev) >= vocab_size) prev = 0;
    std::vector<float> vp(static_cast<size_t>(rank));
    for (int i = 0; i < rows; ++i) {
        if (q4) {
            const uint8_t* prow = reinterpret_cast<const uint8_t*>(pred_cb) + size_t(prev) * size_t(rank / 32 * 18);
            for (int t = 0; t < rank; ++t) vp[size_t(t)] = q4row_at(prow, t) * hp[size_t(i) * size_t(rank) + size_t(t)];
        } else {
            for (int t = 0; t < rank; ++t)
                vp[size_t(t)] = bf16(pred_cb[size_t(prev) * size_t(rank) + size_t(t)]) * hp[size_t(i) * size_t(rank) + size_t(t)];
        }
        float sc[kTopK];
        for (int j = 0; j < kTopK; ++j) {
            const int t = tok[i * kTopK + j];
            const bool valid = t >= 0 && int64_t(t) < vocab_size;
            float acc = 0.0f;
            if (valid) {
                if (q4) {
                    const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + size_t(t) * size_t(rank / 32 * 18);
                    for (int e = 0; e < rank; ++e) acc = std::fma(q4row_at(row, e), vp[size_t(e)], acc);
                } else {
                    for (int e = 0; e < rank; ++e)
                        acc = std::fma(bf16(succ_cb[size_t(t) * size_t(rank) + size_t(e)]), vp[size_t(e)], acc);
                }
            }
            float s = valid ? (unary[i * kTopK + j] * out_mult + acc) : -kInf;
            if (valid && softcap > 0.0f) s = softcap * std::tanh(s / softcap);
            sc[j] = s;
        }
        int bj = 0;
        float bv = sc[0];
        for (int j = 1; j < kTopK; ++j) {
            if (sc[j] > bv || (sc[j] == bv && tok[i * kTopK + j] < tok[i * kTopK + bj])) {
                bv = sc[j];
                bj = j;
            }
        }
        float z = 0.0f;
        for (int j = 0; j < kTopK; ++j) z += sc[j] == -kInf ? 0.0f : std::exp(sc[j] - bv);
        const float draw_temp = draw_meta ? *reinterpret_cast<const float*>(draw_meta) : 0.0f;
        int pick = bj;
        if (draw_temp > 0.0f) {
            const uint64_t seed = uint64_t(uint32_t(draw_meta[1])) | (uint64_t(uint32_t(draw_meta[2])) << 32);
            const uint64_t counter = uint64_t(uint32_t(draw_meta[3])) | (uint64_t(uint32_t(draw_meta[4])) << 32);
            const float inv_t = 1.0f / draw_temp;
            float qw[kTopK], zt = 0.0f;
            for (int j = 0; j < kTopK; ++j) {
                const float e = sc[j] == -kInf ? 0.0f : (sc[j] == bv ? 1.0f : std::exp((sc[j] - bv) * inv_t));
                qw[j] = e;
                zt += e;
            }
            if (zt > 0.0f) {
                const float inv_zt = 1.0f / zt;
                const float u = philox_uniform(seed, counter + uint64_t(i));
                float cum = 0.0f;
                int chosen = -1, last_pos = bj;
                for (int j = 0; j < kTopK; ++j) {
                    const float pj = qw[j] * inv_zt;
                    if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                    if (out_q_p) out_q_p[i * kTopK + j] = pj;
                    if (pj > 0.0f) {
                        last_pos = j;
                        cum += pj;
                        if (chosen < 0 && u < cum) chosen = j;
                    }
                }
                pick = chosen >= 0 ? chosen : last_pos;
            } else {
                for (int j = 0; j < kTopK; ++j) {
                    if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                    if (out_q_p) out_q_p[i * kTopK + j] = j == bj ? 1.0f : 0.0f;
                }
            }
        }
        out_tok[i] = tok[i * kTopK + pick];
        out_prob[i] = z > 0.0f ? 1.0f / z : 0.0f;
        prev = (out_tok[i] >= 0 && int64_t(out_tok[i]) < vocab_size) ? out_tok[i] : 0;
    }
}

}  // namespace strata::poly::df2k
