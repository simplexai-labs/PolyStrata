// Host parity for Vulkan rms, gemv, quantize and Q8_0 MMVQ on the 140T.
#include "uma.hpp"

#include "poly/mmq.hpp"
#include "poly/qwen4_kernels.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static int g_fail = 0;

static void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_fail;
    }
}

static bool close(float a, float b, float tol) { return std::fabs(a - b) <= tol * (1.0f + std::fabs(b)); }

static float f16_round(float x) {
    if (x > 65504.0f) x = 65504.0f;
    if (x < -65504.0f) x = -65504.0f;
    return strata::vk::uma::f16(strata::vk::uma::f16_bits(x));
}

static float mmq_w(float w) { return f16_round(w); }

int main() {
    using namespace strata::gpu;
    using namespace strata::vk::uma;
    if (set_device(0) != kSuccess) {
        std::fprintf(stderr, "FAIL set_device\n");
        return 1;
    }

    {
        const int n = 64, rows = 3;
        std::vector<float> hx(static_cast<size_t>(n * rows)), hw(static_cast<size_t>(n)), hy(static_cast<size_t>(n * rows)),
            ref(static_cast<size_t>(n * rows));
        for (int i = 0; i < n * rows; ++i) hx[size_t(i)] = 0.01f * float((i % 17) - 8);
        for (int i = 0; i < n; ++i) hw[size_t(i)] = 0.5f + 0.01f * float(i);
        for (int r = 0; r < rows; ++r) {
            const float inv = rms_inv(hx.data() + r * n, n, 1e-5f);
            for (int i = 0; i < n; ++i) ref[size_t(r * n + i)] = hx[size_t(r * n + i)] * inv * hw[size_t(i)];
        }
        float *dx = nullptr, *dw = nullptr, *dy = nullptr;
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dw, hw.size() * 4);
        malloc_device(&dy, hy.size() * 4);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        memcpy_sync(dw, hw.data(), hw.size() * 4, kHostToDevice);
        strata::poly::rms_norm(dx, dw, dy, n, rows, 1e-5f, nullptr, 0);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = true;
        for (size_t i = 0; i < hy.size(); ++i) ok = ok && close(hy[i], ref[i], 2e-4f);
        expect(ok, "rms_norm");
        free_device(dx);
        free_device(dw);
        free_device(dy);
    }

    {
        const int n_in = 32, n_out = 8;
        std::vector<float> hw(static_cast<size_t>(n_in * n_out)), hx(static_cast<size_t>(n_in)), hy(static_cast<size_t>(n_out)),
            ref(static_cast<size_t>(n_out));
        for (int i = 0; i < n_in * n_out; ++i) hw[size_t(i)] = 0.02f * float((i % 13) - 6);
        for (int i = 0; i < n_in; ++i) hx[size_t(i)] = 0.03f * float((i % 9) - 4);
        gemv_typed(0, hw.data(), hx.data(), ref.data(), n_in, n_out, n_out, 1);
        float *dw = nullptr, *dx = nullptr, *dy = nullptr;
        malloc_device(&dw, hw.size() * 4);
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dy, hy.size() * 4);
        memcpy_sync(dw, hw.data(), hw.size() * 4, kHostToDevice);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::poly::gemv_f32(dw, dx, dy, n_in, n_out, n_out, 1, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = true;
        for (int i = 0; i < n_out; ++i) ok = ok && close(hy[size_t(i)], ref[size_t(i)], 2e-4f);
        expect(ok, "gemv_f32");
        free_device(dw);
        free_device(dx);
        free_device(dy);
    }

    {
        const int n = 64;
        std::vector<float> hx(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) hx[size_t(i)] = 0.05f * float((i % 11) - 5);
        std::vector<uint8_t> ref(size_t(n / 32) * 36), got(ref.size());
        quantize_q8_1_row(hx.data(), ref.data(), n);
        float* dx = nullptr;
        void* dq = nullptr;
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dq, ref.size());
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::kernels::native_quantize_q8_1(dx, dq, n, 1, nullptr);
        memcpy_sync(got.data(), dq, got.size(), kDeviceToHost);
        expect(got == ref, "quantize_q8_1");
        free_device(dx);
        free_device(dq);
    }

    {
        const int n = 2048, rows = 32;
        std::vector<float> hx(static_cast<size_t>(n * rows));
        for (int i = 0; i < n * rows; ++i) hx[size_t(i)] = 0.03f * float((i % 19) - 9) + 0.001f * float(i / n);
        std::vector<uint8_t> ref(size_t(rows) * size_t(n / 32) * 36), got(ref.size()), one(size_t(n / 32) * 36);
        for (int r = 0; r < rows; ++r) quantize_q8_1_row(hx.data() + r * n, ref.data() + size_t(r) * size_t(n / 32) * 36, n);
        float* dx = nullptr;
        void* dq = nullptr;
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dq, ref.size());
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::kernels::native_quantize_q8_1(dx, dq, n, rows, nullptr);
        memcpy_sync(got.data(), dq, got.size(), kDeviceToHost);
        std::vector<uint8_t> last32(got.end() - ptrdiff_t(one.size()), got.end());
        bool rows_eq_n1 = true;
        const size_t rb = size_t(n / 32) * 36;
        for (int r = 0; r < rows; ++r) {
            strata::kernels::native_quantize_q8_1(dx + r * n, dq, n, 1, nullptr);
            memcpy_sync(one.data(), dq, one.size(), kDeviceToHost);
            if (one != std::vector<uint8_t>(got.begin() + ptrdiff_t(size_t(r) * rb),
                                            got.begin() + ptrdiff_t(size_t(r + 1) * rb)))
                rows_eq_n1 = false;
        }
        expect(rows_eq_n1, "quantize_q8_1_rows32");
        strata::kernels::native_quantize_q8_1(dx + (rows - 1) * n, dq, n, 1, nullptr);
        memcpy_sync(one.data(), dq, one.size(), kDeviceToHost);
        expect(last32 == one, "quantize_q8_1_rows32_last_eq_n1");
        free_device(dx);
        free_device(dq);
    }

    {
        const int n_in = 32, n_out = 4;
        std::vector<uint8_t> W(static_cast<size_t>(n_out) * 34);
        for (int o = 0; o < n_out; ++o) {
            uint8_t* b = W.data() + o * 34;
            const uint16_t d = f16_bits(0.05f);
            std::memcpy(b, &d, 2);
            for (int j = 0; j < 32; ++j) b[2 + j] = uint8_t(int8_t((o + j) % 9 - 4));
        }
        std::vector<float> hx(static_cast<size_t>(n_in));
        for (int i = 0; i < n_in; ++i) hx[size_t(i)] = 0.04f * float((i % 7) - 3);
        std::vector<uint8_t> xq(36);
        quantize_q8_1_row(hx.data(), xq.data(), n_in);
        std::vector<float> ref(static_cast<size_t>(n_out)), hy(static_cast<size_t>(n_out));
        for (int o = 0; o < n_out; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < n_in; ++i) acc += dequant_at(W.data() + o * 34, 8, n_in, i) * q8_1_value(xq.data(), i);
            ref[size_t(o)] = acc;
        }
        void *dw = nullptr, *dq = nullptr;
        float* dy = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dq, xq.size());
        malloc_device(&dy, hy.size() * 4);
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        memcpy_sync(dq, xq.data(), xq.size(), kHostToDevice);
        strata::kernels::native_mmvq(8, dw, dq, dy, n_in, n_out, 1, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = true;
        for (int i = 0; i < n_out; ++i) ok = ok && close(hy[size_t(i)], ref[size_t(i)], 3e-3f);
        expect(ok, "mmvq_q8_0");
        free_device(dw);
        free_device(dq);
        free_device(dy);
    }

    {
        const int n_in = 32, n_out = 4;
        std::vector<uint8_t> W(static_cast<size_t>(n_out) * 22);
        for (int o = 0; o < n_out; ++o) {
            uint8_t* b = W.data() + o * 22;
            const uint16_t d = f16_bits(0.04f);
            std::memcpy(b, &d, 2);
            uint32_t qh = 0;
            for (int j = 0; j < 32; ++j) {
                const int q = ((o + j) % 17);
                if (q & 16) qh |= 1u << j;
                uint8_t& qs = b[6 + (j & 15)];
                if (j < 16) qs = uint8_t((qs & 0xf0) | (q & 15));
                else qs = uint8_t((qs & 0x0f) | ((q & 15) << 4));
            }
            std::memcpy(b + 2, &qh, 4);
        }
        std::vector<float> hx(static_cast<size_t>(n_in));
        for (int i = 0; i < n_in; ++i) hx[size_t(i)] = 0.03f * float((i % 7) - 3);
        std::vector<uint8_t> xq(36);
        quantize_q8_1_row(hx.data(), xq.data(), n_in);
        std::vector<float> ref(static_cast<size_t>(n_out)), hy(static_cast<size_t>(n_out));
        for (int o = 0; o < n_out; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < n_in; ++i) acc += dequant_at(W.data() + o * 22, 6, n_in, i) * q8_1_value(xq.data(), i);
            ref[size_t(o)] = acc;
        }
        void *dw = nullptr, *dq = nullptr;
        float* dy = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dq, xq.size());
        malloc_device(&dy, hy.size() * 4);
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        memcpy_sync(dq, xq.data(), xq.size(), kHostToDevice);
        strata::kernels::native_mmvq(6, dw, dq, dy, n_in, n_out, 1, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = true;
        for (int i = 0; i < n_out; ++i) ok = ok && close(hy[size_t(i)], ref[size_t(i)], 3e-3f);
        expect(ok, "mmvq_q5_0");
        free_device(dw);
        free_device(dq);
        free_device(dy);
    }

    {
        const int n_in = 256, n_out = 2;
        std::vector<uint8_t> W(static_cast<size_t>(n_out) * 84, 0);
        for (int o = 0; o < n_out; ++o) {
            uint8_t* b = W.data() + o * 84;
            for (int i = 0; i < 16; ++i) b[i] = uint8_t(((o + i) % 7) | (((o + 3 * i) % 5) << 4));
            for (int i = 0; i < 64; ++i) b[16 + i] = uint8_t((o * 13 + i * 7) & 255);
            const uint16_t d = f16_bits(0.03f), dmin = f16_bits(0.01f);
            std::memcpy(b + 80, &d, 2);
            std::memcpy(b + 82, &dmin, 2);
        }
        std::vector<float> hx(static_cast<size_t>(n_in));
        for (int i = 0; i < n_in; ++i) hx[size_t(i)] = 0.02f * float((i % 9) - 4);
        std::vector<uint8_t> xq(static_cast<size_t>(n_in / 32) * 36);
        quantize_q8_1_row(hx.data(), xq.data(), n_in);
        std::vector<float> ref(static_cast<size_t>(n_out)), hy(static_cast<size_t>(n_out));
        for (int o = 0; o < n_out; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < n_in; ++i) acc += dequant_at(W.data() + o * 84, 10, n_in, i) * q8_1_value(xq.data(), i);
            ref[size_t(o)] = acc;
        }
        void *dw = nullptr, *dq = nullptr;
        float* dy = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dq, xq.size());
        malloc_device(&dy, hy.size() * 4);
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        memcpy_sync(dq, xq.data(), xq.size(), kHostToDevice);
        strata::kernels::native_mmvq(10, dw, dq, dy, n_in, n_out, 1, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = true;
        for (int i = 0; i < n_out; ++i) ok = ok && close(hy[size_t(i)], ref[size_t(i)], 4e-3f);
        expect(ok, "mmvq_q2_k");
        free_device(dw);
        free_device(dq);
        free_device(dy);
    }

    {
        const int n_in = 32, n_out = 4, count = 2;
        std::vector<uint8_t> W0(static_cast<size_t>(n_out) * 34), W1(W0.size());
        for (int o = 0; o < n_out; ++o) {
            for (int t = 0; t < 2; ++t) {
                uint8_t* b = (t ? W1.data() : W0.data()) + o * 34;
                const uint16_t d = f16_bits(0.04f + 0.01f * float(t));
                std::memcpy(b, &d, 2);
                for (int j = 0; j < 32; ++j) b[2 + j] = uint8_t(int8_t((o + j + t) % 9 - 4));
            }
        }
        std::vector<float> hx0(static_cast<size_t>(n_in)), hx1(static_cast<size_t>(n_in));
        for (int i = 0; i < n_in; ++i) {
            hx0[size_t(i)] = 0.03f * float((i % 7) - 3);
            hx1[size_t(i)] = 0.025f * float((i % 5) - 2);
        }
        std::vector<uint8_t> xq0(36), xq1(36);
        quantize_q8_1_row(hx0.data(), xq0.data(), n_in);
        quantize_q8_1_row(hx1.data(), xq1.data(), n_in);
        std::vector<float> ref0(static_cast<size_t>(n_out)), ref1(ref0.size()), hy0(ref0.size()), hy1(ref0.size());
        for (int o = 0; o < n_out; ++o) {
            float a0 = 0.0f, a1 = 0.0f;
            for (int i = 0; i < n_in; ++i) {
                a0 += dequant_at(W0.data() + o * 34, 8, n_in, i) * q8_1_value(xq0.data(), i);
                a1 += dequant_at(W1.data() + o * 34, 8, n_in, i) * q8_1_value(xq1.data(), i);
            }
            ref0[size_t(o)] = a0;
            ref1[size_t(o)] = a1;
        }
        void *dw0 = nullptr, *dw1 = nullptr, *dq0 = nullptr, *dq1 = nullptr;
        float *dy0 = nullptr, *dy1 = nullptr;
        malloc_device(&dw0, W0.size());
        malloc_device(&dw1, W1.size());
        malloc_device(&dq0, xq0.size());
        malloc_device(&dq1, xq1.size());
        malloc_device(&dy0, hy0.size() * 4);
        malloc_device(&dy1, hy1.size() * 4);
        memcpy_sync(dw0, W0.data(), W0.size(), kHostToDevice);
        memcpy_sync(dw1, W1.data(), W1.size(), kHostToDevice);
        memcpy_sync(dq0, xq0.data(), xq0.size(), kHostToDevice);
        memcpy_sync(dq1, xq1.data(), xq1.size(), kHostToDevice);
        strata::kernels::MmvqSlots slots{};
        slots.w[0] = dw0;
        slots.w[1] = dw1;
        slots.x[0] = dq0;
        slots.x[1] = dq1;
        slots.y[0] = dy0;
        slots.y[1] = dy1;
        const bool launched = strata::kernels::native_mmvq_slots(8, slots, count, n_in, n_out, nullptr);
        memcpy_sync(hy0.data(), dy0, hy0.size() * 4, kDeviceToHost);
        memcpy_sync(hy1.data(), dy1, hy1.size() * 4, kDeviceToHost);
        bool ok = launched;
        for (int i = 0; i < n_out; ++i) {
            ok = ok && close(hy0[size_t(i)], ref0[size_t(i)], 3e-3f);
            ok = ok && close(hy1[size_t(i)], ref1[size_t(i)], 3e-3f);
        }
        expect(ok, "mmvq_slots_q8_0");
        free_device(dw0);
        free_device(dw1);
        free_device(dq0);
        free_device(dq1);
        free_device(dy0);
        free_device(dy1);
    }

    {
        const int dim = 32, n_head = 4, kv_heads = 2, rows = 2, pos = 3;
        const int nk = pos + rows;
        std::vector<float> hq(size_t(rows * n_head * dim)), hout(hq.size()), ref(hq.size());
        std::vector<uint16_t> hk(size_t(nk * kv_heads * dim)), hv(hk.size());
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.02f * float(int(i % 11) - 5);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = f16_bits(0.03f * float(int(i % 9) - 4));
            hv[i] = f16_bits(0.025f * float(int(i % 7) - 3));
        }
        const float scale = 1.0f / std::sqrt(float(dim));
        const int G = n_head / kv_heads;
        for (int t = 0; t < rows; ++t) {
            const int last = pos + t;
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / G;
                const float* qh = hq.data() + (t * n_head + h) * dim;
                std::vector<float> scores(size_t(last + 1));
                float mx = -1e30f;
                for (int k = 0; k <= last; ++k) {
                    float s = 0.0f;
                    for (int d = 0; d < dim; ++d)
                        s += qh[d] * f16(hk[size_t(k * kv_heads * dim + kvh * dim + d)]);
                    scores[size_t(k)] = s * scale;
                    mx = std::max(mx, scores[size_t(k)]);
                }
                float sum = 0.0f;
                for (int k = 0; k <= last; ++k) {
                    scores[size_t(k)] = std::exp(scores[size_t(k)] - mx);
                    sum += scores[size_t(k)];
                }
                float* oh = ref.data() + (t * n_head + h) * dim;
                for (int d = 0; d < dim; ++d) {
                    float acc = 0.0f;
                    for (int k = 0; k <= last; ++k)
                        acc += scores[size_t(k)] / sum * f16(hv[size_t(k * kv_heads * dim + kvh * dim + d)]);
                    oh[d] = acc;
                }
            }
        }
        float* dq = nullptr;
        uint16_t *dk = nullptr, *dv = nullptr, *dq_out_unused = nullptr;
        float* dout = nullptr;
        malloc_device(&dq, hq.size() * 4);
        malloc_device(&dk, hk.size() * 2);
        malloc_device(&dv, hv.size() * 2);
        malloc_device(&dout, hout.size() * 4);
        memcpy_sync(dq, hq.data(), hq.size() * 4, kHostToDevice);
        memcpy_sync(dk, hk.data(), hk.size() * 2, kHostToDevice);
        memcpy_sync(dv, hv.data(), hv.size() * 2, kHostToDevice);
        strata::poly::attend(dq, dk, dv, pos, rows, nullptr, rows, dout, dim, n_head, kv_heads, scale, nullptr);
        memcpy_sync(hout.data(), dout, hout.size() * 4, kDeviceToHost);
        bool ok = true;
        for (size_t i = 0; i < hout.size(); ++i) ok = ok && close(hout[i], ref[i], 3e-3f);
        expect(ok, "attend");
        free_device(dq);
        free_device(dk);
        free_device(dv);
        free_device(dout);
        (void) dq_out_unused;
    }

    {
        const int dim = 32, n_head = 4, kv_heads = 2, rows = 1, pos = 300;
        const int nkeys = pos + rows;
        std::vector<float> hq(size_t(rows * n_head * dim)), hout(hq.size()), ref(hq.size());
        std::vector<uint16_t> hk(size_t(nkeys * kv_heads * dim)), hv(hk.size());
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.02f * float(int(i % 11) - 5);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = f16_bits(0.03f * float(int(i % 9) - 4));
            hv[i] = f16_bits(0.025f * float(int(i % 7) - 3));
        }
        const float scale = 1.0f / std::sqrt(float(dim));
        const int G = n_head / kv_heads;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qh = hq.data() + h * dim;
            std::vector<float> scorev(static_cast<size_t>(nkeys));
            float mx = -1e30f;
            for (int k = 0; k < nkeys; ++k) {
                float s = 0.0f;
                for (int d = 0; d < dim; ++d)
                    s += qh[d] * f16(hk[size_t(k * kv_heads * dim + kvh * dim + d)]);
                scorev[size_t(k)] = s * scale;
                mx = std::max(mx, scorev[size_t(k)]);
            }
            float sum = 0.0f;
            for (int k = 0; k < nkeys; ++k) {
                scorev[size_t(k)] = std::exp(scorev[size_t(k)] - mx);
                sum += scorev[size_t(k)];
            }
            float* oh = ref.data() + h * dim;
            for (int d = 0; d < dim; ++d) {
                float acc = 0.0f;
                for (int k = 0; k < nkeys; ++k)
                    acc += scorev[size_t(k)] / sum * f16(hv[size_t(k * kv_heads * dim + kvh * dim + d)]);
                oh[d] = acc;
            }
        }
        float *dq = nullptr, *dscore = nullptr, *dout = nullptr;
        uint16_t *dk = nullptr, *dv = nullptr;
        const size_t score_n = size_t(n_head) * 2 * size_t(dim + 2);
        malloc_device(&dq, hq.size() * 4);
        malloc_device(&dk, hk.size() * 2);
        malloc_device(&dv, hv.size() * 2);
        malloc_device(&dout, hout.size() * 4);
        malloc_device(&dscore, score_n * 4);
        memcpy_sync(dq, hq.data(), hq.size() * 4, kHostToDevice);
        memcpy_sync(dk, hk.data(), hk.size() * 2, kHostToDevice);
        memcpy_sync(dv, hv.data(), hv.size() * 2, kHostToDevice);
        strata::poly::attend(dq, dk, dv, pos, rows, dscore, rows, dout, dim, n_head, kv_heads, scale, nullptr, 0, 0,
                             false, nullptr, 0, score_n);
        memcpy_sync(hout.data(), dout, hout.size() * 4, kDeviceToHost);
        bool ok = true;
        for (size_t i = 0; i < hout.size(); ++i) ok = ok && close(hout[i], ref[i], 3e-3f);
        expect(ok, "attend_split");
        free_device(dq);
        free_device(dk);
        free_device(dv);
        free_device(dout);
        free_device(dscore);
    }

    {
        const int dim = 32, n_head = 4, n_kv = 2, rows = 1, sel_cap = 4;
        std::vector<float> hq(size_t(rows * n_head * dim)), hout(hq.size()), ref(hq.size());
        std::vector<uint16_t> hk(size_t(8 * n_kv * dim)), hv(hk.size());
        std::vector<int32_t> ids = {0, 2, 3, 5};
        std::vector<int32_t> cnt = {4};
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.02f * float(int(i % 11) - 5);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = f16_bits(0.03f * float(int(i % 9) - 4));
            hv[i] = f16_bits(0.025f * float(int(i % 7) - 3));
        }
        const float scale = 1.0f / std::sqrt(float(dim));
        const int G = n_head / n_kv;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qh = hq.data() + h * dim;
            std::vector<float> scores(4);
            float mx = -1e30f;
            for (int k = 0; k < 4; ++k) {
                const int row = ids[size_t(k)];
                float s = 0.0f;
                for (int d = 0; d < dim; ++d)
                    s += qh[d] * f16(hk[size_t(row * n_kv * dim + kvh * dim + d)]);
                scores[size_t(k)] = s * scale;
                mx = std::max(mx, scores[size_t(k)]);
            }
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                scores[size_t(k)] = std::exp(scores[size_t(k)] - mx);
                sum += scores[size_t(k)];
            }
            float* oh = ref.data() + h * dim;
            for (int d = 0; d < dim; ++d) {
                float acc = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    const int row = ids[size_t(k)];
                    acc += scores[size_t(k)] / sum * f16(hv[size_t(row * n_kv * dim + kvh * dim + d)]);
                }
                oh[d] = acc;
            }
        }
        float* dq = nullptr;
        uint16_t *dk = nullptr, *dv = nullptr;
        float* dout = nullptr;
        int32_t *dids = nullptr, *dcnt = nullptr;
        malloc_device(&dq, hq.size() * 4);
        malloc_device(&dk, hk.size() * 2);
        malloc_device(&dv, hv.size() * 2);
        malloc_device(&dout, hout.size() * 4);
        malloc_device(&dids, ids.size() * 4);
        malloc_device(&dcnt, cnt.size() * 4);
        memcpy_sync(dq, hq.data(), hq.size() * 4, kHostToDevice);
        memcpy_sync(dk, hk.data(), hk.size() * 2, kHostToDevice);
        memcpy_sync(dv, hv.data(), hv.size() * 2, kHostToDevice);
        memcpy_sync(dids, ids.data(), ids.size() * 4, kHostToDevice);
        memcpy_sync(dcnt, cnt.data(), cnt.size() * 4, kHostToDevice);
        strata::poly::q4_qsa_attend(dq, dk, dv, {}, {}, dids, sel_cap, dcnt, dout, nullptr, 0, dim, n_head, n_kv, rows,
                                    scale, 0, nullptr);
        memcpy_sync(hout.data(), dout, hout.size() * 4, kDeviceToHost);
        bool ok = true;
        for (size_t i = 0; i < hout.size(); ++i) ok = ok && close(hout[i], ref[i], 3e-3f);
        expect(ok, "qsa_attend");
        free_device(dq);
        free_device(dk);
        free_device(dv);
        free_device(dout);
        free_device(dids);
        free_device(dcnt);
    }

    {
        const int dim = 32, n_head = 4, n_kv = 2, rows = 1, sel_cap = 128;
        std::vector<float> hq(size_t(rows * n_head * dim)), hout(hq.size()), ref(hq.size());
        std::vector<uint16_t> hk(size_t(160 * n_kv * dim)), hv(hk.size());
        std::vector<int32_t> ids(size_t(sel_cap), 0);
        ids[0] = 0;
        ids[1] = 2;
        ids[2] = 70;
        ids[3] = 90;
        std::vector<int32_t> cnt = {4};
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.02f * float(int(i % 11) - 5);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = f16_bits(0.03f * float(int(i % 9) - 4));
            hv[i] = f16_bits(0.025f * float(int(i % 7) - 3));
        }
        const float scale = 1.0f / std::sqrt(float(dim));
        const int G = n_head / n_kv;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qh = hq.data() + h * dim;
            std::vector<float> scores(4);
            float mx = -1e30f;
            for (int k = 0; k < 4; ++k) {
                const int row = ids[size_t(k)];
                float s = 0.0f;
                for (int d = 0; d < dim; ++d)
                    s += qh[d] * f16(hk[size_t(row * n_kv * dim + kvh * dim + d)]);
                scores[size_t(k)] = s * scale;
                mx = std::max(mx, scores[size_t(k)]);
            }
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                scores[size_t(k)] = std::exp(scores[size_t(k)] - mx);
                sum += scores[size_t(k)];
            }
            float* oh = ref.data() + h * dim;
            for (int d = 0; d < dim; ++d) {
                float acc = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    const int row = ids[size_t(k)];
                    acc += scores[size_t(k)] / sum * f16(hv[size_t(row * n_kv * dim + kvh * dim + d)]);
                }
                oh[d] = acc;
            }
        }
        float *dq = nullptr, *dpart = nullptr, *dout = nullptr;
        uint16_t *dk = nullptr, *dv = nullptr;
        int32_t *dids = nullptr, *dcnt = nullptr;
        const size_t part_n = size_t(rows) * n_head * 2 * size_t(dim + 2);
        malloc_device(&dq, hq.size() * 4);
        malloc_device(&dk, hk.size() * 2);
        malloc_device(&dv, hv.size() * 2);
        malloc_device(&dout, hout.size() * 4);
        malloc_device(&dpart, part_n * 4);
        malloc_device(&dids, ids.size() * 4);
        malloc_device(&dcnt, cnt.size() * 4);
        memcpy_sync(dq, hq.data(), hq.size() * 4, kHostToDevice);
        memcpy_sync(dk, hk.data(), hk.size() * 2, kHostToDevice);
        memcpy_sync(dv, hv.data(), hv.size() * 2, kHostToDevice);
        memcpy_sync(dids, ids.data(), ids.size() * 4, kHostToDevice);
        memcpy_sync(dcnt, cnt.data(), cnt.size() * 4, kHostToDevice);
        strata::poly::q4_qsa_attend(dq, dk, dv, {}, {}, dids, sel_cap, dcnt, dout, dpart, part_n, dim, n_head, n_kv,
                                    rows, scale, 0, nullptr);
        memcpy_sync(hout.data(), dout, hout.size() * 4, kDeviceToHost);
        bool ok = true;
        for (size_t i = 0; i < hout.size(); ++i) ok = ok && close(hout[i], ref[i], 3e-3f);
        expect(ok, "qsa_attend_split");
        free_device(dq);
        free_device(dk);
        free_device(dv);
        free_device(dout);
        free_device(dpart);
        free_device(dids);
        free_device(dcnt);
    }

    {
        const int idx_dim = 128, idx_heads = 4, idx_block = 4, rows = 8, pos = 24;
        const int max_blocks = (pos + rows) / idx_block;
        const int score_stride = max_blocks;
        std::vector<float> hq(size_t(rows * idx_heads * idx_dim)), hpool(size_t(max_blocks * idx_dim));
        std::vector<float> hscore(size_t(rows * score_stride), 0.0f), ref(hscore.size());
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.02f * float(int(i % 11) - 5);
        for (size_t i = 0; i < hpool.size(); ++i) hpool[i] = 0.03f * float(int(i % 9) - 4);
        for (int t = 0; t < rows; ++t) {
            const int nv = (pos + t + 1) / idx_block;
            for (int b = 0; b < max_blocks; ++b) {
                float total = 0.0f;
                if (b < nv) {
                    for (int h = 0; h < idx_heads; ++h) {
                        float d = 0.0f;
                        for (int i = 0; i < idx_dim; ++i)
                            d += hq[size_t((t * idx_heads + h) * idx_dim + i)] * hpool[size_t(b * idx_dim + i)];
                        if (d > 0.0f) total += d;
                    }
                    ref[size_t(t * score_stride + b)] = total / std::sqrt(float(idx_dim));
                } else {
                    ref[size_t(t * score_stride + b)] = -std::numeric_limits<float>::infinity();
                }
            }
        }
        float *dq = nullptr, *dp = nullptr, *ds = nullptr;
        malloc_device(&dq, hq.size() * 4);
        malloc_device(&dp, hpool.size() * 4);
        malloc_device(&ds, hscore.size() * 4);
        memcpy_sync(dq, hq.data(), hq.size() * 4, kHostToDevice);
        memcpy_sync(dp, hpool.data(), hpool.size() * 4, kHostToDevice);
        strata::poly::q4_qsa_score(dq, dp, ds, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows,
                                   nullptr, nullptr);
        memcpy_sync(hscore.data(), ds, hscore.size() * 4, kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        for (size_t i = 0; i < hscore.size(); ++i) {
            if (std::isinf(ref[i])) {
                ok = ok && std::isinf(hscore[i]) && hscore[i] < 0.0f;
            } else {
                worst = std::max(worst, std::fabs(hscore[i] - ref[i]));
                ok = ok && close(hscore[i], ref[i], 2e-4f);
            }
        }
        if (!ok) std::fprintf(stderr, "qsa_score worst %g\n", worst);
        expect(ok, "qsa_score");
        free_device(dq);
        free_device(dp);
        free_device(ds);
    }

    {
        const int idx_dim = 128, idx_block = 4, n_rot = 64, sections = 4, rows = 8, pos = 0, turn0 = 0;
        const float theta_scale = 0.5f, eps = 1e-5f;
        std::vector<float> hraw(size_t(rows * idx_dim)), hwn(size_t(idx_dim), 1.0f);
        std::vector<float> hring(size_t(32 * idx_dim), 0.0f), hpool(size_t((rows / idx_block) * idx_dim), 0.0f);
        std::vector<float> rring = hring, rpool = hpool;
        for (size_t i = 0; i < hraw.size(); ++i) hraw[i] = 0.01f * float(int(i % 13) - 6);
        for (int i = 0; i < idx_dim; ++i) hwn[size_t(i)] = 0.8f + 0.01f * float(i % 7);
        auto pool_ref = [&](std::vector<float>& ring, std::vector<float>& pool) {
            for (int t = 0; t < rows; ++t) {
                const int p = pos + t;
                if (p % idx_block == idx_block - 1) {
                    const int b = p / idx_block;
                    std::vector<float> mean(static_cast<size_t>(idx_dim));
                    for (int d = 0; d < idx_dim; ++d) {
                        float sum = 0.0f;
                        for (int k = 0; k < idx_block; ++k) {
                            const int pk = p - (idx_block - 1 - k);
                            sum += (pk >= pos) ? hraw[size_t((pk - pos) * idx_dim + d)]
                                               : ring[size_t((pk & 31) * idx_dim + d)];
                        }
                        mean[size_t(d)] = sum * (1.0f / float(idx_block));
                    }
                    float ss = 0.0f;
                    for (int d = 0; d < idx_dim; ++d) ss += mean[size_t(d)] * mean[size_t(d)];
                    const float inv = 1.0f / std::sqrt(ss / float(idx_dim) + eps);
                    std::vector<float> nrm(static_cast<size_t>(idx_dim));
                    for (int d = 0; d < idx_dim; ++d) nrm[size_t(d)] = mean[size_t(d)] * inv * hwn[size_t(d)];
                    const int halfn = n_rot / 2;
                    const int turn_first = turn0 + t - (idx_block - 1);
                    for (int d = 0; d < idx_dim; ++d) {
                        if (d >= n_rot) pool[size_t(b * idx_dim + d)] = nrm[size_t(d)];
                        else if (d < halfn) {
                            const float theta = float(turn_first) * std::pow(theta_scale, float(d));
                            const float c = std::cos(theta), s = std::sin(theta);
                            pool[size_t(b * idx_dim + d)] = nrm[size_t(d)] * c - nrm[size_t(d + halfn)] * s;
                            pool[size_t(b * idx_dim + d + halfn)] = nrm[size_t(d)] * s + nrm[size_t(d + halfn)] * c;
                        }
                    }
                }
                for (int d = 0; d < idx_dim; ++d)
                    ring[size_t((p & 31) * idx_dim + d)] = hraw[size_t(t * idx_dim + d)];
            }
        };
        pool_ref(rring, rpool);
        float *draw = nullptr, *dwn = nullptr, *dring = nullptr, *dpool = nullptr;
        malloc_device(&draw, hraw.size() * 4);
        malloc_device(&dwn, hwn.size() * 4);
        malloc_device(&dring, hring.size() * 4);
        malloc_device(&dpool, hpool.size() * 4);
        memcpy_sync(draw, hraw.data(), hraw.size() * 4, kHostToDevice);
        memcpy_sync(dwn, hwn.data(), hwn.size() * 4, kHostToDevice);
        memcpy_sync(dring, hring.data(), hring.size() * 4, kHostToDevice);
        memcpy_sync(dpool, hpool.data(), hpool.size() * 4, kHostToDevice);
        strata::poly::q4_idx_store_pool(draw, dwn, dring, dpool, idx_dim, idx_block, n_rot, theta_scale, sections, pos,
                                        turn0, rows, eps, nullptr, nullptr, nullptr);
        memcpy_sync(hpool.data(), dpool, hpool.size() * 4, kDeviceToHost);
        memcpy_sync(hring.data(), dring, hring.size() * 4, kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        for (size_t i = 0; i < hpool.size(); ++i) {
            worst = std::max(worst, std::fabs(hpool[i] - rpool[i]));
            ok = ok && close(hpool[i], rpool[i], 3e-4f);
        }
        for (size_t i = 0; i < hring.size(); ++i) ok = ok && close(hring[i], rring[i], 0.0f);
        if (!ok) std::fprintf(stderr, "qsa_store worst %g\n", worst);
        expect(ok, "qsa_store");
        free_device(draw);
        free_device(dwn);
        free_device(dring);
        free_device(dpool);
    }

    {
        const int idx_block = 4, top_blocks = 2, rows = 2, pos = 28;
        const int n_kv = pos + rows;
        const int nv = n_kv / idx_block;
        const int score_stride = nv;
        const int sel_cap = top_blocks * idx_block + idx_block;
        std::vector<float> hscore(size_t(rows * score_stride));
        for (int t = 0; t < rows; ++t)
            for (int b = 0; b < nv; ++b) hscore[size_t(t * score_stride + b)] = 0.1f * float((b * 3 + t) % 7) - 0.2f;
        std::vector<int32_t> ref_ids(size_t(rows * sel_cap), -1), got_ids(ref_ids.size(), -1);
        std::vector<int32_t> ref_cnt(size_t(rows), 0), got_cnt(size_t(rows), 0);
        for (int qi = 0; qi < rows; ++qi) {
            const int p = pos + qi;
            const int nkv = p + 1;
            const int nvq = nkv / idx_block;
            const int n_tail = nkv - nvq * idx_block;
            std::vector<int> order(static_cast<size_t>(nvq));
            for (int b = 0; b < nvq; ++b) order[size_t(b)] = b;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                const float sa = hscore[size_t(qi * score_stride + a)];
                const float sb = hscore[size_t(qi * score_stride + b)];
                if (sa > sb) return true;
                if (sa < sb) return false;
                return a < b;
            });
            int n = 0;
            std::vector<int> chosen(order.begin(), order.begin() + top_blocks);
            std::sort(chosen.begin(), chosen.end());
            for (int c : chosen)
                for (int k = 0; k < idx_block; ++k) ref_ids[size_t(qi * sel_cap + n++)] = c * idx_block + k;
            for (int k = 0; k < n_tail; ++k) ref_ids[size_t(qi * sel_cap + n++)] = nvq * idx_block + k;
            ref_cnt[size_t(qi)] = n;
        }
        float* ds = nullptr;
        int32_t *dids = nullptr, *dcnt = nullptr;
        malloc_device(&ds, hscore.size() * 4);
        malloc_device(&dids, got_ids.size() * 4);
        malloc_device(&dcnt, got_cnt.size() * 4);
        memcpy_sync(ds, hscore.data(), hscore.size() * 4, kHostToDevice);
        strata::poly::q4_qsa_topk(ds, score_stride, dids, sel_cap, dcnt, top_blocks, idx_block, pos, rows, nullptr,
                                  nullptr);
        memcpy_sync(got_ids.data(), dids, got_ids.size() * 4, kDeviceToHost);
        memcpy_sync(got_cnt.data(), dcnt, got_cnt.size() * 4, kDeviceToHost);
        bool ok = true;
        for (int qi = 0; qi < rows; ++qi) {
            ok = ok && got_cnt[size_t(qi)] == ref_cnt[size_t(qi)];
            for (int i = 0; i < ref_cnt[size_t(qi)]; ++i)
                ok = ok && got_ids[size_t(qi * sel_cap + i)] == ref_ids[size_t(qi * sel_cap + i)];
        }
        expect(ok, "qsa_topk");
        free_device(ds);
        free_device(dids);
        free_device(dcnt);
    }

    {
        const int n_in = 32, n_out = 4, n_expert = 2, count = 2;
        std::vector<uint8_t> W0(static_cast<size_t>(n_out) * 34), W1(W0.size());
        for (int e = 0; e < n_expert; ++e) {
            auto& W = e ? W1 : W0;
            for (int o = 0; o < n_out; ++o) {
                uint8_t* b = W.data() + o * 34;
                const uint16_t d = f16_bits(0.05f);
                std::memcpy(b, &d, 2);
                for (int j = 0; j < 32; ++j) b[2 + j] = uint8_t(int8_t((o + j + e) % 9 - 4));
            }
        }
        std::vector<float> hx(static_cast<size_t>(n_in));
        for (int i = 0; i < n_in; ++i) hx[size_t(i)] = 0.04f * float((i % 7) - 3);
        std::vector<uint8_t> xq(36);
        quantize_q8_1_row(hx.data(), xq.data(), n_in);
        std::vector<int32_t> ids = {1, 0};
        std::vector<float> ref(size_t(count * n_out)), hy(ref.size());
        for (int j = 0; j < count; ++j) {
            const auto& W = ids[size_t(j)] ? W1 : W0;
            for (int o = 0; o < n_out; ++o) {
                float acc = 0.0f;
                for (int i = 0; i < n_in; ++i)
                    acc += dequant_at(W.data() + o * 34, 8, n_in, i) * q8_1_value(xq.data(), i);
                ref[size_t(j * n_out + o)] = acc;
            }
        }
        void *dw0 = nullptr, *dw1 = nullptr, *dq = nullptr, *dtab = nullptr;
        int32_t* dids = nullptr;
        float* dy = nullptr;
        malloc_device(&dw0, W0.size());
        malloc_device(&dw1, W1.size());
        malloc_device(&dq, xq.size());
        malloc_device(&dy, hy.size() * 4);
        malloc_device(&dids, ids.size() * 4);
        malloc_device(&dtab, size_t(n_expert) * sizeof(void*));
        memcpy_sync(dw0, W0.data(), W0.size(), kHostToDevice);
        memcpy_sync(dw1, W1.data(), W1.size(), kHostToDevice);
        memcpy_sync(dq, xq.data(), xq.size(), kHostToDevice);
        memcpy_sync(dids, ids.data(), ids.size() * 4, kHostToDevice);
        const void* host_tab[2] = {dw0, dw1};
        memcpy_sync(dtab, host_tab, sizeof host_tab, kHostToDevice);
        strata::kernels::MmvqIds args{};
        args.table = static_cast<const void* const*>(dtab);
        args.ids = dids;
        args.x = dq;
        args.x_stride = xq.size();
        args.x_every = count;
        args.y = dy;
        args.y_stride = size_t(n_out);
        const bool launched = strata::kernels::native_mmvq_ids(8, args, count, n_in, n_out, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = launched;
        for (size_t i = 0; i < hy.size(); ++i) ok = ok && close(hy[i], ref[i], 3e-3f);
        expect(ok, "mmvq_ids_q8_0");
        free_device(dw0);
        free_device(dw1);
        free_device(dq);
        free_device(dy);
        free_device(dids);
        free_device(dtab);
    }

    {
        const int rr = 6, n_expert = 4;
        std::vector<int32_t> ids = {1, 3, 1, 0, 3, 1};
        std::vector<int32_t> uses(size_t(n_expert), 0), ref(size_t(n_expert), 0), got(size_t(n_expert), 0);
        for (int e : ids) ref[size_t(e)] += 1;
        int32_t *dids = nullptr, *duses = nullptr;
        malloc_device(&dids, ids.size() * 4);
        malloc_device(&duses, uses.size() * 4);
        memcpy_sync(dids, ids.data(), ids.size() * 4, kHostToDevice);
        memcpy_sync(duses, uses.data(), uses.size() * 4, kHostToDevice);
        strata::poly::count_picks(dids, rr, n_expert, duses, nullptr);
        memcpy_sync(got.data(), duses, got.size() * 4, kDeviceToHost);
        expect(got == ref, "count_picks");
        free_device(dids);
        free_device(duses);
    }

    {
        const int n_in = 32, n_out = 8, rows = 4;
        std::vector<uint8_t> W(static_cast<size_t>(n_out) * 34);
        for (int o = 0; o < n_out; ++o) {
            uint8_t* b = W.data() + o * 34;
            const uint16_t d = f16_bits(0.05f);
            std::memcpy(b, &d, 2);
            for (int j = 0; j < 32; ++j) b[2 + j] = uint8_t(int8_t((o + j) % 9 - 4));
        }
        std::vector<float> hx(static_cast<size_t>(rows * n_in));
        for (int i = 0; i < rows * n_in; ++i) hx[size_t(i)] = 0.04f * float((i % 7) - 3);
        std::vector<uint8_t> xq(static_cast<size_t>(rows) * 36);
        for (int r = 0; r < rows; ++r) quantize_q8_1_row(hx.data() + r * n_in, xq.data() + r * 36, n_in);
        std::vector<float> ref(static_cast<size_t>(rows * n_out)), hy(ref.size());
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < n_out; ++o) {
                float acc = 0.0f;
                for (int i = 0; i < n_in; ++i)
                    acc += mmq_w(dequant_at(W.data() + o * 34, 8, n_in, i)) * f16_round(hx[size_t(r * n_in + i)]);
                ref[size_t(r * n_out + o)] = acc;
            }
        }
        void *dw = nullptr, *dx = nullptr, *dxq = nullptr;
        float* dy = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dxq, strata::poly::Mmq::q8_bytes(rows, n_in));
        malloc_device(&dy, hy.size() * 4);
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::poly::Mmq mmq;
        strata::poly::Mmq::quantize(static_cast<const float*>(dx), nullptr, dxq, 8, n_in, n_in, rows, nullptr);
        mmq.mul(dw, 8, n_out, n_in, 0, 1, dxq, nullptr, nullptr, rows, rows, dy, n_out, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = true;
        for (size_t i = 0; i < hy.size(); ++i) ok = ok && close(hy[i], ref[i], 4e-3f);
        expect(ok, "mmq_q8_0");
        free_device(dw);
        free_device(dx);
        free_device(dxq);
        free_device(dy);
    }

    {
        const int n_in = 32, n_out = 8, rows = 32;
        std::vector<uint8_t> W(static_cast<size_t>(n_out) * 34);
        for (int o = 0; o < n_out; ++o) {
            uint8_t* b = W.data() + o * 34;
            const uint16_t d = f16_bits(0.05f);
            std::memcpy(b, &d, 2);
            for (int j = 0; j < 32; ++j) b[2 + j] = uint8_t(int8_t((o + j) % 9 - 4));
        }
        std::vector<float> hx(static_cast<size_t>(rows * n_in));
        for (int i = 0; i < rows * n_in; ++i) hx[size_t(i)] = 0.04f * float((i % 7) - 3);
        std::vector<uint8_t> xq(static_cast<size_t>(rows) * 36);
        for (int r = 0; r < rows; ++r) quantize_q8_1_row(hx.data() + r * n_in, xq.data() + r * 36, n_in);
        std::vector<float> ref(static_cast<size_t>(rows * n_out)), hy(ref.size());
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < n_out; ++o) {
                float acc = 0.0f;
                for (int i = 0; i < n_in; ++i)
                    acc += mmq_w(dequant_at(W.data() + o * 34, 8, n_in, i)) * f16_round(hx[size_t(r * n_in + i)]);
                ref[size_t(r * n_out + o)] = acc;
            }
        }
        void *dw = nullptr, *dx = nullptr, *dxq = nullptr;
        float* dy = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dxq, strata::poly::Mmq::q8_bytes(rows, n_in));
        malloc_device(&dy, hy.size() * 4);
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::poly::Mmq mmq;
        strata::poly::Mmq::quantize(static_cast<const float*>(dx), nullptr, dxq, 8, n_in, n_in, rows, nullptr);
        mmq.mul(dw, 8, n_out, n_in, 0, 1, dxq, nullptr, nullptr, rows, rows, dy, n_out, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = true;
        for (size_t i = 0; i < hy.size(); ++i) ok = ok && close(hy[i], ref[i], 4e-3f);
        expect(ok, "mmq_q8_0_rows32");
        free_device(dw);
        free_device(dx);
        free_device(dxq);
        free_device(dy);
    }

    {
        const int n_in = 256, n_out = 4, rows = 32;
        std::vector<uint8_t> W(static_cast<size_t>(n_out) * 144);
        for (int o = 0; o < n_out; ++o) {
            uint8_t* b = W.data() + o * 144;
            const uint16_t d = f16_bits(0.02f), dmin = f16_bits(0.01f);
            std::memcpy(b, &d, 2);
            std::memcpy(b + 2, &dmin, 2);
            for (int j = 0; j < 12; ++j) b[4 + j] = uint8_t(1 + ((o + j) % 7));
            for (int j = 0; j < 128; ++j) b[16 + j] = uint8_t((o * 13 + j * 7) & 255);
        }
        std::vector<float> hx(static_cast<size_t>(rows * n_in));
        for (int i = 0; i < rows * n_in; ++i) hx[size_t(i)] = 0.03f * float((i % 11) - 5);
        std::vector<uint8_t> xq(static_cast<size_t>(rows) * (n_in / 32) * 36);
        for (int r = 0; r < rows; ++r) quantize_q8_1_row(hx.data() + r * n_in, xq.data() + r * (n_in / 32) * 36, n_in);
        std::vector<float> ref(static_cast<size_t>(rows * n_out)), hy(ref.size());
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < n_out; ++o) {
                float acc = 0.0f;
                for (int i = 0; i < n_in; ++i)
                    acc += mmq_w(dequant_at(W.data() + o * 144, 12, n_in, i)) * f16_round(hx[size_t(r * n_in + i)]);
                ref[size_t(r * n_out + o)] = acc;
            }
        }
        void *dw = nullptr, *dx = nullptr, *dxq = nullptr;
        float* dy = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dxq, strata::poly::Mmq::q8_bytes(rows, n_in));
        malloc_device(&dy, hy.size() * 4);
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::poly::Mmq mmq;
        strata::poly::Mmq::quantize(static_cast<const float*>(dx), nullptr, dxq, 12, n_in, n_in, rows, nullptr);
        mmq.mul(dw, 12, n_out, n_in, 0, 1, dxq, nullptr, nullptr, rows, rows, dy, n_out, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            ok = ok && close(hy[i], ref[i], 6e-3f);
            worst = std::max(worst, std::fabs(hy[i] - ref[i]));
        }
        if (!ok) std::fprintf(stderr, "mmq_q4_k_rows32 worst %g got %g ref %g\n", worst, hy[0], ref[0]);
        expect(ok, "mmq_q4_k_rows32");
        free_device(dw);
        free_device(dx);
        free_device(dxq);
        free_device(dy);
    }

    {
        const int n_in = 256, n_out = 4, rows = 8;
        std::vector<uint8_t> W(static_cast<size_t>(n_out) * 176);
        for (int o = 0; o < n_out; ++o) {
            uint8_t* b = W.data() + o * 176;
            const uint16_t d = f16_bits(0.02f), dmin = f16_bits(0.01f);
            std::memcpy(b, &d, 2);
            std::memcpy(b + 2, &dmin, 2);
            for (int j = 0; j < 12; ++j) b[4 + j] = uint8_t(1 + ((o + j) % 7));
            for (int j = 0; j < 32; ++j) b[16 + j] = uint8_t((o * 11 + j * 5) & 255);
            for (int j = 0; j < 128; ++j) b[48 + j] = uint8_t((o * 13 + j * 7) & 255);
        }
        std::vector<float> hx(static_cast<size_t>(rows * n_in));
        for (int i = 0; i < rows * n_in; ++i) hx[size_t(i)] = 0.03f * float((i % 11) - 5);
        std::vector<uint8_t> xq(static_cast<size_t>(rows) * (n_in / 32) * 36);
        for (int r = 0; r < rows; ++r) quantize_q8_1_row(hx.data() + r * n_in, xq.data() + r * (n_in / 32) * 36, n_in);
        std::vector<float> ref(static_cast<size_t>(rows * n_out)), hy(ref.size());
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < n_out; ++o) {
                float acc = 0.0f;
                for (int i = 0; i < n_in; ++i)
                    acc += mmq_w(dequant_at(W.data() + o * 176, 13, n_in, i)) * f16_round(hx[size_t(r * n_in + i)]);
                ref[size_t(r * n_out + o)] = acc;
            }
        }
        void *dw = nullptr, *dx = nullptr, *dxq = nullptr;
        float* dy = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dxq, strata::poly::Mmq::q8_bytes(rows, n_in));
        malloc_device(&dy, hy.size() * 4);
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::poly::Mmq mmq;
        strata::poly::Mmq::quantize(static_cast<const float*>(dx), nullptr, dxq, 13, n_in, n_in, rows, nullptr);
        mmq.mul(dw, 13, n_out, n_in, 0, 1, dxq, nullptr, nullptr, rows, rows, dy, n_out, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            ok = ok && close(hy[i], ref[i], 6e-3f);
            worst = std::max(worst, std::fabs(hy[i] - ref[i]));
        }
        if (!ok) std::fprintf(stderr, "mmq_q5_k_rows8 worst %g got %g ref %g\n", worst, hy[0], ref[0]);
        expect(ok, "mmq_q5_k_rows8");
        free_device(dw);
        free_device(dx);
        free_device(dxq);
        free_device(dy);
    }

    {
        const int n_in = 256, n_out = 8, n_exp = 4, total = 10;
        const size_t rb = 144, mat = size_t(n_out) * rb, stride = mat + 64;
        std::vector<uint8_t> W(size_t(n_exp) * stride, 0);
        for (int e = 0; e < n_exp; ++e) {
            for (int o = 0; o < n_out; ++o) {
                uint8_t* b = W.data() + size_t(e) * stride + size_t(o) * rb;
                const uint16_t d = f16_bits(0.02f + 0.005f * float(e)), dmin = f16_bits(0.01f);
                std::memcpy(b, &d, 2);
                std::memcpy(b + 2, &dmin, 2);
                for (int j = 0; j < 12; ++j) b[4 + j] = uint8_t(1 + ((e + o + j) % 7));
                for (int j = 0; j < 128; ++j) b[16 + j] = uint8_t((e * 17 + o * 13 + j * 7) & 255);
            }
        }
        const int32_t bounds_h[5] = {0, 3, 3, 8, 10};
        std::vector<int32_t> ids_h(static_cast<size_t>(total));
        for (int i = 0; i < total; ++i) ids_h[size_t(i)] = total - 1 - i;
        std::vector<float> hx(static_cast<size_t>(total * n_in));
        for (int i = 0; i < total * n_in; ++i) hx[size_t(i)] = 0.03f * float((i % 11) - 5);
        std::vector<uint8_t> xq(static_cast<size_t>(total) * (n_in / 32) * 36);
        for (int r = 0; r < total; ++r) quantize_q8_1_row(hx.data() + r * n_in, xq.data() + r * (n_in / 32) * 36, n_in);
        std::vector<float> ref(static_cast<size_t>(total * n_out), 0.0f), hy(ref.size(), 0.0f);
        for (int e = 0; e < n_exp; ++e) {
            for (int row = bounds_h[e]; row < bounds_h[e + 1]; ++row) {
                const int dst = ids_h[size_t(row)];
                for (int o = 0; o < n_out; ++o) {
                    float acc = 0.0f;
                    const uint8_t* wr = W.data() + size_t(e) * stride + size_t(o) * rb;
                    for (int i = 0; i < n_in; ++i)
                        acc += mmq_w(dequant_at(wr, 12, n_in, i)) * f16_round(hx[size_t(row * n_in + i)]);
                    ref[size_t(dst * n_out + o)] = acc;
                }
            }
        }
        void *dw = nullptr, *dx = nullptr, *dxq = nullptr;
        int32_t *db = nullptr, *di = nullptr;
        float* dy = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dxq, strata::poly::Mmq::q8_bytes(total, n_in));
        malloc_device(&dy, hy.size() * 4);
        malloc_device(&db, sizeof(bounds_h));
        malloc_device(&di, ids_h.size() * 4);
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        memcpy_sync(db, bounds_h, sizeof(bounds_h), kHostToDevice);
        memcpy_sync(di, ids_h.data(), ids_h.size() * 4, kHostToDevice);
        memcpy_sync(dy, hy.data(), hy.size() * 4, kHostToDevice);
        strata::poly::Mmq mmq;
        strata::poly::Mmq::quantize(static_cast<const float*>(dx), nullptr, dxq, 12, n_in, n_in, total, nullptr);
        mmq.mul(dw, 12, n_out, n_in, stride, n_exp, dxq, db, di, total, 5, dy, n_out, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            ok = ok && close(hy[i], ref[i], 6e-3f);
            worst = std::max(worst, std::fabs(hy[i] - ref[i]));
        }
        if (!ok) std::fprintf(stderr, "mmq_moe_q4_k worst %g got %g ref %g\n", worst, hy[0], ref[0]);
        expect(ok, "mmq_moe_q4_k");
        free_device(dw);
        free_device(dx);
        free_device(dxq);
        free_device(dy);
        free_device(db);
        free_device(di);
    }

    {
        const int n_in = 2048, n_out = 32, rows = 32;
        const size_t rb = size_t(n_in / 256) * 144;
        std::vector<uint8_t> W(size_t(n_out) * rb);
        for (int o = 0; o < n_out; ++o) {
            for (int nb = 0; nb < n_in / 256; ++nb) {
                uint8_t* b = W.data() + size_t(o) * rb + size_t(nb) * 144;
                const uint16_t d = f16_bits(0.02f), dmin = f16_bits(0.01f);
                std::memcpy(b, &d, 2);
                std::memcpy(b + 2, &dmin, 2);
                for (int j = 0; j < 12; ++j) b[4 + j] = uint8_t(1 + ((o + nb + j) % 7));
                for (int j = 0; j < 128; ++j) b[16 + j] = uint8_t((o * 13 + nb * 3 + j * 7) & 255);
            }
        }
        std::vector<float> hx(static_cast<size_t>(rows * n_in));
        for (int i = 0; i < rows * n_in; ++i) hx[size_t(i)] = 0.03f * float((i % 11) - 5);
        std::vector<uint8_t> xq(static_cast<size_t>(rows) * (n_in / 32) * 36);
        for (int r = 0; r < rows; ++r) quantize_q8_1_row(hx.data() + r * n_in, xq.data() + r * (n_in / 32) * 36, n_in);
        std::vector<float> ref(static_cast<size_t>(rows * n_out)), hy(ref.size());
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < n_out; ++o) {
                float acc = 0.0f;
                for (int i = 0; i < n_in; ++i)
                    acc += mmq_w(dequant_at(W.data() + size_t(o) * rb, 12, n_in, i)) * f16_round(hx[size_t(r * n_in + i)]);
                ref[size_t(r * n_out + o)] = acc;
            }
        }
        void *dw = nullptr, *dx = nullptr, *dxq = nullptr;
        float* dy = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dxq, strata::poly::Mmq::q8_bytes(rows, n_in));
        malloc_device(&dy, hy.size() * 4);
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::poly::Mmq mmq;
        strata::poly::Mmq::quantize(static_cast<const float*>(dx), nullptr, dxq, 12, n_in, n_in, rows, nullptr);
        mmq.mul(dw, 12, n_out, n_in, 0, 1, dxq, nullptr, nullptr, rows, rows, dy, n_out, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            ok = ok && close(hy[i], ref[i], 8e-3f);
            worst = std::max(worst, std::fabs(hy[i] - ref[i]));
        }
        if (!ok) std::fprintf(stderr, "mmq_q4_k_2048x32 worst %g got %g ref %g\n", worst, hy[0], ref[0]);
        expect(ok, "mmq_q4_k_2048x32");
        free_device(dw);
        free_device(dx);
        free_device(dxq);
        free_device(dy);
    }

    {
        const int n_in = 256, n_out = 8, n_exp = 256, total = 256;
        const size_t rb = 144, mat = size_t(n_out) * rb, stride = mat;
        std::vector<uint8_t> W(size_t(n_exp) * stride);
        for (int e = 0; e < n_exp; ++e) {
            for (int o = 0; o < n_out; ++o) {
                uint8_t* b = W.data() + size_t(e) * stride + size_t(o) * rb;
                const uint16_t d = f16_bits(0.015f + 0.0001f * float(e)), dmin = f16_bits(0.008f);
                std::memcpy(b, &d, 2);
                std::memcpy(b + 2, &dmin, 2);
                for (int j = 0; j < 12; ++j) b[4 + j] = uint8_t(1 + ((e + o + j) % 7));
                for (int j = 0; j < 128; ++j) b[16 + j] = uint8_t((e * 17 + o * 13 + j * 7) & 255);
            }
        }
        std::vector<int32_t> bounds_h(static_cast<size_t>(n_exp + 1), 0), ids_h(static_cast<size_t>(total));
        int at = 0;
        for (int e = 0; e < n_exp; ++e) {
            bounds_h[size_t(e)] = at;
            if ((e % 3) != 0) {
                ids_h[size_t(at)] = at;
                ++at;
            }
        }
        bounds_h[size_t(n_exp)] = at;
        const int used = at;
        std::vector<float> hx(static_cast<size_t>(used * n_in));
        for (int i = 0; i < used * n_in; ++i) hx[size_t(i)] = 0.03f * float((i % 11) - 5);
        std::vector<uint8_t> xq(static_cast<size_t>(used) * (n_in / 32) * 36);
        for (int r = 0; r < used; ++r) quantize_q8_1_row(hx.data() + r * n_in, xq.data() + r * (n_in / 32) * 36, n_in);
        std::vector<float> ref(static_cast<size_t>(used * n_out), 0.0f), hy(ref.size(), 0.0f);
        int max_rows = 1;
        for (int e = 0; e < n_exp; ++e) {
            const int r0 = bounds_h[size_t(e)], r1 = bounds_h[size_t(e + 1)];
            max_rows = std::max(max_rows, r1 - r0);
            for (int row = r0; row < r1; ++row) {
                for (int o = 0; o < n_out; ++o) {
                    float acc = 0.0f;
                    const uint8_t* wr = W.data() + size_t(e) * stride + size_t(o) * rb;
                    for (int i = 0; i < n_in; ++i)
                        acc += mmq_w(dequant_at(wr, 12, n_in, i)) * f16_round(hx[size_t(row * n_in + i)]);
                    ref[size_t(row * n_out + o)] = acc;
                }
            }
        }
        void *dw = nullptr, *dx = nullptr, *dxq = nullptr;
        int32_t *db = nullptr, *di = nullptr;
        float* dy = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dxq, strata::poly::Mmq::q8_bytes(used, n_in));
        malloc_device(&dy, hy.size() * 4);
        malloc_device(&db, bounds_h.size() * 4);
        malloc_device(&di, size_t(used) * 4);
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        memcpy_sync(db, bounds_h.data(), bounds_h.size() * 4, kHostToDevice);
        memcpy_sync(di, ids_h.data(), size_t(used) * 4, kHostToDevice);
        memcpy_sync(dy, hy.data(), hy.size() * 4, kHostToDevice);
        strata::poly::Mmq mmq;
        strata::poly::Mmq::quantize(static_cast<const float*>(dx), nullptr, dxq, 12, n_in, n_in, used, nullptr);
        mmq.mul(dw, 12, n_out, n_in, stride, n_exp, dxq, db, di, used, max_rows, dy, n_out, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            ok = ok && close(hy[i], ref[i], 6e-3f);
            worst = std::max(worst, std::fabs(hy[i] - ref[i]));
        }
        if (!ok) std::fprintf(stderr, "mmq_moe_q4_k_256 worst %g got %g ref %g used=%d\n", worst, hy[0], ref[0], used);
        expect(ok, "mmq_moe_q4_k_256");
        free_device(dw);
        free_device(dx);
        free_device(dxq);
        free_device(dy);
        free_device(db);
        free_device(di);
    }

    {
        const int n_in = 256, n_out = 8, rows = 4;
        const size_t bytes = size_t(1200) << 20;
        const size_t off = size_t(700) << 20;
        void* dw = nullptr;
        malloc_device(&dw, bytes);
        auto* W = static_cast<uint8_t*>(dw) + off;
        for (int o = 0; o < n_out; ++o) {
            uint8_t* b = W + o * 144;
            const uint16_t d = f16_bits(0.02f), dmin = f16_bits(0.01f);
            std::memcpy(b, &d, 2);
            std::memcpy(b + 2, &dmin, 2);
            for (int j = 0; j < 12; ++j) b[4 + j] = uint8_t(1 + ((o + j) % 7));
            for (int j = 0; j < 128; ++j) b[16 + j] = uint8_t((o * 13 + j * 7) & 255);
        }
        std::vector<float> hx(static_cast<size_t>(rows * n_in));
        for (int i = 0; i < rows * n_in; ++i) hx[size_t(i)] = 0.03f * float((i % 11) - 5);
        std::vector<uint8_t> xq(static_cast<size_t>(rows) * (n_in / 32) * 36);
        for (int r = 0; r < rows; ++r) quantize_q8_1_row(hx.data() + r * n_in, xq.data() + r * (n_in / 32) * 36, n_in);
        std::vector<float> ref(static_cast<size_t>(rows * n_out)), ref_mv(ref.size()), hy(ref.size()), hv(ref.size());
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < n_out; ++o) {
                float acc = 0.0f, acc_mv = 0.0f;
                for (int i = 0; i < n_in; ++i) {
                    const float w = dequant_at(W + o * 144, 12, n_in, i);
                    acc += mmq_w(w) * f16_round(hx[size_t(r * n_in + i)]);
                    acc_mv += w * q8_1_value(xq.data() + r * (n_in / 32) * 36, i);
                }
                ref[size_t(r * n_out + o)] = acc;
                ref_mv[size_t(r * n_out + o)] = acc_mv;
            }
        }
        void *dx = nullptr, *dxq = nullptr;
        float *dy = nullptr, *dv = nullptr;
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dxq, strata::poly::Mmq::q8_bytes(rows, n_in));
        malloc_device(&dy, hy.size() * 4);
        malloc_device(&dv, hv.size() * 4);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::poly::Mmq mmq;
        strata::poly::Mmq::quantize(static_cast<const float*>(dx), nullptr, dxq, 12, n_in, n_in, rows, nullptr);
        mmq.mul(W, 12, n_out, n_in, 0, 1, dxq, nullptr, nullptr, rows, rows, dy, n_out, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        for (int r = 0; r < rows; ++r)
            strata::kernels::native_mmvq(12, W, static_cast<uint8_t*>(dxq) + size_t(r) * (n_in / 32) * 36, dv + r * n_out,
                                         n_in, n_out, 1, nullptr);
        memcpy_sync(hv.data(), dv, hv.size() * 4, kDeviceToHost);
        bool ok_mmq = true, ok_mv = true;
        float worst_mmq = 0.0f, worst_mv = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            ok_mmq = ok_mmq && close(hy[i], ref[i], 6e-3f);
            ok_mv = ok_mv && close(hv[i], ref_mv[i], 6e-3f);
            worst_mmq = std::max(worst_mmq, std::fabs(hy[i] - ref[i]));
            worst_mv = std::max(worst_mv, std::fabs(hv[i] - ref_mv[i]));
        }
        if (!ok_mmq) std::fprintf(stderr, "mmq_imported_off worst %g got %g ref %g\n", worst_mmq, hy[0], ref[0]);
        if (!ok_mv) std::fprintf(stderr, "mmvq_imported_off worst %g got %g ref %g\n", worst_mv, hv[0], ref[0]);
        expect(ok_mmq, "mmq_imported_off");
        expect(ok_mv, "mmvq_imported_off");
        free_device(dw);
        free_device(dx);
        free_device(dxq);
        free_device(dy);
        free_device(dv);
    }

    {
        const int dim = 256, n_head = 4, kv_heads = 2, rows = 32, pos = 0;
        const int nk = pos + rows;
        std::vector<float> hq(size_t(rows * n_head * dim)), hout(hq.size()), ref(hq.size());
        std::vector<uint16_t> hk(size_t(nk * kv_heads * dim)), hv(hk.size());
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.02f * float(int(i % 11) - 5);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = f16_bits(0.03f * float(int(i % 9) - 4));
            hv[i] = f16_bits(0.025f * float(int(i % 7) - 3));
        }
        const float scale = 1.0f / std::sqrt(float(dim));
        const int G = n_head / kv_heads;
        for (int t = 0; t < rows; ++t) {
            const int last = pos + t;
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / G;
                const float* qh = hq.data() + (t * n_head + h) * dim;
                std::vector<float> scores(size_t(last + 1));
                float mx = -1e30f;
                for (int k = 0; k <= last; ++k) {
                    float s = 0.0f;
                    for (int d = 0; d < dim; ++d)
                        s += qh[d] * f16(hk[size_t(k * kv_heads * dim + kvh * dim + d)]);
                    scores[size_t(k)] = s * scale;
                    mx = std::max(mx, scores[size_t(k)]);
                }
                float sum = 0.0f;
                for (int k = 0; k <= last; ++k) {
                    scores[size_t(k)] = std::exp(scores[size_t(k)] - mx);
                    sum += scores[size_t(k)];
                }
                float* oh = ref.data() + (t * n_head + h) * dim;
                for (int d = 0; d < dim; ++d) {
                    float acc = 0.0f;
                    for (int k = 0; k <= last; ++k)
                        acc += scores[size_t(k)] / sum * f16(hv[size_t(k * kv_heads * dim + kvh * dim + d)]);
                    oh[d] = acc;
                }
            }
        }
        float* dq = nullptr;
        uint16_t *dk = nullptr, *dv = nullptr;
        float* dout = nullptr;
        malloc_device(&dq, hq.size() * 4);
        malloc_device(&dk, hk.size() * 2);
        malloc_device(&dv, hv.size() * 2);
        malloc_device(&dout, hout.size() * 4);
        memcpy_sync(dq, hq.data(), hq.size() * 4, kHostToDevice);
        memcpy_sync(dk, hk.data(), hk.size() * 2, kHostToDevice);
        memcpy_sync(dv, hv.data(), hv.size() * 2, kHostToDevice);
        strata::poly::attend(dq, dk, dv, pos, rows, nullptr, rows, dout, dim, n_head, kv_heads, scale, nullptr);
        memcpy_sync(hout.data(), dout, hout.size() * 4, kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        for (size_t i = 0; i < hout.size(); ++i) {
            ok = ok && close(hout[i], ref[i], 3e-3f);
            worst = std::max(worst, std::fabs(hout[i] - ref[i]));
        }
        if (!ok) std::fprintf(stderr, "attend_rows32 worst %g got %g ref %g\n", worst, hout[0], ref[0]);
        expect(ok, "attend_rows32");
        free_device(dq);
        free_device(dk);
        free_device(dv);
        free_device(dout);
    }

    {
        const int n_in = 64, n_out = 16, rows = 32;
        std::vector<float> hw(static_cast<size_t>(n_in * n_out)), hx(static_cast<size_t>(n_in * rows)),
            hy(static_cast<size_t>(n_out * rows)), ref(hy.size()), hv(hy.size());
        for (int i = 0; i < n_in * n_out; ++i) hw[size_t(i)] = 0.02f * float((i % 13) - 6);
        for (int i = 0; i < n_in * rows; ++i) hx[size_t(i)] = 0.03f * float((i % 9) - 4);
        for (int t = 0; t < rows; ++t)
            gemv_typed(0, hw.data(), hx.data() + t * n_in, ref.data() + t * n_out, n_in, n_out, n_out, 1);
        float *dw = nullptr, *dx = nullptr, *dy = nullptr, *dv = nullptr;
        malloc_device(&dw, hw.size() * 4);
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dy, hy.size() * 4);
        malloc_device(&dv, hv.size() * 4);
        memcpy_sync(dw, hw.data(), hw.size() * 4, kHostToDevice);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::poly::gemm_f32(nullptr, dw, dx, dy, n_in, n_out, n_out, rows);
        strata::poly::gemv_f32(dw, dx, dv, n_in, n_out, n_out, rows, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        memcpy_sync(hv.data(), dv, hv.size() * 4, kDeviceToHost);
        bool ok_mm = true, ok_mv = true;
        float worst_mm = 0.0f, worst_mv = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            ok_mm = ok_mm && close(hy[i], ref[i], 2e-4f);
            ok_mv = ok_mv && close(hv[i], ref[i], 2e-4f);
            worst_mm = std::max(worst_mm, std::fabs(hy[i] - ref[i]));
            worst_mv = std::max(worst_mv, std::fabs(hv[i] - ref[i]));
        }
        if (!ok_mm) std::fprintf(stderr, "gemm_f32_rows32 worst %g got %g ref %g\n", worst_mm, hy[0], ref[0]);
        if (!ok_mv) std::fprintf(stderr, "gemv_f32_rows32 worst %g got %g ref %g\n", worst_mv, hv[0], ref[0]);
        expect(ok_mm, "gemm_f32_rows32");
        expect(ok_mv, "gemv_f32_rows32");
        free_device(dw);
        free_device(dx);
        free_device(dy);
        free_device(dv);
    }

    {
        const int n_in = 2048, n_out = 256, rows = 32;
        std::vector<float> hw(static_cast<size_t>(n_in * n_out)), hx(static_cast<size_t>(n_in * rows)),
            hy(static_cast<size_t>(n_out * rows)), ref(hy.size()), hv(hy.size());
        for (int i = 0; i < n_in * n_out; ++i) hw[size_t(i)] = 0.002f * float((i % 17) - 8);
        for (int i = 0; i < n_in * rows; ++i) hx[size_t(i)] = 0.01f * float((i % 11) - 5);
        for (int t = 0; t < rows; ++t)
            gemv_typed(0, hw.data(), hx.data() + t * n_in, ref.data() + t * n_out, n_in, n_out, n_out, 1);
        float *dw = nullptr, *dx = nullptr, *dy = nullptr, *dv = nullptr;
        malloc_device(&dw, hw.size() * 4);
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dy, hy.size() * 4);
        malloc_device(&dv, hv.size() * 4);
        memcpy_sync(dw, hw.data(), hw.size() * 4, kHostToDevice);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::poly::gemm_f32(nullptr, dw, dx, dy, n_in, n_out, n_out, rows);
        strata::poly::gemv_f32(dw, dx, dv, n_in, n_out, n_out, rows, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        memcpy_sync(hv.data(), dv, hv.size() * 4, kDeviceToHost);
        bool ok_mm = true, ok_mv = true;
        float worst_mm = 0.0f, worst_mv = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            ok_mm = ok_mm && close(hy[i], ref[i], 5e-4f);
            ok_mv = ok_mv && close(hv[i], ref[i], 5e-4f);
            worst_mm = std::max(worst_mm, std::fabs(hy[i] - ref[i]));
            worst_mv = std::max(worst_mv, std::fabs(hv[i] - ref[i]));
        }
        if (!ok_mm) std::fprintf(stderr, "gemm_f32_router32 worst %g got %g ref %g\n", worst_mm, hy[0], ref[0]);
        if (!ok_mv) std::fprintf(stderr, "gemv_f32_router32 worst %g got %g ref %g\n", worst_mv, hv[0], ref[0]);
        expect(ok_mm, "gemm_f32_router32");
        expect(ok_mv, "gemv_f32_router32");
        free_device(dw);
        free_device(dx);
        free_device(dy);
        free_device(dv);
    }

    auto mmq_vs_mmvq = [&](int n_in, int n_out, int rows, const char* tag) {
        const size_t rb = size_t(n_in / 256) * 144;
        std::vector<uint8_t> W(size_t(n_out) * rb);
        for (int o = 0; o < n_out; ++o) {
            for (int nb = 0; nb < n_in / 256; ++nb) {
                uint8_t* b = W.data() + size_t(o) * rb + size_t(nb) * 144;
                const uint16_t d = f16_bits(0.02f), dmin = f16_bits(0.01f);
                std::memcpy(b, &d, 2);
                std::memcpy(b + 2, &dmin, 2);
                for (int j = 0; j < 12; ++j) b[4 + j] = uint8_t(1 + ((o + nb + j) % 7));
                for (int j = 0; j < 128; ++j) b[16 + j] = uint8_t((o * 13 + nb * 3 + j * 7) & 255);
            }
        }
        std::vector<float> hx(static_cast<size_t>(rows * n_in));
        for (int i = 0; i < rows * n_in; ++i) hx[size_t(i)] = 0.03f * float((i % 11) - 5);
        std::vector<float> hy(static_cast<size_t>(rows * n_out)), hv(hy.size()), ref(hy.size());
        void *dw = nullptr, *dx = nullptr, *dxq = nullptr;
        float *dy = nullptr, *dv = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dxq, strata::poly::Mmq::q8_bytes(rows, n_in));
        malloc_device(&dy, hy.size() * 4);
        malloc_device(&dv, hv.size() * 4);
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::poly::Mmq mmq;
        strata::poly::Mmq::quantize(static_cast<const float*>(dx), nullptr, dxq, 12, n_in, n_in, rows, nullptr);
        mmq.mul(dw, 12, n_out, n_in, 0, 1, dxq, nullptr, nullptr, rows, rows, dy, n_out, nullptr);
        strata::kernels::native_mmvq(12, dw, dxq, dv, n_in, n_out, rows, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        memcpy_sync(hv.data(), dv, hv.size() * 4, kDeviceToHost);
        std::vector<uint8_t> xq(static_cast<size_t>(rows) * (n_in / 32) * 36);
        memcpy_sync(xq.data(), dxq, xq.size(), kDeviceToHost);
        std::vector<float> ref_mv(ref.size());
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < n_out; ++o) {
                float acc = 0.0f, acc_mv = 0.0f;
                for (int i = 0; i < n_in; ++i) {
                    const float w = dequant_at(W.data() + size_t(o) * rb, 12, n_in, i);
                    acc += mmq_w(w) * f16_round(hx[size_t(r * n_in + i)]);
                    acc_mv += w * q8_1_value(xq.data() + size_t(r) * (n_in / 32) * 36, i);
                }
                ref[size_t(r * n_out + o)] = acc;
                ref_mv[size_t(r * n_out + o)] = acc_mv;
            }
        }
        bool ok_mmq = true, ok_mv = true;
        float worst_mmq = 0.0f, worst_mv = 0.0f, worst_gap = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            ok_mmq = ok_mmq && close(hy[i], ref[i], 8e-3f);
            ok_mv = ok_mv && close(hv[i], ref_mv[i], 8e-3f);
            worst_mmq = std::max(worst_mmq, std::fabs(hy[i] - ref[i]));
            worst_mv = std::max(worst_mv, std::fabs(hv[i] - ref_mv[i]));
            worst_gap = std::max(worst_gap, std::fabs(hy[i] - hv[i]));
        }
        if (!ok_mmq) std::fprintf(stderr, "%s mmq_vs_ref %g mmvq_vs_ref %g mmq_vs_mmvq %g\n", tag, worst_mmq, worst_mv, worst_gap);
        expect(ok_mmq, tag);
        free_device(dw);
        free_device(dx);
        free_device(dxq);
        free_device(dy);
        free_device(dv);
    };
    mmq_vs_mmvq(2048, 1024, 32, "mmq_q4k_gu_32");
    mmq_vs_mmvq(512, 2048, 32, "mmq_q4k_dn_32");

    auto mmq_q8_rows = [&](int n_in, int n_out, int rows, const char* tag) {
        std::vector<uint8_t> W(static_cast<size_t>(n_out) * size_t(n_in / 32) * 34);
        for (int o = 0; o < n_out; ++o) {
            for (int nb = 0; nb < n_in / 32; ++nb) {
                uint8_t* b = W.data() + (size_t(o) * size_t(n_in / 32) + size_t(nb)) * 34;
                const uint16_t d = f16_bits(0.02f);
                std::memcpy(b, &d, 2);
                for (int j = 0; j < 32; ++j) b[2 + j] = uint8_t(int8_t((o + nb + j) % 11 - 5));
            }
        }
        std::vector<float> hx(static_cast<size_t>(rows * n_in));
        for (int i = 0; i < rows * n_in; ++i) hx[size_t(i)] = 0.03f * float((i % 13) - 6);
        std::vector<float> hy(static_cast<size_t>(rows * n_out)), hv(hy.size()), ref(hy.size());
        void *dw = nullptr, *dx = nullptr, *dxq = nullptr;
        float *dy = nullptr, *dv = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dxq, strata::poly::Mmq::q8_bytes(rows, n_in));
        malloc_device(&dy, hy.size() * 4);
        malloc_device(&dv, hv.size() * 4);
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        strata::poly::Mmq mmq;
        strata::poly::Mmq::quantize(static_cast<const float*>(dx), nullptr, dxq, 8, n_in, n_in, rows, nullptr);
        mmq.mul(dw, 8, n_out, n_in, 0, 1, dxq, nullptr, nullptr, rows, rows, dy, n_out, nullptr);
        strata::kernels::native_mmvq(8, dw, dxq, dv, n_in, n_out, rows, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        memcpy_sync(hv.data(), dv, hv.size() * 4, kDeviceToHost);
        std::vector<uint8_t> xq(static_cast<size_t>(rows) * size_t(n_in / 32) * 36);
        memcpy_sync(xq.data(), dxq, xq.size(), kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        int worst_row = 0;
        for (int r = 0; r < rows; ++r) {
            float row_worst = 0.0f;
            for (int o = 0; o < n_out; ++o) {
                float acc = 0.0f, acc_mv = 0.0f;
                for (int i = 0; i < n_in; ++i) {
                    const float w = dequant_at(W.data() + size_t(o) * size_t(n_in / 32) * 34, 8, n_in, i);
                    acc += mmq_w(w) * f16_round(hx[size_t(r * n_in + i)]);
                    acc_mv += w * q8_1_value(xq.data() + size_t(r) * size_t(n_in / 32) * 36, i);
                }
                ref[size_t(r * n_out + o)] = acc;
                const float dmm = std::fabs(hy[size_t(r * n_out + o)] - acc);
                const float dmv = std::fabs(hv[size_t(r * n_out + o)] - acc_mv);
                row_worst = std::max(row_worst, std::max(dmm, dmv));
                ok = ok && close(hy[size_t(r * n_out + o)], acc, 8e-3f) &&
                     close(hv[size_t(r * n_out + o)], acc_mv, 8e-3f);
            }
            if (row_worst > worst) {
                worst = row_worst;
                worst_row = r;
            }
        }
        if (!ok) std::fprintf(stderr, "%s worst %g row %d\n", tag, worst, worst_row);
        expect(ok, tag);
        free_device(dw);
        free_device(dx);
        free_device(dxq);
        free_device(dy);
        free_device(dv);
    };
    mmq_q8_rows(2048, 12288, 32, "mmq_q8_gdn_qkv_32");
    mmq_q8_rows(4096, 2048, 32, "mmq_q8_gdn_wo_32");

    {
        const int channels = 8192, rows = 32;
        std::vector<float> hx(static_cast<size_t>(rows * channels)), hw(static_cast<size_t>(channels * 4)),
            href(hx.size()), hgot(hx.size());
        std::vector<float> hst(static_cast<size_t>(channels * 3), 0.0f), hst2(hst);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.01f * float(int(i % 17) - 8);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = 0.05f * float(int(i % 9) - 4);
        auto conv_ref = [&](std::vector<float>& state, int r0, int n) {
            for (int t = 0; t < n; ++t) {
                for (int c = 0; c < channels; ++c) {
                    float s0 = state[size_t(c) * 3], s1 = state[size_t(c) * 3 + 1], s2 = state[size_t(c) * 3 + 2];
                    const float v = hx[size_t(r0 + t) * size_t(channels) + size_t(c)];
                    const float y = s0 * hw[size_t(c) * 4] + s1 * hw[size_t(c) * 4 + 1] + s2 * hw[size_t(c) * 4 + 2] +
                                    v * hw[size_t(c) * 4 + 3];
                    href[size_t(r0 + t) * size_t(channels) + size_t(c)] = y / (1.0f + std::exp(-y));
                    state[size_t(c) * 3] = s1;
                    state[size_t(c) * 3 + 1] = s2;
                    state[size_t(c) * 3 + 2] = v;
                }
            }
        };
        conv_ref(hst, 0, rows);
        float *dx = nullptr, *dw = nullptr, *ds = nullptr, *dy = nullptr;
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dw, hw.size() * 4);
        malloc_device(&ds, hst2.size() * 4);
        malloc_device(&dy, hgot.size() * 4);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        memcpy_sync(dw, hw.data(), hw.size() * 4, kHostToDevice);
        memcpy_sync(ds, hst2.data(), hst2.size() * 4, kHostToDevice);
        strata::poly::conv4_silu(dx, ds, dw, dy, channels, rows, nullptr, nullptr, 0, 0, 0, nullptr);
        memcpy_sync(hgot.data(), dy, hgot.size() * 4, kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        int worst_row = 0;
        for (int r = 0; r < rows; ++r) {
            float row_worst = 0.0f;
            for (int c = 0; c < channels; ++c) {
                const float d = std::fabs(hgot[size_t(r * channels + c)] - href[size_t(r * channels + c)]);
                row_worst = std::max(row_worst, d);
                ok = ok && close(hgot[size_t(r * channels + c)], href[size_t(r * channels + c)], 2e-4f);
            }
            if (row_worst > worst) {
                worst = row_worst;
                worst_row = r;
            }
        }
        if (!ok) std::fprintf(stderr, "conv4_rows32 worst %g row %d\n", worst, worst_row);
        expect(ok, "conv4_rows32");
        free_device(dx);
        free_device(dw);
        free_device(ds);
        free_device(dy);
    }

    {
        const int dim = 128, n_head = 32, k_heads = 16, rows = 32;
        const int conv_dim = (2 * k_heads + n_head) * dim;
        const size_t qn = size_t(conv_dim);
        std::vector<float> hqkv(static_cast<size_t>(rows) * qn), halpha(static_cast<size_t>(rows * n_head)),
            hbeta(halpha.size());
        std::vector<float> hdt(static_cast<size_t>(n_head)), h_a(static_cast<size_t>(n_head)),
            hs(static_cast<size_t>(n_head * dim * dim), 0.0f), hs2(hs);
        std::vector<float> hz(static_cast<size_t>(rows * n_head * dim)), hon(static_cast<size_t>(dim)), href(hz.size()),
            hgot(hz.size());
        for (size_t i = 0; i < hqkv.size(); ++i) hqkv[i] = 0.02f * float(int(i % 13) - 6);
        for (size_t i = 0; i < halpha.size(); ++i) {
            halpha[i] = 0.1f * float(int(i % 7) - 3);
            hbeta[i] = 0.05f * float(int(i % 5) - 2);
        }
        for (int h = 0; h < n_head; ++h) {
            hdt[size_t(h)] = 0.01f * float(h % 5);
            h_a[size_t(h)] = -0.5f - 0.01f * float(h % 3);
        }
        for (size_t i = 0; i < hz.size(); ++i) hz[i] = 0.03f * float(int(i % 11) - 5);
        for (int i = 0; i < dim; ++i) hon[size_t(i)] = 1.0f;
        float *dq = nullptr, *da = nullptr, *db = nullptr, *ddt = nullptr, *dA = nullptr, *ds = nullptr, *dz = nullptr,
              *don = nullptr, *dout = nullptr;
        malloc_device(&dq, hqkv.size() * 4);
        malloc_device(&da, halpha.size() * 4);
        malloc_device(&db, hbeta.size() * 4);
        malloc_device(&ddt, hdt.size() * 4);
        malloc_device(&dA, h_a.size() * 4);
        malloc_device(&ds, hs.size() * 4);
        malloc_device(&dz, hz.size() * 4);
        malloc_device(&don, hon.size() * 4);
        malloc_device(&dout, hgot.size() * 4);
        memcpy_sync(dq, hqkv.data(), hqkv.size() * 4, kHostToDevice);
        memcpy_sync(da, halpha.data(), halpha.size() * 4, kHostToDevice);
        memcpy_sync(db, hbeta.data(), hbeta.size() * 4, kHostToDevice);
        memcpy_sync(ddt, hdt.data(), hdt.size() * 4, kHostToDevice);
        memcpy_sync(dA, h_a.data(), h_a.size() * 4, kHostToDevice);
        memcpy_sync(ds, hs.data(), hs.size() * 4, kHostToDevice);
        memcpy_sync(dz, hz.data(), hz.size() * 4, kHostToDevice);
        memcpy_sync(don, hon.data(), hon.size() * 4, kHostToDevice);
        strata::poly::gdn_step_sigmoid(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, 1e-5f, nullptr,
                                       nullptr, 0, 0, 0, nullptr);
        memcpy_sync(hgot.data(), dout, hgot.size() * 4, kDeviceToHost);
        memcpy_sync(dq, hqkv.data(), hqkv.size() * 4, kHostToDevice);
        memcpy_sync(da, halpha.data(), halpha.size() * 4, kHostToDevice);
        memcpy_sync(db, hbeta.data(), hbeta.size() * 4, kHostToDevice);
        memcpy_sync(ds, hs2.data(), hs2.size() * 4, kHostToDevice);
        for (int t = 0; t < rows; ++t) {
            strata::poly::gdn_step_sigmoid(dq + size_t(t) * qn, da + size_t(t * n_head), db + size_t(t * n_head), ddt, dA,
                                           ds, dz + size_t(t * n_head * dim), don, dout + size_t(t * n_head * dim), dim,
                                           n_head, k_heads, 1, 1e-5f, nullptr, nullptr, 0, 0, 0, nullptr);
        }
        memcpy_sync(href.data(), dout, href.size() * 4, kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        int worst_row = 0;
        for (int r = 0; r < rows; ++r) {
            float row_worst = 0.0f;
            for (int i = 0; i < n_head * dim; ++i) {
                const float d = std::fabs(hgot[size_t(r * n_head * dim + i)] - href[size_t(r * n_head * dim + i)]);
                row_worst = std::max(row_worst, d);
                ok = ok && close(hgot[size_t(r * n_head * dim + i)], href[size_t(r * n_head * dim + i)], 2e-3f);
            }
            if (row_worst > worst) {
                worst = row_worst;
                worst_row = r;
            }
        }
        if (!ok) std::fprintf(stderr, "gdn_step_rows32 worst %g row %d\n", worst, worst_row);
        expect(ok, "gdn_step_rows32");
        free_device(dq);
        free_device(da);
        free_device(db);
        free_device(ddt);
        free_device(dA);
        free_device(ds);
        free_device(dz);
        free_device(don);
        free_device(dout);
    }

    {
        const int n_embd = 2048, hc = 4, rows = 32;
        const int channels = n_embd * hc;
        std::vector<float> hk(static_cast<size_t>(rows * channels)), hv(static_cast<size_t>(rows * n_embd)),
            hh(hk.size()), hwk(static_cast<size_t>(channels)), hwq(hwk.size()), hwc(hwk.size());
        std::vector<float> hg(hk.size()), hc_in(hk.size()), hg1(hk.size()), hc1(hk.size());
        for (size_t i = 0; i < hk.size(); ++i) hk[i] = 0.02f * float(int(i % 17) - 8);
        for (size_t i = 0; i < hv.size(); ++i) hv[i] = 0.03f * float(int(i % 13) - 6);
        for (size_t i = 0; i < hh.size(); ++i) hh[i] = 0.01f * float(int(i % 11) - 5);
        for (size_t i = 0; i < hwk.size(); ++i) {
            hwk[i] = 0.9f + 0.01f * float(int(i % 7) - 3);
            hwq[i] = 1.0f + 0.01f * float(int(i % 5) - 2);
            hwc[i] = 0.95f + 0.01f * float(int(i % 9) - 4);
        }
        float *dk = nullptr, *dv = nullptr, *dh = nullptr, *dwk = nullptr, *dwq = nullptr, *dwc = nullptr,
              *dg = nullptr, *dc = nullptr;
        malloc_device(&dk, hk.size() * 4);
        malloc_device(&dv, hv.size() * 4);
        malloc_device(&dh, hh.size() * 4);
        malloc_device(&dwk, hwk.size() * 4);
        malloc_device(&dwq, hwq.size() * 4);
        malloc_device(&dwc, hwc.size() * 4);
        malloc_device(&dg, hg.size() * 4);
        malloc_device(&dc, hc_in.size() * 4);
        memcpy_sync(dk, hk.data(), hk.size() * 4, kHostToDevice);
        memcpy_sync(dv, hv.data(), hv.size() * 4, kHostToDevice);
        memcpy_sync(dh, hh.data(), hh.size() * 4, kHostToDevice);
        memcpy_sync(dwk, hwk.data(), hwk.size() * 4, kHostToDevice);
        memcpy_sync(dwq, hwq.data(), hwq.size() * 4, kHostToDevice);
        memcpy_sync(dwc, hwc.data(), hwc.size() * 4, kHostToDevice);
        strata::poly::q4_ple_gate_norm(dk, dv, dh, dwk, dwq, dwc, dg, dc, n_embd, hc, rows, 1e-5f, nullptr);
        memcpy_sync(hg.data(), dg, hg.size() * 4, kDeviceToHost);
        memcpy_sync(hc_in.data(), dc, hc_in.size() * 4, kDeviceToHost);
        for (int t = 0; t < rows; ++t) {
            strata::poly::q4_ple_gate_norm(dk + size_t(t) * size_t(channels), dv + size_t(t) * size_t(n_embd),
                                           dh + size_t(t) * size_t(channels), dwk, dwq, dwc,
                                           dg + size_t(t) * size_t(channels), dc + size_t(t) * size_t(channels),
                                           n_embd, hc, 1, 1e-5f, nullptr);
        }
        memcpy_sync(hg1.data(), dg, hg1.size() * 4, kDeviceToHost);
        memcpy_sync(hc1.data(), dc, hc1.size() * 4, kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        int worst_row = 0;
        for (int r = 0; r < rows; ++r) {
            float row_worst = 0.0f;
            for (int i = 0; i < channels; ++i) {
                const size_t at = size_t(r) * size_t(channels) + size_t(i);
                const float dgv = std::fabs(hg[at] - hg1[at]);
                const float dcv = std::fabs(hc_in[at] - hc1[at]);
                row_worst = std::max(row_worst, std::max(dgv, dcv));
                ok = ok && close(hg[at], hg1[at], 2e-4f) && close(hc_in[at], hc1[at], 2e-4f);
            }
            if (row_worst > worst) {
                worst = row_worst;
                worst_row = r;
            }
        }
        if (!ok) std::fprintf(stderr, "ple_gate_rows32 worst %g row %d\n", worst, worst_row);
        expect(ok, "ple_gate_rows32");
        free_device(dk);
        free_device(dv);
        free_device(dh);
        free_device(dwk);
        free_device(dwq);
        free_device(dwc);
        free_device(dg);
        free_device(dc);
    }

    {
        const int channels = 8192, conv_k = 4, dil = 3, rows = 32;
        const int hlen = (conv_k - 1) * dil;
        std::vector<float> hx(static_cast<size_t>(rows * channels)), hg(hx.size()), hw(static_cast<size_t>(channels * conv_k)),
            hh(static_cast<size_t>(channels * hlen)), hhid(hx.size()), hhid1(hx.size()), hh1(hh.size());
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.02f * float(int(i % 19) - 9);
        for (size_t i = 0; i < hg.size(); ++i) hg[i] = 0.01f * float(int(i % 15) - 7);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = 0.05f * float(int(i % 11) - 5);
        for (size_t i = 0; i < hh.size(); ++i) hh[i] = 0.03f * float(int(i % 13) - 6);
        for (size_t i = 0; i < hhid.size(); ++i) hhid[i] = 0.04f * float(int(i % 9) - 4);
        hhid1 = hhid;
        hh1 = hh;
        float *dx = nullptr, *dg = nullptr, *dw = nullptr, *ds = nullptr, *dy = nullptr;
        malloc_device(&dx, hx.size() * 4);
        malloc_device(&dg, hg.size() * 4);
        malloc_device(&dw, hw.size() * 4);
        malloc_device(&ds, hh.size() * 4);
        malloc_device(&dy, hhid.size() * 4);
        memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
        memcpy_sync(dg, hg.data(), hg.size() * 4, kHostToDevice);
        memcpy_sync(dw, hw.data(), hw.size() * 4, kHostToDevice);
        memcpy_sync(ds, hh.data(), hh.size() * 4, kHostToDevice);
        memcpy_sync(dy, hhid.data(), hhid.size() * 4, kHostToDevice);
        strata::poly::q4_ple_conv_res(dx, dg, dw, ds, dy, channels, conv_k, dil, rows, nullptr);
        memcpy_sync(hhid.data(), dy, hhid.size() * 4, kDeviceToHost);
        memcpy_sync(hh.data(), ds, hh.size() * 4, kDeviceToHost);
        memcpy_sync(ds, hh1.data(), hh1.size() * 4, kHostToDevice);
        memcpy_sync(dy, hhid1.data(), hhid1.size() * 4, kHostToDevice);
        for (int t = 0; t < rows; ++t) {
            strata::poly::q4_ple_conv_res(dx + size_t(t) * size_t(channels), dg + size_t(t) * size_t(channels), dw, ds,
                                          dy + size_t(t) * size_t(channels), channels, conv_k, dil, 1, nullptr);
        }
        memcpy_sync(hhid1.data(), dy, hhid1.size() * 4, kDeviceToHost);
        memcpy_sync(hh1.data(), ds, hh1.size() * 4, kDeviceToHost);
        bool ok = true;
        float worst = 0.0f;
        int worst_row = 0;
        for (int r = 0; r < rows; ++r) {
            float row_worst = 0.0f;
            for (int c = 0; c < channels; ++c) {
                const float d = std::fabs(hhid[size_t(r * channels + c)] - hhid1[size_t(r * channels + c)]);
                row_worst = std::max(row_worst, d);
                ok = ok && close(hhid[size_t(r * channels + c)], hhid1[size_t(r * channels + c)], 2e-4f);
            }
            if (row_worst > worst) {
                worst = row_worst;
                worst_row = r;
            }
        }
        for (size_t i = 0; i < hh.size(); ++i) ok = ok && close(hh[i], hh1[i], 2e-4f);
        if (!ok) std::fprintf(stderr, "ple_conv_rows32 worst %g row %d\n", worst, worst_row);
        expect(ok, "ple_conv_rows32");
        free_device(dx);
        free_device(dg);
        free_device(dw);
        free_device(ds);
        free_device(dy);
    }

    {
        const int n_embd = 2048, hc = 4, rows = 32, n_out = 16;
        const int cols = n_embd * hc;
        std::vector<float> hr(static_cast<size_t>(rows * cols)), hw(static_cast<size_t>(cols)),
            hxn(hr.size()), href(hr.size()), hinv(static_cast<size_t>(rows * hc)),
            hrec(hr.size()), hgate(hr.size()), hmix(static_cast<size_t>(rows * n_embd)),
            hmix_r(hmix.size());
        for (size_t i = 0; i < hr.size(); ++i) hr[i] = 0.02f * float(int(i % 23) - 11);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = 0.8f + 0.01f * float(int(i % 9) - 4);
        for (size_t i = 0; i < hgate.size(); ++i) hgate[i] = 0.05f * float(int(i % 13) - 6);
        for (int t = 0; t < rows; ++t) {
            for (int s = 0; s < hc; ++s) {
                const float* rr = hr.data() + (size_t(t) * size_t(hc) + size_t(s)) * size_t(n_embd);
                const float inv = rms_inv(rr, n_embd, 1e-5f);
                hinv[size_t(t * hc + s)] = inv;
                for (int i = 0; i < n_embd; ++i) {
                    const size_t at = (size_t(t) * size_t(hc) + size_t(s)) * size_t(n_embd) + size_t(i);
                    href[at] = rr[i] * inv * hw[size_t(s * n_embd + i)];
                }
            }
        }
        float *dr = nullptr, *dwn = nullptr, *dxn = nullptr, *dinv = nullptr, *dgate = nullptr, *dmix = nullptr,
              *dmix_r = nullptr;
        void* dmq = nullptr;
        malloc_device(&dr, hr.size() * 4);
        malloc_device(&dwn, hw.size() * 4);
        malloc_device(&dxn, hxn.size() * 4);
        malloc_device(&dinv, hinv.size() * 4);
        malloc_device(&dgate, hgate.size() * 4);
        malloc_device(&dmix, hmix.size() * 4);
        malloc_device(&dmix_r, hmix_r.size() * 4);
        malloc_device(&dmq, strata::poly::Mmq::q8_bytes(rows, cols));
        memcpy_sync(dr, hr.data(), hr.size() * 4, kHostToDevice);
        memcpy_sync(dwn, hw.data(), hw.size() * 4, kHostToDevice);
        memcpy_sync(dgate, hgate.data(), hgate.size() * 4, kHostToDevice);
        strata::poly::q4_gr_norm_half(dr, dwn, dxn, dmq, n_embd, hc, rows, 1e-5f, nullptr, nullptr);
        memcpy_sync(hxn.data(), dxn, hxn.size() * 4, kDeviceToHost);
        std::vector<uint16_t> halves(static_cast<size_t>(rows * cols));
        memcpy_sync(halves.data(), static_cast<uint8_t*>(dmq) + strata::poly::mmq_halves_at(rows, cols),
                    halves.size() * 2, kDeviceToHost);
        bool ok_xn = true, ok_h = true;
        float worst_xn = 0.0f, worst_h = 0.0f;
        for (size_t i = 0; i < href.size(); ++i) {
            worst_xn = std::max(worst_xn, std::fabs(hxn[i] - href[i]));
            ok_xn = ok_xn && close(hxn[i], href[i], 2e-4f);
            const float hv = f16_round(hxn[i]);
            const float got = f16(halves[i]);
            worst_h = std::max(worst_h, std::fabs(got - hv));
            ok_h = ok_h && close(got, hv, 0.0f);
        }
        if (!ok_xn || !ok_h) std::fprintf(stderr, "gr_norm_half_rows32 xn_worst %g half_worst %g\n", worst_xn, worst_h);
        expect(ok_xn, "gr_norm_half_rows32_xn");
        expect(ok_h, "gr_norm_half_rows32_halves");

        std::vector<uint8_t> W(static_cast<size_t>(n_out) * size_t(cols / 32) * 34);
        for (int o = 0; o < n_out; ++o) {
            for (int nb = 0; nb < cols / 32; ++nb) {
                uint8_t* b = W.data() + (size_t(o) * size_t(cols / 32) + size_t(nb)) * 34;
                const uint16_t d = f16_bits(0.02f);
                std::memcpy(b, &d, 2);
                for (int j = 0; j < 32; ++j) b[2 + j] = uint8_t(int8_t((o + nb + j) % 11 - 5));
            }
        }
        std::vector<float> hy(static_cast<size_t>(rows * n_out)), hyq(hy.size()), ref(hy.size());
        void* dw = nullptr;
        float* dy = nullptr;
        void* dxq = nullptr;
        malloc_device(&dw, W.size());
        malloc_device(&dy, hy.size() * 4);
        malloc_device(&dxq, strata::poly::Mmq::q8_bytes(rows, cols));
        memcpy_sync(dw, W.data(), W.size(), kHostToDevice);
        strata::poly::Mmq mmq;
        mmq.mul(dw, 8, n_out, cols, 0, 1, dmq, nullptr, nullptr, rows, rows, dy, n_out, nullptr);
        memcpy_sync(hy.data(), dy, hy.size() * 4, kDeviceToHost);
        strata::poly::Mmq::quantize(dxn, nullptr, dxq, 8, cols, cols, rows, nullptr);
        mmq.mul(dw, 8, n_out, cols, 0, 1, dxq, nullptr, nullptr, rows, rows, dy, n_out, nullptr);
        memcpy_sync(hyq.data(), dy, hy.size() * 4, kDeviceToHost);
        bool ok_mmq = true, ok_q = true;
        float worst_mmq = 0.0f, worst_q = 0.0f;
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < n_out; ++o) {
                float acc = 0.0f;
                for (int i = 0; i < cols; ++i)
                    acc += mmq_w(dequant_at(W.data() + size_t(o) * size_t(cols / 32) * 34, 8, cols, i)) *
                           f16_round(hxn[size_t(r * cols + i)]);
                ref[size_t(r * n_out + o)] = acc;
                const float dmm = std::fabs(hy[size_t(r * n_out + o)] - acc);
                const float dq = std::fabs(hy[size_t(r * n_out + o)] - hyq[size_t(r * n_out + o)]);
                worst_mmq = std::max(worst_mmq, dmm);
                worst_q = std::max(worst_q, dq);
                ok_mmq = ok_mmq && close(hy[size_t(r * n_out + o)], acc, 8e-3f);
                ok_q = ok_q && close(hy[size_t(r * n_out + o)], hyq[size_t(r * n_out + o)], 8e-3f);
            }
        }
        if (!ok_mmq || !ok_q) std::fprintf(stderr, "gr_half_mmq_rows32 vs_ref %g vs_quant %g\n", worst_mmq, worst_q);
        expect(ok_mmq, "gr_half_mmq_rows32");
        expect(ok_q, "gr_half_mmq_eq_quantize");

        std::memset(hxn.data(), 0, hxn.size() * 4);
        memcpy_sync(dxn, hxn.data(), hxn.size() * 4, kHostToDevice);
        strata::poly::q4_gr_norm_half(dr, dwn, dxn, dmq, n_embd, hc, rows, 1e-5f, nullptr, dinv);
        memcpy_sync(hinv.data(), dinv, hinv.size() * 4, kDeviceToHost);
        bool ok_inv = true, ok_rec = true;
        float worst_inv = 0.0f, worst_rec = 0.0f;
        for (int t = 0; t < rows; ++t) {
            for (int s = 0; s < hc; ++s) {
                const float* rr = hr.data() + (size_t(t) * size_t(hc) + size_t(s)) * size_t(n_embd);
                const float inv = rms_inv(rr, n_embd, 1e-5f);
                worst_inv = std::max(worst_inv, std::fabs(hinv[size_t(t * hc + s)] - inv));
                ok_inv = ok_inv && close(hinv[size_t(t * hc + s)], inv, 2e-4f);
                for (int i = 0; i < n_embd; ++i) {
                    const size_t at = (size_t(t) * size_t(hc) + size_t(s)) * size_t(n_embd) + size_t(i);
                    hrec[at] = rr[i] * hinv[size_t(t * hc + s)] * hw[size_t(s * n_embd + i)];
                    worst_rec = std::max(worst_rec, std::fabs(hrec[at] - href[at]));
                    ok_rec = ok_rec && close(hrec[at], href[at], 2e-4f);
                }
            }
        }
        if (!ok_inv || !ok_rec) std::fprintf(stderr, "gr_no_xn_rows32 inv_worst %g rec_worst %g\n", worst_inv, worst_rec);
        expect(ok_inv, "gr_no_xn_rows32_inv");
        expect(ok_rec, "gr_no_xn_rows32_recon");

        memcpy_sync(dxn, href.data(), href.size() * 4, kHostToDevice);
        strata::poly::q4_gr_gate_mean_quant(dxn, dgate, dmix, nullptr, n_embd, hc, rows, nullptr);
        strata::poly::q4_gr_gate_mean_r(dr, dinv, dwn, dgate, dmix_r, nullptr, n_embd, hc, rows, nullptr);
        memcpy_sync(hmix.data(), dmix, hmix.size() * 4, kDeviceToHost);
        memcpy_sync(hmix_r.data(), dmix_r, hmix_r.size() * 4, kDeviceToHost);
        bool ok_mean = true;
        float worst_mean = 0.0f;
        for (size_t i = 0; i < hmix.size(); ++i) {
            worst_mean = std::max(worst_mean, std::fabs(hmix[i] - hmix_r[i]));
            ok_mean = ok_mean && close(hmix[i], hmix_r[i], 2e-4f);
        }
        if (!ok_mean) std::fprintf(stderr, "gr_gate_mean_r_rows32 worst %g\n", worst_mean);
        expect(ok_mean, "gr_gate_mean_r_rows32");

        free_device(dr);
        free_device(dwn);
        free_device(dxn);
        free_device(dinv);
        free_device(dgate);
        free_device(dmix);
        free_device(dmix_r);
        free_device(dmq);
        free_device(dw);
        free_device(dy);
        free_device(dxq);
    }

    if (g_fail) {
        std::fprintf(stderr, "%d kernel parity checks failed\n", g_fail);
        return 1;
    }
    std::printf("poly_vk_kernel_parity ok\n");
    return 0;
}
