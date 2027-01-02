// Vulkan MMQ: prompt products of half-rounded quantized weights against half rows, with optional expert bounds.
#include "uma.hpp"
#include "vk/runtime_internal.hpp"

#include "poly/mmq.hpp"
#include "poly/qwen4_kernels.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace strata::poly {
namespace {

int mmq_block(int type) {
    switch (type) {
        case 2:
        case 6:
        case 8:
        case 10:
        case 11:
        case 12:
        case 13:
        case 14:
        case 20:
        case 23:
            return strata::vk::uma::block_elems(type);
        default:
            return 0;
    }
}

float* gather_scratch(size_t n) {
    static float* p = nullptr;
    static size_t cap = 0;
    if (n > cap) {
        if (p && !strata::gpu::stream_capturing(nullptr)) strata::gpu::free_device(p);
        p = nullptr;
        if (strata::gpu::malloc_device(reinterpret_cast<void**>(&p), n * 4) != strata::gpu::kSuccess)
            throw std::runtime_error("mmq vulkan gather scratch");
        cap = n;
    }
    return p;
}

bool window_covers(const void* p, size_t bytes) {
    if (!p || bytes == 0) return false;
    strata::vk::BufRef r;
    return strata::vk::lookup(p, bytes, &r) && r.size >= bytes;
}

void launch_mul_once(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                     const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
                     int64_t ld_dst, void* stream, const int32_t* from) {
    strata::vk::Push p;
    p.i(ggml_type);
    p.i(int(w_rows));
    p.i(int(w_cols));
    p.i(n);
    p.i(int(total_rows));
    p.i(int(max_rows));
    p.i(int(ld_dst));
    p.i(bounds ? 1 : 0);
    p.i(ids ? 1 : 0);
    p.i(0);
    p.i(from ? 1 : 0);
    p.i(int(stride));
    p.i(int(uint64_t(stride) >> 32));
    const uint32_t gx = uint32_t((w_rows + 7) / 8);
    const uint32_t gy = uint32_t((max_rows + 7) / 8);
    strata::vk::run("mmq", gx, gy, uint32_t(n), {w, xq, dst, bounds, ids, nullptr, from}, p, stream);
}

void launch_mul(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
                int64_t ld_dst, void* stream, const int32_t* from, const int64_t* at) {
    if (n <= 0 || max_rows <= 0 || total_rows <= 0) return;
    if (!mmq_block(ggml_type) || w_cols % mmq_block(ggml_type))
        throw std::runtime_error("Mmq::mul: unsupported type or shape");
    if (w_cols % 32) throw std::runtime_error("Mmq::mul: columns of whole 32-value blocks");
    const size_t rb = strata::vk::uma::row_bytes(ggml_type, int(w_cols));
    const size_t mat = size_t(w_rows) * rb;
    if (!w || rb == 0 || mat == 0) throw std::runtime_error("Mmq::mul: empty weight matrix");

    // Imported UMA allocations are bound as ~1 GiB storage windows.  A dispatch sees only the
    // window that contains `w`, so an expert run or mul_at table that walks into the next window
    // must be split.  `at` holds byte offsets from `w` and is resolved on the host (UMA).
    const int64_t* host_at = nullptr;
    if (at) {
        strata::vk::uma::sync();
        host_at = at;
    }
    auto expert_ptr = [&](int e) -> const void* {
        if (host_at) return static_cast<const uint8_t*>(w) + host_at[e];
        return static_cast<const uint8_t*>(w) + size_t(e) * stride;
    };

    bool split = at != nullptr;
    if (!split && n > 1) {
        const size_t span = size_t(n - 1) * stride + mat;
        split = !window_covers(w, span);
    } else if (!split && !window_covers(w, mat)) {
        throw std::runtime_error("Mmq::mul: weight matrix spans Vulkan storage windows");
    }
    if (!split) {
        launch_mul_once(w, ggml_type, w_rows, w_cols, stride, n, xq, bounds, ids, total_rows, max_rows, dst, ld_dst,
                        stream, from);
    } else {
        int e = 0;
        while (e < n) {
            const void* we = expert_ptr(e);
            if (!window_covers(we, mat))
                throw std::runtime_error("Mmq::mul: expert matrix spans Vulkan storage windows");
            int m = 1;
            if (!host_at && stride != 0) {
                while (e + m < n) {
                    const size_t span = size_t(m) * stride + mat;
                    if (!window_covers(we, span)) break;
                    ++m;
                }
            }
            launch_mul_once(we, ggml_type, w_rows, w_cols, host_at ? 0 : stride, m, xq, bounds ? bounds + e : nullptr,
                            ids, total_rows, max_rows, dst, ld_dst, stream, from);
            e += m;
        }
    }
}

}  // namespace

Mmq::Mmq() = default;
Mmq::~Mmq() = default;

bool Mmq::fits(int ggml_type, int64_t w_rows, int64_t w_cols) {
    const int be = mmq_block(ggml_type);
    return be && w_rows > 0 && w_cols > 0 && w_cols % be == 0;
}
size_t Mmq::q8_bytes(int64_t rows, int64_t cols) {
    const int64_t c = (cols + 31) / 32 * 32;
    const size_t q8 = (size_t) rows * (size_t) (c / 32) * 36;
    const size_t halves_at = (q8 + 255) / 256 * 256;
    return halves_at + (size_t) (rows + 8) * (size_t) c * 2;
}
bool Mmq::half_sums(int) { return false; }
bool Mmq::split_exact(int, int64_t) { return true; }
bool Mmq::reads_by_index(int, int64_t) { return false; }
bool Mmq::int8(int ggml_type, int64_t w_cols) { return mmq_block(ggml_type) && w_cols % 32 == 0; }
bool Mmq::nvfp4(int, int64_t) { return false; }
bool Mmq::nvfp4_fast() { return false; }
bool Mmq::swiglu_nvfp4(const float*, void*, int, int, int64_t, float, float, float, const int32_t*, const float*,
                       const float*, void*) {
    return false;
}
void Mmq::quantize(const float* x, const int32_t* ids, void* xq, int, int64_t cols, int64_t ld, int64_t rows,
                   void* stream) {
    if (rows <= 0) return;
    if (cols % 32) throw std::runtime_error("Mmq::quantize: rows of whole 32-value blocks");
    const float* src = x;
    if (ids || ld != cols) {
        float* tmp = gather_scratch(size_t(rows) * size_t(cols));
        strata::vk::Push p;
        p.i(int(cols));
        p.i(int(ld));
        p.i(int(rows));
        p.i(ids ? 1 : 0);
        strata::vk::run_n("mmq_gather", uint32_t((size_t(rows) * size_t(cols) + 255) / 256), {x, ids, tmp}, p, stream);
        src = tmp;
    }
    strata::kernels::native_quantize_q8_1(src, xq, int(cols), int(rows), stream);
    auto* yh = static_cast<uint8_t*>(xq) + mmq_halves_at(rows, cols);
    strata::vk::Push hp;
    hp.i(int(rows * cols));
    strata::vk::run_n("mmq_half", uint32_t((size_t(rows) * size_t(cols) + 255) / 256), {src, yh}, hp, stream);
}
bool Mmq::supports_quantize_slice(int, int64_t) { return false; }
void Mmq::quantize_slice(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, int64_t, int64_t, void*) {
    throw std::runtime_error("Mmq::quantize_slice is not supported on Vulkan");
}
bool Mmq::supports_quantize_bf16_slice(int, int64_t) { return false; }
void Mmq::quantize_bf16_slice(const uint16_t*, const int32_t*, void*, int, int64_t, int64_t, int64_t, int64_t, int64_t,
                              void*) {
    throw std::runtime_error("Mmq::quantize_bf16_slice is not supported on Vulkan");
}
void Mmq::mul(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
              const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst,
              void* stream, const int32_t* from) {
    launch_mul(w, ggml_type, w_rows, w_cols, stride, n, xq, bounds, ids, total_rows, max_rows, dst, ld_dst, stream, from,
               nullptr);
}
void Mmq::mul_at(const void* w, const int64_t* at, int ggml_type, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                 const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
                 int64_t ld_dst, void* stream, const int32_t* from, bool) {
    launch_mul(w, ggml_type, w_rows, w_cols, 0, n, xq, bounds, ids, total_rows, max_rows, dst, ld_dst, stream, from, at);
}
bool Mmq::mul_scatter(const void*, int, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*,
                      const float*, int64_t, int64_t, float*, int64_t, void*, const int32_t*) const {
    return false;
}
bool Mmq::mul_at_scatter(const void*, const int64_t*, int, int64_t, int64_t, int, const void*, const int32_t*,
                         const int32_t*, const float*, int64_t, int64_t, float*, int64_t, void*,
                         const int32_t*, bool) const {
    return false;
}
bool Mmq::swiglu_fits(int ggml_type, int64_t w_rows, int64_t w_cols) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_VK_MMQ_SWIGLU");
        return !(v && v[0] == '0');
    }();
    return on && fits(ggml_type, w_rows, w_cols) && w_cols % 256 == 0 && w_rows % 2 == 0 &&
           (ggml_type == 12 || ggml_type == 13 || ggml_type == 14);
}
void Mmq::mul_swiglu(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                     const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, void* xq_out,
                     int64_t out_rows, float limit, void* stream) {
    if (!swiglu_fits(ggml_type, w_rows, w_cols)) throw std::runtime_error("Mmq::mul_swiglu: not for this matrix");
    if (n <= 0 || max_rows <= 0 || out_rows <= 0) return;
    const int64_t rows = std::max(total_rows, out_rows);
    static float* scratch = nullptr;
    static size_t cap = 0;
    const size_t need = size_t(rows) * size_t(w_rows);
    if (need > cap) {
        if (scratch && !strata::gpu::stream_capturing(nullptr)) strata::gpu::free_device(scratch);
        scratch = nullptr;
        if (strata::gpu::malloc_device(reinterpret_cast<void**>(&scratch), need * 4) != strata::gpu::kSuccess)
            throw std::runtime_error("Mmq::mul_swiglu scratch");
        cap = need;
    }
    Mmq mmq;
    mmq.mul(w, ggml_type, w_rows, w_cols, stride, n, xq, bounds, ids, total_rows, max_rows, scratch, w_rows, stream);
    swiglu_clamp_i8_rows(scratch, xq_out, int(w_rows / 2), int(out_rows), limit, stream, nullptr);
}
bool Mmq::half_fits(int, int64_t, int64_t) { return false; }
void Mmq::mul_half(const void*, int, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*, int64_t,
                   int64_t, void*, int64_t, void*) {
    throw std::runtime_error("Mmq::mul_half is not supported on Vulkan");
}
Mmq::Work Mmq::work(int, int64_t, int64_t, int64_t, bool, int64_t) { return {}; }
void Mmq::give(float*, size_t, void*, size_t, void*) {}

}  // namespace strata::poly
