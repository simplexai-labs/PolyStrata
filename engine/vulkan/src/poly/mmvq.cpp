// Quantized matrix-vector products on Vulkan.  Q8_1 layout matches native_mmvq.hpp.
#include "uma.hpp"
#include "vk/runtime_internal.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::kernels {
namespace {
using namespace strata::vk::uma;

int g_b6_rows = -1;
bool g_multi_exact = true;

struct BdaTab {
    uint64_t* ptr = nullptr;
    int n = 0;
    std::vector<const void*> host;
};
std::unordered_map<const void*, BdaTab> g_bda;

void launch_mmvq(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!block_elems(type)) throw std::invalid_argument("strata-poly vulkan: no MMVQ for GGML type " + std::to_string(type));
    if (n_in <= 0 || n_in % block_elems(type) || n_out <= 0)
        throw std::invalid_argument("native MMVQ shape");
    strata::vk::Push p;
    p.i(type);
    p.i(n_in);
    p.i(n_out);
    p.i(ncols);
    strata::vk::run_n("mmvq", uint32_t(ncols) * uint32_t(n_out), {w, x, y}, p, stream);
}

int table_len(const void* const* table) {
    strata::vk::BufRef r;
    int n = 0;
    while (n < 8192 && strata::vk::lookup(table, size_t(n + 1) * sizeof(void*), &r)) ++n;
    return n;
}

uint64_t* fill_bda(const void* const* table) {
    const int n = table_len(table);
    if (n <= 0) return nullptr;
    BdaTab& slot = g_bda[table];
    bool dirty = !slot.ptr || slot.n < n || int(slot.host.size()) != n;
    if (!dirty) {
        for (int e = 0; e < n; ++e) {
            if (slot.host[size_t(e)] != table[e]) {
                dirty = true;
                break;
            }
        }
    }
    if (!dirty) return slot.ptr;
    if (!slot.ptr || slot.n < n) {
        if (slot.ptr) strata::gpu::free_device(slot.ptr);
        slot.ptr = nullptr;
        if (strata::gpu::malloc_device(&slot.ptr, size_t(n) * sizeof(uint64_t)) != strata::gpu::kSuccess) return nullptr;
        slot.n = n;
    }
    if (!strata::gpu::stream_capturing(nullptr)) strata::gpu::device_synchronize();
    slot.host.resize(size_t(n));
    for (int e = 0; e < n; ++e) {
        uint64_t addr = 0;
        slot.host[size_t(e)] = table[e];
        if (table[e]) strata::vk::device_address(table[e], &addr);
        slot.ptr[e] = addr;
    }
    return slot.ptr;
}
}  // namespace

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    if (n_in <= 0 || n_in % 32 || ncols < 1) throw std::invalid_argument("native Q8_1 shape");
    return size_t(ncols) * size_t(n_in / 32) * 36;
}

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }
void native_mmvq_set_b6_rows(int mode) { g_b6_rows = mode; }
int native_mmvq_b6_rows() {
    if (g_b6_rows < 0) {
        const char* v = std::getenv("STRATA_B6_MMVQ_ROWS");
        g_b6_rows = v ? std::atoi(v) : 0;
    }
    return g_b6_rows;
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 32 || ncols < 1) throw std::invalid_argument("native_quantize_q8_1 shape");
    strata::vk::Push p;
    p.i(n_in);
    p.i(ncols);
    strata::vk::run_n("quant_q8", uint32_t(ncols) * uint32_t(n_in / 32), {x, x_q8_1}, p, stream);
}

void native_add_rms_norm_q8_1(float* x, const float* add, const float* w, float* y, void* y_q8_1, int n, int rows,
                              float eps, int, void* stream) {
    if (add) strata::poly::axpy(add, 1.0f, x, n * rows, true, stream);
    strata::poly::rms_norm(x, w, y, n, rows, eps, stream, 0);
    native_quantize_q8_1(y, y_q8_1, n, rows, stream);
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1, int n_in, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 32 || ncols < 1) throw std::invalid_argument("native_swiglu_quantize_q8_1 shape");
    strata::vk::Push p;
    p.i(n_in);
    p.i(ncols);
    p.i(0);
    p.i(0);
    p.i(0);
    p.i(0);
    p.f(1.0e30f);
    strata::vk::run_n("swiglu_q8", uint32_t(ncols) * uint32_t(n_in / 32), {gate, up, x_q8_1, nullptr, nullptr, nullptr},
                      p, stream);
}

void native_quantize_q8_1_many(const float* const* x, void* const* q, int count, int n_in, void* stream) {
    for (int i = 0; i < count; ++i) native_quantize_q8_1(x[i], q[i], n_in, 1, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept { return strata::vk::uma::block_elems(ggml_type) != 0; }

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    const size_t rb = strata::vk::uma::row_bytes(ggml_type, n_in);
    if (!rb) throw std::invalid_argument("native MMVQ weight bytes");
    return rb * size_t(n_out);
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                 void* stream) {
    launch_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in,
                      int n_out, int ncols, void* stream, int n_out2) {
    native_mmvq(ggml_type, w1, x_q8_1, y1, n_in, n_out, ncols, stream);
    native_mmvq(ggml_type, w2, x_q8_1, y2, n_in, n_out2 > 0 ? n_out2 : n_out, ncols, stream);
    return true;
}

bool native_mmvq_slots(int ggml_type, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream) {
    if (!native_mmvq_supported(ggml_type)) return false;
    if (count < 1 || count > kMmvqSlotsMax) throw std::invalid_argument("native_mmvq_slots shape");
    static uint64_t* tw = nullptr;
    static uint64_t* tx = nullptr;
    static uint64_t* ty = nullptr;
    static int cap = 0;
    if (count > cap) {
        if (!strata::gpu::stream_capturing(nullptr)) {
            if (tw) strata::gpu::free_device(tw);
            if (tx) strata::gpu::free_device(tx);
            if (ty) strata::gpu::free_device(ty);
        }
        tw = tx = ty = nullptr;
        const size_t bytes = size_t(kMmvqSlotsMax) * sizeof(uint64_t);
        if (strata::gpu::malloc_device(&tw, bytes) != strata::gpu::kSuccess ||
            strata::gpu::malloc_device(&tx, bytes) != strata::gpu::kSuccess ||
            strata::gpu::malloc_device(&ty, bytes) != strata::gpu::kSuccess)
            throw std::runtime_error("native_mmvq_slots tables");
        cap = kMmvqSlotsMax;
    }
    if (!strata::gpu::stream_capturing(nullptr)) strata::gpu::device_synchronize();
    bool ok = true;
    for (int i = 0; i < count; ++i) {
        uint64_t aw = 0, ax = 0, ay = 0;
        if (!slots.w[i] || !slots.x[i] || !slots.y[i] || !strata::vk::device_address(slots.w[i], &aw) ||
            !strata::vk::device_address(slots.x[i], &ax) || !strata::vk::device_address(slots.y[i], &ay))
            ok = false;
        tw[i] = aw;
        tx[i] = ax;
        ty[i] = ay;
    }
    if (ok) {
        strata::vk::Push p;
        p.i(ggml_type);
        p.i(n_in);
        p.i(n_out);
        p.i(count);
        strata::vk::run_n("mmvq_slots", uint32_t(count) * uint32_t(n_out), {tw, tx, ty}, p, stream);
        return true;
    }
    for (int i = 0; i < count; ++i) native_mmvq(ggml_type, slots.w[i], slots.x[i], slots.y[i], n_in, n_out, 1, stream);
    return true;
}

bool native_mmvq_ids_supported(int ggml_type) { return native_mmvq_supported(ggml_type); }
void native_mmvq_ids_group(const int32_t*, int, void*, void*) {}

bool native_mmvq_ids(int ggml_type, const MmvqIds& ids, int count, int n_in, int n_out, void* stream) {
    if (!native_mmvq_supported(ggml_type)) return false;
    if (count < 1 || ids.x_every < 1) throw std::invalid_argument("native_mmvq_ids shape");
    if (uint64_t* bda = fill_bda(ids.table)) {
        strata::vk::Push p;
        p.i(ggml_type);
        p.i(n_in);
        p.i(n_out);
        p.i(count);
        p.i(ids.x_every);
        p.i(int(ids.x_stride));
        p.i(int(ids.y_stride));
        p.i(int(ids.offset));
        strata::vk::run_n("mmvq_ids", uint32_t(count) * uint32_t(n_out), {bda, ids.ids, ids.x, ids.y}, p, stream);
        return true;
    }
    strata::vk::uma::sync();
    const int every = ids.x_every > 0 ? ids.x_every : 1;
    for (int j = 0; j < count; ++j) {
        const int e = ids.ids[j];
        const auto* w = static_cast<const uint8_t*>(ids.table[e]) + ids.offset;
        const auto* x = static_cast<const uint8_t*>(ids.x) + size_t(j / every) * ids.x_stride;
        float* y = ids.y + size_t(j) * ids.y_stride;
        native_mmvq(ggml_type, w, x, y, n_in, n_out, 1, stream);
    }
    return true;
}

bool native_mmvq_many_fits(int ggml_type, const NativeMmvqMany& m, int n_in) {
    if (!native_mmvq_supported(ggml_type) || n_in <= 0 || n_in % strata::vk::uma::block_elems(ggml_type)) return false;
    if (m.count < 1 || m.count > 8) return false;
    for (int i = 0; i < m.count; ++i) {
        if (!m.w[i] || !m.x_q8_1[i] || !m.y[i] || m.n_out[i] <= 0) return false;
    }
    return true;
}

void native_mmvq_many(int ggml_type, const NativeMmvqMany& m, int n_in, void* stream) {
    if (!native_mmvq_many_fits(ggml_type, m, n_in)) throw std::invalid_argument("native_mmvq_many");
    for (int i = 0; i < m.count; ++i) native_mmvq(ggml_type, m.w[i], m.x_q8_1[i], m.y[i], n_in, m.n_out[i], 1, stream);
}

namespace {
bool mixed_fit(const int* types, const NativeMmvqMany& m, int n_in) {
    if (!types || m.count < 1 || m.count > 8 || n_in <= 0) return false;
    for (int i = 0; i < m.count; ++i) {
        const int be = strata::vk::uma::block_elems(types[i]);
        if (!be || n_in % be) return false;
        if (!m.w[i] || !m.x_q8_1[i] || !m.y[i] || m.n_out[i] <= 0) return false;
    }
    return true;
}
}  // namespace

bool native_mmvq_mixed_fits(const int* types, const NativeMmvqMany& m, int n_in) { return mixed_fit(types, m, n_in); }

bool native_mmvq_mixed(const int* types, const NativeMmvqMany& m, int n_in, void* stream) {
    if (!native_mmvq_mixed_fits(types, m, n_in)) return false;
    for (int i = 0; i < m.count; ++i) native_mmvq(types[i], m.w[i], m.x_q8_1[i], m.y[i], n_in, m.n_out[i], 1, stream);
    return true;
}

bool native_mmvq_mixed_rows_fits(const int* types, const NativeMmvqMany& m, int n_in, int ncols) {
    return ncols >= 2 && ncols <= 8 && mixed_fit(types, m, n_in);
}

bool native_mmvq_mixed_rows(const int* types, const NativeMmvqMany& m, int n_in, int ncols, void* stream) {
    if (!native_mmvq_mixed_rows_fits(types, m, n_in, ncols)) return false;
    for (int i = 0; i < m.count; ++i)
        native_mmvq(types[i], m.w[i], m.x_q8_1[i], m.y[i], n_in, m.n_out[i], ncols, stream);
    return true;
}

}  // namespace strata::kernels
