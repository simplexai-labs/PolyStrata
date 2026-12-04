// src/poly/decode_warps_test.cu - the one-token launches that take warps instead of blocks on CUDA, against the
// launches they replace, to the bit, on random blocks (no model):
//  - native_mmvq_slots() and native_mmvq_ids() of every format with a slots kernel in native_mmvq.cu, at widths
//    whose (block, part) calls fill one warp and spill into a second (native_mmvq_slots_warp2_kernel: Inkling 2's
//    Q2_0 down of 1152 values, and the other formats' widths in that range) and at the widths just outside it,
//    against one native_mmvq() a matrix;
//  - the same for iq_kernels.cu's i-quant slots launches, whose 2304-wide rows take mmvq_slots_sub8_kernel;
//  - gemv_f32() and gemv_bf16() of 640 to 4096 values on one token, on more tokens than gemv_rows_kernel takes, and
//    with an input per group of rows (gemv_warps_kernel), against gemv_pair(), whose blocks are gemv_kernel's.
// Each case also prints an FNV-1a hash of its outputs, the same on every card that gives the same bits.  The other
// rewritten launches have their checks in poly_project_mixed_test (native_mmvq_mixed_warp_kernel),
// poly_iq_slot_lanes_test and poly_iq3_lanes_test (mmvq_slots_sub8_kernel against the lane kernels, sm_75 by default)
// and poly_inkling2_test (ink_ctrl_down(): one row, the split kernels, against more rows, ink_ctrl_down_kernel).  With
// STRATA_SLOTS_WARP2=0, STRATA_IQ_SUB8=0 and STRATA_GEMV_WARPS=0 the same cases check the launches they replace
// against the same references.
//
// usage: poly_decode_warps_test   (exit 0: all agree; 77: no card)
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace k = strata::kernels;
namespace p = strata::poly;

int failures = 0, cases = 0;
std::mt19937 rng(9409);

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T> T* up(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, v.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

std::vector<float> down(const float* d, size_t n) {
    std::vector<float> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "download");
    return v;
}

uint64_t fnv(const std::vector<float>& v) {
    uint64_t h = 0xcbf29ce484222325ull;
    const auto* b = (const uint8_t*) v.data();
    for (size_t i = 0; i < v.size() * 4; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

void same_bits(const std::string& what, const std::vector<float>& a, const std::vector<float>& b) {
    ++cases;
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
        size_t i = 0;
        while (i < a.size() && std::memcmp(&a[i], &b[i], 4) == 0) ++i;
        std::printf("%-60s differ at %zu: %.9g vs %.9g  FAIL\n", what.c_str(), i, a[i], b[i]);
        ++failures;
    }
}

struct Format {
    int type;
    const char* name;
    int qk;                      // values a block
    std::vector<int> n_in;       // widths: the warp2 range's ends and Inkling 2's, then one each side of it
};

// random bytes with sane scales where each format keeps them
void* random_weights(int type, int qk, int n_in, int n_out) {
    const size_t blk = k::native_mmvq_weight_bytes(type, qk, 1);
    std::vector<uint8_t> h(k::native_mmvq_weight_bytes(type, n_in, n_out));
    for (uint8_t& c : h) c = (uint8_t) rng();
    std::uniform_real_distribution<float> scale(1e-3f, 1e-2f);
    for (size_t b = 0; b < h.size() / blk; ++b) {
        uint8_t* q = h.data() + b * blk;
        const __half d = __float2half(scale(rng)), m = __float2half(scale(rng));
        switch (type) {
        case 39: q[0] = (uint8_t) (117 + rng() % 20); break;   // MXFP4: an E8M0 exponent
        case 29: {   // IQ1_M: the top nibbles of its last four 16-bit scale words
            uint16_t u, sc[4];
            std::memcpy(&u, &d, 2), std::memcpy(sc, q + blk - 8, 8);
            for (int i = 0; i < 4; ++i) sc[i] = (uint16_t) ((sc[i] & 0x0fff) | (((u >> (4 * i)) & 0xf) << 12));
            std::memcpy(q + blk - 8, sc, 8);
            break;
        }
        case 10: std::memcpy(q + 80, &d, 2), std::memcpy(q + 82, &m, 2); break;   // Q2_K: d, dmin at the end
        case 11: std::memcpy(q + 108, &d, 2); break;                               // Q3_K: d at the end
        case 14: std::memcpy(q + blk - 2, &d, 2); break;                           // Q6_K: d at the end
        case 12: case 13: std::memcpy(q, &d, 2), std::memcpy(q + 2, &m, 2); break; // Q4_K, Q5_K: d, dmin first
        default: std::memcpy(q, &d, 2); break;   // Q4_0, Q5_0, Q8_0, IQ4_NL, IQ4_XS, Q2_0, the other i-quants: d first
        }
    }
    return up(h);
}

void* random_q8_1(int n_in, int cols, cudaStream_t st) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> h((size_t) n_in * cols);
    for (float& v : h) v = nd(rng);
    float* x = up(h);
    void* q;
    const size_t qb = k::native_q8_1_bytes(n_in);
    ck(cudaMalloc(&q, qb * cols), "malloc");
    for (int c = 0; c < cols; ++c)   // native_quantize_q8_1() takes 8 columns at most
        k::native_quantize_q8_1(x + (size_t) c * n_in, (uint8_t*) q + c * qb, n_in, 1, st);
    ck(cudaStreamSynchronize(st), "quantize");
    cudaFree(x);
    return q;
}

// count matrices, each on a Q8_1 column of its own, through MmvqSlots and through MmvqIds (the picks reversed)
void slots_case(const Format& f, int n_in, int n_out, int count) {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    std::vector<void*> w;
    for (int j = 0; j < count; ++j) w.push_back(random_weights(f.type, f.qk, n_in, n_out));
    void* xq = random_q8_1(n_in, count, st);
    const size_t qb = k::native_q8_1_bytes(n_in), total = (size_t) count * n_out;
    float *ya, *yb, *yc;
    for (float** y : {&ya, &yb, &yc}) {
        ck(cudaMalloc(y, total * sizeof(float)), "malloc");
        ck(cudaMemset(*y, 0xff, total * sizeof(float)), "memset");
    }
    for (int j = 0; j < count; ++j)
        k::native_mmvq(f.type, w[(size_t) j], (const uint8_t*) xq + j * qb, ya + (size_t) j * n_out, n_in, n_out, 1, st);
    k::MmvqSlots slots{};
    for (int j = 0; j < count; ++j)
        slots.w[j] = w[(size_t) j], slots.x[j] = (const uint8_t*) xq + j * qb, slots.y[j] = yb + (size_t) j * n_out;
    // the picks: matrix j of the launch is table[count - 1 - j] on column j
    std::vector<const void*> table(w.begin(), w.end());
    std::vector<int32_t> ids;
    for (int j = 0; j < count; ++j) ids.push_back(count - 1 - j);
    const void** dtable = (const void**) up(table);
    int32_t* dids = up(ids);
    k::MmvqIds pick{};
    pick.table = dtable, pick.ids = dids, pick.offset = 0, pick.x = xq, pick.x_stride = qb, pick.x_every = 1;
    pick.y = yc, pick.y_stride = (size_t) n_out;
    char what[96];
    std::snprintf(what, sizeof what, "%-7s %4d -> %4d x%d", f.name, n_in, n_out, count);
    if (!k::native_mmvq_slots(f.type, slots, count, n_in, n_out, st) ||
        !k::native_mmvq_ids(f.type, pick, count, n_in, n_out, st)) {
        std::printf("%-60s not taken  FAIL\n", what);
        ++failures;
    } else {
        ck(cudaStreamSynchronize(st), "launch");
        const auto a = down(ya, total), b = down(yb, total), c = down(yc, total);
        same_bits(std::string(what) + ", slots vs native_mmvq", b, a);
        std::vector<float> want(total);   // the picks' rows: matrix count - 1 - j's single launch on column j
        for (int j = 0; j < count; ++j) {
            const int m = count - 1 - j;
            float* yr;
            ck(cudaMalloc(&yr, n_out * sizeof(float)), "malloc");
            k::native_mmvq(f.type, w[(size_t) m], (const uint8_t*) xq + j * qb, yr, n_in, n_out, 1, st);
            const auto r = down(yr, (size_t) n_out);
            std::memcpy(want.data() + (size_t) j * n_out, r.data(), (size_t) n_out * sizeof(float));
            cudaFree(yr);
        }
        same_bits(std::string(what) + ", picks vs native_mmvq", c, want);
        std::printf("hash %-55s slots %016llx picks %016llx\n", what, (unsigned long long) fnv(b),
                    (unsigned long long) fnv(c));
    }
    for (void* q : w) cudaFree(q);
    cudaFree(xq), cudaFree(dtable), cudaFree(dids), cudaFree(ya), cudaFree(yb), cudaFree(yc);
    ck(cudaStreamDestroy(st), "stream");
}

uint16_t to_bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// gemv_f32() / gemv_bf16() of `rows` tokens, an input per rows_per_x outputs, against gemv_pair() of each token's
// groups, one plain product a group (a group's rows of w on its own input)
void gemv_case(bool bf16, int n_in, int n_out, int rows_per_x, int rows) {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    std::normal_distribution<float> nd(0.f, 1.f);
    const int groups = n_out / rows_per_x;
    std::vector<float> wf((size_t) n_out * n_in), x((size_t) rows * groups * n_in);
    for (float& v : wf) v = 0.05f * nd(rng);
    for (float& v : x) v = nd(rng);
    std::vector<uint16_t> wb(wf.size());
    for (size_t i = 0; i < wf.size(); ++i) wb[i] = to_bf16(wf[i]);
    float* dwf = up(wf);
    uint16_t* dwb = up(wb);
    float* dx = up(x);
    const size_t total = (size_t) rows * n_out;
    float *ya, *yb, *yd;
    for (float** y : {&ya, &yb, &yd}) {
        ck(cudaMalloc(y, total * sizeof(float)), "malloc");
        ck(cudaMemset(*y, 0xff, total * sizeof(float)), "memset");
    }
    if (bf16) p::gemv_bf16(dwb, dx, ya, n_in, n_out, rows_per_x, rows, st);
    else p::gemv_f32(dwf, dx, ya, n_in, n_out, rows_per_x, rows, st);
    for (int t = 0; t < rows; ++t)
        for (int g = 0; g < groups; ++g) {
            const size_t wo = (size_t) g * rows_per_x * n_in;
            const void* wg = bf16 ? (const void*) (dwb + wo) : (const void*) (dwf + wo);
            float* yg = yb + (size_t) t * n_out + (size_t) g * rows_per_x;
            p::gemv_pair(bf16 ? 1 : 0, wg, wg, dx + ((size_t) t * groups + g) * n_in, yg, yd, n_in, rows_per_x,
                         rows_per_x, 1, st);
        }
    ck(cudaStreamSynchronize(st), "gemv");
    char what[96];
    std::snprintf(what, sizeof what, "gemv %s %4d -> %4d, %4d a group, %2d tokens", bf16 ? "bf16" : "f32 ", n_in,
                  n_out, rows_per_x, rows);
    const auto a = down(ya, total), b = down(yb, total);
    same_bits(std::string(what) + " vs gemv_pair", a, b);
    std::printf("hash %-55s %016llx\n", what, (unsigned long long) fnv(a));
    cudaFree(dwf), cudaFree(dwb), cudaFree(dx), cudaFree(ya), cudaFree(yb), cudaFree(yd);
    ck(cudaStreamDestroy(st), "stream");
}

}  // namespace

int run() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) {
        std::printf("no CUDA card: skipped\n");
        return 77;
    }
    // the warp2 range is 32 < blocks * T <= 64 (T: a block's threads); the last two widths of each list are outside it
    const std::vector<Format> formats = {
        {42, "Q2_0", 64, {1088, 1152, 2048, 1024, 2112}},
        {2, "Q4_0", 32, {544, 1024, 512, 1056}},
        {6, "Q5_0", 32, {544, 1024, 512, 1056}},
        {20, "IQ4_NL", 32, {544, 1024, 512, 1056}},
        {39, "MXFP4", 32, {544, 1024, 512, 1056}},
        {8, "Q8_0", 32, {288, 512, 256, 544}},
        {10, "Q2_K", 256, {768, 1024, 512, 1280}},
        {11, "Q3_K", 256, {768, 1024, 512, 1280}},
        {12, "Q4_K", 256, {768, 1024, 512, 1280}},
        {13, "Q5_K", 256, {768, 1024, 512, 1280}},
        {14, "Q6_K", 256, {512, 256, 768}},
        {23, "IQ4_XS", 256, {1280, 2048, 1024, 2304}},
        // iq_kernels.cu's slots launches (without MmvqSlots::lanes): rows of 2304 take mmvq_slots_sub8_kernel
        {19, "IQ1_S", 256, {2304, 2048, 2560}},
        {29, "IQ1_M", 256, {2304, 2048, 2560}},
        {16, "IQ2_XXS", 256, {2304, 2048, 2560}},
        {17, "IQ2_XS", 256, {2304, 2048, 2560}},
        {22, "IQ2_S", 256, {2304, 2048, 2560}},
        {18, "IQ3_XXS", 256, {2304, 2048, 2560}},
        {21, "IQ3_S", 256, {2304, 2048, 2560}},
    };
    for (const Format& f : formats)
        for (const int n_in : f.n_in)
            for (const auto& [n_out, count] : {std::pair{37, 1}, std::pair{260, 3}, std::pair{2301, 8}})
                slots_case(f, n_in, n_out, count);
    slots_case(formats[0], 1152, 2304, 32);   // Inkling 2 Mini's Q2_0 down, 32 cached experts a launch
    for (const bool bf16 : {false, true}) {
        for (const int n_in : {640, 1024, 2304, 4096}) {
            gemv_case(bf16, n_in, 64, 64, 1);    // one token (Inkling 2 Mini's loop controllers: 2304 -> 64)
            gemv_case(bf16, n_in, 37, 37, 17);   // more tokens than gemv_rows_kernel takes
            gemv_case(bf16, n_in, 96, 24, 2);    // an input per 24 rows
        }
        gemv_case(bf16, 4608, 64, 64, 1);
    }
    std::printf("poly_decode_warps_test: %d cases, %d failures\n", cases, failures);
    return failures ? 1 : 0;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // the lines so far survive an abort
    try {
        return run();
    } catch (const std::exception& e) {
        std::printf("exception: %s  FAIL\n", e.what());
        return 1;
    }
}
