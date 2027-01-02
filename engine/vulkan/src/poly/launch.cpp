#include "vk/launch.hpp"
#include "vk/runtime_internal.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#include <cstring>
#endif

namespace strata::vk {

int run(const char* shader, uint32_t gx, uint32_t gy, uint32_t gz, std::initializer_list<const void*> bufs,
        const Push& p, void* stream) {
    std::vector<const void*> b(bufs);
    const int e = dispatch(shader, gx, gy, gz, b.data(), (uint32_t) b.size(), p.w, p.n * 4u, stream);
    if (e != 0) throw std::runtime_error(std::string("strata-poly vulkan: dispatch failed for ") + shader);
    return e;
}

int run_n(const char* shader, uint32_t n, std::initializer_list<const void*> bufs, const Push& p, void* stream) {
    if (n == 0) n = 1;
    if (n <= 65535u) return run(shader, n, 1, 1, bufs, p, stream);
    const uint32_t gy = (n + 65534u) / 65535u;
    return run(shader, 65535u, gy, 1, bufs, p, stream);
}

}  // namespace strata::vk
