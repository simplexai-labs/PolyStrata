// Host helpers that pack Vulkan compute launches for the poly kernels.
#pragma once

#include <cstdint>
#include <cstring>
#include <initializer_list>

namespace strata::vk {

struct Push {
    uint32_t w[56]{};
    uint32_t n = 0;
    void u(uint32_t v) { w[n++] = v; }
    void i(int v) { u((uint32_t) v); }
    void f(float v) {
        uint32_t u32;
        std::memcpy(&u32, &v, 4);
        u(u32);
    }
    void i64(int64_t v) {
        u((uint32_t) v);
        u((uint32_t) ((uint64_t) v >> 32));
    }
};

inline uint32_t groups(uint32_t n, uint32_t per = 256) { return n ? (n + per - 1) / per : 1; }

int run(const char* shader, uint32_t gx, uint32_t gy, uint32_t gz, std::initializer_list<const void*> bufs,
        const Push& p, void* stream);

// 1-D work over `n` groups.  Splits past 65535 into a 2-D grid; shaders take
// gid = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x.
int run_n(const char* shader, uint32_t n, std::initializer_list<const void*> bufs, const Push& p, void* stream);

}  // namespace strata::vk
