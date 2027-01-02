#pragma once
#include <cstdio>
#include <cstdlib>

template <typename K, typename... A>
static inline void strata_ds4_launch_at(const char* file, int line, K, A&&...) {
    std::fprintf(stderr, "strata vulkan: kernel launch with no Vulkan dispatch at %s:%d\n", file, line);
    std::abort();
}
#define strata_ds4_launch(...) ::strata_ds4_launch_at(__FILE__, __LINE__, __VA_ARGS__)
