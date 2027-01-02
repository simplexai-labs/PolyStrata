// List Vulkan devices after UUID de-duplication, print the gate and memory types.
#include "strata/gpu/runtime.hpp"
#include "vk/caps.hpp"

#include <cstdio>

int main() {
    int n = 0;
    const auto e = strata::gpu::device_count(&n);
    if (e != strata::gpu::kSuccess) {
        std::fprintf(stderr, "device_count failed: %s\n", strata::gpu::error_string(e));
        return 1;
    }
    std::printf("vulkan devices (UUID-deduped product candidates counted as usable): %d\n", n);
    if (n < 1) return 2;
    strata::gpu::DeviceProp p{};
    if (strata::gpu::get_device_properties(&p, 0) != strata::gpu::kSuccess) return 1;
    size_t free_b = 0, total_b = 0;
    strata::gpu::mem_get_info(&free_b, &total_b);
    std::printf("device0: %s integrated=%d sm=%d total=%.2f GiB free=%.2f GiB\n", p.name, p.integrated,
                p.multiProcessorCount, p.totalGlobalMem / 1073741824.0, free_b / 1073741824.0);
    void* d = nullptr;
    if (strata::gpu::malloc_device(&d, 4096) != strata::gpu::kSuccess || !d) {
        std::fprintf(stderr, "malloc_device failed\n");
        return 1;
    }
    void* view = strata::gpu::host_view(d);
    std::printf("uma malloc 4096 host_view=%s\n", view ? "yes" : "no");
    strata::gpu::free_device(d);
    return 0;
}
