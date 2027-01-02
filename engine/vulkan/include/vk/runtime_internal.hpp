// Internal Vulkan runtime used by kernel launchers.  Not part of strata::gpu.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vulkan/vulkan.h>

namespace strata::vk {

struct BufRef {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

bool ready();
VkDevice device();
VkPhysicalDevice physical();
VkQueue queue();
uint32_t queue_family();
VkCommandPool command_pool();
bool shader_float64();
uint32_t subgroup_size();

// Device pointer on UMA is the mapped host address of a live allocation.
bool lookup(const void* ptr, size_t bytes, BufRef* out);
bool device_address(const void* ptr, uint64_t* out);

// Load SPIR-V next to the executable (shaders/<name>.spv) or from STRATA_VK_SHADER_DIR.
VkShaderModule load_shader(const char* name);

// One storage-buffer binding per pointer, push constants, dispatch, then a compute barrier.
int dispatch(const char* shader, uint32_t gx, uint32_t gy, uint32_t gz, const void* const* bufs, uint32_t nbuf,
             const void* push, uint32_t push_bytes, void* stream);

}  // namespace strata::vk
