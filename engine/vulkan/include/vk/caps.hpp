// engine/vulkan/include/vk/caps.hpp - device gate and UMA memory-type rules.  Pure C++, no GPU needed.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::vk {

inline constexpr uint32_t kVendorIntel = 0x8086u;
inline constexpr uint32_t kMemDeviceLocal = 0x1u;
inline constexpr uint32_t kMemHostVisible = 0x2u;
inline constexpr uint32_t kMemHostCoherent = 0x4u;
inline constexpr uint32_t kMemHostCached = 0x8u;
inline constexpr uint32_t kMemLazilyAllocated = 0x10u;
inline constexpr uint32_t kMemAmdUncached = 0xc0u;  // DEVICE_COHERENT_AMD | DEVICE_UNCACHED_AMD
inline constexpr uint32_t kTypeIntegrated = 1;
inline constexpr uint32_t kTypeDiscrete = 2;
inline constexpr uint32_t kTypeVirtual = 3;
inline constexpr uint32_t kTypeCpu = 4;

struct FeatureBits {
    uint32_t api_version = 0;          // VK_MAKE_API_VERSION packed, compared as major.minor
    uint32_t vendor_id = 0;
    uint32_t device_type = 0;
    uint32_t min_subgroup = 0;
    uint32_t max_subgroup = 0;
    uint32_t default_subgroup = 0;
    bool subgroup_size_control_compute = false;
    bool subgroup_arithmetic = false;
    bool subgroup_shuffle = false;
    bool shader_int16 = false;
    bool shader_int64 = false;
    bool storage_buffer_16 = false;
    bool storage_buffer_8 = false;
    bool buffer_device_address = false;
    bool shader_int8 = false;
    bool shader_float16 = false;
    bool shader_float64 = false;
    bool vulkan_memory_model = false;
    bool vulkan_memory_model_device_scope = false;
    bool subgroup_size_control = false;
    bool compute_full_subgroups = false;
    bool shader_integer_dot_product = false;
    char name[256] = {};
    uint8_t uuid[16] = {};
};

struct MemType {
    uint32_t flags = 0;
    uint32_t heap = 0;
};

// Empty string: the device can run the engine.  Otherwise the missing items, printable.
std::string unusable(const FeatureBits& f, bool allow_discrete);

bool product_device(const FeatureBits& f, bool allow_discrete);

bool supported_subgroup(const FeatureBits& f);

bool mem_type_ok(uint32_t flags, uint32_t want, bool igpu);

int pick_mem_type(const MemType* types, uint32_t n, uint32_t want, bool igpu);

bool uuid_equal(const uint8_t a[16], const uint8_t b[16]);

}  // namespace strata::vk
