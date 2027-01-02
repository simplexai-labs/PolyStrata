// engine/vulkan/src/poly/caps.cpp - device gate and UMA memory-type rules.  No Vulkan calls.
#include "vk/caps.hpp"

#include <cstdio>
#include <cstring>

namespace strata::vk {

bool uuid_equal(const uint8_t a[16], const uint8_t b[16]) { return std::memcmp(a, b, 16) == 0; }

bool product_device(const FeatureBits& f, bool allow_discrete) {
    if (f.vendor_id != kVendorIntel && !allow_discrete) return false;
    if (f.device_type == kTypeIntegrated) return true;
    return allow_discrete;
}

// Subgroup 32, or fixed 64, or a requestable range that includes 32.
bool supported_subgroup(const FeatureBits& f) {
    if (f.subgroup_size_control_compute && f.min_subgroup <= 32 && f.max_subgroup >= 32) return true;
    return f.min_subgroup == f.max_subgroup && f.min_subgroup == f.default_subgroup &&
           (f.default_subgroup == 32 || f.default_subgroup == 64);
}

static void add_miss(std::string& s, const char* name) {
    if (!s.empty()) s += ", ";
    s += name;
}

std::string unusable(const FeatureBits& f, bool allow_discrete) {
    std::string miss;
    const uint32_t major = (f.api_version >> 22) & 0x7fu;
    const uint32_t minor = (f.api_version >> 12) & 0x3ffu;
    if (major < 1 || (major == 1 && minor < 3)) add_miss(miss, "Vulkan 1.3");
    if (f.device_type == kTypeCpu) add_miss(miss, "CPU device");
    if (!product_device(f, allow_discrete)) {
        if (f.vendor_id != kVendorIntel) add_miss(miss, "Intel vendor");
        if (f.device_type != kTypeIntegrated) add_miss(miss, "integrated GPU");
    }
    if (!supported_subgroup(f)) add_miss(miss, "subgroup size 32 or fixed size 64");
    if (!f.subgroup_arithmetic) add_miss(miss, "subgroup arithmetic");
    if (!f.subgroup_shuffle) add_miss(miss, "subgroup shuffle");
    if (!f.shader_float16) add_miss(miss, "shaderFloat16");
    if (!f.shader_int8) add_miss(miss, "shaderInt8");
    if (!f.shader_int16) add_miss(miss, "shaderInt16");
    if (!f.shader_int64) add_miss(miss, "shaderInt64");
    if (!f.shader_integer_dot_product) add_miss(miss, "shaderIntegerDotProduct");
    if (!f.buffer_device_address) add_miss(miss, "bufferDeviceAddress");
    if (!f.vulkan_memory_model) add_miss(miss, "vulkanMemoryModel");
    if (!f.vulkan_memory_model_device_scope) add_miss(miss, "vulkanMemoryModelDeviceScope");
    if (!f.subgroup_size_control) add_miss(miss, "subgroupSizeControl");
    if (!f.compute_full_subgroups) add_miss(miss, "computeFullSubgroups");
    if (!f.storage_buffer_8) add_miss(miss, "storageBuffer8BitAccess");
    if (!f.storage_buffer_16) add_miss(miss, "storageBuffer16BitAccess");
    return miss;
}

bool mem_type_ok(uint32_t flags, uint32_t want, bool igpu) {
    if (flags & kMemLazilyAllocated) return false;
    if ((flags & want) != want) return false;
    // AMD uncached types (0xc0) only when those bits were asked for.
    if (((flags & kMemAmdUncached) & ~want) != 0) return false;
    // Discrete HOST allocs must not pin DEVICE_LOCAL VRAM.  On UMA iGPUs every
    // 140T type is DEVICE_LOCAL, so HOST still accepts DEVICE_LOCAL+HOST_VISIBLE.
    if (!igpu && (flags & kMemDeviceLocal) && !(want & kMemDeviceLocal)) return false;
    return true;
}

int pick_mem_type(const MemType* types, uint32_t n, uint32_t want, bool igpu) {
    int best = -1;
    int best_score = -1;
    for (uint32_t i = 0; i < n; ++i) {
        if (!mem_type_ok(types[i].flags, want, igpu)) continue;
        int score = 0;
        if (types[i].flags & kMemHostCoherent) score += 4;
        if (types[i].flags & kMemHostCached) score += 2;
        if ((want & kMemHostVisible) && (types[i].flags & kMemDeviceLocal)) score += 1;
        if (!(want & kMemHostVisible) && !(types[i].flags & kMemHostVisible)) score += 1;
        if (score > best_score) {
            best_score = score;
            best = (int) i;
        }
    }
    return best;
}

}  // namespace strata::vk
