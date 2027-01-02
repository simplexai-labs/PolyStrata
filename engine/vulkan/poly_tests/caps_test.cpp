// No-GPU tests: missing features print their names; 140T memory types serve HOST; no PCI allowlist.
#include "vk/caps.hpp"

#include <cstdio>
#include <cstring>
#include <string>

static int g_fail = 0;

static void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_fail;
    }
}

static strata::vk::FeatureBits good() {
    strata::vk::FeatureBits f{};
    f.api_version = (1u << 22) | (3u << 12);
    f.vendor_id = strata::vk::kVendorIntel;
    f.device_type = strata::vk::kTypeIntegrated;
    f.min_subgroup = 8;
    f.max_subgroup = 32;
    f.default_subgroup = 32;
    f.subgroup_arithmetic = true;
    f.subgroup_shuffle = true;
    f.shader_int16 = true;
    f.shader_int64 = true;
    f.storage_buffer_16 = true;
    f.storage_buffer_8 = true;
    f.buffer_device_address = true;
    f.shader_int8 = true;
    f.shader_float16 = true;
    f.shader_float64 = false;
    f.vulkan_memory_model = true;
    f.vulkan_memory_model_device_scope = true;
    f.subgroup_size_control = true;
    f.subgroup_size_control_compute = true;
    f.compute_full_subgroups = true;
    f.shader_integer_dot_product = true;
    std::snprintf(f.name, sizeof f.name, "Intel Arc 140T GPU");
    return f;
}

int main() {
    using namespace strata::vk;
    FeatureBits f = good();
    expect(unusable(f, false).empty(), "140T-like device is usable");
    expect(!f.shader_float64, "nofp64 is allowed");

    f = good();
    f.shader_float16 = false;
    f.buffer_device_address = false;
    const std::string miss = unusable(f, false);
    expect(miss.find("shaderFloat16") != std::string::npos, "prints shaderFloat16");
    expect(miss.find("bufferDeviceAddress") != std::string::npos, "prints bufferDeviceAddress");

    f = good();
    f.vendor_id = 0x10de;
    expect(!unusable(f, false).empty(), "NVIDIA is not a product device");
    expect(product_device(good(), false), "Intel iGPU is a product device");

    f = good();
    f.device_type = kTypeDiscrete;
    expect(!product_device(f, false), "discrete Arc is refused by default");
    expect(product_device(f, true), "STRATA_VK_ALLOW_DISCRETE smoke path");

    f = good();
    f.device_type = kTypeCpu;
    expect(!unusable(f, false).empty(), "CPU device is refused");
    expect(unusable(f, false).find("CPU device") != std::string::npos, "prints CPU device");

    f = good();
    f.shader_int64 = false;
    f.vulkan_memory_model_device_scope = false;
    const std::string miss64 = unusable(f, false);
    expect(miss64.find("shaderInt64") != std::string::npos, "prints shaderInt64");
    expect(miss64.find("vulkanMemoryModelDeviceScope") != std::string::npos, "prints vulkanMemoryModelDeviceScope");

    f = good();
    f.min_subgroup = 8;
    f.max_subgroup = 16;
    f.default_subgroup = 16;
    f.subgroup_size_control_compute = true;
    expect(!unusable(f, false).empty(), "subgroup range without 32 is refused");

    // PCI id is not a gate: two Intel iGPUs with different names both pass
    f = good();
    std::snprintf(f.name, sizeof f.name, "Intel Arc B390");
    expect(unusable(f, false).empty(), "no PCI allowlist");

    // 140T: 3 types, all DEVICE_LOCAL, two HOST_VISIBLE|HOST_COHERENT, no plain HOST_VISIBLE
    MemType types[3] = {
        {kMemDeviceLocal, 0},
        {kMemDeviceLocal | kMemHostVisible | kMemHostCoherent, 0},
        {kMemDeviceLocal | kMemHostVisible | kMemHostCoherent | kMemHostCached, 0},
    };
    const int host = pick_mem_type(types, 3, kMemHostVisible | kMemHostCoherent, true);
    expect(host == 1 || host == 2, "140T HOST alloc accepts DEVICE_LOCAL+HOST_VISIBLE");
    const int dev = pick_mem_type(types, 3, kMemDeviceLocal, true);
    expect(dev >= 0, "140T DEVICE alloc finds a type");
    expect(mem_type_ok(types[1].flags, kMemHostVisible, true), "HOST_VISIBLE type ok");
    expect(!mem_type_ok(kMemHostVisible, kMemHostVisible | kMemHostCoherent, true), "missing COHERENT rejected");
    expect(!mem_type_ok(types[1].flags, kMemHostVisible | kMemHostCoherent, false),
           "discrete HOST alloc rejects DEVICE_LOCAL");
    expect(mem_type_ok(kMemHostVisible | kMemHostCoherent, kMemHostVisible | kMemHostCoherent, false),
           "discrete HOST alloc accepts plain HOST_VISIBLE");
    expect(!mem_type_ok(kMemDeviceLocal | kMemAmdUncached, kMemDeviceLocal, true), "AMD uncached type rejected");
    expect(mem_type_ok(kMemDeviceLocal | kMemAmdUncached, kMemDeviceLocal | kMemAmdUncached, true),
           "AMD uncached type ok when asked");

    uint8_t a[16] = {0x86, 0x80, 0x51, 0x7d};
    uint8_t b[16] = {0x86, 0x80, 0x51, 0x7d};
    uint8_t c[16] = {1};
    expect(uuid_equal(a, b), "same UUID");
    expect(!uuid_equal(a, c), "different UUID");

    if (g_fail) {
        std::fprintf(stderr, "%d checks failed\n", g_fail);
        return 1;
    }
    std::printf("caps_test ok\n");
    return 0;
}
