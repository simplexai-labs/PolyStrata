// engine/vulkan/src/poly/runtime.cpp - strata::gpu on Vulkan 1.3 for Intel UMA iGPUs.
// Device pointers are mapped host addresses.  Capture records compute launches and replays them.
#include "strata/gpu/runtime.hpp"
#include "vk/caps.hpp"
#include "vk/launch.hpp"
#include "vk/runtime_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::gpu {

thread_local Error g_last = kSuccess;
Error fail(Error e) {
    g_last = e;
    return e;
}

struct Chunk {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
};

struct Window {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
};

struct Alloc {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
    bool host = false;
    bool imported = false;
    void* host_base = nullptr;
    VkDeviceSize host_bytes = 0;
    std::vector<Chunk> chunks;
    std::vector<Window> windows;
};

struct Ctx {
    bool tried = false;
    bool ok = false;
    std::string why;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem{};
    vk::FeatureBits feat{};
    bool uma = true;
    bool fp64 = false;
    uint32_t subgroup = 32;
    uint32_t max_groups[3] = {65535, 65535, 65535};
    VkDeviceSize max_bind = 1u << 30;
    VkDeviceSize max_alloc = 1u << 30;
    VkDeviceSize max_buffer = 1u << 30;
    VkDeviceSize import_align = 65536;
    bool host_import = false;
    PFN_vkGetMemoryHostPointerPropertiesEXT get_host_ptr_props = nullptr;
    size_t total_mem = 0;
    std::mutex mu;
    std::map<uintptr_t, Alloc> allocs;
    Alloc dummy;
    std::unordered_map<std::string, VkShaderModule> shaders;
    std::unordered_map<std::string, VkPipeline> pipes;
    std::unordered_map<uint32_t, VkDescriptorSetLayout> dsl;
    std::unordered_map<uint32_t, VkPipelineLayout> pll;
    VkPipelineCache pcache = VK_NULL_HANDLE;
    uint32_t mm_sg = 8;
    uint32_t delta_sg = 16;
    bool capturing = false;
    VkCommandBuffer batch = VK_NULL_HANDLE;
    bool batch_open = false;
    struct LiveSet {
        VkDescriptorSet set = VK_NULL_HANDLE;
        uint32_t nbuf = 0;
    };
    std::vector<LiveSet> batch_sets;
    std::vector<LiveSet> free_sets;
    struct Pending {
        VkFence fence = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        std::vector<LiveSet> sets;
        uint64_t serial = 0;
        bool free_cmd = true;
    };
    std::vector<Pending> inflight;
    uint64_t last_serial = 0;
    uint64_t last_completed = 0;
    bool graph_recording = false;
    VkCommandBuffer graph_cmd = VK_NULL_HANDLE;
    VkDescriptorPool graph_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet>* graph_sets = nullptr;
    struct CapNode {
        enum Kind { Dispatch, Copy, Event } kind = Dispatch;
        std::string shader;
        uint32_t gx = 1, gy = 1, gz = 1;
        std::vector<const void*> bufs;
        std::vector<uint32_t> push;
        void* copy_dst = nullptr;
        const void* copy_src = nullptr;
        size_t copy_bytes = 0;
        void* event = nullptr;
    };
    std::vector<CapNode> cap_nodes;
};

Ctx& ctx() {
    static Ctx c;
    return c;
}

Error flush_locked();
Error flush_submit_locked();
Error wait_all_locked();
Error wait_serial_locked(uint64_t serial);
void reap_locked();
VkCommandBuffer begin_cmd();
Error event_synchronize(Event e);

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0';
}

double headroom_gib() {
    double h = 6.0;
    if (const char* v = std::getenv("STRATA_UMA_HEADROOM_GIB"); v && v[0]) h = std::atof(v);
    return h < 0 ? 0 : h;
}

size_t uma_free_bytes(size_t total_b) {
    unsigned long long avail = 0, reclaim = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) avail = ms.ullAvailPhys;
#else
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f)) {
            unsigned long long v = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) avail = v * 1024ull;
            else if (std::sscanf(line, "GPUReclaim: %llu kB", &v) == 1) reclaim = v * 1024ull;
        }
        std::fclose(f);
    }
#endif
    const unsigned long long room = avail + reclaim;
    const unsigned long long head = (unsigned long long) (headroom_gib() * 1073741824.0);
    const unsigned long long free_b = room > head ? room - head : 0;
    return (size_t) (free_b < total_b ? free_b : total_b);
}

vk::FeatureBits query_feat(VkPhysicalDevice pd) {
    vk::FeatureBits out{};
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceSubgroupSizeControlProperties sgs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &id;
    id.pNext = &sg;
    sg.pNext = &sgs;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    out.api_version = p2.properties.apiVersion;
    out.vendor_id = p2.properties.vendorID;
    out.device_type = (uint32_t) p2.properties.deviceType;
    std::snprintf(out.name, sizeof out.name, "%s", p2.properties.deviceName);
    std::memcpy(out.uuid, id.deviceUUID, 16);
    out.default_subgroup = sg.subgroupSize;
    out.min_subgroup = sgs.minSubgroupSize ? sgs.minSubgroupSize : sg.subgroupSize;
    out.max_subgroup = sgs.maxSubgroupSize ? sgs.maxSubgroupSize : sg.subgroupSize;
    const bool sg_compute = (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    out.subgroup_arithmetic = sg_compute && (sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    out.subgroup_shuffle = sg_compute && (sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;

    VkPhysicalDeviceShaderIntegerDotProductFeatures dot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceFeatures2 feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feat.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &f13;
    f13.pNext = &dot;
    vkGetPhysicalDeviceFeatures2(pd, &feat);
    out.shader_int16 = feat.features.shaderInt16;
    out.shader_int64 = feat.features.shaderInt64;
    out.shader_float64 = feat.features.shaderFloat64;
    out.storage_buffer_16 = f11.storageBuffer16BitAccess;
    out.shader_float16 = f12.shaderFloat16;
    out.shader_int8 = f12.shaderInt8;
    out.storage_buffer_8 = f12.storageBuffer8BitAccess;
    out.buffer_device_address = f12.bufferDeviceAddress;
    out.vulkan_memory_model = f12.vulkanMemoryModel;
    out.vulkan_memory_model_device_scope = f12.vulkanMemoryModelDeviceScope;
    out.subgroup_size_control = f13.subgroupSizeControl;
    out.compute_full_subgroups = f13.computeFullSubgroups;
    out.shader_integer_dot_product = dot.shaderIntegerDotProduct;
    out.subgroup_size_control_compute = sgs.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT;
    return out;
}

bool pick_queue(VkPhysicalDevice pd, uint32_t* fam) {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr);
    std::vector<VkQueueFamilyProperties> q(n);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, q.data());
    for (uint32_t i = 0; i < n; ++i) {
        if (q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            *fam = i;
            return true;
        }
    }
    return false;
}

bool init_locked() {
    Ctx& c = ctx();
    if (c.tried) return c.ok;
    c.tried = true;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "strata-poly";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &c.instance) != VK_SUCCESS) {
        c.why = "vkCreateInstance failed (need a Vulkan 1.3 loader)";
        std::fprintf(stderr, "strata-poly vulkan: %s\n", c.why.c_str());
        return false;
    }

    uint32_t nd = 0;
    vkEnumeratePhysicalDevices(c.instance, &nd, nullptr);
    std::vector<VkPhysicalDevice> raw(nd);
    if (nd) vkEnumeratePhysicalDevices(c.instance, &nd, raw.data());

    const bool allow_disc = env_on("STRATA_VK_ALLOW_DISCRETE");
    std::vector<vk::FeatureBits> seen;
    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    vk::FeatureBits chosen_f{};
    std::string last_miss;
    for (VkPhysicalDevice pd : raw) {
        vk::FeatureBits f = query_feat(pd);
        bool dup = false;
        for (const auto& s : seen)
            if (vk::uuid_equal(s.uuid, f.uuid)) dup = true;
        if (dup) continue;
        seen.push_back(f);
        const std::string miss = vk::unusable(f, allow_disc);
        std::fprintf(stderr, "strata-poly vulkan: %s vendor=0x%04x type=%u subgroup=%u..%u fp64=%d%s%s\n", f.name,
                     f.vendor_id, f.device_type, f.min_subgroup, f.max_subgroup, (int) f.shader_float64,
                     miss.empty() ? "" : " missing: ", miss.c_str());
        if (miss.empty() && chosen == VK_NULL_HANDLE) {
            chosen = pd;
            chosen_f = f;
        } else if (!miss.empty()) {
            last_miss = miss;
        }
    }
    if (chosen == VK_NULL_HANDLE) {
        c.why = last_miss.empty() ? "no usable Vulkan device" : ("device gate failed: " + last_miss);
        std::fprintf(stderr, "strata-poly vulkan: %s\n", c.why.c_str());
        return false;
    }

    uint32_t fam = 0;
    if (!pick_queue(chosen, &fam)) {
        c.why = "no compute queue";
        std::fprintf(stderr, "strata-poly vulkan: %s\n", c.why.c_str());
        return false;
    }

    VkPhysicalDeviceShaderIntegerDotProductFeatures dot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceFeatures2 feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feat.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &f13;
    f13.pNext = &dot;
    vkGetPhysicalDeviceFeatures2(chosen, &feat);
    // Intel iGPUs often have no shaderFloat64.  Keep the device feature off when
    // the nofp64 SPIR-V path is selected, including STRATA_VK_NO_FP64.
    if (!chosen_f.shader_float64 || std::getenv("STRATA_VK_NO_FP64")) feat.features.shaderFloat64 = VK_FALSE;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = fam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    uint32_t next = 0;
    vkEnumerateDeviceExtensionProperties(chosen, nullptr, &next, nullptr);
    std::vector<VkExtensionProperties> exts(next);
    if (next) vkEnumerateDeviceExtensionProperties(chosen, nullptr, &next, exts.data());
    bool have_host_import = false;
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) have_host_import = true;
    const char* enable_ext[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &feat;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (have_host_import) {
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = enable_ext;
    }
    if (vkCreateDevice(chosen, &dci, nullptr, &c.device) != VK_SUCCESS) {
        c.why = "vkCreateDevice failed";
        std::fprintf(stderr, "strata-poly vulkan: %s\n", c.why.c_str());
        return false;
    }
    vkGetDeviceQueue(c.device, fam, 0, &c.queue);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = fam;
    if (vkCreateCommandPool(c.device, &pci, nullptr, &c.pool) != VK_SUCCESS) {
        c.why = "vkCreateCommandPool failed";
        return false;
    }

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 65536};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.maxSets = 16384;
    ps.descriptorCount = 65536;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    vkCreateDescriptorPool(c.device, &dpi, nullptr, &c.dpool);

    vkGetPhysicalDeviceMemoryProperties(chosen, &c.mem);
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(chosen, &props);
    c.phys = chosen;
    c.qfam = fam;
    c.feat = chosen_f;
    c.fp64 = chosen_f.shader_float64 && std::getenv("STRATA_VK_NO_FP64") == nullptr;
    c.subgroup = chosen_f.default_subgroup ? chosen_f.default_subgroup : 32;
    const bool intel = chosen_f.vendor_id == vk::kVendorIntel;
    c.mm_sg = (intel && chosen_f.min_subgroup <= 8) ? 8u : 32u;
    c.delta_sg = (intel && chosen_f.min_subgroup <= 16 && chosen_f.max_subgroup >= 16) ? 16u : 32u;
    c.max_groups[0] = props.limits.maxComputeWorkGroupCount[0];
    c.max_groups[1] = props.limits.maxComputeWorkGroupCount[1];
    c.max_groups[2] = props.limits.maxComputeWorkGroupCount[2];
    c.max_bind = props.limits.maxStorageBufferRange ? props.limits.maxStorageBufferRange : (1u << 30);
    c.max_buffer = c.max_bind;
    c.max_alloc = c.max_bind;
    VkPhysicalDeviceMaintenance3Properties m3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
    VkPhysicalDeviceMaintenance4Properties m4{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &m3;
    m3.pNext = &m4;
    vkGetPhysicalDeviceProperties2(chosen, &p2);
    if (m3.maxMemoryAllocationSize) c.max_alloc = m3.maxMemoryAllocationSize;
    if (m4.maxBufferSize) c.max_buffer = m4.maxBufferSize;
    if (have_host_import) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 hp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        hp2.pNext = &hp;
        vkGetPhysicalDeviceProperties2(chosen, &hp2);
        if (hp.minImportedHostPointerAlignment) c.import_align = hp.minImportedHostPointerAlignment;
        c.get_host_ptr_props = (PFN_vkGetMemoryHostPointerPropertiesEXT) vkGetDeviceProcAddr(
            c.device, "vkGetMemoryHostPointerPropertiesEXT");
        c.host_import = c.get_host_ptr_props != nullptr;
    }
    c.uma = chosen_f.device_type == vk::kTypeIntegrated || chosen_f.device_type == vk::kTypeCpu;
    size_t heap = 0;
    for (uint32_t i = 0; i < c.mem.memoryHeapCount; ++i)
        if (c.mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) heap += (size_t) c.mem.memoryHeaps[i].size;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    c.total_mem = GlobalMemoryStatusEx(&ms) ? (size_t) ms.ullTotalPhys : heap;
#else
    c.total_mem = heap;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) c.total_mem = (size_t) kb * 1024ull;
        std::fclose(f);
    }
#endif
    const size_t free_b = uma_free_bytes(c.total_mem);
    std::fprintf(stderr,
                 "strata-poly vulkan: using %s, UMA=%d, RAM %.2f GiB, free after %.1f GiB headroom %.2f GiB, memory types %u\n",
                 chosen_f.name, (int) c.uma, c.total_mem / 1073741824.0, headroom_gib(), free_b / 1073741824.0,
                 c.mem.memoryTypeCount);
    c.ok = true;
    return true;
}

bool ensure() {
    std::lock_guard<std::mutex> lk(ctx().mu);
    return init_locked();
}

int find_type(uint32_t want) {
    Ctx& c = ctx();
    std::vector<vk::MemType> types(c.mem.memoryTypeCount);
    for (uint32_t i = 0; i < c.mem.memoryTypeCount; ++i) {
        types[i].flags = c.mem.memoryTypes[i].propertyFlags;
        types[i].heap = c.mem.memoryTypes[i].heapIndex;
    }
    return vk::pick_mem_type(types.data(), (uint32_t) types.size(), want, c.uma);
}

VkDeviceSize align_down(VkDeviceSize v, VkDeviceSize a) { return a ? v / a * a : v; }
VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) { return a ? (v + a - 1) / a * a : v; }

void* host_pages(size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#endif
}

void host_drop(void* p, size_t bytes) {
    if (!p) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, bytes);
#endif
}

void destroy_alloc_locked(Alloc& a) {
    Ctx& c = ctx();
    for (Window& w : a.windows)
        if (w.buffer) vkDestroyBuffer(c.device, w.buffer, nullptr);
    a.windows.clear();
    for (Chunk& ch : a.chunks) {
        if (ch.buffer) vkDestroyBuffer(c.device, ch.buffer, nullptr);
        if (ch.memory) vkFreeMemory(c.device, ch.memory, nullptr);
    }
    a.chunks.clear();
    if (a.imported) {
        host_drop(a.host_base, (size_t) a.host_bytes);
        return;
    }
    if (a.memory) vkUnmapMemory(c.device, a.memory);
    if (a.buffer) vkDestroyBuffer(c.device, a.buffer, nullptr);
    if (a.memory) vkFreeMemory(c.device, a.memory, nullptr);
}

Error alloc_imported_locked(Alloc& a, size_t bytes) {
    Ctx& c = ctx();
    if (!c.host_import) {
        std::fprintf(stderr, "strata-poly vulkan: allocation of %zu bytes needs VK_EXT_external_memory_host\n", bytes);
        return fail(kErrorMemoryAllocation);
    }
    const VkDeviceSize align = c.import_align ? c.import_align : 65536;
    const VkDeviceSize bind = align_down(std::min(c.max_bind, c.max_buffer), 64);
    const VkDeviceSize piece = align_down(std::min(c.max_alloc, c.max_buffer), align);
    if (bind < 4096 || piece < align) return fail(kErrorMemoryAllocation);
    const size_t mapped_bytes = (size_t) align_up(bytes, align);
    void* base = host_pages(mapped_bytes);
    if (!base) return fail(kErrorMemoryAllocation);
    a.imported = true;
    a.host_base = base;
    a.host_bytes = mapped_bytes;
    a.mapped = base;
    a.size = bytes;
    auto fail_clean = [&]() {
        destroy_alloc_locked(a);
        return fail(kErrorMemoryAllocation);
    };
    // Overlap neighbouring imports by one storage-buffer range so a tensor that starts near a
    // chunk edge still sits entirely inside one imported VkDeviceMemory.
    VkDeviceSize overlap = align_up(bind, align);
    if (overlap >= piece) overlap = 0;
    const VkDeviceSize step = piece - overlap;
    const VkDeviceSize stride = align_down(std::max(bind / 2, VkDeviceSize(256)), 256);
    for (VkDeviceSize off = 0; off < mapped_bytes;) {
        const VkDeviceSize n = std::min(piece, (VkDeviceSize) mapped_bytes - off);
        void* ptr = (char*) base + off;
        VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        if (c.get_host_ptr_props(c.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &hp) !=
            VK_SUCCESS)
            return fail_clean();
        int mt = -1;
        for (uint32_t i = 0; i < c.mem.memoryTypeCount; ++i) {
            if ((hp.memoryTypeBits & (1u << i)) == 0) continue;
            const VkMemoryPropertyFlags f = c.mem.memoryTypes[i].propertyFlags;
            if (vk::mem_type_ok((uint32_t) f, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                c.uma)) {
                mt = (int) i;
                break;
            }
        }
        if (mt < 0) return fail_clean();
        VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp.pHostPointer = ptr;
        VkMemoryAllocateFlagsInfo addr{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        addr.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        addr.pNext = &imp;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = &addr;
        ai.allocationSize = n;
        ai.memoryTypeIndex = (uint32_t) mt;
        Chunk ch;
        ch.offset = off;
        ch.size = n;
        if (vkAllocateMemory(c.device, &ai, nullptr, &ch.memory) != VK_SUCCESS) return fail_clean();
        a.chunks.push_back(ch);
        for (VkDeviceSize woff = 0; woff < n;) {
            const VkDeviceSize wsz = std::min(bind, n - woff);
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = wsz;
            bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            Window w;
            w.offset = off + woff;
            w.size = wsz;
            if (vkCreateBuffer(c.device, &bi, nullptr, &w.buffer) != VK_SUCCESS) return fail_clean();
            if (vkBindBufferMemory(c.device, w.buffer, ch.memory, woff) != VK_SUCCESS) {
                vkDestroyBuffer(c.device, w.buffer, nullptr);
                return fail_clean();
            }
            a.windows.push_back(w);
            if (woff + wsz >= n) break;
            woff += stride ? stride : wsz;
        }
        if (off + n >= mapped_bytes) break;
        off += step ? step : n;
    }
    std::memset(base, 0, bytes);
    std::fprintf(stderr, "strata-poly vulkan: imported %.2f GiB in %zu chunks, %zu windows\n", bytes / 1073741824.0,
                 a.chunks.size(), a.windows.size());
    return kSuccess;
}

Error alloc_buf(void** out, size_t bytes, bool host) {
    *out = nullptr;
    if (bytes == 0) return kSuccess;
    if (!ensure()) return fail(kErrorUnsupported);
    Ctx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    Alloc a;
    a.size = bytes;
    a.host = host;
    if (bytes > c.max_bind || bytes > c.max_alloc || bytes > c.max_buffer) {
        const Error e = alloc_imported_locked(a, bytes);
        if (e != kSuccess) return e;
        c.allocs[(uintptr_t) a.mapped] = a;
        *out = a.mapped;
        return kSuccess;
    }
    const uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const int mt = find_type(want);
    if (mt < 0) {
        std::fprintf(stderr, "strata-poly vulkan: no HOST_VISIBLE|HOST_COHERENT memory type for UMA alloc\n");
        return fail(kErrorMemoryAllocation);
    }
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(c.device, &bi, nullptr, &a.buffer) != VK_SUCCESS) return fail(kErrorMemoryAllocation);
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(c.device, a.buffer, &req);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &flags;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = (uint32_t) mt;
    if (vkAllocateMemory(c.device, &ai, nullptr, &a.memory) != VK_SUCCESS) {
        vkDestroyBuffer(c.device, a.buffer, nullptr);
        return fail(kErrorMemoryAllocation);
    }
    vkBindBufferMemory(c.device, a.buffer, a.memory, 0);
    if (vkMapMemory(c.device, a.memory, 0, bytes, 0, &a.mapped) != VK_SUCCESS || !a.mapped) {
        vkFreeMemory(c.device, a.memory, nullptr);
        vkDestroyBuffer(c.device, a.buffer, nullptr);
        return fail(kErrorMemoryAllocation);
    }
    std::memset(a.mapped, 0, bytes);
    c.allocs[(uintptr_t) a.mapped] = a;
    *out = a.mapped;
    return kSuccess;
}

Error free_buf(void* p) {
    if (!p) return kSuccess;
    if (!ensure()) return fail(kErrorUnsupported);
    Ctx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    flush_locked();
    auto it = c.allocs.find((uintptr_t) p);
    if (it == c.allocs.end()) return kSuccess;
    Alloc a = it->second;
    c.allocs.erase(it);
    destroy_alloc_locked(a);
    return kSuccess;
}

bool lookup_locked(const void* ptr, size_t bytes, vk::BufRef* out) {
    Ctx& c = ctx();
    const uintptr_t p = (uintptr_t) ptr;
    auto it = c.allocs.upper_bound(p);
    if (it == c.allocs.begin()) return false;
    --it;
    const Alloc& a = it->second;
    const uintptr_t base = it->first;
    if (p < base || p + bytes > base + a.size) return false;
    if (out) {
        out->mapped = (char*) a.mapped + (p - base);
        if (!a.imported) {
            out->buffer = a.buffer;
            out->offset = (VkDeviceSize) (p - base);
            out->size = a.size - out->offset;
        } else {
            const VkDeviceSize off = (VkDeviceSize) (p - base);
            const VkDeviceSize need = bytes ? (VkDeviceSize) bytes : 1;
            const Window* best = nullptr;
            bool best_covers = false;
            for (const Window& w : a.windows) {
                if (off < w.offset || off >= w.offset + w.size) continue;
                const bool covers = off + need <= w.offset + w.size;
                const VkDeviceSize remain = w.offset + w.size - off;
                const VkDeviceSize best_remain = best ? best->offset + best->size - off : 0;
                if (!best || (covers && !best_covers) || (covers == best_covers && remain > best_remain)) {
                    best = &w;
                    best_covers = covers;
                }
            }
            if (!best) return false;
            out->buffer = best->buffer;
            out->offset = off - best->offset;
            out->size = best->size - out->offset;
        }
    }
    return true;
}

bool alloc_dummy_locked() {
    Ctx& c = ctx();
    if (c.dummy.buffer) return true;
    const uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const int mt = find_type(want);
    if (mt < 0) return false;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = 256;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    Alloc a;
    a.size = 256;
    a.host = true;
    if (vkCreateBuffer(c.device, &bi, nullptr, &a.buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(c.device, a.buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = (uint32_t) mt;
    if (vkAllocateMemory(c.device, &ai, nullptr, &a.memory) != VK_SUCCESS) {
        vkDestroyBuffer(c.device, a.buffer, nullptr);
        return false;
    }
    vkBindBufferMemory(c.device, a.buffer, a.memory, 0);
    if (vkMapMemory(c.device, a.memory, 0, 256, 0, &a.mapped) != VK_SUCCESS || !a.mapped) {
        vkFreeMemory(c.device, a.memory, nullptr);
        vkDestroyBuffer(c.device, a.buffer, nullptr);
        return false;
    }
    std::memset(a.mapped, 0, 256);
    c.dummy = a;
    return true;
}

std::string shader_path(const char* name) {
    if (const char* d = std::getenv("STRATA_VK_SHADER_DIR"); d && d[0]) return std::string(d) + "/" + name + ".spv";
#ifdef STRATA_VK_SHADER_DIR_DEFAULT
    return std::string(STRATA_VK_SHADER_DIR_DEFAULT) + "/" + name + ".spv";
#else
    return std::string("shaders/") + name + ".spv";
#endif
}

bool want_nofp64() {
    Ctx& c = ctx();
    return !c.fp64 || std::getenv("STRATA_VK_NO_FP64") != nullptr;
}

VkShaderModule load_spv_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return VK_NULL_HANDLE;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> words((size_t) (n + 3) / 4);
    if (n > 0) std::fread(words.data(), 1, (size_t) n, f);
    std::fclose(f);
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = (size_t) n;
    ci.pCode = words.data();
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx().device, &ci, nullptr, &m) != VK_SUCCESS) return VK_NULL_HANDLE;
    return m;
}

VkShaderModule module_of(const char* name) {
    Ctx& c = ctx();
    auto it = c.shaders.find(name);
    if (it != c.shaders.end()) return it->second;
    VkShaderModule m = VK_NULL_HANDLE;
    if (want_nofp64()) {
        const std::string alt = std::string(name) + "_nofp64";
        m = load_spv_file(shader_path(alt.c_str()));
    }
    if (!m) m = load_spv_file(shader_path(name));
    if (!m) {
        std::fprintf(stderr, "strata-poly vulkan: cannot open SPIR-V %s\n", shader_path(name).c_str());
        return VK_NULL_HANDLE;
    }
    c.shaders[name] = m;
    return m;
}

VkDescriptorSetLayout dsl_of(uint32_t n) {
    Ctx& c = ctx();
    auto it = c.dsl.find(n);
    if (it != c.dsl.end()) return it->second;
    std::vector<VkDescriptorSetLayoutBinding> b(n);
    for (uint32_t i = 0; i < n; ++i) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = n;
    ci.pBindings = b.data();
    VkDescriptorSetLayout l = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(c.device, &ci, nullptr, &l);
    c.dsl[n] = l;
    return l;
}

VkPipelineLayout pll_of(uint32_t n) {
    Ctx& c = ctx();
    auto it = c.pll.find(n);
    if (it != c.pll.end()) return it->second;
    VkPushConstantRange pc{};
    pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.size = 256;
    VkDescriptorSetLayout dsl = dsl_of(n);
    VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    ci.setLayoutCount = 1;
    ci.pSetLayouts = &dsl;
    ci.pushConstantRangeCount = 1;
    ci.pPushConstantRanges = &pc;
    VkPipelineLayout l = VK_NULL_HANDLE;
    vkCreatePipelineLayout(c.device, &ci, nullptr, &l);
    c.pll[n] = l;
    return l;
}

VkPipeline pipe_of(const char* name, uint32_t nbuf) {
    Ctx& c = ctx();
    const std::string key = std::string(name) + "#" + std::to_string(nbuf);
    auto it = c.pipes.find(key);
    if (it != c.pipes.end()) return it->second;
    VkShaderModule mod = module_of(name);
    if (!mod) return VK_NULL_HANDLE;
    VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    st.module = mod;
    st.pName = "main";
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    uint32_t want_sg = 0;
    if (std::strcmp(name, "gemm") == 0 || std::strcmp(name, "mmq") == 0) want_sg = c.mm_sg;
    if (std::strcmp(name, "gdn_state") == 0 || std::strcmp(name, "gdn_fused") == 0) want_sg = c.delta_sg;
    if (std::strcmp(name, "mmvq") == 0 || std::strcmp(name, "mmvq_ids") == 0 || std::strcmp(name, "mmvq_slots") == 0 ||
        std::strcmp(name, "gemv") == 0 || std::strcmp(name, "quant_q8") == 0 || std::strcmp(name, "swiglu_q8") == 0 ||
        std::strcmp(name, "attend") == 0 || std::strcmp(name, "attend_part") == 0 ||
        std::strcmp(name, "attend_join") == 0 || std::strcmp(name, "qsa_attend") == 0 ||
        std::strcmp(name, "qsa_part") == 0 || std::strcmp(name, "qsa_join") == 0 ||
        std::strcmp(name, "qsa_score") == 0 || std::strcmp(name, "qsa_store") == 0)
        want_sg = 32;
    if (want_sg && c.feat.subgroup_size_control_compute && c.feat.min_subgroup <= want_sg &&
        c.feat.max_subgroup >= want_sg) {
        req.requiredSubgroupSize = want_sg;
        st.pNext = &req;
    }
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = st;
    ci.layout = pll_of(nbuf);
    VkPipeline p = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(c.device, c.pcache, 1, &ci, nullptr, &p) != VK_SUCCESS) return VK_NULL_HANDLE;
    c.pipes[key] = p;
    return p;
}

void reap_locked() {
    Ctx& c = ctx();
    while (!c.inflight.empty()) {
        Ctx::Pending& p = c.inflight.front();
        if (vkGetFenceStatus(c.device, p.fence) != VK_SUCCESS) break;
        if (p.free_cmd && p.cmd) vkFreeCommandBuffers(c.device, c.pool, 1, &p.cmd);
        for (const Ctx::LiveSet& s : p.sets) c.free_sets.push_back(s);
        vkDestroyFence(c.device, p.fence, nullptr);
        c.last_completed = p.serial;
        c.inflight.erase(c.inflight.begin());
    }
}

Error submit_cmd_locked(VkCommandBuffer cmd, std::vector<Ctx::LiveSet> sets, bool free_cmd) {
    Ctx& c = ctx();
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(c.device, &fi, nullptr, &fence) != VK_SUCCESS) return fail(kErrorLaunchFailure);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    const VkResult r = vkQueueSubmit(c.queue, 1, &si, fence);
    if (r != VK_SUCCESS) {
        vkDestroyFence(c.device, fence, nullptr);
        return fail(kErrorLaunchFailure);
    }
    Ctx::Pending pending;
    pending.fence = fence;
    pending.cmd = cmd;
    pending.sets = std::move(sets);
    pending.serial = ++c.last_serial;
    pending.free_cmd = free_cmd;
    c.inflight.push_back(std::move(pending));
    reap_locked();
    return kSuccess;
}

Error flush_submit_locked() {
    Ctx& c = ctx();
    reap_locked();
    if (!c.batch_open) return kSuccess;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT;
    vkCmdPipelineBarrier(c.batch, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                         nullptr);
    vkEndCommandBuffer(c.batch);
    c.batch_open = false;
    VkCommandBuffer cmd = c.batch;
    c.batch = VK_NULL_HANDLE;
    std::vector<Ctx::LiveSet> sets = std::move(c.batch_sets);
    c.batch_sets.clear();
    return submit_cmd_locked(cmd, std::move(sets), true);
}

Error wait_serial_locked(uint64_t serial) {
    Ctx& c = ctx();
    const Error se = flush_submit_locked();
    if (se != kSuccess) return se;
    if (serial == 0 || serial <= c.last_completed) return kSuccess;
    for (Ctx::Pending& p : c.inflight) {
        if (p.serial < serial) continue;
        if (vkWaitForFences(c.device, 1, &p.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return fail(kErrorLaunchFailure);
        reap_locked();
        return serial <= c.last_completed ? kSuccess : fail(kErrorLaunchFailure);
    }
    reap_locked();
    return serial <= c.last_completed ? kSuccess : fail(kErrorLaunchFailure);
}

Error wait_all_locked() {
    Ctx& c = ctx();
    const Error se = flush_submit_locked();
    if (se != kSuccess) return se;
    if (c.inflight.empty()) {
        reap_locked();
        return kSuccess;
    }
    return wait_serial_locked(c.last_serial);
}

Error flush_locked() { return wait_all_locked(); }

void ensure_batch_locked() {
    Ctx& c = ctx();
    if (c.batch_open) return;
    c.batch = begin_cmd();
    c.batch_open = true;
}

VkCommandBuffer begin_cmd() {
    Ctx& c = ctx();
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = c.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(c.device, &ai, &cmd);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    return cmd;
}

void* host_view(const void* device_pointer) {
    if (!device_pointer || !ensure()) return nullptr;
    Ctx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    flush_locked();
    vk::BufRef r;
    if (!lookup_locked(device_pointer, 1, &r)) return nullptr;
    return r.mapped;
}

void* metal_host_ptr(void* host, size_t) { return host; }

Error get_last_error() {
    Error e = g_last;
    g_last = kSuccess;
    return e;
}
Error peek_last_error() { return g_last; }
const char* error_string(Error e) {
    switch (e) {
        case kSuccess: return "no error";
        case kNotReady: return "not ready";
        case kErrorInvalidValue: return "invalid value";
        case kErrorMemoryAllocation: return "out of memory";
        case kErrorUnsupported: return "operation not supported on Vulkan";
        case kErrorLaunchFailure: return "Vulkan kernel or command failed";
        default: return "Vulkan runtime error";
    }
}

Error get_device(int* dev) {
    if (dev) *dev = 0;
    return kSuccess;
}
Error set_device(int dev) { return dev == 0 ? kSuccess : fail(kErrorInvalidValue); }
Error device_count(int* n) {
    if (!n) return fail(kErrorInvalidValue);
    *n = ensure() ? 1 : 0;
    return kSuccess;
}
Error device_synchronize() {
    if (!ensure()) return fail(kErrorUnsupported);
    Ctx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    return wait_all_locked();
}
Error mem_get_info(size_t* free_b, size_t* total_b) {
    if (!ensure()) return fail(kErrorUnsupported);
    Ctx& c = ctx();
    if (total_b) *total_b = c.total_mem;
    if (free_b) *free_b = uma_free_bytes(c.total_mem);
    return kSuccess;
}
Error get_device_properties(DeviceProp* p, int dev) {
    if (dev != 0 || !p) return fail(kErrorInvalidValue);
    if (!ensure()) return fail(kErrorUnsupported);
    Ctx& c = ctx();
    *p = DeviceProp{};
    std::snprintf(p->name, sizeof p->name, "%s", c.feat.name);
    p->multiProcessorCount = 8;
    p->totalGlobalMem = c.total_mem;
    p->warpSize = (int) c.subgroup;
    p->integrated = c.uma ? 1 : 0;
    p->major = 1;
    p->minor = 3;
    return kSuccess;
}
Error device_integrated(int* v, int dev) {
    if (dev != 0 || !v) return fail(kErrorInvalidValue);
    if (!ensure()) return fail(kErrorUnsupported);
    *v = ctx().uma ? 1 : 0;
    return kSuccess;
}
Error device_sm_count(int* v, int dev) {
    if (dev != 0 || !v) return fail(kErrorInvalidValue);
    *v = 8;
    return kSuccess;
}
Error device_clock_khz(int* v, int dev) {
    if (dev != 0 || !v) return fail(kErrorInvalidValue);
    *v = 0;
    return kSuccess;
}
Error runtime_version(int* v) {
    if (v) *v = 130;
    return kSuccess;
}
Error device_can_access_peer(int* v, int, int) {
    if (v) *v = 0;
    return kSuccess;
}
Error device_enable_peer_access(int, unsigned) { return fail(kErrorUnsupported); }

Error malloc_device_raw(void** p, size_t bytes) { return alloc_buf(p, bytes, false); }
Error free_device(void* p) { return free_buf(p); }
Error host_alloc_raw(void** p, size_t bytes, unsigned) { return alloc_buf(p, bytes, true); }
Error free_host(void* p) { return free_buf(p); }
Error host_device_pointer_raw(void** dev, void* host) {
    if (dev) *dev = host;
    return kSuccess;
}
Error host_register(void*, size_t, unsigned) { return kSuccess; }
Error host_unregister(void*) { return kSuccess; }

Error memset_device(void* p, int value, size_t bytes) {
    if (!bytes) return kSuccess;
    if (!ensure()) return fail(kErrorUnsupported);
    Ctx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    flush_locked();
    vk::BufRef r;
    if (lookup_locked(p, bytes, &r) && r.mapped) {
        std::memset(r.mapped, value, bytes);
        return kSuccess;
    }
    if (p) {
        std::memset(p, value, bytes);
        return kSuccess;
    }
    return fail(kErrorInvalidValue);
}
Error memset_async(void* p, int value, size_t bytes, Stream) { return memset_device(p, value, bytes); }

static bool hostish(const void* p, size_t n) {
    vk::BufRef r;
    return lookup_locked(p, n ? n : 1, &r);
}

Error memcpy_sync(void* dst, const void* src, size_t bytes, CopyKind) {
    if (!bytes) return kSuccess;
    if (!dst || !src) return fail(kErrorInvalidValue);
    if (!ensure()) return fail(kErrorUnsupported);
    device_synchronize();
    std::memcpy(dst, src, bytes);
    return kSuccess;
}
Error memcpy_async(void* dst, const void* src, size_t bytes, CopyKind, Stream) {
    if (!bytes) return kSuccess;
    if (!dst || !src) return fail(kErrorInvalidValue);
    if (!ensure()) return fail(kErrorUnsupported);
    Ctx& c = ctx();
    if (c.capturing) {
        std::lock_guard<std::mutex> lk(c.mu);
        Ctx::CapNode node;
        node.kind = Ctx::CapNode::Copy;
        node.copy_dst = dst;
        node.copy_src = src;
        node.copy_bytes = bytes;
        c.cap_nodes.push_back(std::move(node));
        return kSuccess;
    }
    bool live = false;
    {
        std::lock_guard<std::mutex> lk(c.mu);
        vk::BufRef rd, rs;
        live = (bytes % 4) == 0 && lookup_locked(dst, bytes, &rd) && lookup_locked(src, bytes, &rs) &&
               rd.size >= bytes && rs.size >= bytes;
    }
    if (live) {
        strata::vk::Push p;
        p.i(10);
        p.i(int(bytes / 4));
        p.i(1);
        p.i(0);
        p.i(0);
        p.i(0);
        p.i(0);
        p.i(0);
        p.f(0.0f);
        p.f(0.0f);
        p.f(0.0f);
        uint32_t groups = uint32_t((bytes / 4 + 255) / 256);
        if (groups == 0) groups = 1;
        uint32_t gx = groups, gy = 1;
        if (groups > 65535u) {
            gx = 65535u;
            gy = (groups + 65534u) / 65535u;
        }
        const void* bufs[4] = {src, nullptr, dst, nullptr};
        const int e = strata::vk::dispatch("elem", gx, gy, 1, bufs, 4, p.w, p.n * 4u, nullptr);
        return e == 0 ? kSuccess : fail((Error) e);
    }
    return memcpy_sync(dst, src, bytes, kCopyDefault);
}
Error memcpy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, CopyKind,
                      Stream) {
    if (!ensure()) return fail(kErrorUnsupported);
    device_synchronize();
    auto* d = (char*) dst;
    auto* s = (const char*) src;
    for (size_t y = 0; y < height; ++y) std::memcpy(d + y * dpitch, s + y * spitch, width);
    return kSuccess;
}
Error memcpy_peer_async(void* dst, int, const void* src, int, size_t bytes, Stream s) {
    return memcpy_async(dst, src, bytes, kDeviceToDevice, s);
}

struct StreamImpl {
    bool capturing = false;
};
struct EventImpl {
    bool recorded = false;
    uint64_t serial = 0;
    std::chrono::steady_clock::time_point t{};
};
struct GraphImpl {
    size_t nodes = 0;
    std::vector<Ctx::CapNode> rec;
};
struct GraphExecImpl {
    std::vector<Ctx::CapNode> rec;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets;
    std::vector<EventImpl*> events;
    bool baked = false;
    bool fallback = false;
};

static StreamImpl g_default_stream;

static StreamImpl* as_stream(Stream s) { return s ? s : &g_default_stream; }

Error stream_create(Stream* s, unsigned) {
    if (!s) return fail(kErrorInvalidValue);
    *s = new StreamImpl;
    return kSuccess;
}
Error stream_destroy(Stream s) {
    if (s && s != &g_default_stream) delete s;
    return kSuccess;
}
Error stream_synchronize(Stream) { return device_synchronize(); }
Error stream_query(Stream) {
    if (!ensure()) return fail(kErrorUnsupported);
    Ctx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    reap_locked();
    return (c.batch_open || !c.inflight.empty()) ? kNotReady : kSuccess;
}
Error stream_wait_event(Stream, Event e, unsigned) { return event_synchronize(e); }
Error launch_host_func(Stream, HostFn fn, void* arg) {
    const Error e = device_synchronize();
    if (e != kSuccess) return e;
    if (fn) fn(arg);
    return kSuccess;
}

Error event_create(Event* e, unsigned) {
    if (!e) return fail(kErrorInvalidValue);
    *e = new EventImpl;
    return kSuccess;
}
Error event_destroy(Event e) {
    delete e;
    return kSuccess;
}
Error event_record(Event e, Stream) {
    if (!e) return fail(kErrorInvalidValue);
    if (!ensure()) return fail(kErrorUnsupported);
    Ctx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    if (c.capturing) {
        Ctx::CapNode node;
        node.kind = Ctx::CapNode::Event;
        node.event = e;
        c.cap_nodes.push_back(std::move(node));
        e->recorded = true;
        e->serial = 0;
        e->t = std::chrono::steady_clock::now();
        return kSuccess;
    }
    const Error se = flush_submit_locked();
    if (se != kSuccess) return se;
    e->recorded = true;
    e->serial = c.last_serial;
    e->t = std::chrono::steady_clock::now();
    return kSuccess;
}
Error event_query(Event e) {
    if (!e || !e->recorded) return kSuccess;
    if (!ensure()) return fail(kErrorUnsupported);
    Ctx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    reap_locked();
    return e->serial <= c.last_completed ? kSuccess : kNotReady;
}
Error event_synchronize(Event e) {
    if (!e || !e->recorded) return kSuccess;
    if (!ensure()) return fail(kErrorUnsupported);
    Ctx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    return wait_serial_locked(e->serial);
}
Error event_elapsed_ms(float* ms, Event a, Event b) {
    if (!ms || !a || !b || !a->recorded || !b->recorded) return fail(kErrorInvalidValue);
    const Error ea = event_synchronize(a);
    if (ea != kSuccess) return ea;
    const Error eb = event_synchronize(b);
    if (eb != kSuccess) return eb;
    *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count();
    return kSuccess;
}

Error begin_capture(Stream s) {
    if (!ensure()) return fail(kErrorUnsupported);
    Ctx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    flush_locked();
    c.capturing = true;
    c.cap_nodes.clear();
    as_stream(s)->capturing = true;
    return kSuccess;
}
Error end_capture(Stream s, Graph* g) {
    if (!g) return fail(kErrorInvalidValue);
    Ctx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    if (!c.capturing) {
        *g = nullptr;
        return fail(kErrorUnsupported);
    }
    auto* impl = new GraphImpl;
    impl->rec = std::move(c.cap_nodes);
    impl->nodes = impl->rec.size();
    c.cap_nodes.clear();
    c.capturing = false;
    as_stream(s)->capturing = false;
    *g = impl;
    return kSuccess;
}
bool stream_capturing(Stream s) {
    if (ctx().capturing) return true;
    return as_stream(s)->capturing;
}
Error graph_node_count(Graph g, size_t* n) {
    if (n) *n = g ? g->nodes : 0;
    return g ? kSuccess : fail(kErrorInvalidValue);
}
Error graph_instantiate(GraphExec* x, Graph g);
Error graph_launch(GraphExec x, Stream s);
Error graph_upload(GraphExec, Stream) { return kSuccess; }
Error graph_destroy(Graph g) {
    delete g;
    return kSuccess;
}
Error graph_exec_destroy(GraphExec x) {
    if (!x) return kSuccess;
    if (ensure()) {
        Ctx& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        wait_all_locked();
        if (x->cmd) vkFreeCommandBuffers(c.device, c.pool, 1, &x->cmd);
        if (x->pool) vkDestroyDescriptorPool(c.device, x->pool, nullptr);
    }
    delete x;
    return kSuccess;
}

}  // namespace strata::gpu

namespace strata::vk {

bool ready() { return strata::gpu::ensure(); }
VkDevice device() { return strata::gpu::ctx().device; }
VkPhysicalDevice physical() { return strata::gpu::ctx().phys; }
VkQueue queue() { return strata::gpu::ctx().queue; }
uint32_t queue_family() { return strata::gpu::ctx().qfam; }
VkCommandPool command_pool() { return strata::gpu::ctx().pool; }
bool shader_float64() { return strata::gpu::ctx().fp64; }
uint32_t subgroup_size() { return strata::gpu::ctx().subgroup; }

bool lookup(const void* ptr, size_t bytes, BufRef* out) {
    if (!strata::gpu::ensure()) return false;
    auto& c = strata::gpu::ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    return strata::gpu::lookup_locked(ptr, bytes, out);
}

bool device_address(const void* ptr, uint64_t* out) {
    if (!ptr || !out || !strata::gpu::ensure()) return false;
    auto& c = strata::gpu::ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    BufRef r;
    if (!strata::gpu::lookup_locked(ptr, 1, &r) || !r.buffer) return false;
    VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    info.buffer = r.buffer;
    const uint64_t base = vkGetBufferDeviceAddress(c.device, &info);
    if (!base) return false;
    *out = base + (uint64_t) r.offset;
    return true;
}

VkShaderModule load_shader(const char* name) {
    if (!strata::gpu::ensure()) return VK_NULL_HANDLE;
    auto& c = strata::gpu::ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    return strata::gpu::module_of(name);
}

int dispatch(const char* shader, uint32_t gx, uint32_t gy, uint32_t gz, const void* const* bufs, uint32_t nbuf,
             const void* push, uint32_t push_bytes, void*) {
    using namespace strata::gpu;
    if (!ensure()) return (int) kErrorUnsupported;
    Ctx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    if (gx == 0) gx = 1;
    if (gy == 0) gy = 1;
    if (gz == 0) gz = 1;
    if (c.capturing) {
        Ctx::CapNode node;
        node.shader = shader;
        node.gx = gx;
        node.gy = gy;
        node.gz = gz;
        node.bufs.assign(bufs, bufs + nbuf);
        if (push && push_bytes) {
            node.push.resize((push_bytes + 3) / 4);
            std::memcpy(node.push.data(), push, push_bytes);
        }
        c.cap_nodes.push_back(std::move(node));
        return (int) kSuccess;
    }
    VkPipeline pipe = pipe_of(shader, nbuf);
    if (!pipe) return (int) fail(kErrorLaunchFailure);

    if (!c.graph_recording) {
        reap_locked();
        if (c.batch_sets.size() >= 8000) {
            const Error fe = flush_submit_locked();
            if (fe != kSuccess) return (int) fe;
        }
    }

    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    VkDescriptorSetLayout layout = dsl_of(nbuf);
    dai.descriptorPool = c.graph_recording ? c.graph_pool : c.dpool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (!c.graph_recording) {
        for (size_t i = 0; i < c.free_sets.size(); ++i) {
            if (c.free_sets[i].nbuf != nbuf) continue;
            set = c.free_sets[i].set;
            c.free_sets[i] = c.free_sets.back();
            c.free_sets.pop_back();
            break;
        }
    }
    if (set == VK_NULL_HANDLE && vkAllocateDescriptorSets(c.device, &dai, &set) != VK_SUCCESS) {
        if (c.graph_recording) return (int) fail(kErrorLaunchFailure);
        wait_all_locked();
        vkResetDescriptorPool(c.device, c.dpool, 0);
        c.batch_sets.clear();
        c.free_sets.clear();
        if (vkAllocateDescriptorSets(c.device, &dai, &set) != VK_SUCCESS) return (int) fail(kErrorLaunchFailure);
    }

    std::vector<VkDescriptorBufferInfo> infos(nbuf);
    std::vector<VkWriteDescriptorSet> writes(nbuf);
    std::vector<BufRef> refs(nbuf);
    uint32_t packed[64] = {};
    if (!alloc_dummy_locked()) return (int) fail(kErrorMemoryAllocation);
    for (uint32_t i = 0; i < nbuf; ++i) {
        if (!bufs[i]) {
            refs[i].buffer = c.dummy.buffer;
            refs[i].offset = 0;
            refs[i].size = c.dummy.size;
            refs[i].mapped = c.dummy.mapped;
        } else if (!lookup_locked(bufs[i], 1, &refs[i])) {
            std::fprintf(stderr, "strata-poly vulkan: dispatch %s binding %u is not a live allocation\n", shader, i);
            return (int) fail(kErrorInvalidValue);
        }
        packed[i] = (uint32_t) refs[i].offset;
        infos[i].buffer = refs[i].buffer;
        infos[i].offset = 0;
        infos[i].range = VK_WHOLE_SIZE;
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    if (nbuf) vkUpdateDescriptorSets(c.device, nbuf, writes.data(), 0, nullptr);
    const uint32_t off_bytes = nbuf * 4u;
    if (off_bytes + push_bytes > 256) return (int) fail(kErrorInvalidValue);
    if (push && push_bytes) std::memcpy(packed + nbuf, push, push_bytes);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (c.graph_recording) {
        cmd = c.graph_cmd;
    } else {
        ensure_batch_locked();
        cmd = c.batch;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pll_of(nbuf), 0, 1, &set, 0, nullptr);
    if (nbuf || (push && push_bytes))
        vkCmdPushConstants(cmd, pll_of(nbuf), VK_SHADER_STAGE_COMPUTE_BIT, 0, off_bytes + push_bytes, packed);
    vkCmdDispatch(cmd, gx, gy, gz);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    if (c.graph_recording) {
        if (c.graph_sets) c.graph_sets->push_back(set);
    } else {
        c.batch_sets.push_back(Ctx::LiveSet{set, nbuf});
    }
    return (int) kSuccess;
}

}  // namespace strata::vk

namespace strata::gpu {

static bool copy_gpu_ok_locked(void* dst, const void* src, size_t bytes) {
    vk::BufRef rd, rs;
    return (bytes % 4) == 0 && lookup_locked(dst, bytes, &rd) && lookup_locked(src, bytes, &rs) && rd.size >= bytes &&
           rs.size >= bytes;
}

Error graph_instantiate(GraphExec* x, Graph g) {
    if (!x || !g) return fail(kErrorInvalidValue);
    if (!ensure()) return fail(kErrorUnsupported);
    auto* exec = new GraphExecImpl;
    exec->rec = g->rec;
    Ctx& c = ctx();
    bool bake = true;
    {
        std::lock_guard<std::mutex> lk(c.mu);
        for (const Ctx::CapNode& node : exec->rec) {
            if (node.kind == Ctx::CapNode::Copy && !copy_gpu_ok_locked(node.copy_dst, node.copy_src, node.copy_bytes)) {
                bake = false;
                break;
            }
        }
        if (bake && !exec->rec.empty()) {
            wait_all_locked();
            uint32_t nset = 0, ndesc = 0;
            for (const Ctx::CapNode& node : exec->rec) {
                if (node.kind == Ctx::CapNode::Dispatch) {
                    ++nset;
                    ndesc += (uint32_t) node.bufs.size();
                } else if (node.kind == Ctx::CapNode::Copy) {
                    ++nset;
                    ndesc += 4;
                }
            }
            if (nset == 0) nset = 1;
            if (ndesc == 0) ndesc = 1;
            VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ndesc};
            VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            dpi.maxSets = nset;
            dpi.poolSizeCount = 1;
            dpi.pPoolSizes = &ps;
            if (vkCreateDescriptorPool(c.device, &dpi, nullptr, &exec->pool) != VK_SUCCESS) bake = false;
            if (bake) {
                VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                ai.commandPool = c.pool;
                ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                ai.commandBufferCount = 1;
                if (vkAllocateCommandBuffers(c.device, &ai, &exec->cmd) != VK_SUCCESS) bake = false;
            }
            if (bake) {
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
                vkBeginCommandBuffer(exec->cmd, &bi);
                c.graph_recording = true;
                c.graph_cmd = exec->cmd;
                c.graph_pool = exec->pool;
                c.graph_sets = &exec->sets;
            }
        }
    }
    if (bake && exec->cmd) {
        for (const Ctx::CapNode& node : exec->rec) {
            if (node.kind == Ctx::CapNode::Event) {
                exec->events.push_back(static_cast<EventImpl*>(node.event));
                continue;
            }
            if (node.kind == Ctx::CapNode::Copy) {
                const Error e = memcpy_async(node.copy_dst, node.copy_src, node.copy_bytes, kCopyDefault, nullptr);
                if (e != kSuccess) bake = false;
                continue;
            }
            const int e = strata::vk::dispatch(node.shader.c_str(), node.gx, node.gy, node.gz, node.bufs.data(),
                                               (uint32_t) node.bufs.size(),
                                               node.push.empty() ? nullptr : node.push.data(),
                                               (uint32_t) (node.push.size() * 4), nullptr);
            if (e != 0) bake = false;
        }
        std::lock_guard<std::mutex> lk(c.mu);
        c.graph_recording = false;
        c.graph_cmd = VK_NULL_HANDLE;
        c.graph_pool = VK_NULL_HANDLE;
        c.graph_sets = nullptr;
        if (bake) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(exec->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr);
            vkEndCommandBuffer(exec->cmd);
            exec->baked = true;
        }
    } else {
        std::lock_guard<std::mutex> lk(c.mu);
        c.graph_recording = false;
    }
    if (!exec->baked) exec->fallback = true;
    *x = exec;
    return kSuccess;
}

Error graph_launch(GraphExec x, Stream) {
    if (!x) return fail(kErrorInvalidValue);
    if (x->baked && x->cmd) {
        if (!ensure()) return fail(kErrorUnsupported);
        Ctx& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        const Error se = flush_submit_locked();
        if (se != kSuccess) return se;
        const Error sub = submit_cmd_locked(x->cmd, std::vector<Ctx::LiveSet>{}, false);
        if (sub != kSuccess) return sub;
        for (EventImpl* e : x->events) {
            if (!e) continue;
            e->recorded = true;
            e->serial = c.last_serial;
            e->t = std::chrono::steady_clock::now();
        }
        return kSuccess;
    }
    for (const Ctx::CapNode& node : x->rec) {
        if (node.kind == Ctx::CapNode::Copy) {
            const Error e = memcpy_async(node.copy_dst, node.copy_src, node.copy_bytes, kCopyDefault, nullptr);
            if (e != kSuccess) return e;
            continue;
        }
        if (node.kind == Ctx::CapNode::Event) {
            const Error e = event_record(static_cast<Event>(node.event), nullptr);
            if (e != kSuccess) return e;
            continue;
        }
        const int e = strata::vk::dispatch(node.shader.c_str(), node.gx, node.gy, node.gz, node.bufs.data(),
                                           (uint32_t) node.bufs.size(), node.push.empty() ? nullptr : node.push.data(),
                                           (uint32_t) (node.push.size() * 4), nullptr);
        if (e != 0) return fail((Error) e);
    }
    return kSuccess;
}
}  // namespace strata::gpu




