#pragma once
// sycl_compat/cuda_runtime.h - Maps the CUDA Runtime API surface used by strata-poly host code onto SYCL / dpct.
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>

#if defined(_WIN32)
#include <dxgi1_4.h>
#include <windows.h>
#ifdef far
#undef far
#endif
#ifdef near
#undef near
#endif
#ifdef OUT
#undef OUT
#endif
#ifdef IN
#undef IN
#endif
#endif

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif

typedef int cudaError_t;
enum {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorNotReady = 600,
    cudaErrorPeerAccessAlreadyEnabled = 704,
    cudaErrorStreamCaptureUnsupported = 900,
    cudaErrorNotSupported = 801,
    cudaErrorUnknown = 999
};

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};

enum {
    cudaStreamDefault = 0,
    cudaStreamNonBlocking = 1
};

enum {
    cudaEventDefault = 0,
    cudaEventBlockingSync = 1,
    cudaEventDisableTiming = 2
};

enum {
    cudaHostAllocDefault = 0,
    cudaHostAllocPortable = 1,
    cudaHostAllocMapped = 2,
    cudaHostAllocWriteCombined = 4
};

enum {
    cudaHostRegisterDefault = 0,
    cudaHostRegisterPortable = 1,
    cudaHostRegisterMapped = 2,
    cudaHostRegisterReadOnly = 8
};

enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2
};

enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1,
    cudaStreamCaptureStatusInvalidated = 2
};

enum cudaDeviceAttr {
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrClockRate = 13,
    cudaDevAttrMemoryClockRate = 36,
    cudaDevAttrGlobalMemoryBusWidth = 37,
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76,
    cudaDevAttrIntegrated = 18,
    cudaDevAttrMaxSharedMemoryPerBlock = 8,
    cudaDevAttrUnifiedAddressing = 41,
    cudaDevAttrCanUseHostPointerForRegisteredMem = 91
};

enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
    cudaFuncAttributePreferredSharedMemoryCarveout = 9
};

struct strata_sycl_event {
    sycl::event ev;
    sycl::queue* q = nullptr;
    uint32_t* flag = nullptr;
    uint32_t seq = 0;
    bool captured = false;
};
typedef sycl::queue* cudaStream_t;
typedef strata_sycl_event* cudaEvent_t;
typedef void* cudaGraph_t;
typedef void* cudaGraphExec_t;
typedef void* cudaGraphNode_t;
typedef void (*cudaHostFn_t)(void* userData);

struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    size_t sharedMemPerBlockOptin;
    int regsPerBlock;
    int warpSize;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int multiProcessorCount;
    int clockRate;
    int memoryClockRate;
    int memoryBusWidth;
    int major;
    int minor;
    int integrated;
    int pciDomainID;
    int pciBusID;
    int pciDeviceID;
    int canMapHostMemory;
    char luid[8];
    unsigned int luidDeviceNodeMask;
};

struct cudaFuncAttributes {
    size_t sharedSizeBytes;
    size_t constSizeBytes;
    size_t localSizeBytes;
    int maxThreadsPerBlock;
    int numRegs;
    int ptxVersion;
    int binaryVersion;
    int cacheModeCA;
    int maxDynamicSharedSizeBytes;
    int preferredShmemCarveout;
};

namespace strata::sycl_compat {
inline thread_local cudaError_t g_last_err = cudaSuccess;
inline cudaError_t set_err(cudaError_t e) {
    g_last_err = e;
    return e;
}
inline sycl::queue& q(cudaStream_t s = nullptr) {
    return *strata::q_of(s);
}
#if defined(_WIN32)
inline bool dxgi_free_vram(size_t* free_out, size_t* total_out) {
    IDXGIFactory4* fac = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&fac)) || !fac) return false;
    bool ok = false;
    size_t best_budget = 0;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* a1 = nullptr;
        if (fac->EnumAdapters1(i, &a1) == DXGI_ERROR_NOT_FOUND) break;
        if (!a1) continue;
        DXGI_ADAPTER_DESC1 desc{};
        a1->GetDesc1(&desc);
        if (desc.VendorId == 0x8086 && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
            IDXGIAdapter3* a3 = nullptr;
            if (SUCCEEDED(a1->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3)) && a3) {
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
                    if (info.Budget > best_budget) {
                        best_budget = (size_t)info.Budget;
                        size_t avail = info.Budget > info.CurrentUsage ? (size_t)(info.Budget - info.CurrentUsage) : 0;
                        if (free_out) *free_out = avail;
                        if (total_out && desc.DedicatedVideoMemory > 0) *total_out = (size_t)desc.DedicatedVideoMemory;
                        ok = true;
                    }
                }
                a3->Release();
            }
        }
        a1->Release();
    }
    fac->Release();
    return ok;
}
#endif
}  // namespace strata::sycl_compat

inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidValue: return "invalid argument";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorNotReady: return "device not ready";
        case cudaErrorStreamCaptureUnsupported: return "stream capture unsupported on SYCL";
        case cudaErrorNotSupported: return "operation not supported on SYCL";
        default: return "SYCL runtime error";
    }
}
inline cudaError_t cudaGetLastError() {
    cudaError_t e = strata::sycl_compat::g_last_err;
    strata::sycl_compat::g_last_err = cudaSuccess;
    return e;
}
inline cudaError_t cudaPeekAtLastError() { return strata::sycl_compat::g_last_err; }

inline cudaError_t cudaGetDeviceCount(int* count) {
    if (!count) return cudaErrorInvalidValue;
    *count = (int)dpct::device_count();
    if (*count <= 0) *count = 1;
    return cudaSuccess;
}
inline cudaError_t cudaGetDevice(int* dev) {
    if (!dev) return cudaErrorInvalidValue;
    *dev = (int)dpct::get_current_device_id();
    return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int dev) {
    try {
        dpct::select_device(dev);
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorInvalidValue);
    }
}
inline cudaError_t cudaDriverGetVersion(int* ver) {
    if (ver) *ver = 12000;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceCanAccessPeer(int* can, int, int) {
    if (can) *can = 0;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned int) { return cudaSuccess; }
inline cudaError_t cudaDeviceDisablePeerAccess(int) { return cudaSuccess; }

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int dev) {
    if (!prop) return cudaErrorInvalidValue;
    std::memset(prop, 0, sizeof(*prop));
    try {
        auto& d = dpct::get_device(dev);
        std::string nm = d.get_info<sycl::info::device::name>();
        std::snprintf(prop->name, sizeof(prop->name), "%s", nm.c_str());
        prop->totalGlobalMem = (size_t)d.get_info<sycl::info::device::global_mem_size>();
        prop->sharedMemPerBlock = (size_t)d.get_info<sycl::info::device::local_mem_size>();
        prop->sharedMemPerBlockOptin = prop->sharedMemPerBlock;
        prop->regsPerBlock = 65536;
        prop->warpSize = 32;
        prop->maxThreadsPerBlock = (int)d.get_info<sycl::info::device::max_work_group_size>();
        prop->maxThreadsDim[0] = prop->maxThreadsPerBlock;
        prop->maxThreadsDim[1] = prop->maxThreadsPerBlock;
        prop->maxThreadsDim[2] = 64;
        prop->maxGridSize[0] = 2147483647;
        prop->maxGridSize[1] = 65535;
        prop->maxGridSize[2] = 65535;
        prop->multiProcessorCount = (int)d.get_info<sycl::info::device::max_compute_units>();
        prop->clockRate = (int)d.get_info<sycl::info::device::max_clock_frequency>() * 1000;
        prop->memoryClockRate = 9500000;
        prop->memoryBusWidth = 192;
        prop->major = 8;
        prop->minor = 0;
        prop->integrated = d.get_info<sycl::info::device::host_unified_memory>() ? 1 : 0;
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorInvalidValue);
    }
}

inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int dev) {
    if (!val) return cudaErrorInvalidValue;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return cudaErrorInvalidValue;
    switch (attr) {
        case cudaDevAttrMaxSharedMemoryPerBlockOptin:
        case cudaDevAttrMaxSharedMemoryPerBlock: *val = (int)p.sharedMemPerBlock; break;
        case cudaDevAttrMultiProcessorCount: *val = p.multiProcessorCount; break;
        case cudaDevAttrClockRate: *val = p.clockRate; break;
        case cudaDevAttrMemoryClockRate: *val = p.memoryClockRate; break;
        case cudaDevAttrGlobalMemoryBusWidth: *val = p.memoryBusWidth; break;
        case cudaDevAttrComputeCapabilityMajor: *val = p.major; break;
        case cudaDevAttrComputeCapabilityMinor: *val = p.minor; break;
        case cudaDevAttrIntegrated: *val = p.integrated; break;
        default: *val = 0; break;
    }
    return cudaSuccess;
}

inline cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
    size_t tot = 0, fr = 0;
    try {
        auto& d = dpct::get_current_device();
        tot = (size_t)d.get_info<sycl::info::device::global_mem_size>();
        fr = tot;
#if defined(_WIN32)
        strata::sycl_compat::dxgi_free_vram(&fr, &tot);
#else
        try {
            fr = (size_t)d.get_info<sycl::ext::intel::info::device::free_memory>();
        } catch (...) {
            fr = tot * 8 / 10;
        }
#endif
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
    if (free_bytes) *free_bytes = fr;
    if (total_bytes) *total_bytes = tot;
    return cudaSuccess;
}

inline cudaError_t cudaMalloc(void** ptr, size_t bytes) {
    if (!ptr) return cudaErrorInvalidValue;
    if (bytes == 0) { *ptr = nullptr; return cudaSuccess; }
    try {
        *ptr = sycl::malloc_device(bytes, strata::sycl_compat::q());
        return *ptr ? cudaSuccess : strata::sycl_compat::set_err(cudaErrorMemoryAllocation);
    } catch (...) {
        *ptr = nullptr;
        return strata::sycl_compat::set_err(cudaErrorMemoryAllocation);
    }
}
template <typename T>
inline cudaError_t cudaMalloc(T** ptr, size_t bytes) {
    void* p = nullptr;
    auto e = cudaMalloc(&p, bytes);
    if (ptr) *ptr = static_cast<T*>(p);
    return e;
}
inline cudaError_t cudaFree(void* ptr) {
    if (!ptr) return cudaSuccess;
    try {
        sycl::free(ptr, strata::sycl_compat::q());
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorInvalidValue);
    }
}

inline cudaError_t cudaMallocHost(void** ptr, size_t bytes) {
    if (!ptr) return cudaErrorInvalidValue;
    if (bytes == 0) { *ptr = nullptr; return cudaSuccess; }
    try {
        *ptr = strata::host_malloc_polled(bytes, strata::sycl_compat::q());
        return *ptr ? cudaSuccess : strata::sycl_compat::set_err(cudaErrorMemoryAllocation);
    } catch (...) {
        *ptr = nullptr;
        return strata::sycl_compat::set_err(cudaErrorMemoryAllocation);
    }
}
inline cudaError_t cudaHostAlloc(void** ptr, size_t bytes, unsigned int) {
    return cudaMallocHost(ptr, bytes);
}
template <typename T>
inline cudaError_t cudaMallocHost(T** ptr, size_t bytes) {
    void* p = nullptr;
    auto e = cudaMallocHost(&p, bytes);
    if (ptr) *ptr = static_cast<T*>(p);
    return e;
}
template <typename T>
inline cudaError_t cudaHostAlloc(T** ptr, size_t bytes, unsigned int flags) {
    return cudaMallocHost(ptr, bytes);
}
inline cudaError_t cudaFreeHost(void* ptr) {
    if (!ptr) return cudaSuccess;
    try {
        strata::host_free_polled(ptr, strata::sycl_compat::q());
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorInvalidValue);
    }
}
inline cudaError_t cudaHostGetDevicePointer(void** dev_ptr, void* host_ptr, unsigned int) {
    if (!dev_ptr) return cudaErrorInvalidValue;
    *dev_ptr = host_ptr;
    return cudaSuccess;
}
inline cudaError_t cudaHostRegister(void*, size_t, unsigned int) { return cudaSuccess; }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }

inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind) {
    if (bytes == 0) return cudaSuccess;
    try {
        dpct::get_current_device().queues_wait_and_throw();
        auto& qu = strata::sycl_compat::q();
        qu.memcpy(dst, src, bytes).wait();
        return cudaSuccess;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sycl_compat cudaMemcpy(%zu B) failed: %s\n", bytes, e.what());
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}
inline bool& strata_capturing_flag() {
    thread_local bool cap = false;
    return cap;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t s = nullptr) {
    if (bytes == 0) return cudaSuccess;
    try {
        auto& qu = strata::sycl_compat::q(s);
        // Level Zero V2 allocates internal staging buffers for async H2D from non-USM host memory (e.g. mmap'd GGUF);
        // draining large unpinned H2D copies avoids UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY during weight upload.
        if (!strata_capturing_flag() && kind == cudaMemcpyHostToDevice && bytes >= 65536 &&
            sycl::get_pointer_type(src, qu.get_context()) == sycl::usm::alloc::unknown) {
            qu.memcpy(dst, src, bytes).wait();
        } else {
            qu.memcpy(dst, src, bytes);
        }
        return cudaSuccess;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sycl_compat cudaMemcpyAsync(%zu B) failed: %s\n", bytes, e.what());
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}
inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, cudaMemcpyKind, cudaStream_t s = nullptr) {
    if (width == 0 || height == 0) return cudaSuccess;
    try {
        auto& qu = strata::sycl_compat::q(s);
        if (dpitch == width && spitch == width) {
            qu.memcpy(dst, src, width * height);
        } else {
            auto* d = static_cast<uint8_t*>(dst);
            const auto* p = static_cast<const uint8_t*>(src);
            for (size_t r = 0; r < height; ++r) qu.memcpy(d + r * dpitch, p + r * spitch, width);
        }
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}
inline cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                                size_t width, size_t height, cudaMemcpyKind k) {
    try { dpct::get_current_device().queues_wait_and_throw(); } catch (...) {}
    auto e = cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, k, nullptr);
    if (e == cudaSuccess) strata::sycl_compat::q().wait();
    return e;
}

inline cudaError_t cudaMemset(void* ptr, int val, size_t bytes) {
    if (bytes == 0) return cudaSuccess;
    try {
        dpct::get_current_device().queues_wait_and_throw();
        auto& qu = strata::sycl_compat::q();
        if (val == 0 && bytes >= (64u << 20)) {
            strata::big_fill_zero(qu, ptr, bytes);
        } else {
            qu.memset(ptr, val, bytes).wait();
        }
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}
inline cudaError_t cudaMemsetAsync(void* ptr, int val, size_t bytes, cudaStream_t s = nullptr) {
    if (bytes == 0) return cudaSuccess;
    try {
        strata::sycl_compat::q(s).memset(ptr, val, bytes);
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}

inline cudaError_t cudaStreamCreate(cudaStream_t* s) {
    if (!s) return cudaErrorInvalidValue;
    try {
        *s = dpct::get_current_device().create_queue();
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { return cudaStreamCreate(s); }
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned int, int) { return cudaStreamCreate(s); }
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* lo, int* hi) { if (lo) *lo = 0; if (hi) *hi = 0; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    if (!s) return cudaSuccess;
    try {
        dpct::get_current_device().destroy_queue(s);
        return cudaSuccess;
    } catch (...) {
        return cudaSuccess;
    }
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    try {
        strata::sycl_compat::q(s).wait();
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}
inline cudaError_t cudaDeviceSynchronize() {
    try {
        dpct::get_current_device().queues_wait_and_throw();
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}

inline cudaError_t cudaEventCreate(cudaEvent_t* ev) {
    if (!ev) return cudaErrorInvalidValue;
    *ev = new strata_sycl_event();
    return cudaSuccess;
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned int) { return cudaEventCreate(ev); }
inline bool strata_doorbell_ev_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_DOORBELL_EV");
        return !v || v[0] != '0';
    }();
    return on;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t ev) {
    if (ev) {
        if (ev->flag && ev->q) {
            try { sycl::free(ev->flag, *ev->q); } catch (...) {}
        }
        delete ev;
    }
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t ev, cudaStream_t s = nullptr) {
    if (!ev) return cudaErrorInvalidValue;
    try {
        ev->q = strata::q_of(s);
        if (strata_capturing_flag()) {
            ev->captured = true;
            return cudaSuccess;
        }
        ev->captured = false;
        if (strata_doorbell_ev_on()) {
            if (!ev->flag) {
                ev->flag = sycl::malloc_host<uint32_t>(1, *ev->q);
                if (ev->flag) *ev->flag = 0;
            }
            if (ev->flag) {
                uint32_t next = ++ev->seq;
                ev->ev = ev->q->fill(ev->flag, next, 1);
                return cudaSuccess;
            }
        }
        ev->ev = ev->q->ext_oneapi_submit_barrier();
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t ev) {
    if (!ev) return cudaSuccess;
    try {
        if (ev->captured) {
            if (ev->q && strata_doorbell_ev_on()) {
                if (!ev->flag) {
                    ev->flag = sycl::malloc_host<uint32_t>(1, *ev->q);
                    if (ev->flag) *ev->flag = 0;
                }
                if (ev->flag) {
                    uint32_t target = ++ev->seq;
                    ev->ev = ev->q->fill(ev->flag, target, 1);
                    auto* p = ev->flag;
                    for (uint32_t spins = 0; spins < 50000000u; ++spins) {
                        if (std::atomic_ref<uint32_t>(*p).load(std::memory_order_acquire) >= target)
                            return cudaSuccess;
#if defined(_M_X64) || defined(__x86_64__)
                        __builtin_ia32_pause();
#endif
                    }
                }
            }
            if (ev->q) ev->q->wait();
            return cudaSuccess;
        }
        if (ev->flag && ev->seq > 0 && strata_doorbell_ev_on()) {
            auto* p = ev->flag;
            const uint32_t target = ev->seq;
            for (uint32_t spins = 0; spins < 50000000u; ++spins) {
                if (std::atomic_ref<uint32_t>(*p).load(std::memory_order_acquire) >= target)
                    return cudaSuccess;
#if defined(_M_X64) || defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
        }
        ev->ev.wait();
        if (ev->q) ev->q->wait();
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}
inline cudaError_t cudaEventQuery(cudaEvent_t ev) {
    if (!ev) return cudaSuccess;
    try {
        if (!ev->captured && ev->flag && ev->seq > 0 && strata_doorbell_ev_on()) {
            return std::atomic_ref<uint32_t>(*ev->flag).load(std::memory_order_acquire) >= ev->seq
                       ? cudaSuccess
                       : cudaErrorNotReady;
        }
        auto st = ev->ev.get_info<sycl::info::event::command_execution_status>();
        return st == sycl::info::event_command_status::complete ? cudaSuccess : cudaErrorNotReady;
    } catch (...) {
        return cudaSuccess;
    }
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t stop) {
    if (ms) *ms = 0.0f;
    if (!start || !stop) return cudaSuccess;
    try {
        stop->ev.wait();
        auto t0 = start->ev.get_profiling_info<sycl::info::event_profiling::command_end>();
        auto t1 = stop->ev.get_profiling_info<sycl::info::event_profiling::command_end>();
        if (ms) *ms = (float)(t1 > t0 ? (double)(t1 - t0) * 1e-6 : 0.0);
    } catch (...) {
        if (ms) *ms = 0.0f;
    }
    return cudaSuccess;
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t ev, unsigned int = 0) {
    if (!ev) return cudaSuccess;
    try {
        auto* dst_q = strata::q_of(s);
        if (ev->q && ev->q != dst_q) {
            ev->ev.wait();
            ev->q->wait();
        }
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}
inline cudaError_t cudaLaunchHostFunc(cudaStream_t s, cudaHostFn_t fn, void* data) {
    if (!fn) return cudaSuccess;
    try {
        strata::sycl_compat::q(s).submit([=](sycl::handler& h) {
            h.host_task([=]() { fn(data); });
        });
        return cudaSuccess;
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}

// Stream capture / SYCL Command-Graph via dpct::experimental::command_graph.
inline cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode) {
    try {
        dpct::experimental::begin_recording(strata::q_of(s));
        strata_capturing_flag() = true;
        return cudaSuccess;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sycl_compat cudaStreamBeginCapture failed: %s\n", e.what());
        return strata::sycl_compat::set_err(cudaErrorStreamCaptureUnsupported);
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorStreamCaptureUnsupported);
    }
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) {
    strata_capturing_flag() = false;
    try {
        dpct::experimental::command_graph_ptr cg = nullptr;
        dpct::experimental::end_recording(strata::q_of(s), &cg);
        if (g) *g = static_cast<cudaGraph_t>(cg);
        return cg ? cudaSuccess : cudaErrorUnknown;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sycl_compat cudaStreamEndCapture failed: %s\n", e.what());
        if (g) *g = nullptr;
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    } catch (...) {
        if (g) *g = nullptr;
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) {
    if (st) *st = strata_capturing_flag() ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
inline cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long) {
    if (!e || !g) return cudaErrorInvalidValue;
    try {
        auto* cg = static_cast<dpct::experimental::command_graph_ptr>(g);
        *e = static_cast<cudaGraphExec_t>(
            new sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>(
                cg->finalize()));
        return cudaSuccess;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "sycl_compat cudaGraphInstantiate failed: %s\n", ex.what());
        *e = nullptr;
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    } catch (...) {
        *e = nullptr;
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long flags = 0) {
    return cudaGraphInstantiateWithFlags(e, g, flags);
}
inline cudaError_t cudaGraphUpload(cudaGraphExec_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t s) {
    if (!e) return cudaErrorInvalidValue;
    try {
        auto* exec = static_cast<dpct::experimental::command_graph_exec_ptr>(e);
        strata::sycl_compat::q(s).ext_oneapi_graph(*exec);
        return cudaSuccess;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "sycl_compat cudaGraphLaunch failed: %s\n", ex.what());
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    } catch (...) {
        return strata::sycl_compat::set_err(cudaErrorUnknown);
    }
}
inline cudaError_t cudaGraphDestroy(cudaGraph_t g) {
    if (g) delete static_cast<dpct::experimental::command_graph_ptr>(g);
    return cudaSuccess;
}
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e) {
    if (e) delete static_cast<dpct::experimental::command_graph_exec_ptr>(e);
    return cudaSuccess;
}
inline cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t* nodes, size_t* n) {
    if (!g || !n) return cudaSuccess;
    try {
        auto* cg = static_cast<dpct::experimental::command_graph_ptr>(g);
        auto v = cg->get_nodes();
        *n = v.size();
        (void) nodes;
    } catch (...) {
        *n = 0;
    }
    return cudaSuccess;
}
template <typename T>
inline cudaError_t cudaFuncSetAttribute(T, cudaFuncAttribute, int) { return cudaSuccess; }
template <typename T>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, T) {
    if (attr) {
        std::memset(attr, 0, sizeof(*attr));
        attr->maxThreadsPerBlock = 1024;
        attr->maxDynamicSharedSizeBytes = 65536;
    }
    return cudaSuccess;
}
