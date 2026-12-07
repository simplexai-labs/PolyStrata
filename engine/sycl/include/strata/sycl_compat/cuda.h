#pragma once
// sycl_compat/cuda.h - Driver VMM API stub for SYCL builds.
// Reports VMM unsupported so strata-poly cleanly uses plain sycl::malloc_device allocations.
#include "cuda_runtime.h"

#define STRATA_VMM_NO_PROMPT_LEND 1

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef unsigned long long CUmemGenericAllocationHandle;

enum { CUDA_SUCCESS = 0, CUDA_ERROR_NOT_SUPPORTED = 801 };
enum { CU_MEM_ALLOCATION_TYPE_PINNED = 1 };
enum { CU_MEM_LOCATION_TYPE_DEVICE = 1 };
enum { CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3 };
enum { CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0 };
enum { CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102 };

struct CUmemLocation {
    int type;
    int id;
};
struct CUmemAllocationProp {
    int type;
    int requestedHandleTypes;
    CUmemLocation location;
    void* win32HandleMetaData;
    struct { unsigned char compressionType; unsigned char gpuDirectRDMACapable; unsigned short usage; unsigned char reserved[4]; } allocFlags;
};
struct CUmemAccessDesc {
    CUmemLocation location;
    int flags;
};

inline CUresult cuDeviceGet(CUdevice* dev, int ordinal) { if (dev) *dev = ordinal; return CUDA_SUCCESS; }
inline CUresult cuDeviceGetAttribute(int* val, int attr, CUdevice) {
    if (val) *val = (attr == CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED) ? 0 : 0;
    return CUDA_SUCCESS;
}
inline CUresult cuMemGetAllocationGranularity(size_t* g, const CUmemAllocationProp*, int) {
    if (g) *g = 2u << 20;
    return CUDA_ERROR_NOT_SUPPORTED;
}
inline CUresult cuGetErrorString(CUresult, const char** s) { if (s) *s = "VMM not supported on SYCL"; return CUDA_SUCCESS; }
inline CUresult cuMemCreate(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) { return CUDA_ERROR_NOT_SUPPORTED; }
inline CUresult cuMemRelease(CUmemGenericAllocationHandle) { return CUDA_SUCCESS; }
inline CUresult cuMemAddressReserve(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) { return CUDA_ERROR_NOT_SUPPORTED; }
inline CUresult cuMemAddressFree(CUdeviceptr, size_t) { return CUDA_SUCCESS; }
inline CUresult cuMemMap(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) { return CUDA_ERROR_NOT_SUPPORTED; }
inline CUresult cuMemUnmap(CUdeviceptr, size_t) { return CUDA_SUCCESS; }
inline CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) { return CUDA_ERROR_NOT_SUPPORTED; }
