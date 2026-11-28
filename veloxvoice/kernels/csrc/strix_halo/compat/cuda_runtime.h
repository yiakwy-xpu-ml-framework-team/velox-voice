// CUDA runtime shim for gfx1151 (Strix Halo) builds.
//
// The common kernels are written against CUDA spellings. On ROCm they are
// compiled by hipcc with `-I<csrc>/strix_halo/compat` first, so
// `#include <cuda_runtime.h>` resolves here and maps the handful of runtime
// types/calls used by the kernel packs onto HIP.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)

#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
// Process the bf16 helpers BEFORE the shuffle-widen macros below; that header
// defines its own __shfl_* overloads which must not be macro-expanded.
#include <hip/hip_bf16.h>

using cudaStream_t = hipStream_t;
using cudaError_t = hipError_t;
using cudaFuncAttributes = hipFuncAttributes;

constexpr auto cudaSuccess = hipSuccess;
constexpr auto cudaFuncAttributeMaxDynamicSharedMemorySize =
    hipFuncAttributeMaxDynamicSharedMemorySize;

// CUDA accepts a kernel symbol directly; HIP wants const void*.
template <typename Func>
inline hipError_t cudaFuncSetAttribute(Func *func, hipFuncAttribute attr,
                                       int value) {
  return ::hipFuncSetAttribute(reinterpret_cast<const void *>(func), attr,
                               value);
}

inline const char *cudaGetErrorString(hipError_t err) {
  return ::hipGetErrorString(err);
}
inline hipError_t cudaGetLastError() { return ::hipGetLastError(); }
inline hipError_t cudaDeviceSynchronize() { return ::hipDeviceSynchronize(); }
inline hipError_t cudaGetDevice(int *device) { return ::hipGetDevice(device); }
inline hipError_t cudaSetDevice(int device) { return ::hipSetDevice(device); }
inline hipError_t cudaDeviceGetAttribute(int *value, hipDeviceAttribute_t attr,
                                         int device) {
  return ::hipDeviceGetAttribute(value, attr, device);
}

// CUDA warp masks are 32-bit (0xffffffffu); HIP's wave32 shuffle templates
// require a 64-bit mask. Widen the CUDA spellings instead of touching every
// kernel call site.
__device__ __forceinline__ unsigned long long velox_hip_warp_mask(unsigned int) {
  return 0xffffffffffffffffull;
}
__device__ __forceinline__ unsigned long long velox_hip_warp_mask(unsigned long long mask) {
  return mask;
}
#define __shfl_down_sync(mask, ...) \
  ::__shfl_down_sync(velox_hip_warp_mask(mask), __VA_ARGS__)
#define __shfl_up_sync(mask, ...) \
  ::__shfl_up_sync(velox_hip_warp_mask(mask), __VA_ARGS__)
#define __shfl_xor_sync(mask, ...) \
  ::__shfl_xor_sync(velox_hip_warp_mask(mask), __VA_ARGS__)
#define __shfl_sync(mask, ...) \
  ::__shfl_sync(velox_hip_warp_mask(mask), __VA_ARGS__)

#endif  // __HIP_PLATFORM_AMD__
