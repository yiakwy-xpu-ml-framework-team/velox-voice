#pragma once

#if defined(__HIP_PLATFORM_AMD__)
// RDNA has no named `barrier.sync`; see csrc/strix_halo/barrier_hip.h.
#include "strix_halo/barrier_hip.h"
#else

namespace velox {
namespace hopper {

__device__ __forceinline__ void warpgroup_barrier(int barrier_id) {
  asm volatile("barrier.sync %0, 128;" ::"r"(barrier_id) : "memory");
}

}  // namespace hopper
}  // namespace velox

#endif  // __HIP_PLATFORM_AMD__
