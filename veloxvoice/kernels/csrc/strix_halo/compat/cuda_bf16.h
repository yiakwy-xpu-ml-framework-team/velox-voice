// CUDA bf16 shim for gfx1151 builds: HIP's bf16 header, plus the __nv_*
// spellings used by the CUDA sources.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)

#include <hip/hip_bf16.h>

using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;

#endif  // __HIP_PLATFORM_AMD__
