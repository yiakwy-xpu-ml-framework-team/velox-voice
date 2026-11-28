/* Copyright 2026 veloxVoice authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0.
==============================================================================*/

// Depthwise Conv1d, kernel 31, padding 15, for the MERT Conformer
// convolution module.  MIOpen's generic depthwise path costs ~11.8 ms per
// 7500 x 1024 layer on gfx1151; this direct tiled kernel reads the
// channel-last activation once per tile and accumulates in fp32.

#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/tvm_ffi.h>

#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {

using bf16 = __nv_bfloat16;

constexpr int kKernel = 31;
constexpr int kPad = kKernel / 2;
constexpr int kTileT = 32;
constexpr int kBlockC = 256;
constexpr int kTileRows = kTileT + kKernel - 1;  // 62

__global__ void dwconv_k31_kernel(const bf16* __restrict__ x,
                                  const bf16* __restrict__ w,
                                  bf16* __restrict__ y, int B, int T, int C) {
  const int c = blockIdx.x * kBlockC + threadIdx.x;
  const int t0 = blockIdx.y * kTileT;
  const int b = blockIdx.z;
  const bool active = c < C;

  __shared__ bf16 sx[kTileRows][kBlockC];
  __shared__ bf16 sw[kKernel][kBlockC];

#pragma unroll
  for (int k = 0; k < kKernel; ++k)
    sw[k][threadIdx.x] = active ? w[(long)c * kKernel + k]
                                : __float2bfloat16(0.f);

  const bf16* xb = x + (long)b * T * C;
  bf16* yb = y + (long)b * T * C;

  for (int r = 0; r < kTileRows; ++r) {
    const int t = t0 + r - kPad;
    sx[r][threadIdx.x] = (active && t >= 0 && t < T)
                             ? xb[(long)t * C + c]
                             : __float2bfloat16(0.f);
  }
  __syncthreads();

#pragma unroll
  for (int j = 0; j < kTileT; ++j) {
    const int t = t0 + j;
    if (t >= T) break;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < kKernel; ++k)
      acc += __bfloat162float(sx[j + k][threadIdx.x]) *
             __bfloat162float(sw[k][threadIdx.x]);
    if (active) yb[(long)t * C + c] = __float2bfloat16(acc);
  }
}

void dwconv_k31_impl(tvm::ffi::TensorView x, tvm::ffi::TensorView w,
                     tvm::ffi::TensorView y) {
  const int B = (int)x.size(0);
  const int T = (int)x.size(1);
  const int C = (int)x.size(2);
  cudaStream_t st = static_cast<cudaStream_t>(
      TVMFFIEnvGetStream(x.device().device_type, x.device().device_id));
  dim3 grid((C + kBlockC - 1) / kBlockC, (T + kTileT - 1) / kTileT, B);
  dwconv_k31_kernel<<<grid, kBlockC, 0, st>>>(
      static_cast<const bf16*>(x.data_ptr()),
      static_cast<const bf16*>(w.data_ptr()),
      static_cast<bf16*>(y.data_ptr()), B, T, C);
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(dwconv_k31, dwconv_k31_impl);
