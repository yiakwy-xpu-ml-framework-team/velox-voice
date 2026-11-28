"""Small JIT kernels used by the MERT encoder."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import tvm_ffi


class _StreamModule:
    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        fn = getattr(self._module, name)
        if not callable(fn):
            return fn

        def call(*args, **kwargs):
            with tvm_ffi.use_torch_stream():
                return fn(*args, **kwargs)

        return call


@functools.cache
def _mod():
    from veloxvoice.kernels.helper_cuda import velox_arch_str
    from veloxvoice.kernels.utils import CSRC, build_cuda_module

    mod = build_cuda_module(
        "music_mert_ops",
        ("velox_depthwise_conv1d.cu",),
        ("dwconv_k31",),
        extra_cuda_cflags=(f"-I{CSRC}",),
        arch_override=velox_arch_str(),
    )
    return _StreamModule(mod)


def depthwise_conv1d_k31(x, weight):
    """k=31, padding=15 depthwise conv over the time axis of [B,T,C]."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or weight.shape[-1] != 31:
        return F.conv1d(
            x.transpose(1, 2), weight, None, padding=15, groups=x.shape[-1]
        ).transpose(1, 2)
    y = torch.empty_like(x)
    _mod().dwconv_k31(x.contiguous(), weight.contiguous(), y)
    return y
