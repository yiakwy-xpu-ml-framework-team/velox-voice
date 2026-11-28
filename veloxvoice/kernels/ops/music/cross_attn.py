"""NOTE (yiakwy) : flashinfer decoding attn impl best suit our needs in mega_deocde_step"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def cross_attn_decode(q: torch.Tensor, k_cross: torch.Tensor,
                      v_cross: torch.Tensor, layer: int,
                      *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-attention for decoder ``layer``: ``q`` [H, D] against the
    layer's ``[H, T, D]`` slice of the ``[L, H, T, D]`` cross-KV cache."""
    k = k_cross[layer]
    v = v_cross[layer]
    if not k.is_contiguous():
        k = k.contiguous()
        v = v.contiguous()

    if torch.version.hip is not None:
        # gfx1151 / ROCm: flashinfer has no usable decode op here. This is a
        # single-query attention; SDPA reads the same [H, T, D] cache and is
        # cheap relative to the cross-attention traffic.
        y = F.scaled_dot_product_attention(
            q[None, :, None, :], k[None], v[None]
        )[0, :, 0, :]
        if out is not None:
            out.copy_(y)
            return out
        return y

    import flashinfer

    return flashinfer.single_decode_with_kv_cache(q, k, v, kv_layout="HND")


def cross_attn_decode_all(q_all: torch.Tensor, k_cross: torch.Tensor,
                          v_cross: torch.Tensor) -> list[torch.Tensor]:
    """Batched convenience: ``q_all`` [L, H, D] -> list of [H, D].

    NOTE: in the true decode the layers are strictly sequential, so callers
    use :func:`cross_attn_decode` per layer; this is for profiling the
    batch-everything upper bound.
    """
    return [cross_attn_decode(q_all[l], k_cross, v_cross, l)
            for l in range(q_all.shape[0])]
