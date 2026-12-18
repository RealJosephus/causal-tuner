"""Qwen2 proportional RoPE, storing only the active frequencies."""

import torch


def rotary_values(positions, config, dtype):
    channel = torch.arange(0, config.rotary_dim, 2, device=positions.device, dtype=torch.float32)
    inverse = 1.0 / (config.rope_theta ** (channel / config.head_dim))
    if config.rope_factor != 1.0:
        inverse.div_(config.rope_factor)
    if positions.is_cuda:
        from ..kernels.core_cuda import position_values
        return position_values(positions, inverse, dtype)
    angle = positions.float()[..., None] * inverse
    return angle.cos().to(dtype), angle.sin().to(dtype)


def rotate(x, cosine, sine):
    if x.is_cuda:
        from ..kernels.core_cuda import PartialRoPE
        return PartialRoPE.apply(x, cosine.contiguous(), sine.contiguous())
    pairs = cosine.shape[-1]
    cosine, sine = cosine.unsqueeze(-2), sine.unsqueeze(-2)
    left, right = x.chunk(2, dim=-1)
    a, b = left[..., :pairs], right[..., :pairs]
    return torch.cat((a*cosine - b*sine, left[..., pairs:],
                      b*cosine + a*sine, right[..., pairs:]), dim=-1)
