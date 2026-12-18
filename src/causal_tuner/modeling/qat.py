"""Training-only simulations of low-bit decoder projections and KV cache reads."""

from dataclasses import dataclass, replace
import random

import torch
from torch.nn import functional as F
from ..kernels.linear import LORA_TILE_ROWS, accumulate


@dataclass(frozen=True)
class QATProfile:
    weight: str
    activation: str
    kv: str
    layout_seed: int | None = None
    overrides: tuple[tuple[str, str], ...] = ()

    def for_layer(self, index, count):
        if self.weight != "q4_k":
            return self
        if self.layout_seed is None:
            # The dense Q4_K_M layout promotes V and FFN down in these layers.
            more_bits = index < count//8 or index >= 7*count//8 or (index-count//8) % 3 == 2
            return replace(self, overrides=(("v_proj", "q6_k"), ("down_proj", "q6_k"))) if more_bits else self
        # Sample one mixed allocation for this update. Recompute the same map
        # for every microbatch, checkpoint replay and continuation.
        rng = random.Random(f"{self.layout_seed}/{index}")
        overrides = []
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            chance = 0.5 if name in ("v_proj", "down_proj") else 0.125
            if rng.random() < chance:
                overrides.append((name, rng.choice(("q6_k", "q8_0"))))
        return replace(self, overrides=tuple(overrides))

    def formats_for(self, name):
        weight = next((kind for projection, kind in self.overrides if projection == name), self.weight)
        activation = "q8_0" if weight == "q8_0" and self.activation == "q8_k" else self.activation
        return weight, activation


def sample_profile(seed, round_key, step):
    """One independent draw per normal update, reproducible across continuation."""
    rng = random.Random(f"qat-v1/{seed}/{round_key}/{step}")
    if rng.random() >= 0.05:
        return None
    four = (("q4_k", "none"), ("q4_k", "q8_k"), ("nvfp4", "nvfp4"))
    eight = (("q8_0", "none"), ("q8_0", "q8_0"), ("int8", "int8"), ("fp8", "fp8"))
    weight, activation = rng.choice(rng.choice((four, eight)))
    kv = rng.choices(("none", "q8_0", "q4_0"), weights=(8, 1, 1))[0]
    layout_seed = rng.getrandbits(64) if weight == "q4_k" and rng.random() < 0.5 else None
    return QATProfile(weight, activation, kv, layout_seed=layout_seed)


def _div(x, scale):
    return x / torch.where(scale == 0, 1., scale)


def _signed_peak(x):
    return x.gather(-1, x.abs().argmax(dim=-1, keepdim=True))


def _k_blocks(x, kind):
    if kind == "q4_k":
        groups = x.reshape(-1, 8, 32)
        lower = groups.amin(-1, keepdim=True).clamp(max=0)
        scale = (groups.amax(-1, keepdim=True).clamp(min=0) - lower) / 15
        # Six-bit sub-block scales and minima share two FP16 super-block scales.
        def coefficient(values):
            unit = values.amax(dim=1, keepdim=True) / 63
            return _div(values, unit).round().clamp(0, 63) * unit.half().float()
        scale, offset = coefficient(scale), coefficient(-lower)
        return _div(groups + offset, scale).round().clamp(0, 15) * scale - offset
    groups = x.reshape(-1, 16, 16)
    local = _signed_peak(groups).squeeze(-1) / -32
    unit = _signed_peak(local) / -128
    scale = (_div(local, unit).round().clamp(-128, 127) * unit.half().float()).unsqueeze(-1)
    return _div(groups, scale).round().clamp(-32, 31) * scale


def _quantize_rows(rows, kind, global_scale):
    if kind in ("int8", "fp8"):
        limit = 127 if kind == "int8" else 448
        scale = rows.abs().amax(-1, keepdim=True) / limit
        normalized = _div(rows, scale).clamp(-limit, limit)
        codes = normalized.round() if kind == "int8" else normalized.to(torch.float8_e4m3fn).float()
        return codes * scale

    width = rows.shape[-1]
    block = {"q4_k": 256, "q6_k": 256, "q8_k": 256, "q4_0": 32, "q8_0": 32, "nvfp4": 16}[kind]
    # A partial last group belongs to this row/token, including for tiny fixtures.
    padded = F.pad(rows, (0, -width % block)) if width % block else rows
    groups = padded.reshape(-1, block)
    if kind in ("q4_k", "q6_k"):
        values = _k_blocks(groups, kind)
    elif kind == "nvfp4":
        local = groups.abs().amax(-1, keepdim=True) / 6
        scale = _div(local, global_scale).clamp(max=448).to(torch.float8_e4m3fn).float() * global_scale
        normalized = _div(groups, scale).clamp(-6, 6)
        magnitude = normalized.abs()
        spacing = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1., 2.))
        values = (normalized / spacing).round() * spacing * scale
    elif kind == "q4_0":
        scale = _signed_peak(groups) / -8
        values = (_div(groups, scale) + 0.5).floor().clamp(-8, 7) * scale.half().float()
    elif kind == "q8_k":
        scale = _signed_peak(groups) / -127
        values = _div(groups, scale).round().clamp(-127, 127) * scale
    else:  # Q8_0 stores a half scale and uses round-to-nearest, ties away from zero.
        scale = groups.abs().amax(-1, keepdim=True) / 127
        codes = (_div(groups.abs(), scale) + 0.5).floor().clamp(max=127)
        values = codes.copysign(groups) * scale.half().float()
    return values.reshape_as(padded)[:, :width]


# Bound FP32 workspaces independently of projection size and sequence length.
_TILE_ELEMENTS = 1 << 20


def _quantize(x, kind, *, weight=False, dtype=None):
    dtype = dtype or x.dtype
    if kind == "none" or not x.numel():
        return x.to(dtype)
    rows = x.reshape(-1, x.shape[-1])
    global_scale = None
    if kind == "nvfp4":
        if weight:
            low, high = torch.aminmax(rows)
            global_scale = torch.maximum(-low, high).float() / (6 * 448)
        else:
            # A fixed input tensor scale keeps a token independent of future
            # tokens, packing and rematerialization. Block scales are dynamic.
            global_scale = rows.new_ones((), dtype=torch.float32)
    tile = max(1, _TILE_ELEMENTS // rows.shape[1])
    out = torch.empty(rows.shape, device=x.device, dtype=dtype)
    for start in range(0, len(rows), tile):
        out[start:start+tile].copy_(_quantize_rows(rows[start:start+tile].float(), kind, global_scale))
    return out.reshape_as(x)


class _CacheRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kind):
        return _quantize(x, kind)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


def cache_read(x, kind):
    return x if kind == "none" else _CacheRead.apply(x, kind)


class _MergedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, base, a, b, bias, weight_kind, activation_kind, storage_dtype, compute_dtype):
        # Merge in FP32 and round to the export dtype before simulating inference.
        merged = torch.empty(base.shape, dtype=storage_dtype, device=base.device)
        tile = max(1, _TILE_ELEMENTS // base.shape[1])
        af = a.float()
        for start in range(0, len(b), tile):
            part = slice(start, start+tile)
            merged[part].copy_(base[part].float() + b[part].float() @ af)
        weight = _quantize(merged, weight_kind, weight=True, dtype=compute_dtype)
        inputs = _quantize(x.to(compute_dtype), activation_kind)
        ctx.save_for_backward(inputs, weight if ctx.needs_input_grad[0] else None, a, b)
        ctx.input_dtype = x.dtype
        return F.linear(inputs, weight, None if bias is None else bias.to(compute_dtype))

    @staticmethod
    def backward(ctx, gradient):
        inputs, weight, a, b = ctx.saved_tensors
        x = inputs.reshape(-1, inputs.shape[-1])
        dy = gradient.reshape(-1, gradient.shape[-1]).to(x.dtype)
        dx = (dy @ weight).reshape_as(inputs).to(ctx.input_dtype) if weight is not None else None
        # Identity straight-through derivative for rounding. Factor d(BA)
        # directly into dA and dB without allocating a dense base gradient.
        ac, bc = a.to(x.dtype), b.to(x.dtype)
        da, db = torch.zeros_like(a), torch.zeros_like(b)
        for start in range(0, len(x), LORA_TILE_ROWS):
            part = slice(start, start+LORA_TILE_ROWS)
            accumulate(da, (dy[part] @ bc).T, x[part], add=start > 0)
            accumulate(db, dy[part].T, x[part] @ ac.T, add=start > 0)
        return dx, None, da, db, None, None, None, None, None


def merged_linear(module, x, profile):
    weight_kind, activation_kind = profile.formats_for(module.role)
    return _MergedLinear.apply(x, module.base_weight(), module.lora_A, module.lora_B, module.bias,
                               weight_kind, activation_kind, module.base_dtype, module.compute_dtype)
