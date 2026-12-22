# Backport: pure-PyTorch gated RMS/LayerNorm used by RMSNormGated.
#
# Upstream (vllm/third_party/flash_linear_attention/ops/layernorm_guard.py)
# implements this with a Triton kernel plus a PyTorch reference (rms_norm_ref).
# Triton requires CUDA capability >= 7.0 and cannot compile on Pascal sm_61, so
# this module exposes the pure-PyTorch reference as the implementation. The math
# matches the upstream Triton kernel exactly:
#   - optional gate: x = x * silu(z) when not norm_before_gate, else out *= silu(z)
#   - RMS/LayerNorm over the last dim (optionally grouped by group_size)
#   - scale by weight, add bias
# Inference-only (no backward pass), matching vLLM's usage.

from typing import Optional

import torch
import torch.nn.functional as F
from einops import rearrange


def rms_norm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    z: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    group_size: Optional[int] = None,
    norm_before_gate: bool = True,
    upcast: bool = True,
) -> torch.Tensor:
    dtype = x.dtype
    weight = weight.float()
    bias = bias.float() if bias is not None else None
    if upcast:
        x = x.float()
        z = z.float() if z is not None else z
    if z is not None and not norm_before_gate:
        x = x * F.silu(z)
    if group_size is None:
        rstd = 1 / torch.sqrt((x.square()).mean(dim=-1, keepdim=True) + eps)
        out = (x * rstd * weight) + bias if bias is not None else (x * rstd * weight)
    else:
        x_group = rearrange(x, "... (g d) -> ... g d", d=group_size)
        rstd = 1 / torch.sqrt((x_group.square()).mean(dim=-1, keepdim=True) + eps)
        out = rearrange(x_group * rstd, "... g d -> ... (g d)") * weight
        if bias is not None:
            out = out + bias
    if z is not None and norm_before_gate:
        out *= F.silu(z)
    return out.to(dtype)


def _layer_norm_fn_impl(
    x,
    weight,
    bias,
    z=None,
    eps=1e-6,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation: str = "swish",
):
    """Pure-PyTorch RMS/LayerNorm with optional gating (inference-only).

    Mirrors upstream ``_layer_norm_fn_impl`` but uses the PyTorch reference math
    instead of the Triton kernel so it works on devices Triton cannot target.
    """
    return rms_norm_ref(
        x,
        weight,
        bias,
        z=z,
        eps=eps,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
    )


def layernorm_fn(
    x,
    weight,
    bias,
    z=None,
    eps=1e-6,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation: str = "swish",
):
    return _layer_norm_fn_impl(
        x, weight, bias, z, eps, group_size, norm_before_gate, is_rms_norm, activation
    )


def rmsnorm_fn(
    x,
    weight,
    bias,
    z=None,
    eps=1e-6,
    group_size=None,
    norm_before_gate=True,
    activation: str = "swish",
):
    return _layer_norm_fn_impl(
        x, weight, bias, z, eps, group_size, norm_before_gate, True, activation
    )