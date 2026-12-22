# Wrapper for flash-linear-attention package.
#
# The installed `fla` kernels are @triton.jit and require CUDA compute
# capability >= 7.0. On devices without Triton support (e.g. Pascal sm_61,
# capability 6.1) we fall back to the pure-PyTorch implementations in
# gdn_torch.py, which mirror the fla call signatures used by qwen3_next.py.

def _triton_supported() -> bool:
    try:
        from vllm.platforms import current_platform
        capability = current_platform.get_device_capability()
        return capability is not None and capability.major >= 7
    except Exception:
        # No platform info / no CUDA device: assume Triton unavailable.
        return False


if _triton_supported():
    from fla.ops.gated_delta_rule import chunk as chunk_gated_delta_rule
    from fla.ops.gated_delta_rule import fused_recurrent as fused_recurrent_gated_delta_rule
else:
    from .gdn_torch import chunk_gated_delta_rule_torch as chunk_gated_delta_rule
    from .gdn_torch import fused_recurrent_gated_delta_rule_torch as fused_recurrent_gated_delta_rule

__all__ = ['chunk_gated_delta_rule', 'fused_recurrent_gated_delta_rule']