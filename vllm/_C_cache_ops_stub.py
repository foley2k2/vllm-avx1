"""Stub for _C_cache_ops to provide cache operations in pure Python.

This provides reshape_and_cache_flash and other cache ops that are normally
in the C++ extension, implemented using PyTorch operations.
"""
import torch


def reshape_and_cache_flash(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str = "auto",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
):
    """Reshape and cache keys/values using PyTorch operations.

    Backport: proper slot_mapping-based scatter implementation.
    key_cache/value_cache shape: [num_blocks, block_size, num_heads, head_dim]
    slot_mapping: [num_tokens] — each entry is a flat index into the cache
                  (block_idx * block_size + offset_within_block).
    """
    num_tokens = slot_mapping.shape[0]
    if num_tokens == 0:
        return

    # Reshape key/value to [num_tokens, num_heads, head_dim]
    # Input key/value shape is typically [num_tokens, num_heads * head_dim]
    num_heads = key_cache.shape[2]
    head_dim = key_cache.shape[3]
    key_reshaped = key[:num_tokens].view(num_tokens, num_heads, head_dim)
    value_reshaped = value[:num_tokens].view(num_tokens, num_heads, head_dim)

    # Apply scaling if needed (for fp8 quantization)
    if kv_cache_dtype not in ("auto", "fp8", "fp8_e4m3"):
        key_reshaped = key_reshaped / k_scale
        value_reshaped = value_reshaped / v_scale

    # Scatter into cache using slot_mapping
    # slot_mapping[i] gives the flat position in [num_blocks * block_size] space
    slots = slot_mapping[:num_tokens].long()
    key_cache.view(-1, num_heads, head_dim)[slots] = key_reshaped.to(key_cache.dtype)
    value_cache.view(-1, num_heads, head_dim)[slots] = value_reshaped.to(value_cache.dtype)


def reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    """Reshape and cache keys/values (non-flash version)."""
    reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping)