#!/usr/bin/env python3
"""Test _C_cache_ops_stub reshape_and_cache_flash with proper slot_mapping."""
import torch
import sys
sys.path.insert(0, '/home/jarvis/vllm-avx1')

from vllm._C_cache_ops_stub import reshape_and_cache_flash

# Simulate a small KV cache: 4 blocks, block_size=16, 2 kv_heads, head_dim=64
num_blocks = 4
block_size = 16
num_kv_heads = 2
head_dim = 64

key_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim, device='cuda', dtype=torch.float16)
value_cache = torch.zeros_like(key_cache)

# 3 tokens with slot_mapping pointing to different positions
num_tokens = 3
key = torch.randn(num_tokens, num_kv_heads * head_dim, device='cuda', dtype=torch.float16)
value = torch.randn(num_tokens, num_kv_heads * head_dim, device='cuda', dtype=torch.float16)

# Slot mapping: token 0 -> block 0 offset 0, token 1 -> block 1 offset 5, token 2 -> block 0 offset 1
slot_mapping = torch.tensor([0*block_size + 0, 1*block_size + 5, 0*block_size + 1], device='cuda', dtype=torch.long)

print(f"key_cache shape: {key_cache.shape}")
print(f"slot_mapping: {slot_mapping.tolist()}")

reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping)
torch.cuda.synchronize()

# Verify: check that the written values match
k_reshaped = key.view(num_tokens, num_kv_heads, head_dim)
v_reshaped = value.view(num_tokens, num_kv_heads, head_dim)

# Token 0 should be at [0, 0]
assert torch.allclose(key_cache[0, 0].float(), k_reshaped[0].float(), atol=1e-3), "Token 0 key mismatch"
assert torch.allclose(value_cache[0, 0].float(), v_reshaped[0].float(), atol=1e-3), "Token 0 value mismatch"

# Token 1 should be at [1, 5]
assert torch.allclose(key_cache[1, 5].float(), k_reshaped[1].float(), atol=1e-3), "Token 1 key mismatch"
assert torch.allclose(value_cache[1, 5].float(), v_reshaped[1].float(), atol=1e-3), "Token 1 value mismatch"

# Token 2 should be at [0, 1]
assert torch.allclose(key_cache[0, 1].float(), k_reshaped[2].float(), atol=1e-3), "Token 2 key mismatch"
assert torch.allclose(value_cache[0, 1].float(), v_reshaped[2].float(), atol=1e-3), "Token 2 value mismatch"

print("SUCCESS - slot_mapping scatter works correctly!")