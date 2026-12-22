#!/usr/bin/env python3
"""Manually verify KV cache contents after prefill and decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Get KV caches
kv_caches = model_runner.kv_caches

print(f"\nKV cache shape: {kv_caches[0].shape}")
print(f"KV cache dtype: {kv_caches[0].dtype}")

# Generate first token (prefill)
print("\n=== Step 1: Prefill ===")
out1 = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=1))
token1 = out1[0].outputs[0].token_ids[0]
print(f"Generated token: {token1}")

# Check KV cache after prefill
print("\nKV cache after prefill (layer 0):")
kv0 = kv_caches[0][0]  # First layer, K cache
print(f"  Shape: {kv0.shape}")
print(f"  Non-zero count: {(kv0 != 0).sum().item()}")

# Check specific slots
# Block 0, slot 0 should have the first token's K
block0_slot0 = kv0[0, 0]  # [num_heads, head_size]
print(f"  Block 0, Slot 0: shape={block0_slot0.shape}")
print(f"  Block 0, Slot 0 non-zero: {(block0_slot0 != 0).sum().item()}")

# Generate second token (decode)
print("\n=== Step 2: Decode ===")
out2 = llm.generate(['Hello' + ','], SamplingParams(temperature=0.0, max_tokens=1))
token2 = out2[0].outputs[0].token_ids[0]
print(f"Generated token: {token2}")

# Check KV cache after decode
print("\nKV cache after decode (layer 0):")
kv0_after = kv_caches[0][0]
print(f"  Non-zero count: {(kv0_after != 0).sum().item()}")

# Check block 0, slot 1 (should have the second token's K)
block0_slot1 = kv0_after[0, 1]
print(f"  Block 0, Slot 1: shape={block0_slot1.shape}")
print(f"  Block 0, Slot 1 non-zero: {(block0_slot1 != 0).sum().item()}")

# Compare the two slots
print(f"\n  Block 0, Slot 0 vs Slot 1:")
print(f"    Slot 0 mean: {block0_slot0.mean().item():.6f}")
print(f"    Slot 1 mean: {block0_slot1.mean().item():.6f}")
print(f"    Are they different? {not torch.allclose(block0_slot0, block0_slot1)}")