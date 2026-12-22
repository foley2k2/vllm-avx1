#!/usr/bin/env python3
"""Verify layout conversion is correct."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook FlashAttentionImpl.forward to check layout conversion
from vllm.attention.backends.flash_attn import FlashAttentionImpl
original_fa_forward = FlashAttentionImpl.forward

call_count = [0]

def traced_fa_forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None):
    call_count[0] += 1
    
    is_prefill = attn_metadata.prefill_metadata is not None
    
    if not is_prefill and call_count[0] == 20:  # First decode step, layer 0
        print(f"\n{'='*60}")
        print(f"Checking layout conversion (first decode step)")
        print(f"{'='*60}")
        
        key_cache = kv_cache[0]
        value_cache = kv_cache[1]
        
        print(f"\nFA2 cache shapes:")
        print(f"  K: {key_cache.shape}")
        print(f"  V: {value_cache.shape}")
        
        # Do the conversion manually to verify
        num_blocks, block_size_fa2, num_kv_heads, head_size = key_cache.shape
        
        # Convert K cache
        key_cache_v0 = key_cache.transpose(1, 2).reshape(
            num_blocks, num_kv_heads, head_size // 8, 8, block_size_fa2
        ).contiguous()
        
        # Convert V cache
        value_cache_v0 = value_cache.transpose(1, 2).contiguous()
        
        print(f"\nConverted V0 cache shapes:")
        print(f"  K: {key_cache_v0.shape}")
        print(f"  V: {value_cache_v0.shape}")
        
        # Check data at slot 0 (prefill token) and slot 1 (decode token)
        for slot in [0, 1]:
            block_idx = slot // 16
            slot_in_block = slot % 16
            
            # Original FA2 data
            k_fa2 = key_cache[block_idx, slot_in_block]  # [num_kv_heads, head_size]
            
            # Converted V0 data (should match after transpose)
            # In V0 layout: [num_blocks, num_kv_heads, head_size//8, 8, block_size]
            # To get the same data as FA2 [block_idx, slot_in_block], we need:
            # key_cache_v0[block_idx, :, :, :, slot_in_block]
            k_v0 = key_cache_v0[block_idx, :, :, :, slot_in_block]  # [num_kv_heads, head_size//8, 8]
            
            print(f"\nSlot {slot} (block {block_idx}, pos {slot_in_block}):")
            print(f"  FA2 K shape: {k_fa2.shape}, mean: {k_fa2.float().mean().item():.6f}")
            print(f"  V0 K shape: {k_v0.shape}, mean: {k_v0.float().mean().item():.6f}")
            
            # Check if they match (after accounting for layout difference)
            # FA2: [num_kv_heads, head_size] = [12, 64]
            # V0: [num_kv_heads, head_size//8, 8] = [12, 8, 8] -> reshape to [12, 64]
            k_v0_reshaped = k_v0.reshape(num_kv_heads, head_size)
            
            print(f"  V0 K reshaped mean: {k_v0_reshaped.float().mean().item():.6f}")
            
            # Check if the data matches element-wise
            match = torch.allclose(k_fa2.float(), k_v0_reshaped.float(), atol=1e-5)
            print(f"  Match? {match}")
            
            if not match:
                # Show first few values to debug
                print(f"  FA2 K[0, :8]: {k_fa2[0, :8]}")
                print(f"  V0 K[0, :8] reshaped: {k_v0_reshaped[0, :8]}")
    
    result = original_fa_forward(self, layer, query, key, value, kv_cache, 
                                attn_metadata, output=output)
    
    return result

FlashAttentionImpl.forward = traced_fa_forward

print("\n=== Generating 2 tokens ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
tokens = out[0].outputs[0].token_ids
print(f"\nFinal tokens: {tokens}")

FlashAttentionImpl.forward = original_fa_forward