#!/usr/bin/env python3
"""Trace what's being written to KV cache during decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook reshape_and_cache_flash to see what's being written
original_reshape_and_cache = torch.ops._C_cache_ops.reshape_and_cache_flash

call_count = [0]

def traced_reshape_and_cache(key, value, key_cache, value_cache, slot_mapping, 
                             kv_cache_dtype, k_scale, v_scale):
    call_count[0] += 1
    
    if call_count[0] <= 30:  # First few calls
        print(f"\n[Write Trace] reshape_and_cache_flash #{call_count[0]}")
        print(f"  Key shape: {key.shape}")
        print(f"  Value shape: {value.shape}")
        print(f"  Slot mapping: {slot_mapping.tolist()}")
        
        # Check what's being written
        for slot in slot_mapping.tolist():
            block_idx = slot // 16
            slot_in_block = slot % 16
            
            print(f"  Writing to slot {slot} (block {block_idx}, pos {slot_in_block}):")
            print(f"    Key mean: {key.float().mean().item():.6f}")
            print(f"    Value mean: {value.float().mean().item():.6f}")
            
            # Check what's currently in that slot
            existing_k = key_cache[block_idx, slot_in_block]
            print(f"    Existing K in slot: mean={existing_k.float().mean().item():.6f}")
    
    result = original_reshape_and_cache(key, value, key_cache, value_cache,
                                       slot_mapping, kv_cache_dtype, k_scale, v_scale)
    
    if call_count[0] <= 30:
        # Check what was written
        for slot in slot_mapping.tolist():
            block_idx = slot // 16
            slot_in_block = slot % 16
            
            new_k = key_cache[block_idx, slot_in_block]
            print(f"    After write - K in slot {slot}: mean={new_k.float().mean().item():.6f}")
    
    return result

torch.ops._C_cache_ops.reshape_and_cache_flash = traced_reshape_and_cache

print("\n=== Generating 2 tokens ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
tokens = out[0].outputs[0].token_ids
print(f"\nFinal tokens: {tokens}")
print(f"Expected (from HF): [11, 314]")

torch.ops._C_cache_ops.reshape_and_cache_flash = original_reshape_and_cache