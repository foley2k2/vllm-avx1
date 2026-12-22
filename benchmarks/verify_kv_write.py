#!/usr/bin/env python3
"""Check if reshape_and_cache_flash is actually writing to the correct slot."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook reshape_and_cache_flash to check before/after
original_reshape_and_cache = torch.ops._C_cache_ops.reshape_and_cache_flash

call_count = [0]

def traced_reshape_and_cache(key, value, key_cache, value_cache, slot_mapping, 
                             kv_cache_dtype, k_scale, v_scale):
    call_count[0] += 1
    
    print(f"\n=== reshape_and_cache_flash #{call_count[0]} ===")
    print(f"Slot mapping: {slot_mapping.tolist()}")
    
    # Check the target slot BEFORE write
    for slot in slot_mapping.tolist():
        block_size = key_cache.shape[1]  # Usually 16
        block_idx = slot // block_size
        slot_in_block = slot % block_size
        
        print(f"\nSlot {slot} (block {block_idx}, pos {slot_in_block}):")
        
        # Check K cache
        k_before = key_cache[block_idx, slot_in_block].clone()
        print(f"  K before: mean={k_before.float().mean().item():.6f}, std={k_before.float().std().item():.6f}")
        
        # Check V cache
        v_before = value_cache[block_idx, slot_in_block].clone()
        print(f"  V before: mean={v_before.float().mean().item():.6f}, std={v_before.float().std().item():.6f}")
    
    # Call original
    result = original_reshape_and_cache(key, value, key_cache, value_cache,
                                       slot_mapping, kv_cache_dtype, k_scale, v_scale)
    
    # Check the target slot AFTER write
    for slot in slot_mapping.tolist():
        block_size = key_cache.shape[1]
        block_idx = slot // block_size
        slot_in_block = slot % block_size
        
        print(f"\nSlot {slot} AFTER write:")
        
        # Check K cache
        k_after = key_cache[block_idx, slot_in_block]
        print(f"  K after: mean={k_after.float().mean().item():.6f}, std={k_after.float().std().item():.6f}")
        
        # Check V cache
        v_after = value_cache[block_idx, slot_in_block]
        print(f"  V after: mean={v_after.float().mean().item():.6f}, std={v_after.float().std().item():.6f}")
        
        # Check if it changed
        k_changed = not torch.allclose(k_before, k_after)
        v_changed = not torch.allclose(v_before, v_after)
        print(f"  Changed? K: {k_changed}, V: {v_changed}")
    
    return result

torch.ops._C_cache_ops.reshape_and_cache_flash = traced_reshape_and_cache

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

torch.ops._C_cache_ops.reshape_and_cache_flash = original_reshape_and_cache