#!/usr/bin/env python3
"""Check slot_mapping during KV cache write."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook the reshape_and_cache_flash op to see what's being written
original_reshape_and_cache = torch.ops._C_cache_ops.reshape_and_cache_flash

call_count = [0]

def traced_reshape_and_cache(key, value, key_cache, value_cache, slot_mapping, kv_cache_dtype, k_scale, v_scale):
    call_count[0] += 1
    
    print(f"\n=== reshape_and_cache_flash #{call_count[0]} ===")
    print(f"Key shape: {key.shape}")
    print(f"Value shape: {value.shape}")
    print(f"Key cache shape: {key_cache.shape}")
    print(f"Value cache shape: {value_cache.shape}")
    print(f"Slot mapping shape: {slot_mapping.shape}")
    print(f"Slot mapping: {slot_mapping.tolist()}")
    
    # Check what's in key/value before writing
    print(f"\nKey stats:")
    print(f"  mean: {key.float().mean().item():.6f}")
    print(f"  std: {key.float().std().item():.6f}")
    print(f"  min: {key.float().min().item():.6f}")
    print(f"  max: {key.float().max().item():.6f}")
    
    print(f"\nValue stats:")
    print(f"  mean: {value.float().mean().item():.6f}")
    print(f"  std: {value.float().std().item():.6f}")
    
    # Check slot_mapping values
    for i, slot in enumerate(slot_mapping.tolist()):
        print(f"\nSlot {slot}:")
        # Convert slot to block/slot indices
        # Layout: [num_blocks, block_size, num_kv_heads, head_size]
        block_size = key_cache.shape[1]  # Usually 16
        block_idx = slot // block_size
        slot_in_block = slot % block_size
        
        print(f"  Block index: {block_idx}")
        print(f"  Slot in block: {slot_in_block}")
        
        # Check if this slot already has data
        existing_k = key_cache[block_idx, slot_in_block]
        print(f"  Existing K in this slot:")
        print(f"    mean: {existing_k.float().mean().item():.6f}")
        print(f"    std: {existing_k.float().std().item():.6f}")
    
    # Call original
    result = original_reshape_and_cache(key, value, key_cache, value_cache, 
                                       slot_mapping, kv_cache_dtype, k_scale, v_scale)
    
    # Check what was written
    print(f"\nAfter write:")
    for i, slot in enumerate(slot_mapping.tolist()):
        block_size = key_cache.shape[1]
        block_idx = slot // block_size
        slot_in_block = slot % block_size
        
        new_k = key_cache[block_idx, slot_in_block]
        print(f"  Slot {slot} K after write:")
        print(f"    mean: {new_k.float().mean().item():.6f}")
        print(f"    std: {new_k.float().std().item():.6f}")
    
    return result

torch.ops._C_cache_ops.reshape_and_cache_flash = traced_reshape_and_cache

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

torch.ops._C_cache_ops.reshape_and_cache_flash = original_reshape_and_cache