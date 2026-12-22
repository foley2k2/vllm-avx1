#!/usr/bin/env python3
"""Check KV cache contents during decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook execute_model to inspect KV cache
call_count = [0]
original_execute = model_runner.execute_model

def inspect_kv_cache(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    
    print(f"\n=== execute_model #{call_count[0]} ===")
    
    # Check if this is decode
    if hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        meta = model_input.attn_metadata
        is_prefill = meta.prefill_metadata is not None
        
        if not is_prefill:
            print("Phase: DECODE")
            
            # Inspect KV cache for layer 0
            kv_cache = kv_caches[0]
            print(f"KV cache shape: {kv_cache.shape}")
            print(f"KV cache dtype: {kv_cache.dtype}")
            
            # Check block 0 (where our tokens should be)
            # Layout: [2, num_blocks, block_size, num_kv_heads, head_size]
            # Index 0 = K cache, Index 1 = V cache
            
            k_cache = kv_cache[0]  # K part
            v_cache = kv_cache[1]  # V part
            
            print(f"\nK cache shape: {k_cache.shape}")
            print(f"V cache shape: {v_cache.shape}")
            
            # Check block 0, slots 0 and 1
            # Block 0 starts at index 0
            for slot in range(2):
                k_slot = k_cache[0, slot]  # [num_kv_heads, head_size]
                v_slot = v_cache[0, slot]
                
                print(f"\nBlock 0, Slot {slot}:")
                print(f"  K shape: {k_slot.shape}")
                print(f"  K mean: {k_slot.float().mean().item():.6f}")
                print(f"  K std: {k_slot.float().std().item():.6f}")
                print(f"  K min: {k_slot.float().min().item():.6f}")
                print(f"  K max: {k_slot.float().max().item():.6f}")
                
                print(f"  V mean: {v_slot.float().mean().item():.6f}")
                print(f"  V std: {v_slot.float().std().item():.6f}")
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    return result

model_runner.execute_model = inspect_kv_cache

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

model_runner.execute_model = original_execute