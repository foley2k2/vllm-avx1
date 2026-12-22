#!/usr/bin/env python3
"""Trace both metadata and kernel call together."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Track both metadata and kernel calls
call_count = [0]
kernel_call_count = [0]

original_execute = model_runner.execute_model
original_reshape_and_cache = torch.ops._C_cache_ops.reshape_and_cache_flash

def traced_execute(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    
    print(f"\n{'='*60}")
    print(f"execute_model #{call_count[0]}")
    print(f"{'='*60}")
    
    # Check metadata
    if hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        meta = model_input.attn_metadata
        is_prefill = meta.prefill_metadata is not None
        
        print(f"Phase: {'PREFILL' if is_prefill else 'DECODE'}")
        
        if not is_prefill:
            decode_meta = meta.decode_metadata
            print(f"Metadata slot_mapping: {decode_meta.slot_mapping.tolist()}")
    
    # Reset kernel call counter for this execute_model
    kernel_call_count[0] = 0
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    return result

def traced_reshape_and_cache(key, value, key_cache, value_cache, slot_mapping, 
                             kv_cache_dtype, k_scale, v_scale):
    kernel_call_count[0] += 1
    
    print(f"  Kernel call #{kernel_call_count[0]}: slot_mapping = {slot_mapping.tolist()}")
    
    result = original_reshape_and_cache(key, value, key_cache, value_cache,
                                       slot_mapping, kv_cache_dtype, k_scale, v_scale)
    return result

model_runner.execute_model = traced_execute
torch.ops._C_cache_ops.reshape_and_cache_flash = traced_reshape_and_cache

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

model_runner.execute_model = original_execute
torch.ops._C_cache_ops.reshape_and_cache_flash = original_reshape_and_cache