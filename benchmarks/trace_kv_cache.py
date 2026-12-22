#!/usr/bin/env python3
"""Check KV cache state during decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

call_count = [0]
original_execute = model_runner.execute_model

def trace_kv_cache(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    print(f"\n=== execute_model #{call_count[0]} ===")
    
    # Check metadata
    if hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        meta = model_input.attn_metadata
        is_prefill = meta.prefill_metadata is not None
        print(f"Phase: {'PREFILL' if is_prefill else 'DECODE'}")
    
    # Check input tokens
    if hasattr(model_input, 'input_tokens'):
        tokens = model_input.input_tokens.tolist()
        print(f"Input tokens: {tokens}")
    
    # Check KV cache state BEFORE execution
    print(f"\nKV caches before execution:")
    for i, kv_cache in enumerate(kv_caches):
        if kv_cache is not None:
            print(f"  Layer {i}: shape={kv_cache.shape}, dtype={kv_cache.dtype}")
            # Check if any non-zero values exist
            non_zero = (kv_cache != 0).sum().item()
            print(f"    Non-zero elements: {non_zero}")
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    
    # Check KV cache state AFTER execution
    print(f"\nKV caches after execution:")
    for i, kv_cache in enumerate(kv_caches):
        if kv_cache is not None:
            non_zero = (kv_cache != 0).sum().item()
            print(f"  Layer {i}: Non-zero elements: {non_zero}")
    
    return result

model_runner.execute_model = trace_kv_cache

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

model_runner.execute_model = original_execute