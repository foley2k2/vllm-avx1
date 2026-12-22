#!/usr/bin/env python3
"""Trace decode with proper error handling."""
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

def trace_execute(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    print(f"\n=== execute_model #{call_count[0]} ===")
    
    # Check metadata
    if hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        meta = model_input.attn_metadata
        is_prefill = meta.prefill_metadata is not None
        print(f"Phase: {'PREFILL' if is_prefill else 'DECODE'}")
    
    # Check input
    if hasattr(model_input, 'input_tokens'):
        tokens = model_input.input_tokens.tolist()
        print(f"Input tokens: {tokens}")
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    
    # Check output safely
    if result is not None and len(result) > 0:
        sampler_out = result[0]
        print(f"Sampler output type: {type(sampler_out).__name__}")
        
        # Try to get sampled tokens
        for attr in ['sampled_token_ids', 'token_ids', 'output']:
            if hasattr(sampler_out, attr):
                val = getattr(sampler_out, attr)
                if val is not None:
                    print(f"  {attr}: {val}")
    
    return result

model_runner.execute_model = trace_execute

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=3))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

model_runner.execute_model = original_execute