#!/usr/bin/env python3
"""Inspect SamplerOutput structure."""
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

def inspect_sampler_output(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    
    if hasattr(model_input, 'input_tokens'):
        print(f"\n[CALL #{call_count[0]}] Input: {model_input.input_tokens.tolist()}")
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    
    # Inspect the result structure
    if result is not None and len(result) > 0:
        sampler_out = result[0]
        
        print(f"[CALL #{call_count[0]}] SamplerOutput type: {type(sampler_out).__name__}")
        print(f"[CALL #{call_count[0]}] SamplerOutput attributes:")
        
        # List all non-private attributes
        for attr in sorted(dir(sampler_out)):
            if not attr.startswith('_'):
                try:
                    val = getattr(sampler_out, attr)
                    if val is not None and not callable(val):
                        if hasattr(val, 'shape'):
                            print(f"  {attr}: tensor shape={val.shape}")
                        elif hasattr(val, '__len__') and len(val) < 20:
                            print(f"  {attr}: {val}")
                        elif isinstance(val, (int, float, bool)):
                            print(f"  {attr}: {val}")
                except Exception as e:
                    pass
    
    return result

model_runner.execute_model = inspect_sampler_output

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

model_runner.execute_model = original_execute