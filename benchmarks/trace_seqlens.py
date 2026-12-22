#!/usr/bin/env python3
"""Check sequence lengths during decode."""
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

def trace_seqlens(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    print(f"\n=== execute_model #{call_count[0]} ===")
    
    if hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        meta = model_input.attn_metadata
        
        is_prefill = meta.prefill_metadata is not None
        print(f"Phase: {'PREFILL' if is_prefill else 'DECODE'}")
        
        # Check ALL attributes of the metadata
        if not is_prefill and meta.decode_metadata:
            decode_meta = meta.decode_metadata
            
            # Print all attributes
            print("Decode metadata attributes:")
            for attr in dir(decode_meta):
                if not attr.startswith('_'):
                    try:
                        val = getattr(decode_meta, attr)
                        if val is not None and not callable(val):
                            if hasattr(val, 'shape'):
                                print(f"  {attr}: shape={val.shape}")
                            elif hasattr(val, '__len__') and len(val) < 10:
                                print(f"  {attr}: {val}")
                    except:
                        pass
        
        # Also check prefill metadata for comparison
        if is_prefill and meta.prefill_metadata:
            prefill_meta = meta.prefill_metadata
            print("Prefill metadata attributes:")
            for attr in dir(prefill_meta):
                if not attr.startswith('_'):
                    try:
                        val = getattr(prefill_meta, attr)
                        if val is not None and not callable(val):
                            if hasattr(val, 'shape'):
                                print(f"  {attr}: shape={val.shape}")
                            elif hasattr(val, '__len__') and len(val) < 10:
                                print(f"  {attr}: {val}")
                    except:
                        pass
    
    if hasattr(model_input, 'input_tokens'):
        print(f"Input tokens: {model_input.input_tokens.tolist()}")
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    return result

model_runner.execute_model = trace_seqlens

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

model_runner.execute_model = original_execute