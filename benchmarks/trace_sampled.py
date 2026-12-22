#!/usr/bin/env python3
"""Check what token is sampled during each decode step."""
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

def trace_sampled_tokens(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    
    # Log input
    if hasattr(model_input, 'input_tokens'):
        print(f"\n[CALL #{call_count[0]}] Input: {model_input.input_tokens.tolist()}")
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    
    # Log output - check SamplerOutput structure
    if result is not None and len(result) > 0:
        sampler_out = result[0]
        
        # Try different attribute names
        for attr in ['sampled_token_ids', 'token_ids', 'output_tokens']:
            if hasattr(sampler_out, attr):
                val = getattr(sampler_out, attr)
                if val is not None:
                    print(f"[CALL #{call_count[0]}] Sampled ({attr}): {val.tolist() if hasattr(val, 'tolist') else val}")
                    break
        
        # Also check if there's a logits or probabilities attribute
        if hasattr(sampler_out, 'logits'):
            logits = sampler_out.logits
            if logits is not None:
                print(f"[CALL #{call_count[0]}] Logits shape: {logits.shape}")
                # Get top-3 from logits
                top3 = logits.topk(3)
                print(f"[CALL #{call_count[0]}] Top-3 tokens: {top3.indices.tolist()}")
                print(f"[CALL #{call_count[0]}] Top-3 values: {top3.values.tolist()}")
    
    return result

model_runner.execute_model = trace_sampled_tokens

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=3))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

model_runner.execute_model = original_execute