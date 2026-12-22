#!/usr/bin/env python3
"""Check logits during decode vs prefill."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook into the model's forward to see logits
original_forward = model_runner.model.forward

call_count = [0]

def trace_logits(*args, **kwargs):
    call_count[0] += 1
    
    # Call original forward
    result = original_forward(*args, **kwargs)
    
    # Result should be hidden states or logits
    if isinstance(result, torch.Tensor):
        print(f"\n[FORWARD #{call_count[0]}] Output shape: {result.shape}")
        
        # If it's logits (last dim = vocab size), check top tokens
        if result.shape[-1] > 1000:  # GPT2 vocab is 50257
            logits = result[0, -1]  # Last token's logits
            top5 = logits.topk(5)
            print(f"[FORWARD #{call_count[0]}] Top-5 tokens: {top5.indices.tolist()}")
            print(f"[FORWARD #{call_count[0]}] Top-5 values: {top5.values.tolist()}")
    
    return result

model_runner.model.forward = trace_logits

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

model_runner.model.forward = original_forward