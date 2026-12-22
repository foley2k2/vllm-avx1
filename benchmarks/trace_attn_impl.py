#!/usr/bin/env python3
"""Check the Attention layer (self.attn) during prefill vs decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook into the Attention layer (not GPT2Attention)
attn_impl = model_runner.model.transformer.h[0].attn.attn
print(f"Attention impl type: {type(attn_impl).__name__}")

original_attn_forward = attn_impl.forward

call_count = [0]

def trace_attn_impl(*args, **kwargs):
    call_count[0] += 1
    
    print(f"\n[ATTN_IMPL #{call_count[0]}]")
    
    # Check args
    if len(args) > 0:
        for i, arg in enumerate(args):
            if isinstance(arg, torch.Tensor):
                print(f"  arg[{i}] shape: {arg.shape}, dtype: {arg.dtype}")
    
    # Check kwargs
    for key, val in kwargs.items():
        if isinstance(val, torch.Tensor):
            print(f"  {key} shape: {val.shape}, dtype: {val.dtype}")
        elif hasattr(val, '__len__') and len(val) < 10:
            print(f"  {key}: {val}")
    
    result = original_attn_forward(*args, **kwargs)
    
    if isinstance(result, torch.Tensor):
        print(f"  output shape: {result.shape}")
    
    return result

attn_impl.forward = trace_attn_impl

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

attn_impl.forward = original_attn_forward