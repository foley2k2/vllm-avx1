#!/usr/bin/env python3
"""Trace the full attention computation during decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook the Attention layer's forward method to trace full computation
attn_layer = model_runner.model.transformer.h[0].attn.attn
original_attn_forward = attn_layer.forward

call_count = [0]

def traced_attn_forward(*args, **kwargs):
    call_count[0] += 1
    
    print(f"\n{'='*60}")
    print(f"Attention forward #{call_count[0]}")
    print(f"{'='*60}")
    
    # Check inputs
    if len(args) >= 3:
        q, k, v = args[0], args[1], args[2]
        print(f"\nInput Q shape: {q.shape}, mean={q.float().mean().item():.6f}, std={q.float().std().item():.6f}")
        print(f"Input K shape: {k.shape}, mean={k.float().mean().item():.6f}, std={k.float().std().item():.6f}")
        print(f"Input V shape: {v.shape}, mean={v.float().mean().item():.6f}, std={v.float().std().item():.6f}")
    
    # Call original
    result = original_attn_forward(*args, **kwargs)
    
    # Check output
    if isinstance(result, torch.Tensor):
        print(f"\nOutput shape: {result.shape}")
        print(f"Output mean: {result.float().mean().item():.6f}")
        print(f"Output std: {result.float().std().item():.6f}")
        print(f"Output min: {result.float().min().item():.6f}")
        print(f"Output max: {result.float().max().item():.6f}")
    
    return result

attn_layer.forward = traced_attn_forward

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

attn_layer.forward = original_attn_forward