#!/usr/bin/env python3
"""Check if output tensor is properly updated by flash_attn_with_kvcache."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook flash_attn_with_kvcache to check output tensor before/after
from vllm.vllm_flash_attn import flash_attn_with_kvcache
original_flash_attn_kvcache = flash_attn_with_kvcache

call_count = [0]

def traced_flash_attn_kvcache(q, k_cache, v_cache, **kwargs):
    call_count[0] += 1
    
    print(f"\n=== flash_attn_with_kvcache #{call_count[0]} ===")
    
    # Check output tensor BEFORE
    if 'out' in kwargs:
        out = kwargs['out']
        print(f"Output BEFORE:")
        print(f"  shape: {out.shape}")
        print(f"  mean: {out.float().mean().item():.6f}")
        print(f"  std: {out.float().std().item():.6f}")
    
    # Call original
    result = original_flash_attn_kvcache(q, k_cache, v_cache, **kwargs)
    
    # Check output tensor AFTER
    if 'out' in kwargs:
        out = kwargs['out']
        print(f"Output AFTER:")
        print(f"  shape: {out.shape}")
        print(f"  mean: {out.float().mean().item():.6f}")
        print(f"  std: {out.float().std().item():.6f}")
        print(f"  min: {out.float().min().item():.6f}")
        print(f"  max: {out.float().max().item():.6f}")
    
    # Check return value
    print(f"\nReturn value:")
    print(f"  shape: {result.shape}")
    print(f"  mean: {result.float().mean().item():.6f}")
    print(f"  std: {result.float().std().item():.6f}")
    
    return result

import vllm.attention.backends.flash_attn as fa_backend
fa_backend.flash_attn_with_kvcache = traced_flash_attn_kvcache

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

fa_backend.flash_attn_with_kvcache = original_flash_attn_kvcache