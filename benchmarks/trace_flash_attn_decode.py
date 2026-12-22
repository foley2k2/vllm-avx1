#!/usr/bin/env python3
"""Trace flash_attn_with_kvcache call during decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook flash_attn_with_kvcache
from vllm.vllm_flash_attn import flash_attn_with_kvcache
original_flash_attn_kvcache = flash_attn_with_kvcache

call_count = [0]

def traced_flash_attn_kvcache(q, k_cache, v_cache, **kwargs):
    call_count[0] += 1
    
    print(f"\n=== flash_attn_with_kvcache #{call_count[0]} ===")
    print(f"Query shape: {q.shape}")
    print(f"K cache shape: {k_cache.shape}")
    print(f"V cache shape: {v_cache.shape}")
    
    # Check key parameters
    if 'cache_seqlens' in kwargs:
        print(f"cache_seqlens: {kwargs['cache_seqlens'].tolist()}")
    if 'block_table' in kwargs:
        bt = kwargs['block_table']
        print(f"block_table shape: {bt.shape}")
        print(f"block_table: {bt.tolist()}")
    if 'causal' in kwargs:
        print(f"causal: {kwargs['causal']}")
    
    # Check query stats
    print(f"\nQuery stats:")
    print(f"  mean: {q.float().mean().item():.6f}")
    print(f"  std: {q.float().std().item():.6f}")
    print(f"  min: {q.float().min().item():.6f}")
    print(f"  max: {q.float().max().item():.6f}")
    
    # Check K/V cache stats (first block)
    print(f"\nK cache[0] stats:")
    print(f"  mean: {k_cache[0].float().mean().item():.6f}")
    print(f"  std: {k_cache[0].float().std().item():.6f}")
    
    print(f"\nV cache[0] stats:")
    print(f"  mean: {v_cache[0].float().mean().item():.6f}")
    print(f"  std: {v_cache[0].float().std().item():.6f}")
    
    # Call original
    result = original_flash_attn_kvcache(q, k_cache, v_cache, **kwargs)
    
    # Check output stats
    print(f"\nOutput stats:")
    print(f"  shape: {result.shape}")
    print(f"  mean: {result.float().mean().item():.6f}")
    print(f"  std: {result.float().std().item():.6f}")
    print(f"  min: {result.float().min().item():.6f}")
    print(f"  max: {result.float().max().item():.6f}")
    
    return result

# Patch it in the flash_attn backend
import vllm.attention.backends.flash_attn as fa_backend
fa_backend.flash_attn_with_kvcache = traced_flash_attn_kvcache

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

fa_backend.flash_attn_with_kvcache = original_flash_attn_kvcache