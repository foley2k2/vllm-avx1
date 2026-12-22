#!/usr/bin/env python3
"""Debug FA2 flash_attn_with_kvcache decode path on Pascal."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook flash_attn_with_kvcache to trace the actual FA2 decode call
from vllm.vllm_flash_attn import flash_attn_with_kvcache
original_fa2_decode = flash_attn_with_kvcache

call_count = [0]

def traced_fa2_decode(q, k_cache, v_cache, **kwargs):
    call_count[0] += 1
    
    print(f"\n{'='*60}")
    print(f"FA2 flash_attn_with_kvcache #{call_count[0]}")
    print(f"{'='*60}")
    
    # Check inputs
    print(f"\nQuery:")
    print(f"  shape: {q.shape}")
    print(f"  mean: {q.float().mean().item():.6f}")
    print(f"  std: {q.float().std().item():.6f}")
    
    print(f"\nK cache:")
    print(f"  shape: {k_cache.shape}")
    print(f"  dtype: {k_cache.dtype}")
    
    print(f"\nV cache:")
    print(f"  shape: {v_cache.shape}")
    print(f"  dtype: {v_cache.dtype}")
    
    # Check key parameters
    if 'cache_seqlens' in kwargs:
        print(f"\ncache_seqlens: {kwargs['cache_seqlens'].tolist()}")
    if 'block_table' in kwargs:
        bt = kwargs['block_table']
        print(f"block_table shape: {bt.shape}")
        print(f"block_table: {bt.tolist()}")
    if 'causal' in kwargs:
        print(f"causal: {kwargs['causal']}")
    
    # Check what's in the KV cache at the slots being read
    if 'cache_seqlens' in kwargs and 'block_table' in kwargs:
        seq_len = kwargs['cache_seqlens'][0].item()
        block_table = kwargs['block_table'][0]
        
        print(f"\nKV cache content for seq_len={seq_len}:")
        for i in range(min(seq_len, 3)):  # Check first 3 tokens
            block_idx = block_table[i // 16].item()
            slot_in_block = i % 16
            
            k_data = k_cache[block_idx, slot_in_block]
            v_data = v_cache[block_idx, slot_in_block]
            
            print(f"  Token {i} (block {block_idx}, pos {slot_in_block}):")
            print(f"    K shape: {k_data.shape}, mean: {k_data.float().mean().item():.6f}")
            print(f"    V shape: {v_data.shape}, mean: {v_data.float().mean().item():.6f}")
    
    # Call original FA2 kernel
    result = original_fa2_decode(q, k_cache, v_cache, **kwargs)
    
    # Check output
    print(f"\nFA2 Output:")
    print(f"  shape: {result.shape}")
    print(f"  mean: {result.float().mean().item():.6f}")
    print(f"  std: {result.float().std().item():.6f}")
    print(f"  min: {result.float().min().item():.6f}")
    print(f"  max: {result.float().max().item():.6f}")
    print(f"  has_nan: {torch.isnan(result).any().item()}")
    
    return result

# Patch it
import vllm.attention.backends.flash_attn as fa_backend
fa_backend.flash_attn_with_kvcache = traced_fa2_decode

print("\n=== Generating 2 tokens ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
tokens = out[0].outputs[0].token_ids
print(f"\nFinal tokens: {tokens}")
print(f"Expected (from HF): [11, 314]")

fa_backend.flash_attn_with_kvcache = original_fa2_decode