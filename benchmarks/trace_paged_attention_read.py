#!/usr/bin/env python3
"""Check what paged_attention is actually reading."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook paged_attention_v1 to see what it's reading
import vllm._custom_ops as ops
original_paged_attn_v1 = ops.paged_attention_v1

call_count = [0]

def traced_paged_attn_v1(output, query, key_cache, value_cache, num_kv_heads, 
                         softmax_scale, block_tables, seq_lens, block_size, 
                         max_seq_len, alibi_slopes, kv_cache_dtype, k_scale, v_scale):
    call_count[0] += 1
    
    print(f"\n{'='*60}")
    print(f"paged_attention_v1 #{call_count[0]}")
    print(f"{'='*60}")
    
    print(f"\nInput shapes:")
    print(f"  query: {query.shape}")
    print(f"  key_cache: {key_cache.shape}")
    print(f"  value_cache: {value_cache.shape}")
    
    print(f"\nMetadata:")
    print(f"  seq_lens: {seq_lens.tolist()}")
    print(f"  block_tables: {block_tables.tolist()}")
    print(f"  block_size: {block_size}")
    print(f"  max_seq_len: {max_seq_len}")
    
    # Check what's in the KV cache at the blocks being read
    seq_len = seq_lens[0].item()
    block_table = block_tables[0].tolist()
    
    print(f"\nKV cache content for seq_len={seq_len}:")
    for i in range(seq_len):
        block_idx = block_table[i // block_size]
        slot_in_block = i % block_size
        
        k_data = key_cache[block_idx, :, :, slot_in_block, :] if key_cache.dim() == 5 else key_cache[block_idx, slot_in_block]
        
        print(f"  Token {i} (block {block_idx}, pos {slot_in_block}):")
        print(f"    K shape: {k_data.shape}")
        print(f"    K mean: {k_data.float().mean().item():.6f}")
        print(f"    K std: {k_data.float().std().item():.6f}")
    
    result = original_paged_attn_v1(output, query, key_cache, value_cache, num_kv_heads,
                                   softmax_scale, block_tables, seq_lens, block_size,
                                   max_seq_len, alibi_slopes, kv_cache_dtype, k_scale, v_scale)
    
    print(f"\nOutput:")
    print(f"  shape: {output.shape}")
    print(f"  mean: {output.float().mean().item():.6f}")
    print(f"  std: {output.float().std().item():.6f}")
    
    return result

ops.paged_attention_v1 = traced_paged_attn_v1

print("\n=== Generating 2 tokens ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
tokens = out[0].outputs[0].token_ids
print(f"\nFinal tokens: {tokens}")
print(f"Expected (from HF): [11, 314]")

ops.paged_attention_v1 = original_paged_attn_v1