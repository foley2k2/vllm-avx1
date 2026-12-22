#!/usr/bin/env python3
"""Trace FA2 decode with Pascal fallback disabled."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook FlashAttentionImpl.forward to trace FA2 decode
from vllm.attention.backends.flash_attn import FlashAttentionImpl
original_fa_forward = FlashAttentionImpl.forward

call_count = [0]

def traced_fa_forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None):
    call_count[0] += 1
    
    is_prefill = attn_metadata.prefill_metadata is not None
    
    if not is_prefill and call_count[0] <= 30:  # First few decode steps
        print(f"\n{'='*60}")
        print(f"FA2 Decode #{call_count[0]}")
        print(f"{'='*60}")
        
        # Get metadata
        decode_meta = attn_metadata.decode_metadata
        
        print(f"\nMetadata:")
        print(f"  seq_lens: {decode_meta.seq_lens_tensor.tolist()}")
        print(f"  block_tables: {decode_meta.block_tables.tolist()}")
        print(f"  slot_mapping: {decode_meta.slot_mapping.tolist()}")
        
        # Check KV cache
        key_cache = kv_cache[0]
        value_cache = kv_cache[1]
        
        print(f"\nKV cache shapes:")
        print(f"  K: {key_cache.shape}")
        print(f"  V: {value_cache.shape}")
        
        # Check what's at the slot being written
        slot = decode_meta.slot_mapping[0].item()
        block_idx = slot // 16
        slot_in_block = slot % 16
        
        print(f"\nKV cache at slot {slot} (block {block_idx}, pos {slot_in_block}):")
        print(f"  K mean: {key_cache[block_idx, slot_in_block].float().mean().item():.6f}")
        print(f"  K std: {key_cache[block_idx, slot_in_block].float().std().item():.6f}")
    
    result = original_fa_forward(self, layer, query, key, value, kv_cache, 
                                attn_metadata, output=output)
    
    if not is_prefill and call_count[0] <= 30:
        print(f"\nFA2 Output:")
        print(f"  shape: {result.shape}")
        print(f"  mean: {result.float().mean().item():.6f}")
        print(f"  std: {result.float().std().item():.6f}")
        print(f"  has_nan: {torch.isnan(result).any().item()}")
    
    return result

FlashAttentionImpl.forward = traced_fa_forward

print("\n=== Generating 2 tokens ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
tokens = out[0].outputs[0].token_ids
print(f"\nFinal tokens: {tokens}")
print(f"Expected (from HF): [11, 314]")

FlashAttentionImpl.forward = original_fa_forward