#!/usr/bin/env python3
"""Test if CUDA sync fixes FA2 decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook FlashAttentionImpl.forward to add sync points
from vllm.attention.backends.flash_attn import FlashAttentionImpl
original_fa_forward = FlashAttentionImpl.forward

call_count = [0]

def traced_fa_forward_with_sync(self, layer, query, key, value, kv_cache, attn_metadata, output=None):
    call_count[0] += 1
    
    is_prefill = attn_metadata.prefill_metadata is not None
    
    if not is_prefill and call_count[0] <= 5:  # First few decode steps
        print(f"\n[Sync Test] Decode #{call_count[0]}")
        
        # Sync before attention to ensure KV cache writes are complete
        torch.cuda.synchronize()
        
        # Check KV cache state after sync
        key_cache = kv_cache[0]
        decode_meta = attn_metadata.decode_metadata
        slot = decode_meta.slot_mapping[0].item()
        block_idx = slot // 16
        slot_in_block = slot % 16
        
        print(f"  After sync - KV cache at slot {slot}:")
        print(f"    K mean: {key_cache[block_idx, slot_in_block].float().mean().item():.6f}")
        print(f"    K std: {key_cache[block_idx, slot_in_block].float().std().item():.6f}")
    
    result = original_fa_forward(self, layer, query, key, value, kv_cache, 
                                attn_metadata, output=output)
    
    if not is_prefill and call_count[0] <= 5:
        print(f"  FA2 output: mean={result.float().mean().item():.6f}, std={result.float().std().item():.6f}")
    
    return result

FlashAttentionImpl.forward = traced_fa_forward_with_sync

print("\n=== Generating 2 tokens with sync ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
tokens = out[0].outputs[0].token_ids
print(f"\nFinal tokens: {tokens}")
print(f"Expected (from HF): [11, 314]")
print(f"Match: {list(tokens) == [11, 314]}")

FlashAttentionImpl.forward = original_fa_forward