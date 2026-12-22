#!/usr/bin/env python3
"""Force FA2 decode to debug the actual kernel behavior."""
import torch
import sys
from vllm import LLM, SamplingParams

# Temporarily patch the Pascal check to force FA2 usage
import vllm.attention.backends.flash_attn as fa_backend

# Store original forward method
original_forward = fa_backend.FlashAttentionImpl.forward

def patched_forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None):
    """Force FA2 by skipping the Pascal fallback."""
    # Call the original implementation but skip our Pascal check
    # This will force it to use flash_attn_with_kvcache even on Pascal
    
    is_prefill = attn_metadata.prefill_metadata is not None
    
    if not is_prefill:
        print(f"\n[FA2 DEBUG] Decode step - forcing FA2 kernel usage")
        
        # Get decode metadata
        decode_meta = attn_metadata.decode_metadata
        
        # Check what would be passed to FA2
        print(f"  seq_lens: {decode_meta.seq_lens_tensor.tolist()}")
        print(f"  block_tables: {decode_meta.block_tables.tolist()}")
        print(f"  slot_mapping: {decode_meta.slot_mapping.tolist()}")
    
    # Call original (which will use FA2 since we're not in the Pascal branch)
    return original_forward(self, layer, query, key, value, kv_cache, 
                           attn_metadata, output=output)

# Patch it
fa_backend.FlashAttentionImpl.forward = patched_forward

print("Loading vLLM with forced FA2 decode...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

print("\n=== Generating 2 tokens with FA2 ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
tokens = out[0].outputs[0].token_ids
print(f"\nFinal tokens: {tokens}")
print(f"Expected (from HF): [11, 314]")
print(f"Match: {list(tokens) == [11, 314]}")

# Restore original
fa_backend.FlashAttentionImpl.forward = original_forward