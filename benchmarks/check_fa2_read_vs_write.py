#!/usr/bin/env python3
"""Check if FA2 reads from the same slot that was just written."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Track writes and reads for layer 0 only
write_tracking = {}

# Hook reshape_and_cache_flash for layer 0
original_reshape_and_cache = torch.ops._C_cache_ops.reshape_and_cache_flash

def traced_write(key, value, key_cache, value_cache, slot_mapping, 
                 kv_cache_dtype, k_scale, v_scale):
    # Only track first layer (check if this is layer 0 by looking at cache size)
    if len(write_tracking) < 10:  # Track first few writes
        for slot in slot_mapping.tolist():
            write_tracking[slot] = {
                'key_mean': key.float().mean().item(),
                'value_mean': value.float().mean().item(),
            }
    
    result = original_reshape_and_cache(key, value, key_cache, value_cache,
                                       slot_mapping, kv_cache_dtype, k_scale, v_scale)
    return result

torch.ops._C_cache_ops.reshape_and_cache_flash = traced_write

# Hook FlashAttentionImpl.forward to check what FA2 reads
from vllm.attention.backends.flash_attn import FlashAttentionImpl
original_fa_forward = FlashAttentionImpl.forward

fa_call_count = [0]

def traced_fa_read(self, layer, query, key, value, kv_cache, attn_metadata, output=None):
    fa_call_count[0] += 1
    
    is_prefill = attn_metadata.prefill_metadata is not None
    
    if not is_prefill and fa_call_count[0] <= 3:  # First few decode steps
        print(f"\n[FA2 Read Check] Decode #{fa_call_count[0]}")
        
        # Check what's in the KV cache that FA2 will read
        key_cache = kv_cache[0]
        decode_meta = attn_metadata.decode_metadata
        
        seq_len = decode_meta.seq_lens_tensor[0].item()
        block_table = decode_meta.block_tables[0]
        
        print(f"  FA2 will read seq_len={seq_len} tokens:")
        for i in range(seq_len):
            block_idx = block_table[i // 16].item()
            slot_in_block = i % 16
            slot = block_idx * 16 + slot_in_block
            
            k_data = key_cache[block_idx, slot_in_block]
            k_mean = k_data.float().mean().item()
            
            # Check if this was written
            if slot in write_tracking:
                expected_mean = write_tracking[slot]['key_mean']
                status = "✓ WRITTEN" if abs(k_mean - expected_mean) < 1e-6 else "✗ MISMATCH"
                print(f"    Slot {slot}: K mean={k_mean:.6f} (expected {expected_mean:.6f}) {status}")
            else:
                print(f"    Slot {slot}: K mean={k_mean:.6f} (not tracked)")
    
    result = original_fa_forward(self, layer, query, key, value, kv_cache, 
                                attn_metadata, output=output)
    return result

FlashAttentionImpl.forward = traced_fa_read

print("\n=== Generating 2 tokens ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
tokens = out[0].outputs[0].token_ids
print(f"\nFinal tokens: {tokens}")
print(f"Expected (from HF): [11, 314]")

torch.ops._C_cache_ops.reshape_and_cache_flash = original_reshape_and_cache
FlashAttentionImpl.forward = original_fa_forward