#!/usr/bin/env python3
"""Trace KV cache state across multiple decode steps in one generation."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook execute_model to trace state across steps
call_count = [0]
original_execute = model_runner.execute_model

def trace_decode_state(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    
    print(f"\n{'='*60}")
    print(f"execute_model #{call_count[0]}")
    print(f"{'='*60}")
    
    # Check metadata
    if hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        meta = model_input.attn_metadata
        is_prefill = meta.prefill_metadata is not None
        
        print(f"Phase: {'PREFILL' if is_prefill else 'DECODE'}")
        
        if not is_prefill:
            decode_meta = meta.decode_metadata
            
            print(f"seq_lens_tensor: {decode_meta.seq_lens_tensor.tolist()}")
            print(f"block_tables shape: {decode_meta.block_tables.shape}")
            print(f"block_tables: {decode_meta.block_tables.tolist()}")
            print(f"slot_mapping: {decode_meta.slot_mapping.tolist()}")
            
            # Check KV cache state for layer 0
            kv_cache = kv_caches[0]
            k_cache = kv_cache[0]
            v_cache = kv_cache[1]
            
            # Check what's in the slots that will be read
            slot = decode_meta.slot_mapping[0].item()
            block_size = 16  # Standard block size
            block_idx = slot // block_size
            slot_in_block = slot % block_size
            
            print(f"\nKV cache state at slot {slot} (block {block_idx}, pos {slot_in_block}):")
            print(f"  K mean: {k_cache[block_idx, slot_in_block].float().mean().item():.6f}")
            print(f"  K std: {k_cache[block_idx, slot_in_block].float().std().item():.6f}")
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    
    # Check KV cache state AFTER execution
    if not is_prefill and hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        decode_meta = model_input.attn_metadata.decode_metadata
        
        # Check what was written
        slot = decode_meta.slot_mapping[0].item()
        block_size = 16
        block_idx = slot // block_size
        slot_in_block = slot % block_size
        
        kv_cache = kv_caches[0]
        k_cache = kv_cache[0]
        
        print(f"\nKV cache AFTER write at slot {slot}:")
        print(f"  K mean: {k_cache[block_idx, slot_in_block].float().mean().item():.6f}")
        print(f"  K std: {k_cache[block_idx, slot_in_block].float().std().item():.6f}")
    
    return result

model_runner.execute_model = trace_decode_state

print("\n=== Generating 5 tokens ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=5))
tokens = out[0].outputs[0].token_ids
print(f"\nFinal tokens: {tokens}")
print(f"Final text: {repr(out[0].outputs[0].text)}")

model_runner.execute_model = original_execute