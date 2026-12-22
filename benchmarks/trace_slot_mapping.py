#!/usr/bin/env python3
"""Trace context_len and seq_len during decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook compute_slot_mapping to see what parameters it receives
from vllm.attention.backends import utils as attn_utils
original_compute_slot_mapping = attn_utils.compute_slot_mapping

call_count = [0]

def traced_compute_slot_mapping(is_profile_run, slot_mapping, seq_id, seq_len, 
                                context_len, start_idx, block_size, block_tables):
    call_count[0] += 1
    
    print(f"\n=== compute_slot_mapping #{call_count[0]} ===")
    print(f"seq_id: {seq_id}")
    print(f"seq_len: {seq_len}")
    print(f"context_len: {context_len}")
    print(f"start_idx: {start_idx}")
    print(f"block_size: {block_size}")
    print(f"block_tables[{seq_id}]: {block_tables[seq_id]}")
    
    # Call original
    result = original_compute_slot_mapping(is_profile_run, slot_mapping, seq_id,
                                          seq_len, context_len, start_idx, 
                                          block_size, block_tables)
    
    print(f"slot_mapping after: {slot_mapping}")
    
    return result

attn_utils.compute_slot_mapping = traced_compute_slot_mapping

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

attn_utils.compute_slot_mapping = original_compute_slot_mapping