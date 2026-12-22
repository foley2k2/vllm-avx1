#!/usr/bin/env python3
"""Check block_tables and seq_lens across all decode steps."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook execute_model to trace metadata
call_count = [0]
original_execute = model_runner.execute_model

def trace_metadata(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    
    if hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        meta = model_input.attn_metadata
        is_prefill = meta.prefill_metadata is not None
        
        if not is_prefill:
            decode_meta = meta.decode_metadata
            
            print(f"\nDecode step #{call_count[0]}:")
            print(f"  seq_lens_tensor: {decode_meta.seq_lens_tensor.tolist()}")
            print(f"  block_tables: {decode_meta.block_tables.tolist()}")
            print(f"  slot_mapping: {decode_meta.slot_mapping.tolist()}")
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    return result

model_runner.execute_model = trace_metadata

print("\n=== Generating 3 tokens ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=3))
tokens = out[0].outputs[0].token_ids
print(f"\nFinal tokens: {tokens}")
print(f"Expected (from HF): [11, 314, 1101]")

model_runner.execute_model = original_execute