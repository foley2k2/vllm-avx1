#!/usr/bin/env python3
"""Trace context_lens directly from inter_data."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook execute_model to inspect inter_data before metadata is built
call_count = [0]
original_execute = model_runner.execute_model

def trace_inter_data(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    
    print(f"\n=== execute_model #{call_count[0]} ===")
    
    # Check if this is decode
    if hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        meta = model_input.attn_metadata
        is_prefill = meta.prefill_metadata is not None
        
        print(f"Phase: {'PREFILL' if is_prefill else 'DECODE'}")
        
        if not is_prefill:
            # This is decode - check the metadata that was built
            decode_meta = meta.decode_metadata
            
            print(f"seq_lens_tensor: {decode_meta.seq_lens_tensor.tolist()}")
            print(f"block_tables: {decode_meta.block_tables.tolist()}")
            print(f"slot_mapping: {decode_meta.slot_mapping.tolist()}")
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    return result

model_runner.execute_model = trace_inter_data

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

model_runner.execute_model = original_execute