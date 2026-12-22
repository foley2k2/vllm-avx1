#!/usr/bin/env python3
"""Check seq_lens_tensor values during decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

call_count = [0]
original_execute = model_runner.execute_model

def trace_seq_lens_values(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    
    if hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        meta = model_input.attn_metadata
        
        is_prefill = meta.prefill_metadata is not None
        
        if not is_prefill and meta.decode_metadata:
            decode_meta = meta.decode_metadata
            
            # Get seq_lens_tensor
            if hasattr(decode_meta, 'seq_lens_tensor'):
                seq_lens = decode_meta.seq_lens_tensor
                print(f"\n[DECODE #{call_count[0]}] seq_lens_tensor: {seq_lens.tolist()}")
            
            # Get block_tables
            if hasattr(decode_meta, 'block_tables'):
                bt = decode_meta.block_tables
                print(f"[DECODE #{call_count[0]}] block_tables: {bt.tolist()}")
            
            # Get slot_mapping
            if hasattr(decode_meta, 'slot_mapping'):
                sm = decode_meta.slot_mapping
                print(f"[DECODE #{call_count[0]}] slot_mapping: {sm.tolist()}")
        
        elif is_prefill and meta.prefill_metadata:
            prefill_meta = meta.prefill_metadata
            
            # Check what prefill has for comparison
            if hasattr(prefill_meta, 'seq_lens_tensor'):
                seq_lens = prefill_meta.seq_lens_tensor
                print(f"\n[PREFILL #{call_count[0]}] seq_lens_tensor: {seq_lens.tolist()}")
    
    if hasattr(model_input, 'input_tokens'):
        print(f"[CALL #{call_count[0]}] Input tokens: {model_input.input_tokens.tolist()}")
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    return result

model_runner.execute_model = trace_seq_lens_values

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=3))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

model_runner.execute_model = original_execute