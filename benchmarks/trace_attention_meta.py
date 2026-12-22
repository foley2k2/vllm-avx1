#!/usr/bin/env python3
"""Check attention metadata during decode."""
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

def trace_attention_meta(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    print(f"\n=== execute_model #{call_count[0]} ===")
    
    if hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        meta = model_input.attn_metadata
        
        # Check prefill vs decode
        is_prefill = meta.prefill_metadata is not None
        print(f"Phase: {'PREFILL' if is_prefill else 'DECODE'}")
        
        if not is_prefill and meta.decode_metadata:
            decode_meta = meta.decode_metadata
            
            # Check block table
            if hasattr(decode_meta, 'block_tables'):
                bt = decode_meta.block_tables
                print(f"Block tables shape: {bt.shape}")
                print(f"Block tables: {bt.tolist()}")
            
            # Check context lengths / sequence lengths
            for attr in ['context_lens', 'seq_lens', 'seqlens']:
                if hasattr(decode_meta, attr):
                    val = getattr(decode_meta, attr)
                    if val is not None:
                        print(f"{attr}: {val.tolist() if hasattr(val, 'tolist') else val}")
            
            # Check slot mapping
            if hasattr(decode_meta, 'slot_mapping'):
                sm = decode_meta.slot_mapping
                print(f"Slot mapping shape: {sm.shape}")
                print(f"Slot mapping: {sm.tolist()}")
    
    # Check input tokens
    if hasattr(model_input, 'input_tokens'):
        print(f"Input tokens: {model_input.input_tokens.tolist()}")
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    return result

model_runner.execute_model = trace_attention_meta

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

model_runner.execute_model = original_execute