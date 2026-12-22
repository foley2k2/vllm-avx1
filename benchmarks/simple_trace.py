#!/usr/bin/env python3
"""Simpler decode trace - just log what execute_model receives."""
import torch
from vllm import LLM, SamplingParams

# Load model
print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Simple counter and logger
call_count = [0]
original_execute = model_runner.execute_model

def simple_trace(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    print(f"\n--- execute_model call #{call_count[0]} ---")
    
    # Check what type of metadata we have
    if hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        meta = model_input.attn_metadata
        print(f"  prefill_metadata: {meta.prefill_metadata is not None}")
        print(f"  decode_metadata: {meta.decode_metadata is not None}")
    
    # Check input tokens
    if hasattr(model_input, 'input_tokens'):
        print(f"  input_tokens shape: {model_input.input_tokens.shape}")
        print(f"  input_tokens: {model_input.input_tokens.tolist()}")
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    
    # Check output
    if result and len(result) > 0:
        sampler_out = result[0]
        if hasattr(sampler_out, 'sampled_token_ids'):
            print(f"  sampled_token_ids: {sampler_out.sampled_token_ids.tolist()}")
    
    return result

model_runner.execute_model = simple_trace

# Generate
print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=3))
print(f"\nFinal: {repr(out[0].outputs[0].text)}")
print(f"Tokens: {out[0].outputs[0].token_ids}")

model_runner.execute_model = original_execute