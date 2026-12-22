#!/usr/bin/env python3
"""Trace inside unified_attention_with_output to find corruption point."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook unified_attention_with_output
from vllm.attention.layer import unified_attention_with_output
original_unified_attn = unified_attention_with_output

call_count = [0]

def traced_unified_attn(query, key, value, output, layer_name):
    call_count[0] += 1
    
    print(f"\n{'='*60}")
    print(f"unified_attention_with_output #{call_count[0]}")
    print(f"{'='*60}")
    
    print(f"\nOutput at entry:")
    print(f"  shape: {output.shape}")
    print(f"  mean: {output.float().mean().item():.6f}")
    print(f"  std: {output.float().std().item():.6f}")
    print(f"  data_ptr: {output.data_ptr()}")
    
    # Call original
    result = original_unified_attn(query, key, value, output, layer_name)
    
    print(f"\nOutput at exit:")
    print(f"  shape: {output.shape}")
    print(f"  mean: {output.float().mean().item():.6f}")
    print(f"  std: {output.float().std().item():.6f}")
    print(f"  data_ptr: {output.data_ptr()}")
    
    return result

# Patch it
import vllm.attention.layer as attn_layer_module
attn_layer_module.unified_attention_with_output = traced_unified_attn

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

attn_layer_module.unified_attention_with_output = original_unified_attn