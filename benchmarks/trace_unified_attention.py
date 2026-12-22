#!/usr/bin/env python3
"""Trace unified_attention_with_output during decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook the custom op
original_unified_attention_with_output = torch.ops.vllm.unified_attention_with_output

call_count = [0]

def traced_unified_attention_with_output(query, key, value, output, layer_name):
    call_count[0] += 1
    
    print(f"\n=== unified_attention_with_output #{call_count[0]} ===")
    print(f"Query shape: {query.shape}, mean={query.float().mean().item():.6f}, std={query.float().std().item():.6f}")
    print(f"Key shape: {key.shape}, mean={key.float().mean().item():.6f}, std={key.float().std().item():.6f}")
    print(f"Value shape: {value.shape}, mean={value.float().mean().item():.6f}, std={value.float().std().item():.6f}")
    print(f"Output shape (before): {output.shape}, mean={output.float().mean().item():.6f}, std={output.float().std().item():.6f}")
    
    # Call original
    result = original_unified_attention_with_output(query, key, value, output, layer_name)
    
    print(f"Output shape (after): {output.shape}, mean={output.float().mean().item():.6f}, std={output.float().std().item():.6f}")
    print(f"Output min: {output.float().min().item():.6f}")
    print(f"Output max: {output.float().max().item():.6f}")
    
    return result

torch.ops.vllm.unified_attention_with_output = traced_unified_attention_with_output

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

torch.ops.vllm.unified_attention_with_output = original_unified_attention_with_output