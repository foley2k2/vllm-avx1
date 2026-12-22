#!/usr/bin/env python3
"""Trace the exact path through Attention.forward during decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook Attention.forward to trace each step
attn_layer = model_runner.model.transformer.h[0].attn.attn
original_attn_forward = attn_layer.forward

call_count = [0]

def traced_attn_forward(query, key, value, output_shape=None):
    call_count[0] += 1
    
    print(f"\n{'='*60}")
    print(f"Attention.forward #{call_count[0]}")
    print(f"{'='*60}")
    
    # Step 1: Create output tensor
    if attn_layer.use_output:
        output_shape = (output_shape if output_shape is not None else query.shape)
        output = torch.empty(output_shape, dtype=query.dtype, device=query.device)
        
        print(f"\nStep 1 - Output created:")
        print(f"  shape: {output.shape}")
        print(f"  mean: {output.float().mean().item():.6f}")
        print(f"  std: {output.float().std().item():.6f}")
    
    # Step 2: Reshape query, output, key, value
    if not attn_layer.use_mla:
        query_reshaped = query.view(-1, attn_layer.num_heads, attn_layer.head_size)
        output_reshaped = output.view(-1, attn_layer.num_heads, attn_layer.head_size)
        key_reshaped = key.view(-1, attn_layer.num_kv_heads, attn_layer.head_size) if key is not None else None
        value_reshaped = value.view(-1, attn_layer.num_kv_heads, attn_layer.head_size) if value is not None else None
        
        print(f"\nStep 2 - After reshape:")
        print(f"  query: {query_reshaped.shape}, mean={query_reshaped.float().mean().item():.6f}")
        print(f"  output: {output_reshaped.shape}, mean={output_reshaped.float().mean().item():.6f}, std={output_reshaped.float().std().item():.6f}")
        print(f"  key: {key_reshaped.shape if key_reshaped is not None else None}")
        print(f"  value: {value_reshaped.shape if value_reshaped is not None else None}")
    
    # Step 3: Call unified_attention_with_output
    print(f"\nStep 3 - Before unified_attention_with_output:")
    print(f"  output mean: {output.float().mean().item():.6f}")
    print(f"  output std: {output.float().std().item():.6f}")
    
    result = original_attn_forward(query, key, value, output_shape)
    
    print(f"\nStep 4 - After attention:")
    print(f"  result shape: {result.shape}")
    print(f"  result mean: {result.float().mean().item():.6f}")
    print(f"  result std: {result.float().std().item():.6f}")
    
    return result

attn_layer.forward = traced_attn_forward

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

attn_layer.forward = original_attn_forward