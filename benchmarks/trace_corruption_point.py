#!/usr/bin/env python3
"""Trace output tensor corruption point-by-point."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook Attention.forward to trace output tensor at each step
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
        
        print(f"\n1. After torch.empty:")
        print(f"   shape: {output.shape}")
        print(f"   mean: {output.float().mean().item():.6f}")
        print(f"   std: {output.float().std().item():.6f}")
        print(f"   data_ptr: {output.data_ptr()}")
    
    # Step 2: Reshape output
    if not attn_layer.use_mla:
        output = output.view(-1, attn_layer.num_heads, attn_layer.head_size)
        
        print(f"\n2. After view(-1, num_heads, head_size):")
        print(f"   shape: {output.shape}")
        print(f"   mean: {output.float().mean().item():.6f}")
        print(f"   std: {output.float().std().item():.6f}")
        print(f"   data_ptr: {output.data_ptr()}")
    
    # Step 3: Call original (which will call unified_attention_with_output)
    result = original_attn_forward(query, key, value, output_shape)
    
    print(f"\n3. After attention computation:")
    print(f"   shape: {result.shape}")
    print(f"   mean: {result.float().mean().item():.6f}")
    print(f"   std: {result.float().std().item():.6f}")
    
    return result

attn_layer.forward = traced_attn_forward

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

attn_layer.forward = original_attn_forward