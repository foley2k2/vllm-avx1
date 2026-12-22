#!/usr/bin/env python3
"""Check if output tensor is uninitialized during decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook Attention.forward to check output tensor initialization
attn_layer = model_runner.model.transformer.h[0].attn.attn
original_attn_forward = attn_layer.forward

call_count = [0]

def traced_attn_forward(query, key, value, output_shape=None):
    call_count[0] += 1
    
    print(f"\n=== Attention.forward #{call_count[0]} ===")
    
    # Simulate what the forward method does
    if attn_layer.use_output:
        output_shape = (output_shape if output_shape is not None else query.shape)
        output = torch.empty(output_shape, dtype=query.dtype, device=query.device)
        
        print(f"Output tensor created with torch.empty:")
        print(f"  shape: {output.shape}")
        print(f"  mean: {output.float().mean().item():.6f}")
        print(f"  std: {output.float().std().item():.6f}")
        print(f"  min: {output.float().min().item():.6f}")
        print(f"  max: {output.float().max().item():.6f}")
        
        # Check if it's garbage (uninitialized)
        is_garbage = output.float().std().item() > 10.0
        print(f"  Is garbage? {is_garbage}")
    
    # Call original
    result = original_attn_forward(query, key, value, output_shape)
    
    print(f"\nFinal result:")
    print(f"  shape: {result.shape}")
    print(f"  mean: {result.float().mean().item():.6f}")
    print(f"  std: {result.float().std().item():.6f}")
    
    return result

attn_layer.forward = traced_attn_forward

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

attn_layer.forward = original_attn_forward