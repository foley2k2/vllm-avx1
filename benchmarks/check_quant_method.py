#!/usr/bin/env python3
"""Check what quant_method is used and how it applies the weight."""
import torch
from vllm import LLM

# Load model
print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=64, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)
worker = llm.llm_engine.model_executor.driver_worker
vllm_model = worker.model_runner.model

# Check the quant_method for c_attn
c_attn = vllm_model.transformer.h[0].attn.c_attn
print(f"\nc_attn type: {type(c_attn).__name__}")
print(f"quant_method type: {type(c_attn.quant_method).__name__}")

# Check the weight shape and how it's stored
print(f"\nWeight shape: {c_attn.weight.shape}")
print(f"Bias shape: {c_attn.bias.shape}")

# Test manual application
input_test = torch.randn(1, 768, device='cuda', dtype=torch.float16)

# Method 1: Using quant_method.apply
output_qm, bias_out = c_attn.quant_method.apply(c_attn, input_test, c_attn.bias)
print(f"\nquant_method.apply output shape: {output_qm.shape}")

# Method 2: Manual F.linear with weight.T (since weight is [out, in])
output_manual = torch.nn.functional.linear(input_test, c_attn.weight, c_attn.bias)
print(f"Manual F.linear output shape: {output_manual.shape}")

# Compare
print(f"\nMatch: {torch.allclose(output_qm, output_manual)}")
print(f"Max diff: {(output_qm - output_manual).abs().max().item()}")

# Check if weight is being used correctly
print(f"\nWeight stats:")
print(f"  min: {c_attn.weight.min().item()}")
print(f"  max: {c_attn.weight.max().item()}")
print(f"  mean: {c_attn.weight.mean().item()}")

# Check the quant_method's apply implementation
import inspect
apply_func = c_attn.quant_method.apply
print(f"\nquant_method.apply source location:")
print(inspect.getfile(apply_func))