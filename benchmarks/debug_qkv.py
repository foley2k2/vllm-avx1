#!/usr/bin/env python3
"""Debug QKV projection mismatch between vLLM and HF."""
import torch
from vllm import LLM, SamplingParams
from transformers import AutoModelForCausalLM

# Load both models
print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=64, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)
worker = llm.llm_engine.model_executor.driver_worker
vllm_model = worker.model_runner.model

print("Loading HF...")
hf_model = AutoModelForCausalLM.from_pretrained('gpt2', dtype=torch.float16).to('cuda')

# Prepare input
input_ids = torch.tensor([[464]], device='cuda')  # 'Hello'
positions = torch.tensor([0], device='cuda')

# Get hidden states (these match)
vllm_hidden = vllm_model.transformer.wte(input_ids) + vllm_model.transformer.wpe(positions)
hf_hidden = hf_model.transformer.wte(input_ids) + hf_model.transformer.wpe(positions)

print(f"Hidden states match: {torch.allclose(vllm_hidden, hf_hidden)}")

# Get LayerNorm output (these should match too)
vllm_ln1 = vllm_model.transformer.h[0].ln_1(vllm_hidden)
hf_ln1 = hf_model.transformer.h[0].ln_1(hf_hidden)
print(f"LayerNorm output match: {torch.allclose(vllm_ln1, hf_ln1)}")

# Now compare QKV projection
vllm_qkv, _ = vllm_model.transformer.h[0].attn.c_attn(vllm_ln1)
hf_qkv = hf_model.transformer.h[0].attn.c_attn(hf_ln1)

print(f"\nQKV projection match: {torch.allclose(vllm_qkv, hf_qkv)}")
print(f"vLLM QKV shape: {vllm_qkv.shape}")
print(f"HF QKV shape: {hf_qkv.shape}")

# Check weights
vllm_weight = vllm_model.transformer.h[0].attn.c_attn.weight
hf_weight = hf_model.transformer.h[0].attn.c_attn.weight  # Conv1D: [in, out]

print(f"\nvLLM weight shape: {vllm_weight.shape}")
print(f"HF weight shape (Conv1D): {hf_weight.shape}")

# HF Conv1D weight is [in_features, out_features] = [768, 2304]
# vLLM Linear weight is [out_features, in_features] = [2304, 768]
# They should be transposes of each other

hf_weight_transposed = hf_weight.t()
print(f"HF weight transposed shape: {hf_weight_transposed.shape}")
print(f"Weights match (vLLM vs HF.T): {torch.allclose(vllm_weight, hf_weight_transposed)}")

# Check bias
vllm_bias = vllm_model.transformer.h[0].attn.c_attn.bias
hf_bias = hf_model.transformer.h[0].attn.c_attn.bias
print(f"\nvLLM bias shape: {vllm_bias.shape}")
print(f"HF bias shape: {hf_bias.shape}")
print(f"Bias match: {torch.allclose(vllm_bias, hf_bias)}")

# Manual computation using HF's Conv1D
# Conv1D does: output = input @ weight + bias where weight is [in, out]
manual_hf_qkv = torch.nn.functional.linear(hf_ln1, hf_weight.t(), hf_bias)
print(f"\nManual HF QKV (using transposed weight): {torch.allclose(manual_hf_qkv, hf_qkv)}")

# Manual computation using vLLM's Linear
# Linear does: output = input @ weight.T + bias where weight is [out, in]
manual_vllm_qkv = torch.nn.functional.linear(vllm_ln1, vllm_weight, vllm_bias)
print(f"Manual vLLM QKV (using F.linear): {torch.allclose(manual_vllm_qkv, vllm_qkv)}")

# Compare the two manual computations
print(f"\nManual HF vs Manual vLLM match: {torch.allclose(manual_hf_qkv, manual_vllm_qkv)}")

# Show first few values
print(f"\nFirst 4 values:")
print(f"  vLLM QKV: {vllm_qkv[0, :4].tolist()}")
print(f"  HF QKV:   {hf_qkv[0, :4].tolist()}")
print(f"  Manual HF: {manual_hf_qkv[0, :4].tolist()}")
print(f"  Manual vLLM: {manual_vllm_qkv[0, :4].tolist()}")