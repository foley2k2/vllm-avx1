#!/usr/bin/env python3
"""Direct test of F.linear with vLLM weights vs HF weights."""
import torch
from vllm import LLM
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

# Get the same input for both
input_ids = torch.tensor([[464]], device='cuda')
positions = torch.tensor([0], device='cuda')

vllm_hidden = vllm_model.transformer.wte(input_ids) + vllm_model.transformer.wpe(positions)
hf_hidden = hf_model.transformer.wte(input_ids) + hf_model.transformer.wpe(positions)

vllm_ln1 = vllm_model.transformer.h[0].ln_1(vllm_hidden)
hf_ln1 = hf_model.transformer.h[0].ln_1(hf_hidden)

# Get weights
vllm_weight = vllm_model.transformer.h[0].attn.c_attn.weight
vllm_bias = vllm_model.transformer.h[0].attn.c_attn.bias
hf_weight_conv1d = hf_model.transformer.h[0].attn.c_attn.weight  # [768, 2304]
hf_bias = hf_model.transformer.h[0].attn.c_attn.bias

print(f"\nvLLM weight shape: {vllm_weight.shape}, dtype: {vllm_weight.dtype}")
print(f"HF Conv1D weight shape: {hf_weight_conv1d.shape}, dtype: {hf_weight_conv1d.dtype}")

# Manual computation using F.linear (what vLLM does)
manual_vllm = torch.nn.functional.linear(vllm_ln1, vllm_weight, vllm_bias)
print(f"\nManual vLLM (F.linear with [2304,768] weight): {manual_vllm.shape}")

# Manual computation using HF's Conv1D approach
# Conv1D does: output = input @ weight + bias where weight is [in, out]
manual_hf = torch.nn.functional.linear(vllm_ln1, hf_weight_conv1d.t(), hf_bias)
print(f"Manual HF (F.linear with transposed [768,2304] weight): {manual_hf.shape}")

# Compare manual computations
print(f"\nManual vLLM vs Manual HF match: {torch.allclose(manual_vllm, manual_hf)}")
print(f"Max diff: {(manual_vllm - manual_hf).abs().max().item()}")

# Now compare with actual forward passes
actual_vllm_qkv, _ = vllm_model.transformer.h[0].attn.c_attn(vllm_ln1)
actual_hf_qkv = hf_model.transformer.h[0].attn.c_attn(hf_ln1)

print(f"\nActual vLLM forward vs Manual match: {torch.allclose(actual_vllm_qkv, manual_vllm)}")
print(f"Actual HF forward vs Manual match: {torch.allclose(actual_hf_qkv, manual_hf)}")

# The key question: does the actual forward use the same computation?
print(f"\nActual vLLM vs Actual HF match: {torch.allclose(actual_vllm_qkv, actual_hf_qkv)}")
print(f"Max diff (actual): {(actual_vllm_qkv - actual_hf_qkv).abs().max().item()}")