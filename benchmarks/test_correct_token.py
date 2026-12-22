#!/usr/bin/env python3
"""Test vLLM vs HF with CORRECT token ID for 'Hello'."""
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

# Use CORRECT token ID for 'Hello'
input_ids = torch.tensor([[15496]], device='cuda')  # 'Hello', NOT 464!
positions = torch.tensor([0], device='cuda')

print(f"\nInput token: {input_ids.item()} (should be 'Hello')")

# Get HF logits
with torch.no_grad():
    hf_logits = hf_model(input_ids).logits[0, 0]

print(f"\nHF top-5 tokens: {hf_logits.topk(5).indices.tolist()}")
print(f"HF top-5 values: {hf_logits.topk(5).values.tolist()}")

# Get vLLM output
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=1))
vllm_token = out[0].outputs[0].token_ids[0]

print(f"\nvLLM token: {vllm_token}")
print(f"Expected (HF top-1): {hf_logits.topk(1).indices.item()}")

# Check if they match now
if vllm_token == hf_logits.topk(1).indices.item():
    print("\n✓ MATCH! The bug was using wrong token ID in debug scripts.")
else:
    print(f"\n✗ Still mismatched. Token {vllm_token} vs expected {hf_logits.topk(1).indices.item()}")