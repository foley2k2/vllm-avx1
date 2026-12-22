#!/usr/bin/env python3
"""Check if the QKV mismatch is just floating-point noise."""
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

# Get the same input for both
input_ids = torch.tensor([[464]], device='cuda')
positions = torch.tensor([0], device='cuda')

vllm_hidden = vllm_model.transformer.wte(input_ids) + vllm_model.transformer.wpe(positions)
hf_hidden = hf_model.transformer.wte(input_ids) + hf_model.transformer.wpe(positions)

vllm_ln1 = vllm_model.transformer.h[0].ln_1(vllm_hidden)
hf_ln1 = hf_model.transformer.h[0].ln_1(hf_hidden)

# Compare QKV with appropriate tolerance for float16
actual_vllm_qkv, _ = vllm_model.transformer.h[0].attn.c_attn(vllm_ln1)
actual_hf_qkv = hf_model.transformer.h[0].attn.c_attn(hf_ln1)

# Use rtol=1e-3, atol=1e-3 for float16 comparison
match_strict = torch.allclose(actual_vllm_qkv, actual_hf_qkv, rtol=1e-5, atol=1e-5)
match_loose = torch.allclose(actual_vllm_qkv, actual_hf_qkv, rtol=1e-3, atol=1e-3)

print(f"\nQKV match (strict tolerance 1e-5): {match_strict}")
print(f"QKV match (loose tolerance 1e-3): {match_loose}")
print(f"Max absolute diff: {(actual_vllm_qkv - actual_hf_qkv).abs().max().item()}")
print(f"Mean absolute diff: {(actual_vllm_qkv - actual_hf_qkv).abs().mean().item()}")

# Now check if this small difference propagates to wrong logits
print("\n=== Testing full forward pass ===")

with torch.no_grad():
    hf_logits = hf_model(input_ids).logits[0, 0]

# Get vLLM logits by running through engine
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=1))
vllm_token = out[0].outputs[0].token_ids[0]

print(f"\nHF top-5: {hf_logits.topk(5).indices.tolist()}")
print(f"vLLM token: {vllm_token}")
print(f"Expected (HF): 198")
print(f"Got (vLLM): {vllm_token}")

# The issue: even a tiny difference in QKV can propagate through 12 layers
# and cause the final logits to be completely different
# Let's check layer-by-layer accumulation