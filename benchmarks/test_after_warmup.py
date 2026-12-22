#!/usr/bin/env python3
"""Check if multi-token generation works after warmup."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

# Do a warmup generation first
print("\nWarmup generation...")
out = llm.generate(['test'], SamplingParams(temperature=0.0, max_tokens=1))
print(f"Warmup done: {out[0].outputs[0].token_ids}")

# Now do the actual test
print("\n=== Actual test: 3 tokens ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=3))
tokens = out[0].outputs[0].token_ids
print(f"Tokens: {tokens}")
print(f"Text: {repr(out[0].outputs[0].text)}")

# Expected from HF: [11, 314, 1101]
expected = [11, 314, 1101]
print(f"Expected: {expected}")
print(f"Match: {list(tokens) == expected}")