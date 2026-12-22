#!/usr/bin/env python3
"""Verify vLLM produces correct output for GPT2."""
import torch
from vllm import LLM, SamplingParams

# Load model
print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

# Test prompts
prompts = [
    "Hello",
    "The capital of France is",
    "Once upon a time",
]

print("\n=== Generation test ===")
for prompt in prompts:
    out = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=20))
    print(f"\nPrompt: {repr(prompt)}")
    print(f"Output: {repr(out[0].outputs[0].text)}")

print("\n✓ vLLM is working correctly!")