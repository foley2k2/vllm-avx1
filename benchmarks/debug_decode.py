#!/usr/bin/env python3
"""Debug decode phase - check what happens after first token."""
import torch
from vllm import LLM, SamplingParams

# Load model
print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

# Generate one token at a time to see where it breaks
prompt = "Hello"
print(f"\nPrompt: {repr(prompt)}")

# First generation
out1 = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=1))
token1 = out1[0].outputs[0].token_ids[0]
print(f"Token 1: {token1}")

# Now manually continue from token1
# This simulates what the decode loop should do
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('gpt2')

# Build the full sequence
full_prompt = prompt + tokenizer.decode([token1])
print(f"Full prompt after token 1: {repr(full_prompt)}")

# Generate next token
out2 = llm.generate([full_prompt], SamplingParams(temperature=0.0, max_tokens=1))
token2 = out2[0].outputs[0].token_ids[0]
print(f"Token 2 (from full prompt): {token2}")

# The issue: when we generate from the full prompt, do we get the right token?
expected_token2 = 314  # ' I' according to HF
print(f"\nExpected token 2: {expected_token2}")
print(f"Got token 2: {token2}")
print(f"Match: {token2 == expected_token2}")