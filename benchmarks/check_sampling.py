#!/usr/bin/env python3
"""Check if the issue is in sampling or logits processing."""
import torch
from vllm import LLM, SamplingParams

# Load model
print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

# Test with greedy sampling (temperature=0)
prompt = "Hello"
print(f"\nPrompt: {repr(prompt)}")

# Generate 5 tokens
out = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=5))
tokens = out[0].outputs[0].token_ids
print(f"Generated tokens: {tokens}")
print(f"Generated text: {repr(out[0].outputs[0].text)}")

# Decode each token individually to see what's happening
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('gpt2')

for i, token_id in enumerate(tokens):
    decoded = tokenizer.decode([token_id])
    print(f"Token {i}: {token_id} -> {repr(decoded)}")

# The issue: tokens 11, 0, 0, 0, 0
# Token 11 is ',' (comma)
# Token 0 is '<|endoftext|>' or padding?
# Let's check what token 0 is
print(f"\nToken 0 decodes to: {repr(tokenizer.decode([0]))}")
print(f"Token 11 decodes to: {repr(tokenizer.decode([11]))}")