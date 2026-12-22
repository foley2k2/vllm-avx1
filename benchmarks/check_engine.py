#!/usr/bin/env python3
"""Check if vLLM engine preprocessing is corrupting inputs."""
import torch
from vllm import LLM, SamplingParams

# Load model
print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=64, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

# Test with a simple prompt
prompt = "Hello"
print(f"\nPrompt: {repr(prompt)}")

# Generate
out = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=5))
print(f"Output: {repr(out[0].outputs[0].text)}")
print(f"Token IDs: {out[0].outputs[0].token_ids}")

# Now check what tokens the tokenizer produces
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('gpt2')
input_ids = tokenizer.encode(prompt)
print(f"\nTokenized input IDs: {input_ids}")
print(f"Expected first token after 'Hello': should be 198 (newline)")

# The issue might be in how vLLM's engine handles the prompt
# Let's check if there's any preprocessing or special token handling