#!/usr/bin/env python3
"""Test FA2 decode with the fix applied."""
import torch
from vllm import LLM, SamplingParams

print('Testing FA2 decode with fix applied...')
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=5))
tokens = out[0].outputs[0].token_ids
print(f'Tokens: {tokens}')
print(f'Text: {repr(out[0].outputs[0].text)}')

# Expected from HF: [11, 314, 1101, 7926, 11]
expected = [11, 314, 1101, 7926, 11]
print(f'Expected: {expected}')
print(f'Match: {list(tokens) == expected}')