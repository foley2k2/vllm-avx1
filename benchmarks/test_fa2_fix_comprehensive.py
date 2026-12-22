#!/usr/bin/env python3
"""Comprehensive test of FA2 decode with the fix applied."""
import torch
from vllm import LLM, SamplingParams

print('=== COMPREHENSIVE FA2 DECODE TEST ===')
print('Testing with FA2 kernel (PyTorch fallback disabled)')
print()

llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

# Test multiple prompts
test_prompts = [
    ('Hello', [11, 314, 1101, 7926, 11]),
    ('The capital of France is', [262, 3139, 286, 262, 4141]),
    ('Once upon a time', [11, 262, 995, 373, 257]),
]

all_pass = True
for prompt, expected in test_prompts:
    out = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=5))
    tokens = list(out[0].outputs[0].token_ids)
    match = tokens == expected
    all_pass = all_pass and match
    status = '✓ PASS' if match else '✗ FAIL'
    print(f'{status}: {prompt!r}')
    print(f'  vLLM: {tokens}')
    print(f'  HF:   {expected}')

print()
if all_pass:
    print('🎉 ALL TESTS PASS - FA2 decode is FIXED on Pascal sm_61!')
else:
    print('❌ Some tests failed')