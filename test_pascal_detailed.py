#!/usr/bin/env python
"""Test vLLM with detailed error tracing."""
import torch_compat_shims
import traceback

from vllm import LLM, SamplingParams

print('Testing vLLM with detailed error tracing...')

try:
    llm = LLM(
        model='gpt2',
        max_model_len=32,
        dtype='float16',
        enforce_eager=True,
        disable_log_stats=True,
        gpu_memory_utilization=0.5,
    )
    print('✓ LLM initialized successfully!')
    
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=10)
    
    print('\nGenerating...')
    outputs = llm.generate(['Hello, world!'], sampling_params)
    print(f'✓ Generated {len(outputs)} output(s)')
    print(f'Output: {outputs[0].outputs[0].text[:100]}')
    
except Exception as e:
    print(f'\n✗ Error: {type(e).__name__}')
    print(f'Message: {str(e)}')
    print('\nFull traceback:')
    traceback.print_exc()