#!/usr/bin/env python
"""Test vLLM with properly built C++ extensions on Pascal GPU."""
import torch_compat_shims
import mslk_stub  # register mslk stub before xformers imports it

from vllm import LLM, SamplingParams

print('Testing vLLM with properly built C++ extensions...')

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
    print(f'✗ Error: {type(e).__name__}')
    print(f'Message: {str(e)[:300]}')