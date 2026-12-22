#!/usr/bin/env python3
"""Test vLLM with float32 to check if fp16 precision is the issue."""
import os
os.environ['VLLM_USE_V1'] = '0'

from vllm import LLM, SamplingParams
import torch

try:
    llm = LLM(
        model='gpt2',
        dtype=torch.float32,
        gpu_memory_utilization=0.5,
        max_model_len=64,
        enforce_eager=True,
        disable_log_stats=True,
        enable_chunked_prefill=False,
    )
    out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=3))
    print(f'FP32 GPT2: {repr(out[0].outputs[0].text)}')
    print(f'Tokens: {out[0].outputs[0].token_ids}')
except Exception as e:
    print(f'FP32 failed: {type(e).__name__}: {str(e)[:200]}')