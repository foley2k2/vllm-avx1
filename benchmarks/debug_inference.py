#!/usr/bin/env python3
"""Debug vLLM inference on Pascal - check if any model produces correct output."""
from vllm import LLM, SamplingParams
import torch

print("Testing gpt2 with async_output_proc disabled...")
llm = LLM(
    model='gpt2',
    dtype=torch.float16,
    gpu_memory_utilization=0.3,
    max_model_len=64,
    enforce_eager=True,
    disable_log_stats=True,
    disable_async_output_proc=True,
)

out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=5, top_p=1.0))
print(f'GPT2 Hello: {repr(out[0].outputs[0].text)}')
print(f'Token IDs: {out[0].outputs[0].token_ids}')

out2 = llm.generate(['Hello world'], SamplingParams(temperature=0.0, max_tokens=5))
print(f'GPT2 Hello world: {repr(out2[0].outputs[0].text)}')