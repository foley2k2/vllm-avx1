#!/usr/bin/env python3
"""
Phase 5 Benchmark: Qwen3.5-9B-MTP-GPTQ-Int4 with concurrency 4, 120k context
"""

import torch
from vllm import LLM, SamplingParams
import time

# Model configuration
MODEL_PATH = "InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128"
CONCURRENCY = 4
MAX_CONTEXT = 120000  # 120k total context
MAX_TOKENS_PER_STREAM = 30000  # 30k per stream

# Sampling parameters
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=MAX_TOKENS_PER_STREAM,
)

# Initialize LLM with Qwen3.5 support (without speculative decoding for now)
print("Initializing Qwen3.5-9B-GPTQ-Int4 model...")
llm = LLM(
    model=MODEL_PATH,
    dtype=torch.float16,
    gpu_memory_utilization=0.90,
    max_model_len=MAX_CONTEXT,
    disable_async_output_proc=True,
    enforce_eager=False,  # Use CUDA graphs for better performance
)

print(f"Model initialized. Max context: {MAX_CONTEXT}")
print(f"Concurrency: {CONCURRENCY}")

# Prepare test prompts
test_prompts = [
    "Explain the theory of relativity in detail.",
    "Write a comprehensive essay about climate change.",
    "Describe the history of artificial intelligence.",
    "Analyze the impact of quantum computing on cryptography.",
] * CONCURRENCY  # Repeat to fill concurrency slots

print(f"\nStarting benchmark with {len(test_prompts)} prompts...")
start_time = time.time()

# Generate outputs
outputs = llm.generate(test_prompts, sampling_params)

end_time = time.time()
elapsed_time = end_time - start_time

# Calculate metrics
total_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
tokens_per_second = total_tokens / elapsed_time

print("\n" + "="*60)
print("BENCHMARK RESULTS")
print("="*60)
print(f"Total prompts: {len(test_prompts)}")
print(f"Total tokens generated: {total_tokens}")
print(f"Elapsed time: {elapsed_time:.2f} seconds")
print(f"Tokens per second (aggregate): {tokens_per_second:.2f}")
print(f"Tokens per second (per stream): {tokens_per_second / CONCURRENCY:.2f}")
print("="*60)

# Print sample outputs
print("\nSample outputs:")
for i, output in enumerate(outputs[:4]):  # Show first 4
    text = output.outputs[0].text[:200] + "..." if len(output.outputs[0].text) > 200 else output.outputs[0].text
    print(f"\n[{i}] {text}")

print("\nBenchmark complete!")