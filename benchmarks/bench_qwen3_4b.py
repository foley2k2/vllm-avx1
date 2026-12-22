#!/usr/bin/env python3
"""Benchmark Qwen3-4B fp16 with CUDA graphs on Pascal sm_61."""
import torch
import time
from vllm import LLM, SamplingParams

print("Benchmarking: Qwen/Qwen3-4B (fp16 + CUDA graphs)")
print("head_dim=128, 36 layers, 8.04 GB weights")
print()

llm = LLM(
    model="Qwen/Qwen3-4B",
    dtype=torch.float16,
    gpu_memory_utilization=0.90,
    max_model_len=2048,
    disable_log_stats=True,
)

sampling = SamplingParams(temperature=0.0, max_tokens=128)

# Warmup + graph capture
print("Warming up (CUDA graph capture)...")
llm.generate(["Hello"], sampling)

prompts = [
    "Write a short poem about the ocean.",
    "Explain how photosynthesis works in 3 sentences.",
    "What are the main differences between Python and Rust?",
]

t0 = time.perf_counter()
outputs = llm.generate(prompts, sampling)
t1 = time.perf_counter()

total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
elapsed = t1 - t0
tps = total_tokens / elapsed
print(f"\n  Tokens: {total_tokens}, Time: {elapsed:.3f}s")
print(f"  Throughput: {tps:.1f} tok/s")
status = "PASS >40" if tps > 40 else "FAIL <40"
print(f"  Status: [{status}]")
print(f"\n  Sample output: {outputs[0].outputs[0].text[:200]}")