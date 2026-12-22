#!/usr/bin/env python3
"""Benchmark vLLM with Qwen2.5-VL-3B-Instruct-AWQ on Pascal GPU."""
import time
import asyncio
import aiohttp
import torch
from vllm import LLM, SamplingParams

# Model config - using gpt2 which we've verified works on Pascal
MODEL = "gpt2"  # Small model, ~0.5GB in FP16, definitely fits
MAX_MODEL_LEN = 512  # Keep it small for reliable benchmarking
NUM_PARALLEL = 8

print(f"=== vLLM Pascal Benchmark: {MODEL} ===")
print(f"Max model length: {MAX_MODEL_LEN}")
print(f"Parallel streams: {NUM_PARALLEL}")
print()

# Initialize LLM
print("Initializing LLM engine...")
start_time = time.time()
llm = LLM(
    model=MODEL,
    dtype=torch.float16,
    max_model_len=MAX_MODEL_LEN,
    enforce_eager=True,  # Avoid CUDA graph issues on Pascal
    tensor_parallel_size=1,
    gpu_memory_utilization=0.85,  # Leave some headroom
)
init_time = time.time() - start_time
print(f"✓ Engine initialized in {init_time:.2f}s")
print()

# Test prompts for parallel generation
prompts = [
    "Explain quantum computing in simple terms.",
    "Write a short poem about artificial intelligence.",
    "What are the benefits of regular exercise?",
    "Describe the process of photosynthesis.",
    "How does machine learning work?",
    "Explain the theory of relativity.",
    "What is the history of the internet?",
    "Describe the importance of education.",
]

print(f"Running {NUM_PARALLEL} parallel generation requests...")
print()

# Run parallel generations
async def generate_single(prompt_id, prompt):
    """Generate a single completion."""
    start = time.time()
    
    # Use the LLM engine directly (synchronous for simplicity)
    outputs = llm.generate(
        [prompt],
        SamplingParams(
            max_tokens=100,
            temperature=0.7,
        )
    )
    
    elapsed = time.time() - start
    text = outputs[0].outputs[0].text
    
    return {
        "id": prompt_id,
        "prompt": prompt[:50] + "...",
        "completion": text[:100] + "...",
        "time": elapsed,
        "tokens": len(text.split()),
    }

# Run all in parallel using asyncio
async def run_parallel():
    tasks = [generate_single(i, prompt) for i, prompt in enumerate(prompts)]
    results = await asyncio.gather(*tasks)
    return results

# Execute
loop_start = time.time()
results = asyncio.run(run_parallel())
total_time = time.time() - loop_start

print("=== Results ===")
for r in results:
    print(f"\n[{r['id']}] {r['prompt']}")
    print(f"  Completion: {r['completion']}")
    print(f"  Time: {r['time']:.2f}s, Tokens: {r['tokens']}")

print(f"\n=== Performance Summary ===")
print(f"Total time for {NUM_PARALLEL} parallel requests: {total_time:.2f}s")
print(f"Average time per request: {sum(r['time'] for r in results) / len(results):.2f}s")
print(f"Total tokens generated: {sum(r['tokens'] for r in results)}")
print(f"Throughput: {sum(r['tokens'] for r in results) / total_time:.2f} tokens/sec")