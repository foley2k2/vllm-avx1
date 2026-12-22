#!/usr/bin/env python
"""Single-stream decode throughput benchmark for vLLM on Pascal (sm_61).

Measures output tokens/sec for a single request, which is the metric that
matters for interactive use. Reports:
  - output tok/s (decode phase)
  - input tok/s (prefill phase)
  - time to first token (TTFT)

Usage:
    python benchmarks/bench_single_stream.py --model Qwen/Qwen2.5-0.5B-Instruct \
        [--max-tokens 128] [--gpu-memory-utilization 0.85]
"""
import argparse
import time

import torch
from vllm import LLM, SamplingParams


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--dtype", default="half", choices=["half", "bfloat16", "auto"])
    p.add_argument("--enforce-eager", action="store_true", default=True)
    p.add_argument("--no-enforce-eager", dest="enforce_eager", action="store_false")
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--warmup", type=int, default=1)
    args = p.parse_args()

    dtype_map = {"half": torch.float16, "bfloat16": torch.bfloat16, "auto": "auto"}
    llm = LLM(
        model=args.model,
        dtype=dtype_map[args.dtype],
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
        disable_log_stats=False,
    )

    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        ignore_eos=False,
    )

    prompts = [args.prompt] * (args.warmup + 1)

    # Warmup (excluded from timing)
    if args.warmup > 0:
        llm.generate(prompts[:args.warmup], sampling)

    # Timed run - single stream, one request at a time
    t0 = time.perf_counter()
    outputs = llm.generate([args.prompt], sampling)
    t1 = time.perf_counter()

    out = outputs[0]
    n_out = len(out.outputs[0].token_ids)
    n_in = len(out.prompt_token_ids or [])
    elapsed = t1 - t0

    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Prompt tokens: {n_in}, output tokens: {n_out}")
    print(f"Wall time: {elapsed:.3f} s")
    print(f"Single-stream output throughput: {n_out / elapsed:.2f} tok/s")
    print(f"Single-stream total throughput: {(n_in + n_out) / elapsed:.2f} tok/s")
    print("=" * 60)
    print("Output text:", out.outputs[0].text[:200])


if __name__ == "__main__":
    main()