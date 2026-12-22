#!/usr/bin/env python3
"""Check attention layer parameters."""
import torch
from vllm import LLM

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

attn_layer = model_runner.model.transformer.h[0].attn.attn

print(f"\nAttention layer parameters:")
print(f"  num_heads: {attn_layer.num_heads}")
print(f"  head_size: {attn_layer.head_size}")
print(f"  num_kv_heads: {attn_layer.num_kv_heads}")
print(f"  use_output: {attn_layer.use_output}")
print(f"  use_direct_call: {attn_layer.use_direct_call}")

# Check what hidden_size would be
hidden_size = attn_layer.num_heads * attn_layer.head_size
print(f"  hidden_size (num_heads * head_size): {hidden_size}")