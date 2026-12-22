#!/usr/bin/env python3
"""Check KV cache AFTER generation completes."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

# NOW check the KV cache after generation
print("\n=== KV Cache AFTER Generation ===")
kv_cache = model_runner.kv_caches[0]  # Layer 0

k_cache = kv_cache[0]
v_cache = kv_cache[1]

for slot in range(3):
    k_slot = k_cache[0, slot]
    v_slot = v_cache[0, slot]
    
    print(f"\nBlock 0, Slot {slot}:")
    print(f"  K mean: {k_slot.float().mean().item():.6f}")
    print(f"  K std: {k_slot.float().std().item():.6f}")
    print(f"  V mean: {v_slot.float().mean().item():.6f}")
    print(f"  V std: {v_slot.float().std().item():.6f}")
    print(f"  Non-zero? K: {(k_slot != 0).any().item()}, V: {(v_slot != 0).any().item()}")