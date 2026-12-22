#!/usr/bin/env python3
"""Check attention call during prefill vs decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook into attention layer
attn_layer = model_runner.model.transformer.h[0].attn
original_attn_forward = attn_layer.forward

call_count = [0]

def trace_attention(*args, **kwargs):
    call_count[0] += 1
    
    # Check query, key, value shapes
    if 'query' in kwargs:
        q = kwargs['query']
        print(f"\n[ATTN #{call_count[0]}] Query shape: {q.shape}")
    
    if 'key' in kwargs:
        k = kwargs['key']
        print(f"[ATTN #{call_count[0]}] Key shape: {k.shape}")
    
    if 'value' in kwargs:
        v = kwargs['value']
        print(f"[ATTN #{call_count[0]}] Value shape: {v.shape}")
    
    # Check KV cache info if available
    if hasattr(attn_layer, 'kv_cache') and attn_layer.kv_cache is not None:
        kv = attn_layer.kv_cache
        print(f"[ATTN #{call_count[0]}] KV cache shape: {kv.shape}")
    
    result = original_attn_forward(*args, **kwargs)
    
    if isinstance(result, torch.Tensor):
        print(f"[ATTN #{call_count[0]}] Output shape: {result.shape}")
    
    return result

attn_layer.forward = trace_attention

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

attn_layer.forward = original_attn_forward