#!/usr/bin/env python3
"""Trace when output tensor gets corrupted."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook FlashAttentionImpl.forward to trace output tensor
from vllm.attention.backends.flash_attn import FlashAttentionImpl
original_fa_forward = FlashAttentionImpl.forward

call_count = [0]

def traced_fa_forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None):
    call_count[0] += 1
    
    print(f"\n{'='*60}")
    print(f"FlashAttentionBackend.forward #{call_count[0]}")
    print(f"{'='*60}")
    
    # Check output at entry
    if output is not None:
        print(f"\nOutput at entry:")
        print(f"  shape: {output.shape}")
        print(f"  mean: {output.float().mean().item():.6f}")
        print(f"  std: {output.float().std().item():.6f}")
    
    # Check if this is prefill or decode
    is_prefill = attn_metadata.prefill_metadata is not None
    print(f"\nPhase: {'PREFILL' if is_prefill else 'DECODE'}")
    
    # Call original
    result = original_fa_forward(self, layer, query, key, value, kv_cache, 
                                attn_metadata, output=output)
    
    # Check output at exit
    if output is not None:
        print(f"\nOutput at exit:")
        print(f"  shape: {output.shape}")
        print(f"  mean: {output.float().mean().item():.6f}")
        print(f"  std: {output.float().std().item():.6f}")
    
    print(f"\nReturn value:")
    print(f"  shape: {result.shape}")
    print(f"  mean: {result.float().mean().item():.6f}")
    print(f"  std: {result.float().std().item():.6f}")
    
    return result

FlashAttentionImpl.forward = traced_fa_forward

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

FlashAttentionImpl.forward = original_fa_forward