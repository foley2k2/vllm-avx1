#!/usr/bin/env python3
"""Debug multi-token generation issue - trace attention output."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook FlashAttentionImpl.forward to trace attention output
from vllm.attention.backends.flash_attn import FlashAttentionImpl
original_fa_forward = FlashAttentionImpl.forward

call_count = [0]

def traced_fa_forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None):
    call_count[0] += 1
    
    is_prefill = attn_metadata.prefill_metadata is not None
    
    print(f"\n{'='*60}")
    print(f"FlashAttentionImpl.forward #{call_count[0]} - {'PREFILL' if is_prefill else 'DECODE'}")
    print(f"{'='*60}")
    
    # Call original
    result = original_fa_forward(self, layer, query, key, value, kv_cache, 
                                attn_metadata, output=output)
    
    # Check output stats
    if not is_prefill:
        print(f"\nDecode attention output:")
        print(f"  shape: {result.shape}")
        print(f"  mean: {result.float().mean().item():.6f}")
        print(f"  std: {result.float().std().item():.6f}")
        print(f"  min: {result.float().min().item():.6f}")
        print(f"  max: {result.float().max().item():.6f}")
        
        # Check if output is reasonable (should be similar to prefill)
        if result.float().std().item() > 10.0:
            print(f"  ⚠️ WARNING: Output std too high! Expected ~0.2-0.5")
    
    return result

FlashAttentionImpl.forward = traced_fa_forward

print("\n=== Generating 3 tokens ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=3))
tokens = out[0].outputs[0].token_ids
print(f"\nFinal tokens: {tokens}")
print(f"Expected (from HF): [11, 314, 1101]")

FlashAttentionImpl.forward = original_fa_forward