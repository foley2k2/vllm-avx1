#!/usr/bin/env python3
"""Trace context_len in flash_attn.py during decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook the FlashAttentionMetadataBuilder to see context_lens
from vllm.attention.backends.flash_attn import FlashAttentionMetadataBuilder

original_add_seq_group = FlashAttentionMetadataBuilder._add_seq_group

call_count = [0]

def traced_add_seq_group(self, inter_data):
    call_count[0] += 1
    
    print(f"\n=== _add_seq_group #{call_count[0]} ===")
    print(f"seq_ids: {inter_data.seq_ids}")
    print(f"input_tokens lens: {[len(t) for t in inter_data.input_tokens]}")
    print(f"orig_seq_lens: {inter_data.orig_seq_lens}")
    print(f"seq_lens: {inter_data.seq_lens}")
    print(f"query_lens: {inter_data.query_lens}")
    print(f"context_lens: {inter_data.context_lens}")
    
    result = original_add_seq_group(self, inter_data)
    
    print(f"After: self.slot_mapping = {self.slot_mapping}")
    
    return result

FlashAttentionMetadataBuilder._add_seq_group = traced_add_seq_group

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

FlashAttentionMetadataBuilder._add_seq_group = original_add_seq_group