#!/usr/bin/env python3
"""Check if the issue is in FA2 decode specifically."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

# Test: generate one token at a time by manually building prompts
print("\n=== Manual step-by-step generation ===")

prompts = ["Hello"]
generated_tokens = []

for step in range(3):
    current_prompt = prompts[0] + "".join([chr(t) if t > 0 else "" for t in generated_tokens])
    
    # Actually, let's use the tokenizer properly
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('gpt2')
    
    if step == 0:
        full_prompt = "Hello"
    else:
        # Decode all tokens so far
        full_text = tokenizer.decode([15496] + generated_tokens)
        full_prompt = full_text
    
    print(f"\nStep {step}: prompt = {repr(full_prompt)}")
    
    out = llm.generate([full_prompt], SamplingParams(temperature=0.0, max_tokens=1))
    next_token = out[0].outputs[0].token_ids[0]
    generated_tokens.append(next_token)
    
    print(f"  Generated token: {next_token}")
    print(f"  Decoded: {repr(tokenizer.decode([next_token]))}")

print(f"\nFinal tokens: {generated_tokens}")
print(f"Expected (from HF): [11, 314, 1101]")