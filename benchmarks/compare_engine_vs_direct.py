#!/usr/bin/env python3
"""Compare vLLM engine output vs direct model forward."""
import torch
from vllm import LLM, SamplingParams

# Load model
print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

# Test with "Hello"
prompt = "Hello"
print(f"\nPrompt: {repr(prompt)}")

# Generate via engine
out_engine = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=5))
print(f"Engine output: {repr(out_engine[0].outputs[0].text)}")
print(f"Engine tokens: {out_engine[0].outputs[0].token_ids}")

# Now try direct model forward
worker = llm.llm_engine.model_executor.driver_worker
model = worker.model_runner.model

from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('gpt2')
input_ids = tokenizer.encode(prompt, return_tensors='pt').to('cuda')

print(f"\nInput IDs: {input_ids}")

with torch.no_grad():
    outputs = model.generate(input_ids, max_new_tokens=5, temperature=0.0, do_sample=False)

generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"Direct forward output: {repr(generated_text)}")
print(f"Direct forward tokens: {outputs[0].tolist()}")

# Compare first generated token
engine_first_token = out_engine[0].outputs[0].token_ids[0]
direct_first_token = outputs[0, len(input_ids[0])].item()

print(f"\nEngine first token: {engine_first_token}")
print(f"Direct first token: {direct_first_token}")
print(f"Match: {engine_first_token == direct_first_token}")