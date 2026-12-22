#!/usr/bin/env python3
"""Trace decode phase step-by-step to find where it breaks."""
import torch
from vllm import LLM, SamplingParams

# Load model
print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

# Hook into the model runner to trace decode steps
worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Store intermediate states
decode_trace = []

original_execute_model = model_runner.execute_model

def traced_execute_model(model_input, kv_caches, *args, **kwargs):
    """Trace what happens during execute_model."""
    result = original_execute_model(model_input, kv_caches, *args, **kwargs)
    
    # Log the input tokens and output
    if hasattr(model_input, 'input_tokens'):
        input_tokens = model_input.input_tokens.tolist()
    else:
        input_tokens = None
    
    # Get the sampled token from result
    if result and len(result) > 0:
        sampler_output = result[0]
        if hasattr(sampler_output, 'sampled_token_ids'):
            sampled_tokens = sampler_output.sampled_token_ids.tolist()
        else:
            sampled_tokens = None
    else:
        sampled_tokens = None
    
    decode_trace.append({
        'input_tokens': input_tokens,
        'sampled_tokens': sampled_tokens,
        'is_prefill': model_input.attn_metadata.prefill_metadata is not None if model_input.attn_metadata else True
    })
    
    return result

model_runner.execute_model = traced_execute_model

# Generate and trace
print("\n=== Tracing decode steps ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=5))
print(f"Final output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

print("\n=== Decode trace ===")
for i, step in enumerate(decode_trace):
    print(f"\nStep {i}:")
    print(f"  Phase: {'prefill' if step['is_prefill'] else 'decode'}")
    print(f"  Input tokens: {step['input_tokens']}")
    print(f"  Sampled tokens: {step['sampled_tokens']}")

# Restore original
model_runner.execute_model = original_execute_model