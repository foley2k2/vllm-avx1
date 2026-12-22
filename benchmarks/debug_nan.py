#!/usr/bin/env python3
"""Debug: check for NaN/Inf in vLLM model forward pass on Pascal."""
import torch
from vllm import LLM, SamplingParams

llm = LLM(
    model='gpt2',
    dtype=torch.float16,
    gpu_memory_utilization=0.3,
    max_model_len=64,
    enforce_eager=True,
    disable_log_stats=True,
)

# Get the model and check for NaN after a forward pass
model_runner = llm.llm_engine.model_executor.driver_worker.model_runner
model = model_runner.model

# Run one forward pass manually through layers
input_ids = torch.tensor([[464, 7558]], device='cuda')  # 'Hello' in gpt2
positions = torch.tensor([0, 1], device='cuda')

with torch.no_grad():
    hidden = model.model.embed_tokens(input_ids)
    print(f'After embed: nan={hidden.isnan().any().item()}, inf={hidden.isinf().any().item()}')
    
    for i, layer in enumerate(model.model.layers):
        # GPT2 layers take (hidden_states,) and return just hidden_states
        hidden = layer(hidden, positions)
        if hasattr(hidden, 'isnan'):
            has_nan = hidden.isnan().any().item()
            has_inf = hidden.isinf().any().item()
        else:
            # Some layers return (hidden, residual) tuple
            h, r = hidden
            has_nan = h.isnan().any().item() or r.isnan().any().item()
            has_inf = h.isinf().any().item() or r.isinf().any().item()
            hidden = h
        if has_nan or has_inf:
            print(f'NaN/Inf detected at layer {i}!')
            break
    else:
        print(f'After all layers: nan={hidden.isnan().any().item()}, inf={hidden.isinf().any().item()}')
        print(f'Hidden stats: min={hidden.min().item():.4f}, max={hidden.max().item():.4f}, mean={hidden.mean().item():.6f}')