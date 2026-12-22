#!/usr/bin/env python3
"""Compare vLLM logits vs HF transformers logits for gpt2 on Pascal."""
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

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner
model = model_runner.model

# Run the full model forward with proper inputs
input_ids = torch.tensor([[464, 7558]], device='cuda')
positions = torch.arange(2, device='cuda')

with torch.no_grad():
    # Use the model's own forward to get logits
    logits = model(input_ids, positions)
    print(f'Logits shape: {logits.shape}')
    print(f'Logits nan: {logits.isnan().any().item()}')
    print(f'Logits inf: {logits.isinf().any().item()}')
    topk = logits[0, -1].topk(5)
    print(f'Logits[0,-1] top-5 values: {topk.values.tolist()}')
    print(f'Logits[0,-1] top-5 indices: {topk.indices.tolist()}')

# Compare with HF transformers
from transformers import AutoModelForCausalLM
hf_model = AutoModelForCausalLM.from_pretrained('gpt2', torch_dtype=torch.float16, device='cuda')
with torch.no_grad():
    hf_logits = hf_model(input_ids).logits
topk_hf = hf_logits[0, -1].topk(5)
print(f'\nHF logits[0,-1] top-5 values: {topk_hf.values.tolist()}')
print(f'HF logits[0,-1] top-5 indices: {topk_hf.indices.tolist()}')

# Compare
diff = (logits.float() - hf_logits.float()).abs().max().item()
print(f'\nMax diff vLLM vs HF logits: {diff:.6f}')
print(f'Argmax match: {logits[0,-1].argmax().item() == hf_logits[0,-1].argmax().item()}')