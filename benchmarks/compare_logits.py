#!/usr/bin/env python3
"""Compare vLLM vs HF logits for gpt2 'Hello' prompt."""
import torch
import sys
from vllm import LLM, SamplingParams
from transformers import AutoModelForCausalLM

llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=64, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)
worker = llm.llm_engine.model_executor.driver_worker
model = worker.model_runner.model

input_ids = torch.tensor([[464]], device='cuda')
positions = torch.tensor([[0]], device='cuda')

# HF forward
hf_model = AutoModelForCausalLM.from_pretrained('gpt2', torch_dtype=torch.float16)
hf_model = hf_model.to('cuda')
with torch.no_grad():
    hf_logits = hf_model(input_ids).logits

print('HF logits[0] top-5:', hf_logits[0].topk(5).indices.tolist())
print('HF logits[0] values:', hf_logits[0].topk(5).values.tolist())
print('HF logit for token 11:', hf_logits[0, 11].item())
print('HF logit for token 198:', hf_logits[0, 198].item())
print('HF logit range:', hf_logits[0].min().item(), 'to', hf_logits[0].max().item())

# Now run vLLM and capture logits
import vllm.model_executor.layers.logits_processor as lp_mod
original_forward = lp_mod.LogitsProcessor.forward

def debug_logits_forward(self, lm_head, hidden_states, sampling_metadata=None, embedding_bias=None):
    logits = original_forward(self, lm_head, hidden_states, sampling_metadata, embedding_bias)
    if not hasattr(debug_logits_forward, 'called'):
        debug_logits_forward.called = True
        print('\nvLLM hidden_states[:4]:', hidden_states[0, :4].tolist())
        print('vLLM logits[0] top-5:', logits[0].topk(5).indices.tolist())
        print('vLLM logits[0] values:', logits[0].topk(5).values.tolist())
        print('vLLM logit for token 11:', logits[0, 11].item())
        print('vLLM logit for token 198:', logits[0, 198].item() if logits.shape[1] > 198 else 'N/A')
        print('vLLM logit range:', logits.min().item(), 'to', logits.max().item())
    return logits

lp_mod.LogitsProcessor.forward = debug_logits_forward

out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=1))
print('\nvLLM output:', repr(out[0].outputs[0].text))
sys.stdout.flush()