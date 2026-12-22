#!/usr/bin/env python3
"""Check attention output and downstream operations."""
import torch
from vllm import LLM, SamplingParams
from transformers import AutoModelForCausalLM

# Load both models
print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=64, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)
worker = llm.llm_engine.model_executor.driver_worker
vllm_model = worker.model_runner.model

print("Loading HF...")
hf_model = AutoModelForCausalLM.from_pretrained('gpt2', dtype=torch.float16).to('cuda')

# Get the same input for both
input_ids = torch.tensor([[464]], device='cuda')
positions = torch.tensor([0], device='cuda')

vllm_hidden = vllm_model.transformer.wte(input_ids) + vllm_model.transformer.wpe(positions)
hf_hidden = hf_model.transformer.wte(input_ids) + hf_model.transformer.wpe(positions)

# Run through all 12 layers and compare intermediate outputs
print("\n=== Layer-by-layer comparison ===")
for layer_idx in range(12):
    vllm_ln1 = vllm_model.transformer.h[layer_idx].ln_1(vllm_hidden)
    hf_ln1 = hf_model.transformer.h[layer_idx].ln_1(hf_hidden)
    
    # QKV
    vllm_qkv, _ = vllm_model.transformer.h[layer_idx].attn.c_attn(vllm_ln1)
    hf_qkv = hf_model.transformer.h[layer_idx].attn.c_attn(hf_ln1)
    
    qkv_diff = (vllm_qkv - hf_qkv).abs().max().item()
    
    # Split and reshape for attention
    vllm_q, vllm_k, vllm_v = vllm_qkv.chunk(3, dim=-1)
    hf_q, hf_k, hf_v = hf_qkv.chunk(3, dim=-1)
    
    vllm_q_attn = vllm_q.view(1, 12, 64)
    vllm_k_attn = vllm_k.view(1, 12, 64)
    vllm_v_attn = vllm_v.view(1, 12, 64)
    
    hf_q_attn = hf_q.view(1, 12, 64)
    hf_k_attn = hf_k.view(1, 12, 64)
    hf_v_attn = hf_v.view(1, 12, 64)
    
    # Attention using FA2 (vLLM) vs manual (HF reference)
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device='cuda')
    
    vllm_attn_out = flash_attn_varlen_func(
        q=vllm_q_attn, k=vllm_k_attn, v=vllm_v_attn,
        cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
        max_seqlen_q=1, max_seqlen_k=1, causal=True
    )
    
    # Manual attention for HF reference
    scale = 1.0 / (64 ** 0.5)
    hf_scores = torch.matmul(hf_q_attn.transpose(1,2), hf_k_attn.transpose(1,2).transpose(-2,-1)) * scale
    hf_attn_weights = torch.softmax(hf_scores, dim=-1)
    hf_attn_out = torch.matmul(hf_attn_weights, hf_v_attn.transpose(1,2)).transpose(1,2)
    
    attn_diff = (vllm_attn_out - hf_attn_out).abs().max().item()
    
    # Output projection
    vllm_attn_reshaped = vllm_attn_out.view(1, 768)
    hf_attn_reshaped = hf_attn_out.view(1, 768)
    
    vllm_proj, _ = vllm_model.transformer.h[layer_idx].attn.c_proj(vllm_attn_reshaped)
    hf_proj = hf_model.transformer.h[layer_idx].attn.c_proj(hf_attn_reshaped)
    
    proj_diff = (vllm_proj - hf_proj).abs().max().item()
    
    # Residual
    vllm_after_attn = vllm_proj + vllm_hidden
    hf_after_attn = hf_proj + hf_hidden
    
    residual_diff = (vllm_after_attn - hf_after_attn).abs().max().item()
    
    print(f"Layer {layer_idx}: QKV={qkv_diff:.2e}, Attn={attn_diff:.2e}, Proj={proj_diff:.2e}, Residual={residual_diff:.2e}")
    
    # Update hidden for next layer (use HF's as reference)
    vllm_hidden = vllm_after_attn
    hf_hidden = hf_after_attn

print("\n=== Final comparison ===")
with torch.no_grad():
    hf_logits = hf_model(input_ids).logits[0, 0]

out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=1))
vllm_token = out[0].outputs[0].token_ids[0]

print(f"HF top-5: {hf_logits.topk(5).indices.tolist()}")
print(f"vLLM token: {vllm_token}")