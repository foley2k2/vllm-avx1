#!/usr/bin/env python3
"""Compare vLLM vs HF transformers layer-by-layer for GPT2 'Hello' prompt."""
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

# Prepare inputs
input_ids = torch.tensor([[464]], device='cuda')  # 'Hello'
positions = torch.tensor([0], device='cuda')

print("\n=== Step-by-step comparison ===\n")

# 1. Embeddings
vllm_emb = vllm_model.transformer.wte(input_ids)
hf_emb = hf_model.transformer.wte(input_ids)
print(f"1. Token embedding match: {torch.allclose(vllm_emb, hf_emb)}")

vllm_pos = vllm_model.transformer.wpe(positions)
hf_pos = hf_model.transformer.wpe(positions)
print(f"2. Position embedding match: {torch.allclose(vllm_pos, hf_pos)}")

vllm_hidden = vllm_emb + vllm_pos
hf_hidden = hf_emb + hf_pos
print(f"3. Combined hidden match: {torch.allclose(vllm_hidden, hf_hidden)}")

# 4. LayerNorm (layer 0)
vllm_ln1 = vllm_model.transformer.h[0].ln_1(vllm_hidden)
hf_ln1 = hf_model.transformer.h[0].ln_1(hf_hidden)
print(f"4. LayerNorm match: {torch.allclose(vllm_ln1, hf_ln1)}")

# 5. QKV projection
vllm_qkv, _ = vllm_model.transformer.h[0].attn.c_attn(vllm_ln1)
hf_qkv = hf_model.transformer.h[0].attn.c_attn(hf_ln1)
print(f"5. QKV projection match: {torch.allclose(vllm_qkv, hf_qkv)}")

# 6. Split QKV and reshape for attention
vllm_q, vllm_k, vllm_v = vllm_qkv.chunk(3, dim=-1)
hf_q, hf_k, hf_v = hf_qkv.chunk(3, dim=-1)

vllm_q_attn = vllm_q.view(1, 12, 64)
vllm_k_attn = vllm_k.view(1, 12, 64)
vllm_v_attn = vllm_v.view(1, 12, 64)

hf_q_attn = hf_q.view(1, 12, 64)
hf_k_attn = hf_k.view(1, 12, 64)
hf_v_attn = hf_v.view(1, 12, 64)

print(f"6. Q reshape match: {torch.allclose(vllm_q_attn, hf_q_attn)}")
print(f"7. K reshape match: {torch.allclose(vllm_k_attn, hf_k_attn)}")
print(f"8. V reshape match: {torch.allclose(vllm_v_attn, hf_v_attn)}")

# 7. Attention computation using FA2
from vllm.vllm_flash_attn import flash_attn_varlen_func
cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device='cuda')

vllm_attn_out = flash_attn_varlen_func(
    q=vllm_q_attn, k=vllm_k_attn, v=vllm_v_attn,
    cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
    max_seqlen_q=1, max_seqlen_k=1, causal=True
)

# HF attention (manual for comparison)
scale = 1.0 / (64 ** 0.5)
hf_scores = torch.matmul(hf_q_attn.transpose(1,2), hf_k_attn.transpose(1,2).transpose(-2,-1)) * scale
hf_attn_weights = torch.softmax(hf_scores, dim=-1)
hf_attn_out = torch.matmul(hf_attn_weights, hf_v_attn.transpose(1,2)).transpose(1,2)

print(f"9. Attention output (FA2 vs manual HF): max diff = {(vllm_attn_out - hf_attn_out).abs().max().item():.6f}")

# 8. Output projection
vllm_attn_reshaped = vllm_attn_out.view(1, 768)
hf_attn_reshaped = hf_attn_out.view(1, 768)

vllm_proj, _ = vllm_model.transformer.h[0].attn.c_proj(vllm_attn_reshaped)
hf_proj = hf_model.transformer.h[0].attn.c_proj(hf_attn_reshaped)
print(f"10. Output projection match: {torch.allclose(vllm_proj, hf_proj)}")

# 9. Residual connection
vllm_after_attn = vllm_proj + vllm_hidden
hf_after_attn = hf_proj + hf_hidden
print(f"11. After residual match: {torch.allclose(vllm_after_attn, hf_after_attn)}")

print("\n=== Final logits comparison ===\n")

# Run full forward passes
with torch.no_grad():
    hf_logits = hf_model(input_ids).logits[0, 0]  # [50257]
    
print(f"HF top-5 tokens: {hf_logits.topk(5).indices.tolist()}")
print(f"HF top-5 values: {hf_logits.topk(5).values.tolist()}")

# Get vLLM logits by running through engine
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=1))
print(f"\nvLLM output: {repr(out[0].outputs[0].text)}")
print(f"vLLM token IDs: {out[0].outputs[0].token_ids}")

# The issue: vLLM gives token 11, HF gives token 198
# Both have similar logit ranges (-32 to -33), but different rankings
print(f"\nExpected: token 198 ('\\n')")
print(f"Got: token {out[0].outputs[0].token_ids[0]} ({repr(out[0].outputs[0].text)})")