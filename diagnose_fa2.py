#!/usr/bin/env python3
"""Diagnose why head_dim=128 fails but head_dim=64 works."""
import torch
import sys

print("=== FA2 Scalar MMA Diagnostic ===\n")

# Test various configurations
configs = [
    (12, 64, "GPT2-like"),
    (16, 128, "Qwen-like"),
    (8, 64, "Small heads"),
    (32, 64, "Many small heads"),
]

for nheads, headdim, desc in configs:
    print(f"\nTesting {desc}: nheads={nheads}, headdim={headdim}")
    
    # Create test tensors
    batch, seqlen = 1, 10
    q = torch.randn(batch, seqlen, nheads, headdim, device='cuda', dtype=torch.float16)
    k = torch.randn(batch, seqlen, nheads, headdim, device='cuda', dtype=torch.float16)
    v = torch.randn(batch, seqlen, nheads, headdim, device='cuda', dtype=torch.float16)
    
    # Reshape for varlen interface
    q_flat = q.view(seqlen, nheads, headdim)
    k_flat = k.view(seqlen, nheads, headdim)
    v_flat = v.view(seqlen, nheads, headdim)
    
    cu_seqlens = torch.tensor([0, seqlen], device='cuda', dtype=torch.int32)
    
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func
        result = flash_attn_varlen_func(
            q=q_flat, k=k_flat, v=v_flat,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=seqlen,
            max_seqlen_k=seqlen,
            dropout_p=0.0,
            softmax_scale=None,
            causal=False,
        )
        print(f"  ✓ SUCCESS - output shape: {result.shape}")
    except Exception as e:
        print(f"  ✗ FAILED - {type(e).__name__}: {e}")

print("\n=== Diagnostic Complete ===")