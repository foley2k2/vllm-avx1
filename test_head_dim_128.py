#!/usr/bin/env python3
"""Test FA2 with head_dim=128 on Pascal to verify shared memory fix."""

import torch
import sys
sys.path.insert(0, '/home/jarvis/vllm-avx1')

# Import vLLM's flash attention
from vllm.vllm_flash_attn import flash_attn_varlen_func

print("=== Testing FA2 head_dim=128 on Pascal (sm_61) ===\n")

# Test configuration that previously failed
batch_size = 1
seqlen = 10
nheads = 16
headdim = 128
dtype = torch.float16

print(f"Configuration: batch={batch_size}, seqlen={seqlen}, nheads={nheads}, headdim={headdim}")
print(f"Dtype: {dtype}\n")

# Create test tensors
q = torch.randn(batch_size * seqlen, nheads, headdim, dtype=dtype, device='cuda')
k = torch.randn(batch_size * seqlen, nheads, headdim, dtype=dtype, device='cuda')
v = torch.randn(batch_size * seqlen, nheads, headdim, dtype=dtype, device='cuda')

cu_seqlens_q = torch.tensor([0, seqlen], dtype=torch.int32, device='cuda')
cu_seqlens_k = torch.tensor([0, seqlen], dtype=torch.int32, device='cuda')

print("Attempting flash_attn_varlen_func with head_dim=128...")

try:
    out = flash_attn_varlen_func(
        q=q, k=k, v=v,
        cu_seqlens_q=cu_seqlens_q, 
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=seqlen,
        max_seqlen_k=seqlen,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False
    )
    
    print(f"✓ SUCCESS! Output shape: {out.shape}")
    print(f"✓ Output dtype: {out.dtype}")
    print(f"✓ Output device: {out.device}")
    print("\n=== head_dim=128 WORKS on Pascal! ===")
    
except Exception as e:
    print(f"✗ FAILED: {e}")
    print("\n=== head_dim=128 still broken ===")
    sys.exit(1)