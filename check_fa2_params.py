#!/usr/bin/env python3
"""Check FA2 parameter differences between head_dim=64 and 128."""
import torch

print("=== FA2 Parameter Analysis ===\n")

# Test both configurations
configs = [
    (12, 64, "head_dim=64"),
    (16, 128, "head_dim=128"),
]

for nheads, headdim, desc in configs:
    print(f"\n{desc}:")
    
    batch, seqlen = 1, 10
    q = torch.randn(batch, seqlen, nheads, headdim, device='cuda', dtype=torch.float16)
    k = torch.randn(batch, seqlen, nheads, headdim, device='cuda', dtype=torch.float16)
    v = torch.randn(batch, seqlen, nheads, headdim, device='cuda', dtype=torch.float16)
    
    q_flat = q.view(seqlen, nheads, headdim)
    k_flat = k.view(seqlen, nheads, headdim)
    v_flat = v.view(seqlen, nheads, headdim)
    
    cu_seqlens = torch.tensor([0, seqlen], device='cuda', dtype=torch.int32)
    
    print(f"  q shape: {q_flat.shape}, dtype: {q_flat.dtype}")
    print(f"  k shape: {k_flat.shape}, dtype: {k_flat.dtype}")
    print(f"  v shape: {v_flat.shape}, dtype: {v_flat.dtype}")
    print(f"  cu_seqlens: {cu_seqlens}, dtype: {cu_seqlens.dtype}")
    print(f"  max_seqlen: {seqlen}")
    
    # Check tensor properties
    print(f"  q contiguous: {q_flat.is_contiguous()}")
    print(f"  k contiguous: {k_flat.is_contiguous()}")
    print(f"  v contiguous: {v_flat.is_contiguous()}")
    print(f"  q stride: {q_flat.stride()}")
    print(f"  k stride: {k_flat.stride()}")
    print(f"  v stride: {v_flat.stride()}")

print("\n=== Analysis Complete ===")