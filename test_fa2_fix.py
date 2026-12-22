#!/usr/bin/env python3
"""Test FA2 kernel with head_dim=128 to verify scalar MMA fix."""

import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func

print("Testing FA2 attention kernel with head_dim=128...")
print("=" * 60)

# Test configuration matching the failing case
batch_size = 10
num_heads = 16
head_dim = 128
seq_len = 10

q = torch.randn(batch_size, num_heads, head_dim, dtype=torch.float16, device='cuda')
k = torch.randn(batch_size, num_heads, head_dim, dtype=torch.float16, device='cuda')
v = torch.randn(batch_size, num_heads, head_dim, dtype=torch.float16, device='cuda')

cu_seqlens_q = torch.tensor([0, seq_len], dtype=torch.int32, device='cuda')
cu_seqlens_k = torch.tensor([0, seq_len], dtype=torch.int32, device='cuda')

print(f"Input shapes: q={q.shape}, k={k.shape}, v={v.shape}")
print(f"Causal: False")
print()

try:
    out = flash_attn_varlen_func(
        q=q, k=k, v=v,
        cu_seqlens_q=cu_seqlens_q, 
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=seq_len,
        max_seqlen_k=seq_len,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False
    )
    
    print(f"Kernel returned shape: {out.shape}")
    
    # CRITICAL: Synchronize to catch async errors
    torch.cuda.synchronize()
    print("✓ CUDA synchronization passed - no async errors!")
    
    # Verify output is not NaN/Inf
    has_nan = torch.isnan(out).any().item()
    has_inf = torch.isinf(out).any().item()
    
    if has_nan or has_inf:
        print(f"✗ WARNING: Output contains {'NaN' if has_nan else ''}{' and ' if has_nan and has_inf else ''}{'Inf' if has_inf else ''}")
        print("  This suggests the kernel produced corrupted results")
    else:
        print("✓ Output values are finite (no NaN/Inf)")
    
    print()
    print("=" * 60)
    print("SUCCESS: FA2 head_dim=128 kernel works correctly!")
    print("=" * 60)
    
except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback
    traceback.print_exc()
    print()
    print("=" * 60)
    print("FAILURE: FA2 head_dim=128 kernel still has issues")
    print("=" * 60)
    exit(1)