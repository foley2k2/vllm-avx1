#!/usr/bin/env python3
"""Test if scalar MMA produces correct results for head_dim=128."""
import torch
import numpy as np

print("=== Scalar MMA Numerical Validation ===\n")

# Create a simple test case that exercises the MMA atom
# We'll manually compute what the expected result should be

batch, seqlen, nheads, headdim = 1, 4, 2, 128  # Small test case

# Create input tensors
q = torch.randn(batch, seqlen, nheads, headdim, device='cuda', dtype=torch.float16)
k = torch.randn(batch, seqlen, nheads, headdim, device='cuda', dtype=torch.float16)
v = torch.randn(batch, seqlen, nheads, headdim, device='cuda', dtype=torch.float16)

print(f"Test case: batch={batch}, seqlen={seqlen}, nheads={nheads}, headdim={headdim}")
print(f"q shape: {q.shape}")
print(f"k shape: {k.shape}")
print(f"v shape: {v.shape}")

# Compute reference attention using standard PyTorch
# Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d)) @ V
scale = 1.0 / np.sqrt(headdim)

# Reshape for batch processing
q_flat = q.view(batch * nheads, seqlen, headdim)
k_flat = k.view(batch * nheads, seqlen, headdim)
v_flat = v.view(batch * nheads, seqlen, headdim)

# Q @ K^T
attn_scores = torch.bmm(q_flat, k_flat.transpose(1, 2)) * scale
print(f"Attention scores shape: {attn_scores.shape}")

# Softmax
attn_weights = torch.softmax(attn_scores, dim=-1)
print(f"Attn weights shape: {attn_weights.shape}")

# @ V
reference_output = torch.bmm(attn_weights, v_flat)
print(f"Reference output shape: {reference_output.shape}")

# Now try FA2
print("\n--- Testing FA2 ---")
q_fa2 = q.view(seqlen, batch * nheads, headdim)
k_fa2 = k.view(seqlen, batch * nheads, headdim)
v_fa2 = v.view(seqlen, batch * nheads, headdim)

cu_seqlens = torch.tensor([0, seqlen], device='cuda', dtype=torch.int32)

try:
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    fa2_output = flash_attn_varlen_func(
        q=q_fa2, k=k_fa2, v=v_fa2,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=seqlen,
        max_seqlen_k=seqlen,
        dropout_p=0.0,
        softmax_scale=scale,
        causal=False,
    )
    
    # Reshape FA2 output to match reference
    fa2_reshaped = fa2_output.view(batch * nheads, seqlen, headdim)
    
    # Compare
    max_diff = torch.max(torch.abs(fa2_reshaped - reference_output)).item()
    print(f"FA2 output shape: {fa2_output.shape}")
    print(f"Max difference from reference: {max_diff}")
    
    if max_diff < 1e-3:
        print("✓ Results match!")
    else:
        print(f"✗ Results differ significantly (max_diff={max_diff})")
        
except Exception as e:
    print(f"✗ FA2 failed: {type(e).__name__}: {e}")
    
    # Try to get more info
    import traceback
    traceback.print_exc()

print("\n=== Validation Complete ===")