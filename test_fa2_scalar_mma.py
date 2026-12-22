#!/usr/bin/env python3
"""Test FA2 scalar MMA emulation on Pascal GPU."""
import torch
import sys

print("=== FA2 Scalar MMA Test ===")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    print("ERROR: CUDA not available")
    sys.exit(1)

device = torch.cuda.get_device_name(0)
capability = torch.cuda.get_device_capability(0)
print(f"GPU: {device}")
print(f"Compute capability: {capability[0]}.{capability[1]}")

# Test FA2 import
try:
    import vllm.vllm_flash_attn as fa2
    print("✓ FA2 module imported successfully")
except Exception as e:
    print(f"✗ FA2 import failed: {e}")
    sys.exit(1)

# Test a simple attention operation
try:
    batch, seq_len, n_heads, head_dim = 1, 32, 8, 64
    q = torch.randn(batch, n_heads, seq_len, head_dim, device='cuda', dtype=torch.float16)
    k = torch.randn(batch, n_heads, seq_len, head_dim, device='cuda', dtype=torch.float16)
    v = torch.randn(batch, n_heads, seq_len, head_dim, device='cuda', dtype=torch.float16)
    
    print(f"✓ Created test tensors: q/k/v shape {q.shape}")
    
    # Try FA2 flash attention
    from vllm.vllm_flash_attn import flash_attn_func
    output = flash_attn_func(q, k, v, causal=False)
    
    print(f"✓ Flash attention executed successfully")
    print(f"  Output shape: {output.shape}")
    print(f"  Output dtype: {output.dtype}")
    print(f"  Output has NaN: {torch.isnan(output).any().item()}")
    print(f"  Output has Inf: {torch.isinf(output).any().item()}")
    
    if torch.isnan(output).any() or torch.isinf(output).any():
        print("✗ WARNING: Output contains NaN or Inf")
    else:
        print("✓ Output is valid (no NaN/Inf)")
        
except Exception as e:
    print(f"✗ Flash attention test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n=== Test Complete ===")