#!/usr/bin/env python3
"""Check what FA2 operations are available."""

import torch
import sys
sys.path.insert(0, '/home/jarvis/vllm-avx1')

print("=== Checking FA2 operations ===\n")

# Try to import and check available ops
try:
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    print("✓ flash_attn_varlen_func imported")
except Exception as e:
    print(f"✗ Failed to import flash_attn_varlen_func: {e}")

# Check what's in the _vllm_fa2_C namespace
try:
    ops = dir(torch.ops._vllm_fa2_C)
    print(f"\nAvailable operations in _vllm_fa2_C:")
    for op in ops:
        if not op.startswith('_'):
            print(f"  - {op}")
except Exception as e:
    print(f"✗ Failed to list operations: {e}")

# Try direct import
try:
    import vllm.vllm_flash_attn._vllm_fa2_C as fa2
    print(f"\n✓ FA2 module loaded from: {fa2.__file__}")
except Exception as e:
    print(f"✗ Failed to load FA2 module: {e}")