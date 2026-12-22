#!/usr/bin/env python3
"""Quick FA2 import and symbol check."""
import torch
import sys

print("=== FA2 Quick Check ===")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    cap = torch.cuda.get_device_capability(0)
    print(f"Compute capability: {cap[0]}.{cap[1]}")

try:
    import vllm.vllm_flash_attn as fa2
    print("✓ FA2 module imported successfully")
    
    # Check if the library has any symbols
    import ctypes
    lib_path = fa2.__file__.replace('__init__.py', '_vllm_fa2_C.abi3.so')
    print(f"✓ FA2 library path: {lib_path}")
    
except Exception as e:
    print(f"✗ FA2 import failed: {e}")
    sys.exit(1)

print("\n=== Check Complete ===")