#!/usr/bin/env python3
"""Check FA2 library symbols."""

import subprocess
import sys

print("=== Checking FA2 library symbols ===\n")

lib_path = "/home/jarvis/vllm-avx1/vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so"

# Check for run_mha_fwd symbols
result = subprocess.run(
    ["nm", "-D", lib_path],
    capture_output=True,
    text=True
)

if result.returncode == 0:
    lines = result.stdout.split('\n')
    mha_lines = [l for l in lines if 'run_mha_fwd' in l]
    print(f"Found {len(mha_lines)} run_mha_fwd symbols:")
    for line in mha_lines[:10]:  # Show first 10
        print(f"  {line}")
    
    # Check specifically for bfloat16 hd192
    bf16_192 = [l for l in lines if 'bfloat16' in l and '192' in l]
    print(f"\nFound {len(bf16_192)} bfloat16+192 symbols:")
    for line in bf16_192[:5]:
        print(f"  {line}")
else:
    print(f"✗ nm failed: {result.stderr}")