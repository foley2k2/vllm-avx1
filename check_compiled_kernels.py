#!/usr/bin/env python3
"""Check what FA2 kernels were actually compiled."""

import subprocess

print("=== Checking compiled FA2 kernels ===\n")

lib_path = "/home/jarvis/vllm-avx1/vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so"

# Check for defined (T) run_mha_fwd symbols
result = subprocess.run(
    ["nm", "-D", lib_path],
    capture_output=True,
    text=True
)

if result.returncode == 0:
    lines = result.stdout.split('\n')
    
    # Find defined symbols (marked with T)
    defined_mha = [l for l in lines if 'run_mha_fwd' in l and l.strip().startswith('T')]
    print(f"Found {len(defined_mha)} DEFINED run_mha_fwd symbols:")
    for line in defined_mha:
        # Extract head dimension from symbol name
        print(f"  {line}")
    
    # Count undefined vs defined
    undefined = [l for l in lines if 'run_mha_fwd' in l and ' U ' in l]
    print(f"\nFound {len(undefined)} UNDEFINED run_mha_fwd symbols")
    print(f"(These are referenced but not implemented)")
else:
    print(f"✗ nm failed: {result.stderr}")