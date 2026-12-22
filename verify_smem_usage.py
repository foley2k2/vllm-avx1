#!/usr/bin/env python3
"""Check actual shared memory usage for FA2 kernels."""
import torch
import ctypes

print("=== FA2 Shared Memory Verification ===\n")

# Get device info
libcudart = ctypes.CDLL('libcudart.so')
value = ctypes.c_int()

# Max shared memory per block (default)
cudaDevAttrMaxSharedMemoryPerBlock = 8
libcudart.cudaDeviceGetAttribute(ctypes.byref(value), cudaDevAttrMaxSharedMemoryPerBlock, 0)
max_smem_default = value.value
print(f"Max shared memory per block (default): {max_smem_default / 1024:.1f} KB")

# Max shared memory per block (opt-in)
cudaDevAttrMaxSharedMemoryPerBlockOptin = 97
libcudart.cudaDeviceGetAttribute(ctypes.byref(value), cudaDevAttrMaxSharedMemoryPerBlockOptin, 0)
max_smem_optin = value.value
print(f"Max shared memory per block (opt-in): {max_smem_optin / 1024:.1f} KB")

# Check if opt-in is supported
if max_smem_optin > max_smem_default:
    print("✓ Device supports opt-in shared memory")
else:
    print("✗ Device does NOT support opt-in shared memory (hard limit)")

print("\n=== Kernel Requirements ===\n")

# Calculate what FA2 needs for different head dims
for headdim in [64, 128]:
    kblockm = 64
    kblockn = 256 if headdim <= 64 else 128
    
    # Q, K, V in fp16 (2 bytes), O accumulator in fp32 (4 bytes)
    smem_q = kblockm * headdim * 2
    smem_k = kblockn * headdim * 2
    smem_v = kblockn * headdim * 2
    smem_o = kblockm * headdim * 4
    
    total = smem_q + smem_k + smem_v + smem_o
    
    print(f"head_dim={headdim}:")
    print(f"  kBlockM={kblockm}, kBlockN={kblockn}")
    print(f"  Q: {smem_q/1024:.1f} KB, K: {smem_k/1024:.1f} KB, V: {smem_v/1024:.1f} KB, O: {smem_o/1024:.1f} KB")
    print(f"  Total: {total/1024:.1f} KB")
    
    if total > max_smem_default:
        print(f"  ✗ EXCEEDS default limit by {(total - max_smem_default)/1024:.1f} KB")
    else:
        print(f"  ✓ Fits within default limit")
    print()

print("=== Conclusion ===")
if max_smem_optin == max_smem_default:
    print("Pascal has a HARD shared memory limit. Kernels requiring >48KB will fail.")
    print("This explains why head_dim=128 fails but head_dim=64 may work if it uses <48KB in practice.")