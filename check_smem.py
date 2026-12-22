#!/usr/bin/env python3
"""Check shared memory requirements for different head dims."""
import torch

print("=== Shared Memory Analysis ===\n")

# Calculate smem for different configurations
configs = [
    (64, 256, "head_dim=64, kBlockN=256"),
    (128, 128, "head_dim=128, kBlockN=128"),
]

for headdim, kblockn, desc in configs:
    kblockm = 64
    knwarps = 4
    
    # Rough estimate of shared memory usage
    # Q: kBlockM x headdim (fp16)
    # K: kBlockN x headdim (fp16)  
    # V: kBlockN x headdim (fp16)
    # O: kBlockM x headdim (fp32 accumulator)
    
    smem_q = kblockm * headdim * 2  # fp16 = 2 bytes
    smem_k = kblockn * headdim * 2
    smem_v = kblockn * headdim * 2
    smem_o = kblockm * headdim * 4  # fp32 = 4 bytes
    
    total_smem_bytes = smem_q + smem_k + smem_v + smem_o
    total_smem_kb = total_smem_bytes / 1024
    
    print(f"{desc}:")
    print(f"  Q: {smem_q/1024:.1f} KB")
    print(f"  K: {smem_k/1024:.1f} KB")
    print(f"  V: {smem_v/1024:.1f} KB")
    print(f"  O: {smem_o/1024:.1f} KB")
    print(f"  Total: {total_smem_kb:.1f} KB")
    
    # Check if this exceeds typical limits
    if total_smem_kb > 48:
        print(f"  ⚠ Exceeds 48KB default limit - needs cudaFuncSetAttribute")
    else:
        print(f"  ✓ Within 48KB default limit")
    print()

# Now check actual device limits
print("=== Device Limits ===")
props = torch.cuda.get_device_properties(0)
print(f"Device: {props.name}")
print(f"Max shared memory per block: {props.max_shared_memory_per_block / 1024:.1f} KB")
print(f"Max shared memory per multiprocessor: {getattr(props, 'max_shared_memory_per_multiprocessor', 'N/A')}")

print("\n=== Analysis Complete ===")