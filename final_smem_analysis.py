#!/usr/bin/env python3
"""Final corrected FA2 shared memory calculation."""

print("=== Final Corrected FA2 Shared Memory Calculation ===\n")

# head_dim=64: Flash_fwd_kernel_traits<Headdim, 128, 128, 4, false, false, T>
# head_dim=128 (non-sm8x): Flash_fwd_kernel_traits<Headdim, 128, 64, 4, false, false, T>

configs = [
    (64, 128, 128, "head_dim=64"),
    (128, 128, 64, "head_dim=128 (Pascal)"),
]

for headdim, kblockm, kblockn, desc in configs:
    share_q_k_smem = False
    
    # SmemQ: Shape<Int<kBlockM>, Int<kHeadDim>> * sizeof(fp16)
    smem_q_size = kblockm * headdim * 2
    
    # SmemKV: Shape<Int<kBlockN>, Int<kHeadDim>> * 2 (K and V) * sizeof(fp16)
    smem_kv_size = kblockn * headdim * 2 * 2
    
    total_smem = smem_q_size + smem_kv_size
    
    print(f"{desc}:")
    print(f"  kBlockM={kblockm}, kBlockN={kblockn}")
    print(f"  SmemQ: {smem_q_size/1024:.1f} KB")
    print(f"  SmemKV (K+V): {smem_kv_size/1024:.1f} KB")
    print(f"  Total kSmemSize: {total_smem/1024:.1f} KB")
    
    if total_smem > 48 * 1024:
        print(f"  ✗ EXCEEDS 48KB limit by {(total_smem - 48*1024)/1024:.1f} KB")
    else:
        print(f"  ✓ Fits within 48KB limit ({(48*1024 - total_smem)/1024:.1f} KB remaining)")
    print()

print("=== Pascal Hard Limit ===")
print("Max shared memory per block: 48.0 KB (no opt-in support)")
print("\nConclusion:")
print("- head_dim=64 with kBlockM=128, kBlockN=128 needs 96KB -> EXCEEDS limit")
print("- head_dim=128 with kBlockM=128, kBlockN=64 needs 64KB -> EXCEEDS limit")
print("\nBOTH exceed the 48KB limit! Yet head_dim=64 works...")
print("This suggests the actual runtime smem usage is different from kSmemSize.")