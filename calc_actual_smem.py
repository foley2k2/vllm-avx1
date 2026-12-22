#!/usr/bin/env python3
"""Calculate actual FA2 shared memory usage."""

print("=== Actual FA2 Shared Memory Calculation ===\n")

for headdim in [64, 128]:
    # From launch template
    if headdim <= 64:
        kblockm = 64
        kblockn = 256
    else:
        kblockm = 64  
        kblockn = 128
    
    knwarps = 4
    share_q_k_smem = False  # From Flash_fwd_kernel_traits<..., false, false, ...>
    
    # kBlockKSmem depends on headdim
    kblockksmem = 64 if headdim % 64 == 0 else 32
    
    # SmemLayoutQ: Shape<Int<kBlockM>, Int<kHeadDim>>
    smem_q_size = kblockm * headdim * 2  # fp16 = 2 bytes
    
    # SmemLayoutKV: Shape<Int<kBlockN>, Int<kHeadDim>>  
    # But it's stored as K and V, so * 2
    smem_kv_size = kblockn * headdim * 2 * 2  # * 2 for K and V
    
    if share_q_k_smem:
        total_smem = max(smem_q_size, smem_kv_size)
    else:
        total_smem = smem_q_size + smem_kv_size
    
    print(f"head_dim={headdim}:")
    print(f"  kBlockM={kblockm}, kBlockN={kblockn}")
    print(f"  SmemQ: {smem_q_size/1024:.1f} KB")
    print(f"  SmemKV (K+V): {smem_kv_size/1024:.1f} KB")
    print(f"  Total kSmemSize: {total_smem/1024:.1f} KB")
    
    if total_smem > 48 * 1024:
        print(f"  ✗ EXCEEDS 48KB limit by {(total_smem - 48*1024)/1024:.1f} KB")
    else:
        print(f"  ✓ Fits within 48KB limit ({(48*1024 - total_smem)/1024:.1f} KB remaining)")
    print()

print("=== Pascal Limit ===")
print("Max shared memory per block: 48.0 KB (hard limit, no opt-in support)")