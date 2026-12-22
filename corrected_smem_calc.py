#!/usr/bin/env python3
"""Correct FA2 shared memory calculation based on actual kernel parameters."""

print("=== Corrected FA2 Shared Memory Calculation ===\n")

# From run_mha_fwd_hdim64: Flash_fwd_kernel_traits<Headdim, 128, 128, 4, false, false, T>
# From run_mha_fwd_hdim128: need to check

for headdim in [64, 128]:
    # Check what the actual launch template uses
    if headdim == 64:
        kblockm = 128  # From line above
        kblockn = 128
    elif headdim == 128:
        # Need to check run_mha_fwd_hdim128
        kblockm = 64   # Assumption - need to verify
        kblockn = 128
    else:
        continue
    
    knwarps = 4
    share_q_k_smem = False
    
    # SmemLayoutQ: Shape<Int<kBlockM>, Int<kHeadDim>>
    smem_q_size = kblockm * headdim * 2  # fp16
    
    # SmemLayoutKV: Shape<Int<kBlockN>, Int<kHeadDim>> * 2 (for K and V)
    smem_kv_size = kblockn * headdim * 2 * 2
    
    total_smem = smem_q_size + smem_kv_size
    
    print(f"head_dim={headdim}:")
    print(f"  kBlockM={kblockm}, kBlockN={kblockn}")
    print(f"  SmemQ: {smem_q_size/1024:.1f} KB")
    print(f"  SmemKV (K+V): {smem_kv_size/1024:.1f} KB")
    print(f"  Total: {total_smem/1024:.1f} KB")
    
    if total_smem > 48 * 1024:
        print(f"  ✗ EXCEEDS 48KB by {(total_smem - 48*1024)/1024:.1f} KB")
    else:
        print(f"  ✓ Fits within 48KB ({(48*1024 - total_smem)/1024:.1f} KB remaining)")
    print()

print("=== Need to verify head_dim=128 parameters ===")