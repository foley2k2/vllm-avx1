#!/usr/bin/env python3
"""Find FA2 block configurations that fit in 48KB for head_dim=128."""

print("=== Finding Valid Configurations for head_dim=128 on Pascal ===\n")

headdim = 128
max_smem_kb = 48

# Try different kBlockM and kBlockN combinations
for kblockm in [32, 64, 128]:
    for kblockn in [32, 64, 128]:
        smem_q = kblockm * headdim * 2 / 1024
        smem_kv = kblockn * headdim * 2 * 2 / 1024
        total = smem_q + smem_kv
        
        if total <= max_smem_kb:
            print(f"✓ kBlockM={kblockm}, kBlockN={kblockn}: {total:.1f} KB (fits!)")
        else:
            print(f"✗ kBlockM={kblockm}, kBlockN={kblockn}: {total:.1f} KB (exceeds by {total - max_smem_kb:.1f} KB)")

print("\n=== Recommended Fix ===")
print("Modify run_mha_fwd_hdim128 to use a configuration that fits in 48KB for Pascal.")
print("For example: kBlockM=64, kBlockN=64 would use 48KB exactly.")