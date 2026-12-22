#!/usr/bin/env python3
"""Figure out the correct V0 layout conversion."""
import torch

# Create a test tensor with known values
num_blocks = 2
block_size = 16
num_kv_heads = 12
head_size = 64

# FA2 layout: [num_blocks, block_size, num_kv_heads, head_size]
fa2_k = torch.arange(num_blocks * block_size * num_kv_heads * head_size, 
                     dtype=torch.float32).reshape(num_blocks, block_size, num_kv_heads, head_size)

print("FA2 K shape:", fa2_k.shape)
print("FA2 K[0, 0, 0, :5]:", fa2_k[0, 0, 0, :5])  # First 5 values of head 0 at block 0, pos 0

# Expected V0 layout: [num_blocks, num_kv_heads, head_size/x, block_size, x] where x=8
# For fp16, x=8 (since fp16 is 2 bytes, and we want 16-byte alignment)
x = 8
v0_k_expected_shape = (num_blocks, num_kv_heads, head_size // x, block_size, x)
print("\nExpected V0 K shape:", v0_k_expected_shape)

# The data at FA2[block_idx, slot_in_block, head_idx, :] should map to 
# V0[block_idx, head_idx, :, slot_in_block, :]
# But we need to figure out how head_size maps to (head_size//x, x)

# Let's try a manual approach: extract data and reconstruct
print("\nManual conversion test:")
for block_idx in range(num_blocks):
    for slot_in_block in range(2):  # Just test first 2 slots
        for head_idx in range(2):  # Just test first 2 heads
            # Get FA2 data: [head_size]
            fa2_data = fa2_k[block_idx, slot_in_block, head_idx]
            
            # Reshape to V0 layout: [head_size//x, x]
            v0_data = fa2_data.reshape(head_size // x, x)
            
            print(f"\nBlock {block_idx}, Slot {slot_in_block}, Head {head_idx}:")
            print(f"  FA2 data shape: {fa2_data.shape}")
            print(f"  FA2 data[:8]: {fa2_data[:8]}")
            print(f"  V0 data shape: {v0_data.shape}")
            print(f"  V0 data[0, :8]: {v0_data[0, :8]}")
            
            # Check if reshape is correct
            reconstructed = v0_data.reshape(head_size)
            print(f"  Reconstructed matches FA2? {torch.allclose(reconstructed, fa2_data)}")