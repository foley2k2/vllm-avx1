#!/usr/bin/env python3
"""Test attention computation in isolation."""
import torch

# Create test tensors matching the shapes
num_seqs = 1
num_heads = 12
head_size = 64
seq_len = 2
num_kv_heads = 12

# Create dummy query, K, V
decode_query = torch.randn(num_seqs, num_heads, head_size, dtype=torch.float16)
k_gathered = torch.randn(seq_len, num_kv_heads, head_size, dtype=torch.float16)
v_gathered = torch.randn(seq_len, num_kv_heads, head_size, dtype=torch.float16)

print("Input shapes:")
print(f"  decode_query: {decode_query.shape}")
print(f"  k_gathered: {k_gathered.shape}")
print(f"  v_gathered: {v_gathered.shape}")

# Method 1: My einsum approach
attn_scores_1 = torch.einsum('qhd,skd->qhs', decode_query, k_gathered)
attn_scores_1 = attn_scores_1 / (head_size ** 0.5)
attn_weights_1 = torch.softmax(attn_scores_1, dim=-1)
output_1 = torch.einsum('qhs,skd->qhd', attn_weights_1, v_gathered)

print("\nMethod 1 (einsum):")
print(f"  attn_scores: {attn_scores_1.shape}")
print(f"  attn_weights: {attn_weights_1.shape}")
print(f"  output: {output_1.shape}")

# Method 2: Manual approach using matmul
# Reshape for batch matmul
q = decode_query  # [1, 12, 64]
k = k_gathered.transpose(0, 1)  # [12, 2, 64] -> transpose to [12, 64, 2]? No...

# Actually, let's do it step by step
# For each head, compute Q @ K^T
# Q: [1, 64], K: [2, 64], so Q @ K^T = [1, 2]
attn_scores_2 = torch.zeros(num_seqs, num_heads, seq_len, dtype=torch.float32)
for h in range(num_heads):
    q_h = decode_query[0, h]  # [64]
    k_h = k_gathered[:, h]  # [2, 64]
    attn_scores_2[0, h] = (q_h @ k_h.T) / (head_size ** 0.5)

attn_weights_2 = torch.softmax(attn_scores_2, dim=-1)

# Compute output: for each head, weights @ V
output_2 = torch.zeros(num_seqs, num_heads, head_size, dtype=torch.float16)
for h in range(num_heads):
    w_h = attn_weights_2[0, h].half()  # [2]
    v_h = v_gathered[:, h]  # [2, 64]
    output_2[0, h] = w_h @ v_h

print("\nMethod 2 (manual loop):")
print(f"  attn_scores: {attn_scores_2.shape}")
print(f"  attn_weights: {attn_weights_2.shape}")
print(f"  output: {output_2.shape}")

# Compare
print("\nComparison:")
print(f"  Scores match? {torch.allclose(attn_scores_1.float(), attn_scores_2, atol=1e-4)}")
print(f"  Weights match? {torch.allclose(attn_weights_1.float(), attn_weights_2, atol=1e-4)}")
print(f"  Output match? {torch.allclose(output_1.float(), output_2, atol=1e-4)}")

if not torch.allclose(output_1.float(), output_2, atol=1e-4):
    print(f"\n  Max diff in output: {(output_1.float() - output_2).abs().max().item()}")