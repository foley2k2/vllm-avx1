#!/usr/bin/env python3
"""Test GDN kernel with asymmetric heads (H=16, HV=32) like Qwen3.5."""
import torch
import sys
sys.path.insert(0, '/home/jarvis/vllm-avx1')

from vllm.model_executor.layers.fla.ops.gdn_torch import chunk_gated_delta_rule_torch

# Qwen3.5 config: H_k=16, H_v=32, K=128, V=128
H_k = 16
HV = 32
K_dim = 128
V_dim = 128
T = 64  # sequence length

device = 'cuda'
dtype = torch.float16

# Create inputs matching what qwen3_next.py passes
q = torch.randn(1, T, H_k, K_dim, device=device, dtype=dtype)
k = torch.randn(1, T, H_k, K_dim, device=device, dtype=dtype)
v = torch.randn(1, T, HV, V_dim, device=device, dtype=dtype)
g = torch.randn(1, T, HV, device=device, dtype=dtype) * -0.1  # log-space decay
beta = torch.sigmoid(torch.randn(1, T, HV, device=device, dtype=dtype))

cu_seqlens = torch.tensor([0, T], device=device, dtype=torch.int32)

print(f"Input shapes: q={q.shape}, k={k.shape}, v={v.shape}, g={g.shape}, beta={beta.shape}")

try:
    out, final_state = chunk_gated_delta_rule_torch(
        q=q, k=k, v=v, g=g, beta=beta,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
    )
    torch.cuda.synchronize()
    print(f"Output shape: {out.shape}")
    print(f"Final state shape: {final_state.shape}")
    print(f"Output has NaN: {torch.isnan(out).any().item()}")
    print(f"Output has Inf: {torch.isinf(out).any().item()}")
    print(f"Output mean: {out.float().mean().item():.6f}")
    print(f"Output std: {out.float().std().item():.6f}")
    print("SUCCESS - no crash, valid output")
except Exception as e:
    print(f"FAILED: {e}")
    import traceback
    traceback.print_exc()