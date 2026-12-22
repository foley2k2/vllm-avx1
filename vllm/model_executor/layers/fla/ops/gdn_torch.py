# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-PyTorch Gated Delta Net (GDN) recurrent kernels for devices without
Triton support (e.g. Pascal sm_61, capability < 7.0).

The installed ``fla`` package ships ``@triton.jit`` kernels for the gated delta
rule; Triton requires CUDA capability >= 7.0 so those cannot compile on Pascal.
This module re-implements the two entry points used by
``vllm/model_executor/models/qwen3_next.py`` in plain PyTorch:

* :func:`fused_recurrent_gated_delta_rule_torch` -- decode / spec-decode.
* :func:`chunk_gated_delta_rule_torch`           -- prefill (varlen packed).

Both are inference-only (no backward) and compute internally in fp32 before
casting back to the input dtype.

Recurrence (per batch/head, state ``h`` of shape ``[K, V]``, key-first layout),
matching fla ``ops/gated_delta_rule/fused_recurrent.py`` lines 114-162::

    if use_qk_l2norm_in_kernel:
        q = q / sqrt(sum(q*q) + 1e-6)
        k = k / sqrt(sum(k*k) + 1e-6)
    q = q * scale                       # scale defaults to K ** -0.5
    if use_beta_sigmoid_in_kernel: beta = sigmoid(beta)
    h      = h * exp(g)                 # decay by the gate g (scalar per step)
    v_pred = k^T @ h                    # shape [V]
    v_new  = beta * (v - v_pred)
    h      = h + k[:, None] * v_new[None, :]
    o      = q^T @ h                    # shape [V]

i.e. ``S <- exp(g)*S + beta * k outer (v - k^T S)`` and ``o = q^T S``.

Backport: vectorized chunked prefill implementation using cumulative decay
products and masked intra-chunk matmuls, batched over heads for performance.
"""

from __future__ import annotations

from typing import Optional

import torch

__all__ = [
    "fused_recurrent_gated_delta_rule_torch",
    "chunk_gated_delta_rule_torch",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _resolve_scale(scale: Optional[float], head_k_dim: int) -> float:
    """fla default scale is ``k.shape[-1] ** -0.5``."""
    if scale is None:
        return head_k_dim**-0.5
    return float(scale)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Row-wise L2 normalisation with the ``+eps`` inside the sqrt."""
    denom = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)
    return x / denom


def _squeeze_leading_batch(t: torch.Tensor) -> torch.Tensor:
    """``[1, num_tokens, H, D] -> [num_tokens, H, D]`` (varlen packed form)."""
    if t.dim() == 4 and t.shape[0] == 1:
        return t.squeeze(0)
    return t


def _gate_beta_2d(t: torch.Tensor, num_tokens: int, heads: int) -> torch.Tensor:
    """Normalise g/beta to ``[num_tokens, H]``.

    Accepts ``[1, num_tokens, H]`` (varlen packed), ``[num_tokens, H]``, or
    ``[B, T, H]``/``[batch, H]`` forms where the token axis is folded.
    """
    if t.dim() == 3:
        if t.shape[0] == 1:
            t = t.squeeze(0)          # [1, T, H] -> [T, H]
        else:
            # [B, T, H] with B*T == num_tokens is ambiguous; flatten token axis
            t = t.reshape(-1, t.shape[-1])
    elif t.dim() == 2 and t.shape[0] != num_tokens and t.shape[0] * t.shape[1] == num_tokens * heads:
        # e.g. [B, T*H]? unlikely; flatten defensively
        t = t.reshape(-1, heads)
    if t.shape[0] != num_tokens:
        raise ValueError(
            f"gdn_torch: gate/beta token axis mismatch: got {tuple(t.shape)}, "
            f"expected [{num_tokens}, {heads}]")
    return t


def _recurrence_head(
    q: torch.Tensor,      # [T, K] fp32 (scaled; optionally l2-normed)
    k: torch.Tensor,      # [T, K] fp32
    v: torch.Tensor,      # [T, V] fp32
    g: torch.Tensor,      # [T]    fp32 decay gate (log-space)
    beta: torch.Tensor,   # [T]    fp32 correction gain
    h: torch.Tensor,      # [K, V] fp32 state -- MUTATED IN PLACE
    out: Optional[torch.Tensor] = None,  # [T, V] fp32 destination (or None)
) -> torch.Tensor:
    """Run the gated delta rule for one head over T tokens.

    ``h`` is updated in place; returns outputs ``[T, V]`` (written into ``out``
    when provided).
    """
    T = q.shape[0]
    if out is None:
        out = torch.empty((T, v.shape[1]), device=q.device, dtype=q.dtype)

    for t in range(T):
        gt = g[t]
        if gt != 0.0:
            h.mul_(torch.exp(gt))
        kt = k[t]
        # v_pred = k^T @ h  -> [V]
        v_pred = (h * kt[:, None]).sum(dim=0)
        v_new = beta[t] * (v[t] - v_pred)
        h.add_(kt[:, None] * v_new[None, :])
        out[t] = (h * q[t][:, None]).sum(dim=0)
    return out


def _run_sequence(
    q: torch.Tensor,      # [T, H, K] fp32 scaled
    k: torch.Tensor,      # [T, H, K] fp32
    v: torch.Tensor,      # [T, H, V] fp32
    g: torch.Tensor,      # [T, H]    fp32
    beta: torch.Tensor,   # [T, H]    fp32
    h_state: torch.Tensor,  # [H, K, V] fp32 -- MUTATED IN PLACE
) -> torch.Tensor:
    """Run all heads of one sequence; returns outputs ``[T, H, V]``."""
    T, H, _ = q.shape
    V = v.shape[-1]
    out = torch.empty((T, H, V), device=q.device, dtype=q.dtype)
    for h_idx in range(H):
        _recurrence_head(
            q[:, h_idx, :],
            k[:, h_idx, :],
            v[:, h_idx, :],
            g[:, h_idx],
            beta[:, h_idx],
            h_state[h_idx],
            out=out[:, h_idx, :],
        )
    return out


# ---------------------------------------------------------------------------
# vectorized chunked implementation (Backport)
# ---------------------------------------------------------------------------
def _chunk_gdn_vectorized(
    q: torch.Tensor,      # [T, H, K] fp32 (already scaled + l2-normed by caller)
    k: torch.Tensor,      # [T, H, K] fp32
    v: torch.Tensor,      # [T, H, V] fp32
    g: torch.Tensor,      # [T, H]    fp32 decay gates (log-space)
    beta: torch.Tensor,   # [T, H]    fp32 correction gains
    h_state: torch.Tensor,  # [H, K, V] fp32 -- MUTATED IN PLACE
    chunk_size: int = 64,
) -> torch.Tensor:
    """Vectorized chunked gated delta rule for one sequence.

    Backport: adapted from the fla reference ``naive_chunk_gated_delta_rule``
    (fla/ops/gated_delta_rule/naive.py), which is proven-correct pure PyTorch.
    The only Python loop is over ``chunk_size`` (the intra-chunk UT-transform
    correction, built once for all chunks via batched ops); the main chunk loop
    is fully vectorized with batched matmuls. This avoids the O(T) per-timestep
    Python loop that hung profile_run on Pascal sm_61.

    ``h_state`` ([H,K,V]) is mutated in place to the final state; returns
    outputs ``[T, H, V]``. Input tensors are treated as a single sequence with
    an implicit batch of 1 (varlen-packed callers slice per sequence).
    """
    T, H, K = q.shape
    V = v.shape[-1]
    device = q.device

    # Work in float32 for numerical stability (matches the reference).
    q = q.float()
    k = k.float()
    v = v.float()
    g = g.float()
    beta = beta.float()

    BT = chunk_size
    pad_len = (BT - (T % BT)) % BT
    if pad_len > 0:
        q = torch.nn.functional.pad(q, (0, 0, 0, 0, 0, pad_len))
        k = torch.nn.functional.pad(k, (0, 0, 0, 0, 0, pad_len))
        v = torch.nn.functional.pad(v, (0, 0, 0, 0, 0, pad_len))
        beta = torch.nn.functional.pad(beta, (0, 0, 0, pad_len))
        g = torch.nn.functional.pad(g, (0, 0, 0, pad_len))

    # Pre-scale: v and k carry beta; q is already scaled by the caller.
    v_beta = v * beta[..., None]          # [T, H, V]
    k_beta = k * beta[..., None]          # [T, H, K]

    # Reshape into chunks: [H, n_chunks, C, D].
    n_chunks = (T + pad_len) // BT
    q_c = q.view(n_chunks, BT, H, K).permute(2, 0, 1, 3)   # [H, n, C, K]
    k_c = k.view(n_chunks, BT, H, K).permute(2, 0, 1, 3)   # [H, n, C, K]
    v_c = v_beta.view(n_chunks, BT, H, V).permute(2, 0, 1, 3)  # [H, n, C, V]
    kb_c = k_beta.view(n_chunks, BT, H, K).permute(2, 0, 1, 3)  # [H, n, C, K]
    decay = g.view(n_chunks, BT, H).permute(2, 0, 1)       # [H, n, C]

    # Cumulative decay within each chunk and the decay-weighted lower-triangular
    # mask L_mask[t,s] = exp(cdec[t] - cdec[s]) for s <= t.
    decay_cs = decay.cumsum(-1)                            # [H, n, C]
    decay_exp = decay_cs.exp()[..., None]                  # [H, n, C, 1]
    L_mask = ((decay_cs.unsqueeze(-1) - decay_cs.unsqueeze(-2))
              .tril().exp()).tril()                        # [H, n, C, C]

    # Intra-chunk correction matrix (UT transform). Diagonal masked to 0 first.
    tri_upper = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=device),
                           diagonal=0)
    attn = -((kb_c @ k_c.transpose(-1, -2)) * L_mask).masked_fill(tri_upper, 0)
    # Build the lower-triangular inverse via a chunk_size-length loop (vectorized
    # over H and n_chunks); this is the ONLY Python loop and it is O(chunk_size),
    # not O(T).
    for i in range(1, BT):
        attn[..., i, :i] = (attn[..., i, :i] +
                            (attn[..., i, :i, None] * attn[..., :i, :i]).sum(-2))
    attn = attn + torch.eye(BT, dtype=torch.float32, device=device)

    k_cumsum = attn @ v_c                                 # [H, n, C, V]
    k_cumdecay = attn @ (kb_c * decay_exp)                # [H, n, C, K]

    # Main chunk loop: fully vectorized batched matmuls over chunks.
    S = h_state.clone()                                   # [H, K, V] start state
    o = torch.zeros_like(v_c)                             # [H, n, C, V]
    mask_strict = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=device),
                             diagonal=1)
    for i in range(n_chunks):
        q_i = q_c[:, i]                                   # [H, C, K]
        k_i = k_c[:, i]                                   # [H, C, K]
        v_i = k_cumsum[:, i]                              # [H, C, V]
        Lm_i = L_mask[:, i]                               # [H, C, C]
        attn_i = (q_i @ k_i.transpose(-1, -2) * Lm_i).masked_fill_(mask_strict, 0)
        v_prime = k_cumdecay[:, i] @ S                    # [H, C, V]
        v_new = v_i - v_prime                             # [H, C, V]
        o_inter = (q_i * decay_cs[:, i, :, None].exp()) @ S   # [H, C, V]
        o[:, i] = o_inter + attn_i @ v_new                # [H, C, V]
        # State update: decay the carried state by the chunk total, then add the
        # decay-weighted outer products of keys and the new corrections.
        S = (S * decay_cs[:, i, -1, None, None].exp() +
             (k_i * (decay_cs[:, i, -1, None] - decay_cs[:, i]).exp()[..., None]
              ).transpose(-1, -2) @ v_new)

    # Mutate the caller's state in place to the final state.
    h_state.copy_(S)

    # Unflatten chunks -> [T, H, V] and trim padding.
    o = o.permute(1, 2, 0, 3).reshape(T + pad_len, H, V)[:T]
    return o.to(v.dtype if v.is_floating_point() else torch.float32)


# ---------------------------------------------------------------------------
# public API 1: fused_recurrent (decode / spec-decode)
# ---------------------------------------------------------------------------
def fused_recurrent_gated_delta_rule_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    inplace_final_state: bool = True,
    cu_seqlens: Optional[torch.Tensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = True,
    scale: Optional[float] = None,
    use_beta_sigmoid_in_kernel: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Pure-PyTorch ``fused_recurrent_gated_delta_rule`` (decode path).

    Mirrors the vLLM call site in ``qwen3_next.py``::

        fused_recurrent_gated_delta_rule(
            q=..., k=..., v=..., g=..., beta=...,
            initial_state=ssm_state, inplace_final_state=True,
            cu_seqlens=<[num_seqs+1]>, ssm_state_indices=<slot idx tensor>,
            num_accepted_tokens=<optional>, use_qk_l2norm_in_kernel=True)

    Each sequence contributes one or more tokens (decode: exactly 1; spec
    decode: ``num_spec + 1`` draft positions).  Per-sequence state lives at
    cache slot ``ssm_state_indices[i, 0]``.

    Spec decode (``num_accepted_tokens`` given): outputs are produced for all
    tokens, but the recurrent state is only advanced through the first
    ``num_accepted_tokens[i]`` accepted tokens of sequence ``i`` (best-effort
    semantics -- see module caveats).

    Returns ``(outputs [1, num_tokens, H, V], final_state [slots, H, K, V])``.
    """
    device = q.device
    in_dtype = q.dtype

    # ---- unpack varlen-packed inputs to [num_tokens, H, D] --------------
    q_t = _squeeze_leading_batch(q).float()
    k_t = _squeeze_leading_batch(k).float()
    v_t = _squeeze_leading_batch(v).float()

    num_tokens, H, K = q_t.shape
    HV = v_t.shape[1]  # Backport: GDN supports asymmetric heads (HV != H)
    V = v_t.shape[-1]

    scale_val = _resolve_scale(scale, K)

    # ---- optional in-kernel transforms ----------------------------------
    if use_qk_l2norm_in_kernel:
        q_t = _l2norm(q_t)
        k_t = _l2norm(k_t)
    q_t = q_t * scale_val

    # Backport: GVA (Grouped Value Attention) — when HV > H, repeat q/k heads
    # to match HV. HV must be divisible by H (e.g. Qwen3.5: H=16, HV=32).
    if HV != H:
        assert HV % H == 0, f"HV ({HV}) must be divisible by H ({H})"
        repeat_factor = HV // H
        q_t = q_t.repeat_interleave(repeat_factor, dim=1)
        k_t = k_t.repeat_interleave(repeat_factor, dim=1)

    beta_f = torch.sigmoid(beta.float()) if use_beta_sigmoid_in_kernel         else beta.float()
    g_f = g.float()
    g_2d = _gate_beta_2d(g_f, num_tokens, HV)
    beta_2d = _gate_beta_2d(beta_f, num_tokens, HV)

    # ---- sequence bookkeeping -------------------------------------------
    if cu_seqlens is None:
        # one token per sequence (plain decode without varlen metadata)
        cu = torch.arange(num_tokens + 1, device=device, dtype=torch.int32)
    else:
        cu = cu_seqlens.to(device=device)
    num_seqs = cu.shape[0] - 1

    # state slots: [num_seqs] or [num_seqs, num_spec+1] (take column 0)
    if ssm_state_indices is not None:
        slot_idx = ssm_state_indices.to(device=device)
        if slot_idx.dim() == 2:
            slot_col = slot_idx[:, 0].long()
        else:
            slot_col = slot_idx.long()
    else:
        slot_col = torch.arange(num_seqs, device=device)

    # accepted-token counts per sequence (spec decode); None => all tokens
    if num_accepted_tokens is not None:
        accepted = num_accepted_tokens.to(device=device).reshape(-1).long()
        if accepted.shape[0] != num_seqs:
            raise ValueError(
                f"gdn_torch: num_accepted_tokens has {accepted.shape[0]} "
                f"entries but cu_seqlens implies {num_seqs} sequences")
    else:
        accepted = None

    # ---- working state (fp32 private copy; cache slots are read/written below) ---
    if initial_state is None:
        state_buf = torch.zeros((int(slot_col[-1].item()) + 1, HV, K, V),
                                device=device, dtype=torch.float32)
    else:
        # .float() on a float32 tensor returns the same storage; force a copy
        # so in-place recurrence updates do not corrupt the caller's cache.
        state_buf = initial_state.to(device=device).float().clone()

    outputs = torch.empty((num_tokens, HV, V), device=device, dtype=torch.float32)

    for i in range(num_seqs):
        start = int(cu[i].item())
        end = int(cu[i + 1].item())
        slot = int(slot_col[i].item())

        if accepted is None:
            outputs[start:end] = _run_sequence(
                q_t[start:end], k_t[start:end], v_t[start:end],
                g_2d[start:end], beta_2d[start:end],
                state_buf[slot])
        else:
            # Spec decode: advance the recurrent state through ONLY the
            # accepted prefix (num_accepted_tokens[i] tokens).  Rejected
            # suffix tokens still produce outputs, but computed from a
            # throwaway copy of the post-acceptance state so that the final
            # cached state reflects only accepted tokens.  Best-effort
            # semantics (see module docstring caveats).
            n_acc = max(0, min(int(accepted[i].item()), end - start))
            acc_end = start + n_acc
            if n_acc > 0:
                _run_sequence(
                    q_t[start:acc_end], k_t[start:acc_end], v_t[start:acc_end],
                    g_2d[start:acc_end], beta_2d[start:acc_end],
                    state_buf[slot])
            if acc_end < end:
                # outputs for rejected tokens, from a copy (state untouched)
                suffix_state = state_buf[slot].clone()
                outputs[acc_end:end] = _run_sequence(
                    q_t[acc_end:end], k_t[acc_end:end], v_t[acc_end:end],
                    g_2d[acc_end:end], beta_2d[acc_end:end],
                    suffix_state)

    # ---- write final state back into the cache ---------------------------
    final_state = state_buf.to(dtype=in_dtype)

    if inplace_final_state and initial_state is not None:
        for i in range(num_seqs):
            slot = int(slot_col[i].item())
            initial_state[slot] = final_state[slot]

    out_shape = (1, num_tokens, HV, V)
    return outputs.reshape(out_shape).to(dtype=in_dtype), final_state


# ---------------------------------------------------------------------------
# public API 2: chunk (prefill, varlen packed)
# ---------------------------------------------------------------------------
def chunk_gated_delta_rule_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
    cu_seqlens: Optional[torch.Tensor] = None,
    head_first: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    scale: Optional[float] = None,
    use_beta_sigmoid_in_kernel: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Pure-PyTorch ``chunk_gated_delta_rule`` for prefill.

    Mirrors the vLLM call site in ``qwen3_next.py``::

        chunk_gated_delta_rule(q=..., k=..., v=..., g=..., beta=...,
            initial_state=<[num_seqs, H, K, V]>, output_final_state=True,
            cu_seqlens=<varlen>, head_first=False, use_qk_l2norm_in_kernel=True)

    Sequences may have multiple tokens; varlen-packed layout is expected
    (``q.shape[0] == 1``, matching fla's requirement with ``cu_seqlens``).
    The result is mathematically identical to the chunked Triton kernel (the
    gated delta rule recurrence is exact); only the implementation differs.

    Returns ``(outputs [1, num_tokens, H, V], final_state [num_seqs, H, K, V])``.
    """
    device = q.device
    in_dtype = q.dtype

    # ---- unpack varlen-packed inputs to [num_tokens, H, D] --------------
    if q.dim() == 4 and q.shape[0] != 1:
        raise NotImplementedError(
            "chunk_gated_delta_rule_torch expects varlen-packed input with a "
            "leading batch of 1 (fla requires q.shape[0] == 1 with cu_seqlens).")

    q_t = _squeeze_leading_batch(q).float()
    k_t = _squeeze_leading_batch(k).float()
    v_t = _squeeze_leading_batch(v).float()

    num_tokens, H, K = q_t.shape
    HV = v_t.shape[1]  # Backport: GDN supports asymmetric heads (HV != H)
    V = v_t.shape[-1]

    scale_val = _resolve_scale(scale, K)

    if use_qk_l2norm_in_kernel:
        q_t = _l2norm(q_t)
        k_t = _l2norm(k_t)
    q_t = q_t * scale_val

    # Backport: GVA (Grouped Value Attention) — when HV > H, repeat q/k heads
    # to match HV. HV must be divisible by H (e.g. Qwen3.5: H=16, HV=32).
    if HV != H:
        assert HV % H == 0, f"HV ({HV}) must be divisible by H ({H})"
        repeat_factor = HV // H
        q_t = q_t.repeat_interleave(repeat_factor, dim=1)
        k_t = k_t.repeat_interleave(repeat_factor, dim=1)

    beta_f = torch.sigmoid(beta.float()) if use_beta_sigmoid_in_kernel         else beta.float()
    g_2d = _gate_beta_2d(g.float(), num_tokens, HV)
    beta_2d = _gate_beta_2d(beta_f, num_tokens, HV)

    # ---- sequences -------------------------------------------------------
    if cu_seqlens is None:
        cu = torch.tensor([0, num_tokens], device=device, dtype=torch.int32)
    else:
        cu = cu_seqlens.to(device=device)
    num_seqs = cu.shape[0] - 1

    # ---- initial states ([num_seqs, HV, K, V]; zeros when None) -----------
    if initial_state is None:
        state_buf = torch.zeros((num_seqs, HV, K, V), device=device,
                                dtype=torch.float32)
    else:
        st = initial_state.to(device=device)
        if st.shape[0] < num_seqs:
            raise ValueError(
                f"gdn_torch: initial_state has {st.shape[0]} sequences but "
                f"cu_seqlens implies {num_seqs}")
        # .float() on a float32 tensor returns the same storage; force a copy
        # so in-place recurrence updates do not corrupt the caller's state.
        state_buf = st[:num_seqs].float().clone()

    outputs = torch.empty((num_tokens, HV, V), device=device, dtype=torch.float32)

    for i in range(num_seqs):
        start = int(cu[i].item())
        end = int(cu[i + 1].item())
        outputs[start:end] = _chunk_gdn_vectorized(
            q_t[start:end], k_t[start:end], v_t[start:end],
            g_2d[start:end], beta_2d[start:end],
            state_buf[i])

    final_state = state_buf.to(dtype=in_dtype) if output_final_state else None

    out_shape = (1, num_tokens, HV, V)
    return outputs.reshape(out_shape).to(dtype=in_dtype), final_state
