# SPDX-License-Identifier: Apache-2.0
"""V1 Torch SDPA attention backend for Pascal sm_61 (head_dim up to 256).

Backport: FA2 varlen_fwd fails for head_dim > 128 on Pascal (shared memory limit).
torch.nn.functional.scaled_dot_product_attention works via MATH backend.
"""
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn.functional as F

from vllm.v1.attention.backend import AttentionBackend, AttentionImpl


class TorchSDPABackend(AttentionBackend):
    """V1 attention backend using torch SDPA for Pascal compatibility."""

    accept_output_buffer: bool = True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [32, 64, 96, 128, 160, 192, 224, 256]

    @staticmethod
    def get_name() -> str:
        return "TORCH_SDPA_V1"

    @staticmethod
    def get_impl_cls() -> type:
        return TorchSDPAImpl

    @staticmethod
    def get_metadata_cls() -> type:
        return TorchSDPAMetadata

    @staticmethod
    def get_builder_cls() -> type:
        return TorchSDPAMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
    ) -> tuple[int, ...]:
        if block_size % 16 != 0:
            raise ValueError("Block size must be a multiple of 16.")
        return (2, num_blocks, block_size, num_kv_heads, head_size)


@dataclass
class TorchSDPAMetadata:
    """Metadata for Torch SDPA backend."""
    num_actual_tokens: int = 0
    query_start_loc: torch.Tensor = field(default_factory=lambda: torch.tensor([0], dtype=torch.int32))
    seq_lens: torch.Tensor = field(default_factory=lambda: torch.tensor([0], dtype=torch.int32))
    max_query_len: int = 0
    max_seq_len: int = 0
    block_table: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.int32))
    slot_mapping: torch.Tensor = field(default_factory=lambda: torch.tensor([], dtype=torch.long))
    num_prefills: int = 0
    num_decodes: int = 0


class TorchSDPAMetadataBuilder:
    """Builds TorchSDPAMetadata from runner state."""

    def __init__(self, runner):
        self.runner = runner
        self.vllm_config = runner.vllm_config
        self.device = runner.device
        model_config = runner.model_config
        self.num_heads = model_config.get_num_attention_heads(runner.parallel_config)
        self.num_kv_heads = model_config.get_num_kv_heads(runner.parallel_config)
        self.headdim = model_config.get_head_size()
        self.page_size = runner.block_size

    def reorder_batch(self, input_batch, scheduler_output) -> bool:
        return False

    def use_cascade_attention(self, *args, **kwargs) -> bool:
        return False

    def build(self, num_reqs: int, num_actual_tokens: int,
              max_query_len: int, common_prefix_len: int) -> TorchSDPAMetadata:
        runner = self.runner
        query_start_loc_cpu = runner.query_start_loc_cpu[:num_reqs + 1]
        query_start_loc = query_start_loc_cpu.to(runner.device, non_blocking=True)
        seq_lens_cpu = runner.seq_lens_cpu[:num_reqs]
        seq_lens = seq_lens_cpu.to(runner.device, non_blocking=True)
        block_table = runner.input_batch.block_table.get_device_tensor()[:num_reqs]
        slot_mapping = runner.slot_mapping_cpu[:num_actual_tokens].to(
            runner.device, non_blocking=True).long()

        return TorchSDPAMetadata(
            num_actual_tokens=num_actual_tokens,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            max_query_len=max_query_len,
            max_seq_len=int(seq_lens_cpu.max().item()) if num_reqs > 0 else 0,
            block_table=block_table,
            slot_mapping=slot_mapping,
            num_prefills=num_reqs,
            num_decodes=0,
        )


class TorchSDPAImpl(AttentionImpl):
    """Attention implementation using torch SDPA with paged KV cache."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: Optional[list[float]],
        sliding_window: Optional[int],
        kv_cache_dtype: str,
        blocksparse_params: Optional[dict] = None,
        logits_soft_cap: Optional[float] = None,
        attn_type: str = "decoder",
        **extra_impl_args,
    ):
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type
        self.num_queries_per_kv = num_heads // num_kv_heads if num_kv_heads > 0 else 1
        self.page_size = 16  # Default; will be set by builder if available

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: TorchSDPAMetadata,
        output: Optional[torch.Tensor] = None,
        output_scale: Optional[torch.Tensor] = None,
        output_block_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass using SDPA with paged KV cache."""
        if output is None:
            output = torch.empty_like(query)

        # Profiling run: attn_metadata is None, just return empty output
        if attn_metadata is None:
            return output

        num_actual_tokens = attn_metadata.num_actual_tokens
        key_cache, value_cache = kv_cache.unbind(0)

        # Write K/V to cache using slot_mapping
        try:
            torch.ops._C_cache_ops.reshape_and_cache_flash(
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                key_cache,
                value_cache,
                attn_metadata.slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )
        except (AttributeError, TypeError):
            from vllm._C_cache_ops_stub import reshape_and_cache_flash
            reshape_and_cache_flash(
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                key_cache,
                value_cache,
                attn_metadata.slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )

        # Gather K/V from cache and compute attention per sequence
        query_start_loc = attn_metadata.query_start_loc
        seq_lens = attn_metadata.seq_lens
        block_table = attn_metadata.block_table
        batch_size = seq_lens.shape[0]
        page_size = self.page_size

        for i in range(batch_size):
            q_start = int(query_start_loc[i].item())
            q_end = int(query_start_loc[i + 1].item())
            seq_len = int(seq_lens[i].item())
            q_len = q_end - q_start

            # Get query for this sequence: [q_len, num_heads, head_size]
            q = query[q_start:q_end]

            # Gather K/V from paged cache for this sequence
            block_ids = block_table[i]  # [max_blocks]
            k_list = []
            v_list = []
            for pos in range(seq_len):
                block_idx = int(block_ids[pos // page_size].item())
                offset = pos % page_size
                k_list.append(key_cache[block_idx, offset])  # [num_kv_heads, head_size]
                v_list.append(value_cache[block_idx, offset])

            if not k_list:
                continue

            k_gathered = torch.stack(k_list, dim=0)  # [seq_len, num_kv_heads, head_size]
            v_gathered = torch.stack(v_list, dim=0)

            # Handle GQA by repeating KV heads
            if self.num_queries_per_kv > 1:
                k_gathered = k_gathered.repeat_interleave(self.num_queries_per_kv, dim=1)
                v_gathered = v_gathered.repeat_interleave(self.num_queries_per_kv, dim=1)

            # Reshape for SDPA: [1, num_heads, seq_len, head_dim]
            q_sdpa = q.transpose(0, 1).unsqueeze(0).float()   # [1, H, q_len, D]
            k_sdpa = k_gathered.transpose(0, 1).unsqueeze(0).float()  # [1, H, seq_len, D]
            v_sdpa = v_gathered.transpose(0, 1).unsqueeze(0).float()

            # Causal mask: only for prefill where q_len == seq_len
            is_causal = (q_len == seq_len)

            out = F.scaled_dot_product_attention(
                q_sdpa, k_sdpa, v_sdpa,
                is_causal=is_causal,
                scale=self.scale,
            )  # [1, H, q_len, D]

            # Reshape back and write to output
            out = out.squeeze(0).transpose(0, 1).to(query.dtype)  # [q_len, H, D]
            output[q_start:q_end] = out

        return output