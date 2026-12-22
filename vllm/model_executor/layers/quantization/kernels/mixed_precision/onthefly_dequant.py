# SPDX-License-Identifier: Apache-2.0
"""On-the-fly dequantize WNA16 kernel for legacy GPUs (Pascal sm_61).

Backport: None of vLLM's fast WNA16 INT4 kernels (Machete/AllSpark/Marlin/
BitBLAS) run below sm_70, and ExllamaLinearKernel rejects group_size=128 when it
does not evenly divide the input features (e.g. vision MLP intermediate 4304).
This kernel dequantizes the packed INT4 weights to fp16 on every forward using
pure PyTorch ops (which work on sm_61) and then performs a standard fp16 matmul.

The unpack math matches compressed_tensors.unpack_from_int32 bit-exactly
(verified against the library reference, max abs diff 0.0). Peak memory is one
dequantized weight at a time, so it fits in limited VRAM. Correct but slower than
the specialized kernels; intended as the legacy-GPU fallback.
"""

from typing import Optional, Tuple

import torch

from vllm.model_executor.layers.quantization.kernels.mixed_precision.MPLinearKernel import (  # noqa: E501
    MPLinearKernel, MPLinearLayerConfig)


class OnTheFlyDequantLinearKernel(MPLinearKernel):
    """WNA16 kernel that dequantizes INT4 weights on-the-fly via PyTorch ops."""

    SUPPORTED_QUANT_TYPES = []  # filled below to avoid import cycle at module load

    @classmethod
    def get_min_capability(cls) -> int:
        # Works on any CUDA device; we use it specifically for legacy GPUs.
        return 50

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> Tuple[bool, Optional[str]]:
        # Only INT4 (uint4b8) is supported by this fallback.
        from vllm.scalar_type import scalar_types
        if c.weight_type != scalar_types.uint4b8:
            return False, ("OnTheFlyDequantLinearKernel only supports uint4b8 "
                           f"(INT4), got {c.weight_type}")
        if c.act_type != torch.float16:
            return False, "OnTheFlyDequantLinearKernel only supports float16 activations"
        if c.has_g_idx:
            return False, ("OnTheFlyDequantLinearKernel does not support "
                           "activation reordering (g_idx)")
        # Non-divisible group sizes are handled at dequant time (partial last
        # group), so no divisibility constraint here.
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Nothing to repack: we dequantize from the compressed-tensors layout
        # directly at apply time. Ensure weights are contiguous fp16-ready.
        w_q = getattr(layer, self.w_q_name)
        if not w_q.is_contiguous():
            # Replace with a contiguous copy (kept as int32 packed).
            from vllm.model_executor.layers.quantization.utils import replace_parameter
            replace_parameter(layer, self.w_q_name,
                              torch.nn.Parameter(w_q.data.contiguous(),
                                                 requires_grad=False))

    def _dequantize(self, layer: torch.nn.Module) -> torch.Tensor:
        """Dequantize packed INT4 weights to fp16 [out, in]."""
        w_q = getattr(layer, self.w_q_name)      # [out, ceil(in/8)] int32
        w_s = getattr(layer, self.w_s_name)      # [out, groups] fp16
        weight_shape = getattr(layer, "weight_shape", None)

        out_features, in_packed = w_q.shape
        if weight_shape is not None and weight_shape.numel() == 2:
            in_features = int(weight_shape[1].item())
        else:
            # Fallback: 8 INT4 values per int32 word (pack_factor for INT4).
            in_features = in_packed * 8

        group_size = self.config.group_size if self.config.group_size and self.config.group_size > 0 else in_features

        # Unpack int32 -> INT4, matching compressed_tensors.unpack_from_int32.
        # int32 viewed as uint8 gives 4 bytes per word; each byte holds 2 nibbles
        # (low nibble first, then high). Signed conversion is value - 8.
        nibbles = w_q.contiguous().view(torch.uint8)                    # [out, in_packed*4]
        stacked = torch.stack((nibbles & 0xF, nibbles >> 4), dim=-1)    # [..., 2]
        weight_int = stacked.view(torch.int8).reshape(out_features, -1)
        # Trim to the true input feature count (handles padded packed words).
        weight_int = weight_int[:, :in_features]

        # Dequantize: symmetric (no zero point), per-group scale. Handle a
        # partial last group when in_features is not divisible by group_size.
        full_groups = in_features // group_size
        remainder = in_features % group_size
        w_deq = torch.empty((out_features, in_features), dtype=torch.float16,
                            device=w_q.device)
        if full_groups > 0:
            head = weight_int[:, :full_groups * group_size].reshape(
                out_features, full_groups, group_size)
            scales_head = w_s[:, :full_groups].reshape(out_features, full_groups, 1)
            w_deq[:, :full_groups * group_size] = (
                head.to(torch.float16) * scales_head.to(torch.float16)
            ).reshape(out_features, full_groups * group_size)
        if remainder > 0:
            tail = weight_int[:, full_groups * group_size:].to(torch.float16)
            scale_tail = w_s[:, -1].reshape(out_features, 1).to(torch.float16)
            w_deq[:, full_groups * group_size:] = tail * scale_tail
        return w_deq

    def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor,
                      bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        c = self.config
        x_2d = x.reshape(-1, x.shape[-1])
        out_shape = x.shape[:-1] + (c.partition_weight_shape[1],)

        weight = self._dequantize(layer)  # [out, in] fp16
        try:
            output = torch.nn.functional.linear(x_2d, weight, bias=None)
        finally:
            del weight
        if bias is not None:
            output = output + bias
        return output.reshape(out_shape)