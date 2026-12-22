#!/usr/bin/env python3
"""Verify our on-the-fly dequantize matches compressed_tensors reference."""
import os, sys
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, '/home/jarvis/vllm-avx1')

import torch
from transformers import AutoModelForImageTextToText
from compressed_tensors.compressors.pack_quantized.base import (
    unpack_from_int32, dequantize as ct_dequantize,
)
from compressed_tensors.quantization import QuantizationArgs

MODEL_PATH = "/home/jarvis/.cache/huggingface/hub/models--InfiniCloud--Qwen3.5-9B-GPTQ-INT4-G128/snapshots/7c547e676b704a12ae979d8bc0458fbaf9ddae1f"

# Import our function (inline copy to avoid executing test_vision_onthefly's top-level model load)
import torch.nn.functional as F

def dequantize_pack_quantized(module):
    """Dequantize a pack-quantized INT4 group-symmetric weight to fp16."""
    packed = module.weight_packed
    scale = module.weight_scale
    orig_shape = tuple(module.weight_shape.tolist())
    out_features, in_features = orig_shape
    group_size = 128
    groups = in_features // group_size
    rows, num_words = packed.shape
    nibbles = packed.contiguous().view(torch.uint8)
    stacked = torch.stack((nibbles & 0xF, nibbles >> 4), dim=-1)
    weight_int = stacked.view(torch.int8).view(rows, -1)[:, :in_features] - 8
    weight_grouped = weight_int.to(torch.float16).reshape(out_features, groups, group_size)
    scale_expanded = scale.reshape(out_features, groups, 1).to(torch.float16)
    weight_fp16 = (weight_grouped * scale_expanded).reshape(out_features, in_features)
    return weight_fp16

print("Loading one layer to CPU...")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH, dtype=torch.float16, device_map="cpu", trust_remote_code=True
)

# Grab first compressed layer
target = None
for name, module in model.named_modules():
    if hasattr(module, 'weight_packed') and str(module.quantization_status).endswith('COMPRESSED'):
        target = (name, module)
        break

name, module = target
print(f"Testing layer: {name}")

# Our dequantize
ours = dequantize_pack_quantized(module)
print(f"Our output: shape={ours.shape} dtype={ours.dtype}")

# Reference: unpack then dequantize via compressed_tensors
packed = module.weight_packed
scale = module.weight_scale
orig_shape = tuple(module.weight_shape.tolist())
out_f, in_f = orig_shape

ref_unpacked = unpack_from_int32(packed, num_bits=4, shape=torch.Size(orig_shape), packed_dim=1)
print(f"Reference unpacked: shape={ref_unpacked.shape} dtype={ref_unpacked.dtype}")

# Reference dequantize (group strategy, symmetric, no zp)
args = QuantizationArgs(num_bits=4, type='int', symmetric=True, group_size=128, strategy='group')
ref_deq = ct_dequantize(x_q=ref_unpacked.to(torch.int32), scale=scale, zero_point=None, args=args, dtype=torch.float16)
print(f"Reference dequant: shape={ref_deq.shape} dtype={ref_deq.dtype}")

# Compare
if ours.shape == ref_deq.shape:
    diff = (ours.float() - ref_deq.float()).abs()
    print(f"\nMax abs diff: {diff.max().item():.6f}")
    print(f"Mean abs diff: {diff.mean().item():.6f}")
    print(f"Our sample [0,:8]: {ours[0,:8].tolist()}")
    print(f"Ref  sample [0,:8]: {ref_deq[0,:8].tolist()}")
    if diff.max().item() < 1e-3:
        print("\n✅ MATCH - dequantize is correct")
    else:
        print("\n❌ MISMATCH - dequantize differs from reference")
else:
    print(f"\n❌ SHAPE MISMATCH: ours={ours.shape} ref={ref_deq.shape}")