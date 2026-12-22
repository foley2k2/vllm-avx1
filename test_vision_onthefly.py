#!/usr/bin/env python3
"""Qwen3.5-9B vision test with per-layer on-the-fly INT4 dequantize.

Pascal sm_61 strategy:
- cuDNN disabled (no conv3d engine on sm_61) -> math backend for patch embed
- FLA Triton kernels disabled -> torch reference impl for gated delta rule
- compressed-tensors full decompression OOMs (needs ~18GB) -> per-layer dequantize:
  unpack INT4 weight_packed + weight_scale to fp16 right before each matmul, free after.
  Peak memory = 1 layer's fp16 weights, fits in 12GB.
"""
import os, sys, traceback
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, '/home/jarvis/vllm-avx1')

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

# Pascal sm_61: cuDNN has no conv3d engine for fp16/fp32. Use math backend.
torch.backends.cudnn.enabled = False

# Pascal sm_61: FLA Triton kernels fail to compile (LLVM rounding error). Use torch ref impl.
import transformers.integrations.hub_kernels as _hk
_hk._PACKAGE_SUPPORTED_DEVICES['fla'] = tuple(d for d in _hk._PACKAGE_SUPPORTED_DEVICES.get('fla', ()) if d != 'cuda')

MODEL_PATH = "/home/jarvis/.cache/huggingface/hub/models--InfiniCloud--Qwen3.5-9B-GPTQ-INT4-G128/snapshots/7c547e676b704a12ae979d8bc0458fbaf9ddae1f"


def dequantize_pack_quantized(module):
    """Dequantize a pack-quantized INT4 group-symmetric weight to fp16.

    weight_packed: int32 [out, in/8], 8x int4 per int32 (little-endian nibble order)
    weight_scale:  fp16 [out, in/group_size]
    Returns fp16 weight of shape weight_shape.
    """
    packed = module.weight_packed            # [out, in//8] int32
    scale = module.weight_scale              # [out, groups] fp16
    orig_shape = tuple(module.weight_shape.tolist())  # [out, in]
    out_features, in_features = orig_shape

    group_size = 128
    num_bits = 4
    groups = in_features // group_size       # 32

    # Unpack int32 -> INT4 values, matching compressed_tensors.unpack_from_int32 exactly.
    # int32 viewed as uint8 gives 4 bytes per word; each byte holds 2 nibbles
    # (low nibble first, then high). Signed conversion is value - 8 (range [-8, 7]).
    rows, num_words = packed.shape
    nibbles = packed.contiguous().view(torch.uint8)              # [out, in//8 * 4] bytes
    # stack low & high nibble of each byte -> [out, words*4, 2]
    stacked = torch.stack((nibbles & 0xF, nibbles >> 4), dim=-1)
    weight_int = stacked.view(torch.int8).view(rows, -1)[:, :in_features] - 8

    # Dequantize: symmetric, no zero point. scale per group of 128.
    # Reshape weight to [out, groups, group_size] and scale to [out, groups, 1]
    weight_grouped = weight_int.to(torch.float16).reshape(out_features, groups, group_size)
    scale_expanded = scale.reshape(out_features, groups, 1).to(torch.float16)
    weight_fp16 = (weight_grouped * scale_expanded).reshape(out_features, in_features)
    return weight_fp16


def make_onthefly_forward(module):
    """Create a forward that dequantizes weight on-the-fly, does matmul, frees weight."""
    def forward(self, x):
        weight = dequantize_pack_quantized(self)
        try:
            output = F.linear(x, weight, bias=self.bias)
        finally:
            del weight
        return output
    return forward


def patch_compressed_layers(model):
    """Replace forward of every COMPRESSED linear layer with on-the-fly dequantize."""
    n = 0
    for name, module in model.named_modules():
        if (hasattr(module, 'quantization_status')
                and hasattr(module, 'weight_packed')
                and str(module.quantization_status).endswith('COMPRESSED')):
            module.forward = make_onthefly_forward(module).__get__(module)
            n += 1
    return n


print("Loading model...")
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH, dtype=torch.float16, device_map="cuda:0", trust_remote_code=True
)
model.eval()

# Remove the full-model decompress hook (OOMs on 12GB)
if hasattr(model, "ct_decompress_hook"):
    model.ct_decompress_hook.remove()
    delattr(model, "ct_decompress_hook")
    print("Removed ct_decompress_hook")

# Replace forward of every COMPRESSED linear layer with on-the-fly dequantize
n_replaced = patch_compressed_layers(model)
print(f"Replaced {n_replaced} compressed layers with on-the-fly dequantize forward")

import glob
image_paths = sorted(glob.glob("/home/jarvis/vllm-avx1/test_images/image*.jpg"))
print(f"Testing {len(image_paths)} images: {[os.path.basename(p) for p in image_paths]}")

successes = 0
for ipath in image_paths:
    image = Image.open(ipath)
    prompt = [{"type": "image"}, {"type": "text", "text": "Describe this image."}]
    messages = [{"role": "user", "content": prompt}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=image, return_tensors="pt").to("cuda")

    print(f"\n=== {os.path.basename(ipath)} ({image.size[0]}x{image.size[1]}) ===")
    try:
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=60)
        result = processor.decode(outputs[0], skip_special_tokens=True)
        # Strip the prompt echo, show just the generated part
        gen = result.split("assistant")[-1].replace("<think>", "").strip()
        print(gen[:400])
        if gen and not set(gen) <= set("!"):
            successes += 1
    except Exception as e:
        print(f"FAILED: {e}")
        traceback.print_exc()

print(f"\n=== SUMMARY: {successes}/{len(image_paths)} images produced coherent descriptions ===")