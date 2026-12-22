#!/usr/bin/env python3
"""Inspect compressed module attributes to build per-layer dequantize."""
import os, sys
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, '/home/jarvis/vllm-avx1')

import torch
from transformers import AutoModelForImageTextToText

MODEL_PATH = "/home/jarvis/.cache/huggingface/hub/models--InfiniCloud--Qwen3.5-9B-GPTQ-INT4-G128/snapshots/7c547e676b704a12ae979d8bc0458fbaf9ddae1f"

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH, dtype=torch.float16, device_map="cpu", trust_remote_code=True
)

# Find a compressed linear layer and inspect its attributes
count = 0
for name, module in model.named_modules():
    if hasattr(module, 'quantization_status') and hasattr(module, 'weight_packed'):
        print(f"=== {name} ({type(module).__name__}) ===")
        attrs = [a for a in dir(module) if not a.startswith('__')]
        relevant = [a for a in attrs if any(k in a for k in ['weight', 'scale', 'zero', 'quant', 'packed', 'gidx', 'shape'])]
        for a in sorted(relevant):
            try:
                v = getattr(module, a)
                if isinstance(v, torch.Tensor):
                    print(f"  {a}: Tensor shape={v.shape} dtype={v.dtype}")
                elif isinstance(v, (int, float, str, bool)) or v is None:
                    print(f"  {a}: {v}")
            except Exception as e:
                print(f"  {a}: <error {e}>")
        count += 1
        if count >= 2:
            break

# Also check the quantization scheme/args
print("\n=== Quantization args on first compressed layer ===")
for name, module in model.named_modules():
    if hasattr(module, 'quantization_scheme'):
        scheme = module.quantization_scheme
        print(f"scheme: {scheme}")
        if hasattr(scheme, 'weights'):
            w = scheme.weights
            print(f"weights args: type={w.type} num_bits={w.num_bits} symmetric={w.symmetric} group_size={w.group_size} strategy={w.strategy}")
        break