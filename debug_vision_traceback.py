#!/usr/bin/env python3
"""Get full traceback for the vision computation failure."""
import os, sys, traceback
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, '/home/jarvis/vllm-avx1')

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

# Pascal sm_61 fix: cuDNN has no conv3d engine for fp16/fp32 on this arch.
# Disable cuDNN so PyTorch uses the math backend for conv3d (verified working).
torch.backends.cudnn.enabled = False

# Pascal sm_61 fix: FLA's Triton kernels (gated_delta_rule etc.) fail to compile on
# sm_61 with "LLVM ERROR: Unsupported rounding mode for conversion". Force the pure-torch
# reference implementation by removing 'cuda' from FLA's supported devices. Correct but slower.
import transformers.integrations.hub_kernels as _hk
_hk._PACKAGE_SUPPORTED_DEVICES['fla'] = tuple(d for d in _hk._PACKAGE_SUPPORTED_DEVICES.get('fla', ()) if d != 'cuda')

MODEL_PATH = "/home/jarvis/.cache/huggingface/hub/models--InfiniCloud--Qwen3.5-9B-GPTQ-INT4-G128/snapshots/7c547e676b704a12ae979d8bc0458fbaf9ddae1f"

print("Loading model...")
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH, dtype=torch.float16, device_map="cuda:0", trust_remote_code=True
)
model.eval()
print("Model loaded. Device:", next(model.parameters()).device)

# Pascal 12GB fix: the ct_decompress_hook decompresses the full INT4 model to fp16
# on first forward, which OOMs (needs ~18GB). Remove the hook so the model stays
# quantized and runs through compressed-tensors' quantized kernels instead.
if hasattr(model, "ct_decompress_hook"):
    model.ct_decompress_hook.remove()
    delattr(model, "ct_decompress_hook")
    print("Removed ct_decompress_hook (keeping model quantized to avoid OOM)")

image = Image.open("/home/jarvis/vllm-avx1/test_images/image1.jpg")
prompt = [{"type": "image"}, {"type": "text", "text": "Describe this image."}]
messages = [{"role": "user", "content": prompt}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=image, return_tensors="pt").to("cuda")

print("Inputs:", {k: (v.shape if hasattr(v, 'shape') else v) for k, v in inputs.items()})

try:
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=20)
    print("SUCCESS:", processor.decode(outputs[0], skip_special_tokens=True))
except Exception as e:
    print("\n=== FULL TRACEBACK ===")
    traceback.print_exc()