#!/usr/bin/env python3
"""Test Qwen3_VisionTransformer forward pass on Pascal (vLLM-native path)."""
import os, sys, traceback
os.environ.setdefault("VLLM_USAGE_SOURCE", "test")
sys.path.insert(0, '/home/jarvis/vllm-avx1')

import torch
from PIL import Image

# Disable cuDNN for conv3d on Pascal (patch embed uses F.conv3d)
torch.backends.cudnn.enabled = False

# Initialize minimal TP group so ColumnParallelLinear/RowParallelLinear work standalone
from vllm.distributed import parallel_state
parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)

from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer
from vllm.config import VllmConfig
from transformers import AutoConfig

MODEL_PATH = "/home/jarvis/.cache/huggingface/hub/models--InfiniCloud--Qwen3.5-9B-GPTQ-INT4-G128/snapshots/7c547e676b704a12ae979d8bc0458fbaf9ddae1f"

print("Loading config...")
hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
vision_config = hf_config.vision_config

# Build a minimal VllmConfig
try:
    vllm_config = VllmConfig()
except Exception as e:
    print(f"VllmConfig construction issue: {e}")
    vllm_config = None

print("Building Qwen3_VisionTransformer...")
try:
    visual = Qwen3_VisionTransformer(
        vision_config=vision_config,
        quant_config=None,
        prefix="visual",
    )
except TypeError as e:
    print(f"TypeError with kwargs: {e}")
    import inspect
    print(inspect.signature(Qwen3_VisionTransformer.__init__))
    raise

visual = visual.to("cuda", dtype=torch.float16).eval()
print("Vision transformer built. Params:", sum(p.numel() for p in visual.parameters()))

# Prepare a real image's pixel_values via the processor
from transformers import AutoProcessor
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
image = Image.open("/home/jarvis/vllm-avx1/test_images/image1.jpg").convert("RGB")
messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe."}]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=image, return_tensors="pt")
pixel_values = inputs["pixel_values"].to("cuda", dtype=torch.float16)
grid_thw = inputs["image_grid_thw"].to("cuda")
print("pixel_values:", pixel_values.shape, "grid_thw:", grid_thw.tolist())

print("Running vision forward...")
try:
    with torch.no_grad():
        out = visual(pixel_values, grid_thw=grid_thw)
    torch.cuda.synchronize()
    print(f"SUCCESS: vision output shape={out.shape} dtype={out.dtype}")
    print(f"Output stats: mean={out.float().mean().item():.4f} std={out.float().std().item():.4f}")
except Exception as e:
    print("FAILED:")
    traceback.print_exc()