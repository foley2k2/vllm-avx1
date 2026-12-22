#!/usr/bin/env python3
"""Diagnose conv3d failure on Pascal sm_61."""
import torch
import torch.nn.functional as F

print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("cudnn:", torch.backends.cudnn.version())
print("device:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))

# Mimic the patch_embed conv3d: Conv3d(in_channels=3, embed_dim, kernel_size=(2,16,16), stride=(2,16,16))
# pixel_values shape [1900, 1536] -> reshaped to patches. Let's use a realistic shape.
# Qwen3.5 vision: patch_size=16, temporal_patch_size=2, in_channels=3
# Input to conv3d is [batch, channels, frames, H, W] roughly

for dtype in [torch.float32, torch.float16, torch.bfloat16]:
    for backend_name in ["cudnn", "math"]:
        try:
            if backend_name == "cudnn":
                torch.backends.cudnn.enabled = True
            else:
                torch.backends.cudnn.enabled = False
            
            # conv3d: [N, C_in, D, H, W] -> [N, C_out, D_out, H_out, W_out]
            x = torch.randn(1, 3, 2, 32, 32, device="cuda", dtype=dtype)
            w = torch.randn(1152, 3, 2, 16, 16, device="cuda", dtype=dtype)
            y = F.conv3d(x, w, stride=(2, 16, 16))
            torch.cuda.synchronize()
            print(f"conv3d dtype={dtype} backend={'cudnn' if torch.backends.cudnn.enabled else 'math'}: OK shape={y.shape}")
        except Exception as e:
            print(f"conv3d dtype={dtype} backend={'cudnn' if torch.backends.cudnn.enabled else 'math'}: FAIL - {str(e)[:100]}")

# Also test conv2d as comparison
print("\n--- conv2d comparison ---")
for dtype in [torch.float32, torch.float16]:
    try:
        x = torch.randn(1, 3, 32, 32, device="cuda", dtype=dtype)
        w = torch.randn(1152, 3, 16, 16, device="cuda", dtype=dtype)
        y = F.conv2d(x, w, stride=16)
        torch.cuda.synchronize()
        print(f"conv2d dtype={dtype}: OK shape={y.shape}")
    except Exception as e:
        print(f"conv2d dtype={dtype}: FAIL - {str(e)[:100]}")