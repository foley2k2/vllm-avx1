import xformers
print('xformers version:', xformers.__version__)
print('location:', xformers.__file__)
# Check if there's a cutlass-based memory_efficient_attention that doesn't need mslk
try:
    from xformers.ops import fmha
    print('fmha module:', fmha.__file__)
    # Look for cutlass ops
    import os
    fmha_dir = os.path.dirname(fmha.__file__)
    print('fmha contents:', os.listdir(fmha_dir))
except Exception as e:
    print('fmha error:', e)