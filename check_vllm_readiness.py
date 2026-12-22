#!/usr/bin/env python3
"""Check vLLM readiness for Pascal GPU."""
import sys
import torch

print("=== vLLM Pascal Readiness Check ===\n")

# 1. FA2 (just verified - should work)
try:
    import vllm.vllm_flash_attn as fa2
    print("✓ FA2 backend available")
except Exception as e:
    print(f"✗ FA2 failed: {e}")

# 2. XFormers fallback (known blocker - mslk missing)
try:
    import xformers.ops
    print("✓ XFormers imports")
    
    # Check if mslk is available
    try:
        from xformers.ops.fmha import cutlass_fav2  # or similar
        print("  ✓ XFormers FMHA kernels available")
    except:
        print("  ✗ XFormers FMHA kernels missing (mslk not available)")
except Exception as e:
    print(f"✗ XFormers failed: {e}")

# 3. Torch SDPA backend (known blocker - CPU-only in v0.8.5)
try:
    from vllm.attention.backends.torch_sdpa import TorchSDPAMetadataBuilder
    print("✓ Torch SDPA backend imports")
    # Check if it's GPU-compatible
    import inspect
    sig = inspect.signature(TorchSDPAMetadataBuilder.__init__)
    params = list(sig.parameters.keys())
    if 'input_builder' in params:
        param_type = sig.parameters['input_builder'].annotation
        if 'CPU' in str(param_type):
            print("  ✗ Torch SDPA is CPU-only (expects ModelInputForCPUBuilder)")
except Exception as e:
    print(f"✗ Torch SDPA failed: {e}")

# 4. Check _C ops registration
try:
    from vllm import _custom_ops
    # Try to access a few key ops
    ops_to_check = ['reshape_and_cache_flash', 'gelu_new']
    for op_name in ops_to_check:
        try:
            getattr(_custom_ops, op_name)
            print(f"✓ _C op '{op_name}' available")
        except AttributeError:
            print(f"✗ _C op '{op_name}' missing")
except Exception as e:
    print(f"✗ _C ops check failed: {e}")

# 5. Try to actually initialize an engine (smoke test)
print("\n=== Engine initialization smoke test ===")
try:
    from vllm import LLM, SamplingParams
    
    # Use a tiny model that should fit in VRAM
    print("Attempting to create LLM with gpt2 (tiny model)...")
    llm = LLM(
        model="gpt2",
        dtype=torch.float16,
        max_model_len=32,
        enforce_eager=True,  # avoid CUDA graph issues
        tensor_parallel_size=1,
    )
    print("✓ LLM engine initialized successfully")
    
    # Try a simple generation
    print("Testing generation...")
    outputs = llm.generate(["Hello"], SamplingParams(max_tokens=5))
    print(f"✓ Generation successful: {outputs[0].outputs[0].text[:50]}...")
    
except Exception as e:
    print(f"✗ Engine test failed: {e}")
    import traceback
    traceback.print_exc()

print("\n=== Readiness check complete ===")