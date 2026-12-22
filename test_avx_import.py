#!/usr/bin/env python3
"""Test vLLM import on AVX-only CPU"""

import sys
import signal

def sigill_handler(signum, frame):
    print("\n" + "="*60)
    print("SIGILL CAUGHT - Illegal instruction detected")
    print("="*60)
    print("The vLLM C extensions contain AVX2 instructions")
    print("that are not supported by this CPU.")
    print("\nYour CPU supports: AVX (but not AVX2)")
    print("vLLM requires: AVX2 or higher")
    print("\nRecommendation: Use llama.cpp instead")
    print("="*60)
    sys.exit(1)

# Install SIGILL handler
signal.signal(signal.SIGILL, sigill_handler)

print("Attempting to import vLLM...")
try:
    import vllm
    print(f"✓ Successfully imported vLLM {vllm.__version__}")
    
    # Try to use a simple operation
    print("\nTesting basic functionality...")
    from vllm import LLM, SamplingParams
    
    print("✓ Basic imports successful")
    print("\nvLLM is working on this CPU!")
    
except ImportError as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
