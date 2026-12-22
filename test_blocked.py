
import sys
sys.path.insert(0, '/home/jarvis/vllm-avx1')

# Import the blocking module first
import block_cuda_deps

# Now try to import vLLM
print("\nAttempting to import vLLM...")
try:
    from vllm import LLM, SamplingParams
    print("✓ SUCCESS: vLLM imported with blocked dependencies!")
except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
