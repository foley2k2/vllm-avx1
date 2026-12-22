
import sys
sys.path.insert(0, '/home/jarvis/vllm-avx1')

# Import the mock FIRST before anything else
import mock_torchvision

print("Mock torchvision installed")

# Now try to import vLLM
print("\nAttempting to import vLLM...")
try:
    from vllm import LLM, SamplingParams
    print("✓ SUCCESS: vLLM imported with mock torchvision!")
except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
