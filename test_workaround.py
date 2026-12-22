
import os
import sys
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Set environment for CPU-only operation
os.environ['VLLM_TARGET_DEVICE'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

# Mock torchaudio to prevent CUDA loading
class MockTorchaudio:
    def __getattr__(self, name):
        raise ImportError("torchaudio not available in CPU-only mode")

sys.modules['torchaudio'] = MockTorchaudio()

# Now try to import vLLM
try:
    from vllm import LLM, SamplingParams
    print("✓ Successfully imported vLLM LLM and SamplingParams")
    print("✓ vLLM is ready for use on AVX-only CPU (limited functionality)")
except Exception as e:
    print(f"✗ Failed to import vLLM: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
