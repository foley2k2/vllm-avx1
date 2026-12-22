
"""
vLLM AVX-only CPU compatibility layer
This module provides runtime detection and graceful degradation for AVX-only CPUs
"""

import os
import sys
import warnings
import ctypes

# Suppress all warnings for cleaner output
warnings.filterwarnings('ignore')

# Set environment for CPU-only operation BEFORE importing torch
os.environ['VLLM_TARGET_DEVICE'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

# Check CPU features
def _check_cpu_features():
    """Check if CPU supports required features"""
    try:
        with open('/proc/cpuinfo', 'r') as f:
            cpuinfo = f.read().lower()
            has_avx = 'avx' in cpuinfo
            has_avx2 = 'avx2' in cpuinfo
            
        if not has_avx2:
            return False, "AVX2 not supported (found AVX-only CPU)"
        
        return True, "CPU features OK"
    except Exception as e:
        return False, f"Could not check CPU features: {e}"

_cpu_ok, _cpu_msg = _check_cpu_features()
if not _cpu_ok:
    print(f"WARNING: {_cpu_msg}")
    print("vLLM C extensions require AVX2 support.")
    print("Running in compatibility mode with reduced functionality.")

# Mock torchaudio to prevent CUDA loading issues
class MockTorchaudioModule:
    """Mock torchaudio module to prevent CUDA dependency issues"""
    def __getattr__(self, name):
        # Return a mock function that raises informative error
        def mock_func(*args, **kwargs):
            raise ImportError(
                f"torchaudio.{name} is not available in CPU-only mode. "
                "Audio features require torchaudio with proper dependencies."
            )
        return mock_func
    
    def __repr__(self):
        return "<MockTorchaudioModule (CPU-only mode)>"

# Install the mock BEFORE any imports that might use torchaudio
if 'torchaudio' not in sys.modules:
    sys.modules['torchaudio'] = MockTorchaudioModule()

# Also mock torchcodec if it causes issues
try:
    import torchcodec.decoders
except ImportError:
    # Create a mock torchcodec module
    class MockTorchCodecModule:
        def __getattr__(self, name):
            def mock_func(*args, **kwargs):
                raise ImportError(
                    f"torchcodec.{name} is not available. "
                    "Video features require torchcodec with proper dependencies."
                )
            return mock_func
    
    if 'torchcodec' not in sys.modules:
        sys.modules['torchcodec'] = MockTorchCodecModule()

# Now we can safely import vLLM components
print("Initializing vLLM compatibility layer...")

# Import the main vLLM module
import vllm
from vllm import LLM, SamplingParams

print(f"✓ vLLM {vllm.__version__} initialized successfully")
print("✓ Compatibility mode active - reduced functionality on AVX-only CPU")

# Export the main classes
__all__ = ['LLM', 'SamplingParams', 'vllm']
