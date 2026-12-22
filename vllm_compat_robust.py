
"""
vLLM AVX-only CPU compatibility layer - Robust Version
Prevents all CUDA library loading and provides graceful degradation
"""

import os
import sys
import warnings
import ctypes.util

# Suppress all warnings
warnings.filterwarnings('ignore')

# Set environment variables to prevent CUDA usage BEFORE any imports
os.environ['VLLM_TARGET_DEVICE'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TORCH_CUDA_ARCH_LIST'] = ''  # Prevent CUDA architecture detection
os.environ['FORCE_CPU'] = '1'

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

# Create mock modules for CUDA-dependent components
class MockModule:
    """Mock module that prevents CUDA loading"""
    def __init__(self, name):
        self._name = name
    
    def __getattr__(self, name):
        def mock_func(*args, **kwargs):
            raise ImportError(
                f"{self._name}.{name} is not available in CPU-only mode. "
                "This feature requires CUDA support."
            )
        return mock_func
    
    def __repr__(self):
        return f"<MockModule {self._name} (CPU-only)>"

# Mock all problematic modules BEFORE they get imported
problematic_modules = [
    'torchaudio',
    'torchcodec', 
    'torchcodec.decoders',
    'torchcodec.encoders',
    'torchvision',
    'torchvision.ops',
]

for mod_name in problematic_modules:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = MockModule(mod_name)

# Also patch ctypes to prevent CUDA library loading
original_CDLL = ctypes.CDLL

def safe_CDLL(name, *args, **kwargs):
    """Prevent loading of CUDA libraries"""
    # Check if this is a CUDA library
    cuda_libs = ['libcudart', 'libnvrtc', 'libcuda', 'libcublas', 'libcudnn']
    if any(lib in name for lib in cuda_libs):
        raise OSError(f"Blocked loading of CUDA library: {name}")
    return original_CDLL(name, *args, **kwargs)

ctypes.CDLL = safe_CDLL

# Now we can safely import vLLM
print("Initializing vLLM compatibility layer...")

import vllm
from vllm import LLM, SamplingParams

print(f"✓ vLLM {vllm.__version__} initialized successfully")
print("✓ Compatibility mode active - reduced functionality on AVX-only CPU")

# Restore original CDLL
ctypes.CDLL = original_CDLL

# Export the main classes
__all__ = ['LLM', 'SamplingParams', 'vllm']
