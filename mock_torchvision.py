
"""
Mock torchvision module for AVX-only CPUs
Prevents CUDA-dependent operations from being loaded
"""

import sys
import types

# Create a mock module
class MockTorchVisionModule(types.ModuleType):
    """Mock torchvision module that doesn't load CUDA dependencies"""
    
    def __getattr__(self, name):
        # Return mock functions for any attribute access
        def mock_func(*args, **kwargs):
            raise ImportError(
                f"torchvision.{name} is not available in AVX-only mode. "
                "This feature requires CUDA support."
            )
        return mock_func
    
    def __repr__(self):
        return "<MockTorchVisionModule (AVX-only mode)>"

# Install the mock BEFORE torchvision can be imported
if 'torchvision' not in sys.modules:
    sys.modules['torchvision'] = MockTorchVisionModule('torchvision')
    
# Also mock torchvision.ops specifically
if 'torchvision.ops' not in sys.modules:
    sys.modules['torchvision.ops'] = MockTorchVisionModule('torchvision.ops')

print("[AVX-only mode] Installed mock torchvision module")
