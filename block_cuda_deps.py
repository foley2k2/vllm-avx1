
"""
Block torchaudio and other CUDA-dependent modules before they can be imported
"""

import sys
import os

# Set environment to prevent CUDA usage
os.environ['VLLM_TARGET_DEVICE'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

# Create a block list of modules that require CUDA
blocked_modules = [
    'torchaudio',
    'torchcodec',
    'torchvision.ops',
]

# Create mock modules that will raise informative errors
class BlockedModule:
    def __init__(self, name):
        self._name = name
    
    def __getattr__(self, attr):
        raise ImportError(
            f"Module '{self._name}' is blocked on AVX-only CPUs. "
            f"This module requires CUDA support which is not available."
        )

# Install the blocks BEFORE any imports happen
for mod_name in blocked_modules:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = BlockedModule(mod_name)

print("[AVX-only mode] Blocked CUDA-dependent modules:", ", ".join(blocked_modules))
