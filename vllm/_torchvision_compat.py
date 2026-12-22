
"""
Torchvision compatibility layer for AVX-only CPUs.
Handles missing C extensions gracefully.
"""

import torch
import warnings

# Suppress torchvision warnings about missing C extensions
warnings.filterwarnings("ignore", message="Failed to load extension")

def safe_torchvision_import():
    """Safely import torchvision components, handling missing C extensions."""
    try:
        import torchvision
        return torchvision
    except ImportError as e:
        # Create a minimal mock torchvision module
        class MockTorchvision:
            def __getattr__(self, name):
                # Return a dummy function for any attribute access
                def dummy_func(*args, **kwargs):
                    raise NotImplementedError(f"torchvision.{name} not available on AVX-only CPU")
                return dummy_func
        
        mock_tv = MockTorchvision()
        return mock_tv

def patch_torch_library():
    """Patch torch.library to handle missing operations gracefully."""
    original_register_fake = torch.library.register_fake
    
    def safe_register_fake(op, func=None, lib=None):
        """Safe version of register_fake that handles missing operations."""
        try:
            if lib is None:
                return original_register_fake(op, func)
            else:
                return original_register_fake(op, func, lib=lib)
        except (RuntimeError, AttributeError, TypeError) as e:
            # Operation not available, skip registration
            warnings.warn(f"Skipping registration for {op}: {e}")
            return None
    
    torch.library.register_fake = safe_register_fake

# Apply the patches
patch_torch_library()
