"""Compatibility shims for torch internal modules missing in older versions.

This module creates minimal implementations of torch._opaque_base, 
torch._custom_class_base, and torch._library.opaque_object to allow vLLM 
to import with torch versions that don't have these modules yet.

These are only needed for torch.compile functionality which we disable anyway.
"""
import sys
import types


def install_shims():
    """Install compatibility shims for missing torch modules."""
    
    # Check if we need the shims
    try:
        import torch._custom_class_base
        return  # Newer torch, no shims needed
    except ImportError:
        pass
    
    try:
        import torch._opaque_base
        return  # Has opaque_base, no shims needed  
    except ImportError:
        pass
    
    # Create shim for torch._opaque_base
    opaque_base = types.ModuleType('torch._opaque_base')
    
    class OpaqueBase:
        """Minimal OpaqueBase implementation."""
        pass
    
    opaque_base.OpaqueBase = OpaqueBase
    sys.modules['torch._opaque_base'] = opaque_base
    
    # Create shim for torch._custom_class_base
    custom_class_base = types.ModuleType('torch._custom_class_base')
    
    class CustomClassBase:
        """Minimal CustomClassBase implementation."""
        pass
    
    custom_class_base.CustomClassBase = CustomClassBase
    sys.modules['torch._custom_class_base'] = custom_class_base
    
    # Create torch._library module if it doesn't exist
    if 'torch._library' not in sys.modules:
        library = types.ModuleType('torch._library')
        sys.modules['torch._library'] = library
    
    # Create shim for torch._library.opaque_object
    opaque_object = types.ModuleType('torch._library.opaque_object')
    
    def register_custom_class(*args, **kwargs):
        """No-op registration function."""
        pass
    
    def register_opaque_type(*args, **kwargs):
        """No-op registration function."""
        pass
    
    opaque_object.register_custom_class = register_custom_class
    opaque_object.register_opaque_type = register_opaque_type
    sys.modules['torch._library.opaque_object'] = opaque_object
    
    # Also attach to torch._library if it exists
    if hasattr(sys.modules.get('torch', None), '_library'):
        sys.modules['torch']._library.opaque_object = opaque_object


# Auto-install on import
install_shims()