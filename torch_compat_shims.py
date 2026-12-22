"""Compatibility shims for torch APIs missing in older versions.

This module patches torch.distributed.distributed_c10d to add GroupName,
which is needed by xformers 0.0.36 but doesn't exist in torch 2.6.0.
"""


def install_shims():
    """Install compatibility shims for missing torch APIs."""
    import torch.distributed.distributed_c10d as c10d
    
    # Add GroupName if it doesn't exist
    # Use a simple type alias that won't confuse torch's schema inference
    if not hasattr(c10d, 'GroupName'):
        # Just use str directly - this is what GroupName effectively is
        c10d.GroupName = str


# Auto-install on import
install_shims()