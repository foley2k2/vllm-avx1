# Stub for vllm._C_stable_libtorch
# This module is not available on AVX-only CPUs
# Provides minimal functionality to allow imports to succeed

__version__ = "0.0.0-stub"

def is_available():
    """Check if stable libtorch is available"""
    return False

# Stub functions that raise informative errors
def get_version():
    raise NotImplementedError("Stable libtorch not available on AVX-only CPUs")
