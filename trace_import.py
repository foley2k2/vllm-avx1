
import sys
import traceback

# Monkey-patch ctypes.CDLL to trace what's being loaded
original_CDLL = ctypes.CDLL

def traced_CDLL(name, *args, **kwargs):
    print(f"Attempting to load: {name}")
    try:
        return original_CDLL(name, *args, **kwargs)
    except Exception as e:
        print(f"FAILED to load {name}: {e}")
        print("\nCall stack:")
        traceback.print_stack()
        raise

import ctypes
ctypes.CDLL = traced_CDLL

# Now try to import vllm
print("Importing vllm...")
try:
    from vllm import LLM
    print("SUCCESS")
except Exception as e:
    print(f"FAILED: {e}")
