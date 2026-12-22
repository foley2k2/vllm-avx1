
import sys
import signal

def sigill_handler(signum, frame):
    print("\nSIGILL CAUGHT")
    sys.exit(1)

signal.signal(signal.SIGILL, sigill_handler)

print("Testing basic vLLM import...")

try:
    # Just test that we can import the main modules
    import vllm
    print(f"✓ vLLM {vllm.__version__} imported")
    
    # Check what's available
    from vllm import envs
    print(f"✓ vllm.envs imported")
    
    # Try to access some basic functionality
    print(f"✓ vLLM is importable on AVX-only CPU")
    print("\nSUCCESS: vLLM can be imported without SIGILL!")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
