
import sys
sys.path.insert(0, '/home/jarvis/vllm-avx1')

print("Testing robust compatibility layer...")

try:
    import vllm_compat_robust
    from vllm_compat_robust import LLM, SamplingParams
    
    print("✓ Successfully imported with robust compatibility layer")
    
    # Try to create a simple model
    print("\nCreating LLM instance...")
    llm = LLM(
        model="facebook/opt-125m",
        enforce_eager=True,
        dtype="float32",
        max_model_len=64
    )
    print("✓ LLM created!")
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
