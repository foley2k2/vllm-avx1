
import sys
sys.path.insert(0, '/home/jarvis/vllm-avx1')

# Import the compatibility layer first
import vllm_compat

print("\n" + "="*60)
print("Testing vLLM functionality with compatibility layer")
print("="*60)

try:
    from vllm_compat import LLM, SamplingParams
    
    print("\n✓ Successfully imported LLM and SamplingParams")
    
    # Try to create a simple model instance
    print("\nAttempting to create LLM instance...")
    print("(This may fail if C extensions are required)")
    
    # Use a very small model for testing
    llm = LLM(
        model="facebook/opt-125m",
        enforce_eager=True,
        dtype="float32",
        max_model_len=128,
        gpu_memory_utilization=0.01
    )
    
    print("✓ LLM instance created successfully!")
    
    # Try a simple generation
    print("\nTesting generation...")
    outputs = llm.generate(["Hello"], SamplingParams(max_tokens=3))
    print(f"✓ Generated: {outputs[0].outputs[0].text}")
    print("\n" + "="*60)
    print("SUCCESS: vLLM is working on AVX-only CPU!")
    print("="*60)

except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
    
    # Check if it's a fundamental limitation
    if "AVX" in str(e) or "illegal instruction" in str(e).lower():
        print("\nThis is a fundamental AVX2 compatibility limitation.")
        print("vLLM requires AVX2+ for full functionality.")
    
    sys.exit(1)
