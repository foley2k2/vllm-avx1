
import sys
import signal
import torch

def sigill_handler(signum, frame):
    print("\n" + "="*60)
    print("SIGILL CAUGHT - Illegal instruction detected")
    print("="*60)
    print("The C extensions contain AVX2 instructions")
    print("that are not supported by this CPU.")
    sys.exit(1)

signal.signal(signal.SIGILL, sigill_handler)

print("Testing vLLM functionality on AVX-only CPU...")
print("="*60)

try:
    import vllm
    print(f"✓ vLLM {vllm.__version__} imported")
    
    # Check if C extensions are available
    print(f"\ntorch.ops._C exists: {hasattr(torch.ops, '_C')}")
    
    if hasattr(torch.ops, '_C'):
        ops = [x for x in dir(torch.ops._C) if not x.startswith('_')]
        print(f"Available operations: {len(ops)}")
        
        # Try a simple operation
        print("\nTesting rms_norm operation...")
        try:
            input_tensor = torch.randn(4, 8)
            weight = torch.randn(8)
            result = torch.ops._C.rms_norm(input_tensor, weight, 1e-5)
            print(f"✓ rms_norm succeeded: {result.shape}")
        except Exception as e:
            print(f"✗ rms_norm failed: {e}")
    
    # Try to create a simple LLM
    print("\nTesting LLM creation...")
    try:
        from vllm import LLM, SamplingParams
        
        # Use a very small model
        llm = LLM(model="facebook/opt-125m", enforce_eager=True, dtype=torch.float32)
        print("✓ LLM instance created")
        
        # Try generation
        print("\nTesting generation...")
        outputs = llm.generate(["Hello"], SamplingParams(max_tokens=3))
        print(f"✓ Generated: {outputs[0].outputs[0].text}")
        
    except Exception as e:
        print(f"✗ LLM test failed: {e}")
        import traceback
        traceback.print_exc()

except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
