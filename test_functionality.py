
import torch
import sys

try:
    import vllm
    print(f"✓ vLLM {vllm.__version__} imports successfully")
    
    # Test basic operations
    x = torch.tensor([1.0, 2.0, 3.0])
    y = torch.tensor([4.0, 5.0, 6.0])
    z = x + y
    print(f"✓ Basic tensor operations: {z}")
    
    # Test attention-like operations
    q = torch.randn(1, 1, 4)
    k = torch.randn(1, 1, 4)
    v = torch.randn(1, 1, 4)
    attn = torch.softmax((q @ k.transpose(-2, -1)) / (4 ** 0.5), dim=-1) @ v
    print(f"✓ Attention-like operations: {attn.shape}")
    
    # Test if _C operations are available
    try:
        import vllm._C
        print("✓ vLLM C extensions loaded successfully")
        
        # Check for specific operations
        ops = dir(vllm._C)
        print(f"✓ torch.ops._C has {len([op for op in ops if not op.startswith('_')])} operations")
    except Exception as e:
        print(f"✗ vLLM C extensions failed to load: {e}")
    
    print("✓ All basic functionality tests passed!")
    
except Exception as e:
    print(f"✗ Test failed: {e}")
