import torch
import torch.nn.functional as F

# Test SDPA on Pascal (sm61) - should use non-MMA fallback
q = torch.randn(1, 8, 16, 64, device='cuda', dtype=torch.float16)
k = torch.randn(1, 8, 16, 64, device='cuda', dtype=torch.float16)
v = torch.randn(1, 8, 16, 64, device='cuda', dtype=torch.float16)

try:
    out = F.scaled_dot_product_attention(q, k, v)
    torch.cuda.synchronize()
    print('SDPA OK:', out.shape, out.dtype)
    # Check which backend was used
    from torch.nn.attention import SDPBackend, sdpa_kernel
    for backend in [SDPBackend.MATH, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION]:
        try:
            with sdpa_kernel(backend):
                F.scaled_dot_product_attention(q, k, v)
            torch.cuda.synchronize()
            print(f'  {backend}: works')
        except Exception as e:
            print(f'  {backend}: FAIL - {str(e)[:80]}')
except Exception as e:
    print('SDPA FAILED:', str(e)[:200])