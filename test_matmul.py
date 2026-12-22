import torch

# Test basic matmul on Pascal
a = torch.randn(768, 3072, device='cuda', dtype=torch.float16)
b = torch.randn(3072, 2048, device='cuda', dtype=torch.float16)
try:
    c = a @ b
    torch.cuda.synchronize()
    print('matmul OK:', c.shape, c.dtype)
except Exception as e:
    print('matmul FAILED:', str(e)[:300])

# Test cublasLt specifically (the failing path)
print("\n=== cuBLAS version ===")
print(torch.version.cuda)