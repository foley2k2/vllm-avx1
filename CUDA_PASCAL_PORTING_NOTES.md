# CUDA Compute Capability 6.1 (Pascal) vs 7.0 (Volta) - Minimum Changes Required

## Key Difference Causing Build Failure

**atomicAdd for __half (FP16)** is only supported on compute capability 7.0 and higher.

From NVIDIA documentation:
> "The 16-bit `__half` floating-point version of `atomicAdd()` is only supported by devices of compute capability 7.x and higher."

## Minimum Changes Required for Pascal (sm_61) Support

### 1. atomicAdd Workaround for Half Precision

**Location**: Any CUDA kernel using `atomicAdd` with `__half` or `c10::Half` types

**Solution**: Provide a software implementation using atomicCAS (compare-and-swap):

```cpp
#ifdef __CUDA_ARCH__
#if __CUDA_ARCH__ < 700
// Software implementation of atomicAdd for half precision on compute capability < 7.0
__device__ __forceinline__ void atomicAdd(__half* address, __half val) {
    unsigned int *address_as_ui = reinterpret_cast<unsigned int *>(
        reinterpret_cast<char *>(address) - (reinterpret_cast<size_t>(address) & 2)
    );
    unsigned int old = *address_as_ui;
    unsigned int assumed;
    do {
        assumed = old;
        unsigned short hsum = reinterpret_cast<size_t>(address) & 2 
            ? (old >> 16) 
            : (old & 0xffff);
        hsum += __half2float(val);
        old = atomicCAS(address_as_ui, assumed, 
            reinterpret_cast<size_t>(address) & 2
                ? (old & 0xffff) | (hsum << 16)
                : (old & 0xffff0000) | hsum
        );
    } while (assumed != old);
}
#endif
#endif
```

**Source**: https://github.com/torch/cutorch/blob/master/lib/THC/THCAtomics.cuh

### 2. Files Requiring Changes in vLLM

Based on the build error, the following file needs the atomicAdd workaround:

- **csrc/moe/moe_wna16.cu** - Line 216 uses `atomicAdd(&output[...], ...)` with half precision

### 3. Other Potential Differences (Lower Priority)

From CUDA documentation, compute capability 7.0 adds:
- Tensor Cores (not required for basic functionality)
- Improved atomic operations for float2/float4 (optional optimization)
- Better warp-level synchronization primitives

**These are NOT required** for basic vLLM functionality on Pascal.

## Implementation Strategy

### Option A: Add Conditional Compilation (Recommended)

Add the atomicAdd workaround to a common header file and include it where needed:

```cpp
// In a common header (e.g., csrc/common_cuda_utils.cuh)
#ifdef __CUDA_ARCH__
#if __CUDA_ARCH__ < 700
// Software atomicAdd for half precision
__device__ __forceinline__ void atomicAdd(__half* address, __half val) {
    // ... implementation above ...
}
#endif
#endif
```

Then include this header in files that use atomicAdd with half precision.

### Option B: Disable Half Precision Paths

If the workaround is too complex, disable half precision code paths for Pascal:

```cpp
#if __CUDA_ARCH__ >= 700
// Enable half precision optimizations
atomicAdd(&output[idx], val);
#else
// Use float accumulation instead
float* output_float = reinterpret_cast<float*>(output);
atomicAdd(&output_float[idx], static_cast<float>(val));
#endif
```

## Testing Strategy

1. Build with the atomicAdd workaround
2. Test on Pascal GPU (sm_61)
3. Verify correctness against CPU reference implementation
4. Benchmark performance to ensure no regression

## References

- NVIDIA CUDA Programming Guide: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
- CUTorch atomicAdd implementation: https://github.com/torch/cutorch/blob/master/lib/THC/THCAtomics.cuh
- NVIDIA Forum discussion: https://forums.developer.nvidia.com/t/atomicadd-not-overloaded-for-c10-half/204474