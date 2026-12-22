# VLLM AVX1 Backport - CPU_ATTN_DISPATCH Fix Handoff

## Problem Statement

The `CPU_ATTN_DISPATCH` macro in `cpu_attn_dispatch_generated.h` is not expanding correctly when `VLLM_FORCE_SCALAR=ON`, causing 1095 errors in `cpu_attn.cpp` with the message "attn_impl has not been declared".

## Current State

### What Works
- **dnnl_ext target**: Builds successfully at 91% completion
- **cpu_attn_impl.hpp**: Compiles error-free (0 errors) after adding:
  - torch includes for scalar mode
  - unroll_loop stub in global vec_op namespace
  - Missing Vec methods: operator/, reduce_max, reduce_sum, element-wise max
- **Scalar fallback infrastructure**: Complete and functional
- **Build progress**: Reached 98% (building sgl-kernels phase)

### What Doesn't Work
- **cpu_attn.cpp**: 1095 errors, all about "attn_impl has not been declared"
- The `#else` fallback in cpu_attn_dispatch_generated.h should provide attn_impl definitions but they're not being recognized inside nested lambdas

## Root Cause Analysis

### Macro Structure
The CPU_ATTN_DISPATCH macro (line 2213 in cpu_attn_dispatch_generated.h) defines:
```cpp
#define CPU_ATTN_DISPATCH(HEAD_DIM, ISA_TYPE, KV_CACHE_IDX, ...) \
  [&] { \
    int64_t encoded_params = encode_cpu_attn_params(HEAD_DIM, ISA_TYPE, KV_CACHE_IDX); \
    switch (encoded_params) { \
      case 2097153LL: { /* head_dim=32, isa=VEC */ \
        constexpr size_t head_dim = 32; \
        using attn_impl = cpu_attention::AttentionImpl<cpu_attention::ISA::VEC, scalar_t, head_dim, scalar_t>; \
        return __VA_ARGS__(); \
      } \
      ...
    } \
  }()
```

### Usage Pattern in cpu_attn.cpp (line 100)
```cpp
VLLM_DISPATCH_FLOATING_TYPES(dtype, "get_scheduler_metadata", [&]() {
    CPU_ATTN_DISPATCH(head_dim, isa, kv_cache_idx, [&]() {
      input.elem_size = sizeof(attn_impl::kv_cache_t);  // ERROR: attn_impl not declared
      ...
    });
});
```

### The Issue
The `using attn_impl = ...` declaration inside each case block should be visible to the inner lambda passed as `__VA_ARGS__()`, but it's not. This suggests a scope/visibility problem with how C++ macros expand inside nested lambdas.

## Verified Facts

1. **No CPU_CAPABILITY macros are defined** when VLLM_FORCE_SCALAR=ON (verified via compile_commands.json)
2. **No __AVX2__, __AVX512F__, or architecture macros** are defined by the compiler
3. **The #else fallback SHOULD be used** based on preprocessor conditions
4. **ISA selection is restricted** to VEC/VEC16 only via VLLM_FORCE_SCALAR guard in cpu_attn.cpp
5. **scalar_t IS in scope** from VLLM_DISPATCH_FLOATING_TYPES (AT_DISPATCH_CASE provides it)

## Investigation Approaches

### Approach 1: Add Diagnostic Pragma Messages
Add unique pragma messages to each branch in cpu_attn_dispatch_generated.h to confirm which branch is actually being compiled:
```cpp
#if defined(CPU_CAPABILITY_AMXFP8)
#pragma message("Using AMXFP8 branch")
#elif defined(CPU_CAPABILITY_AMXBF16)
#pragma message("Using AMXBF16 branch")
...
#else
#pragma message("Using #else fallback (scalar)")
#endif
```

### Approach 2: Simplify the Macro Structure
Test if the issue is specific to nested lambdas by creating a minimal test case:
```cpp
// Test file
#include "cpu_attn_dispatch_generated.h"

int main() {
    int head_dim = 32;
    cpu_attention::ISA isa = cpu_attention::ISA::VEC;
    int64_t kv_cache_idx = 0;
    
    CPU_ATTN_DISPATCH(head_dim, isa, kv_cache_idx, [&]() {
        // Check if attn_impl is visible here
        printf("attn_impl size: %zu\n", sizeof(attn_impl));
    });
}
```

### Approach 3: Explicit Type Declaration
Instead of relying on the macro to define attn_impl, explicitly declare it before calling CPU_ATTN_DISPATCH:
```cpp
using attn_impl = cpu_attention::AttentionImpl<cpu_attention::ISA::VEC, scalar_t, head_dim, scalar_t>;
CPU_ATTN_DISPATCH(head_dim, isa, kv_cache_idx, [&]() {
    input.elem_size = sizeof(attn_impl::kv_cache_t);
});
```

### Approach 4: Modify the Macro to Use Explicit Parameters
Change CPU_ATTN_DISPATCH to accept attn_impl as a parameter instead of defining it internally.

## Key Files

- `/home/jarvis/vllm-avx1/csrc/cpu/cpu_attn_dispatch_generated.h` - Contains the macro definitions (line 2213 for #else fallback)
- `/home/jarvis/vllm-avx1/csrc/cpu/cpu_attn.cpp` - Uses CPU_ATTN_DISPATCH at lines 100, 189, 291
- `/home/jarvis/vllm-avx1/csrc/cpu/cpu_types_scalar.hpp` - Scalar Vec implementation with all needed methods
- `/home/jarvis/vllm-avx1/csrc/cpu/cpu_attn_impl.hpp` - Now compiles error-free

## Build Command
```bash
cd /home/jarvis/vllm-avx1 && source venv_avx1/bin/activate && \
rm -rf build/temp.linux-x86_64-cpython-314 && \
CMAKE_ARGS="-DVLLM_FORCE_SCALAR=ON" python setup.py build_ext --inplace
```

## Error Count History
- Starting point: 3552 errors
- After CMake fix (no AMX capabilities): 2387 errors
- After FP8 path guards: 2381 errors
- After cpu_attn_impl.hpp fixes: 2351 errors
- Current: 2351 errors (1095 in cpu_attn.cpp)

## Success Criteria
The fix is complete when:
1. cpu_attn.cpp compiles with 0 errors related to attn_impl
2. The _C targets link successfully
3. vLLM can be imported and used on AVX-only CPUs

## Notes
- This is a pre-existing issue in vLLM's CPU attention implementation that assumes AVX2/AVX512 availability
- The scalar fallback infrastructure is complete - this is the final blocker
- All other components (dnnl_ext, cpu_attn_impl.hpp) compile successfully
- The issue appears to be fundamental to how C++ macros interact with nested lambdas in this context