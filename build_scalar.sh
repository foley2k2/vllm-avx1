#!/bin/bash
# Scalar-only build for AVX1 CPUs (no AVX2/AVX512)
set -e

cd "$(dirname "$0")"

# Activate virtual environment
source venv_avx1/bin/activate

# Force scalar compilation - NO AVX2, NO AVX512
export CXXFLAGS="-O2 -fPIC -DNDEBUG -DVLLM_NUMA_DISABLED -DVLLM_FORCE_SCALAR=1"
export CFLAGS="-O2 -fPIC -DNDEBUG -DVLLM_FORCE_SCALAR=1"

# Explicit compilers
export CXX=/usr/bin/g++
export CC=/usr/bin/gcc

# CPU-only target
export VLLM_TARGET_DEVICE=cpu
export MAX_JOBS=$(nproc)

echo "=== Scalar-Only Build Configuration ==="
echo "CXX: $CXX"
echo "CC: $CC"
echo "CXXFLAGS: $CXXFLAGS"
echo "VLLM_FORCE_SCALAR: 1 (forces scalar fallback)"
echo ""

# Clean previous build
echo "Cleaning previous build artifacts..."
rm -rf build/
rm -rf .deps/

# Build with explicit CMake configuration
echo "Starting scalar-only build..."
python setup.py build_ext --inplace 2>&1 | tee build_scalar.log

echo ""
echo "Build complete. Check build_scalar.log for details."
echo "Looking for .so files..."
find vllm -name "*.so" -ls 2>/dev/null || echo "No .so files found in vllm/"
find build -name "*.so" -ls 2>/dev/null | head -10
