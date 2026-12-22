#!/bin/bash
# Build script for vLLM with AVX-only support (no AVX2)
set -e

cd "$(dirname "$0")"

# Activate virtual environment
source venv_avx1/bin/activate

# Set compiler flags for AVX-only (NOT AVX2)
export CXXFLAGS="-mavx -O2 -fPIC -DNDEBUG -DVLLM_NUMA_DISABLED"
export CFLAGS="-mavx -O2 -fPIC -DNDEBUG"

# Use explicit compiler paths that work with CMake
export CXX=/usr/bin/g++
export CC=/usr/bin/gcc

# Disable any AVX2 detection in the build system
export VLLM_TARGET_DEVICE=cpu
export MAX_JOBS=$(nproc)

echo "=== AVX-Only Build Configuration ==="
echo "CXX: $CXX"
echo "CC: $CC"
echo "CXXFLAGS: $CXXFLAGS"
echo "CFLAGS: $CFLAGS"
echo "MAX_JOBS: $MAX_JOBS"
echo ""

# Clean previous build
echo "Cleaning previous build artifacts..."
rm -rf build/
rm -rf .deps/

# Build with explicit CMake configuration
echo "Starting build..."
python setup.py build_ext --inplace 2>&1 | tee build_avx1.log

echo ""
echo "Build complete. Check build_avx1.log for details."
echo "Looking for .so files..."
find vllm -name "*.so" -ls 2>/dev/null || echo "No .so files found"
