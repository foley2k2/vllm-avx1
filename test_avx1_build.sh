#!/bin/bash
# Test script to build vLLM with AVX1 support

cd /home/jarvis/vllm-avx1

# Try to build without AVX2 flags
export CXXFLAGS="-mavx -O2"  # AVX only, no AVX2
export CFLAGS="-mavx -O2"

echo "Attempting build with AVX-only flags..."
python setup.py build_ext --inplace 2>&1 | tee build_avx1.log

# Check for errors
if grep -q "error:" build_avx1.log; then
    echo "Build failed - check build_avx1.log"
    exit 1
else
    echo "Build completed - check for warnings"
    grep -i "warning" build_avx1.log | head -20
fi
