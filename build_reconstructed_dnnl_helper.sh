#!/bin/bash
set -e

cd /home/jarvis/vllm-avx1

# Set up the build environment for scalar fallback
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export CXXFLAGS="-mavx -O2 -fPIC -DNDEBUG -DVLLM_NUMA_DISABLED -DVLLM_FORCE_SCALAR"
export CFLAGS="-mavx -O2 -fPIC -DNDEBUG -DVLLM_NUMA_DISABLED -DVLLM_FORCE_SCALAR"
export VLLM_TARGET_DEVICE=cpu
export MAX_JOBS=$(nproc)

# Clean any existing build artifacts
rm -rf build/temp.linux-x86_64-cpython-314

# Run the build with the venv Python
/home/jarvis/vllm-avx1/venv_avx1/bin/python setup.py build_ext --inplace 2>&1 | tee build_reconstructed_dnnl_helper.log

echo "Build completed. Check build_reconstructed_dnnl_helper.log for details."
