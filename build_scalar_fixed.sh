
#!/bin/bash
set -e

cd /home/jarvis/vllm-avx1

# Use the venv Python
VENV_PYTHON="/home/jarvis/vllm-avx1/venv_avx1/bin/python"

# Clean previous build
rm -rf build/ .deps/

# Set up environment for scalar-only build
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export CXXFLAGS="-mavx -O2 -fPIC -DNDEBUG -DVLLM_NUMA_DISABLED -DVLLM_FORCE_SCALAR"
export CFLAGS="-mavx -O2 -fPIC -DNDEBUG -DVLLM_NUMA_DISABLED -DVLLM_FORCE_SCALAR"
export VLLM_TARGET_DEVICE=cpu
export MAX_JOBS=$(nproc)

# Build with scalar fallback using venv Python
$VENV_PYTHON setup.py build_ext --inplace 2>&1 | tee build_scalar_fixed.log

echo "Build complete. Check build_scalar_fixed.log for details."
