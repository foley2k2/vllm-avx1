import sys
sys.path.insert(0, '/home/jarvis/vllm-avx1')
import vllm.multimodal.processing as p
print("processing.py file:", p.__file__)
import inspect
src = inspect.getsource(p.BaseProcessingInfo)
print("BaseProcessingInfo has get_allowed_mm_limits:", 'def get_allowed_mm_limits' in src)
print("BaseProcessingInfo has allowed_mm_limits:", 'allowed_mm_limits' in src)
# Show the relevant lines
for i, line in enumerate(src.split('\n')):
    if 'allowed_mm_limits' in line or 'def get_supported' in line:
        print(f"  L{i}: {line.strip()}")