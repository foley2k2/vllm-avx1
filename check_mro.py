import sys
sys.path.insert(0, '/home/jarvis/vllm-avx1')
from vllm.model_executor.models.qwen3_5 import Qwen3_5ProcessingInfo
print("MRO:", [c.__name__ for c in Qwen3_5ProcessingInfo.__mro__])
print("has get_allowed_mm_limits:", hasattr(Qwen3_5ProcessingInfo, 'get_allowed_mm_limits'))
print("has allowed_mm_limits:", hasattr(Qwen3_5ProcessingInfo, 'allowed_mm_limits'))
# Where is get_allowed_mm_limits defined?
for c in Qwen3_5ProcessingInfo.__mro__:
    if 'get_allowed_mm_limits' in c.__dict__:
        print("get_allowed_mm_limits defined in:", c.__name__)
    if 'allowed_mm_limits' in c.__dict__:
        print("allowed_mm_limits defined in:", c.__name__, type(c.__dict__['allowed_mm_limits']))