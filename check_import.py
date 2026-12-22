import sys
sys.path.insert(0, '/home/jarvis/vllm-avx1')
try:
    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration
    print("qwen3_5 import OK")
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"IMPORT FAILED: {e}")