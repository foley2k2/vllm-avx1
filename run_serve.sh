#!/bin/bash
cd ~/vllm-avx1
find . -type f -name "*.pyc" -delete 2>/dev/null
source venv_py313/bin/activate
export PYTHONPATH=/home/jarvis/vllm-avx1
export VLLM_LOGGING_LEVEL=INFO
export CUDA_LAUNCH_BLOCKING=1
python3 -m vllm.entrypoints.openai.api_server \
  --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --served-model-name qwen35 \
  --dtype half \
  --gpu-memory-utilization 0.95 \
  --max-model-len 4096 \
  --max-num-seqs 32 \
  --allowed-local-media-path /tmp \
  --limit-mm-per-prompt image=1 \
  --enforce-eager \
  --host 127.0.0.1 --port 8000 \
  > /tmp/vllm_serve.log 2>&1