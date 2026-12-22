#!/usr/bin/env python3
"""Test Qwen2.5-0.5B with HF transformers directly to verify model weights are correct."""
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen2.5-0.5B-Instruct', 
    torch_dtype=torch.float16,
    device_map='cuda:0'
)
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')

inputs = tokenizer('The capital of France is', return_tensors='pt').to('cuda:0')
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    
text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f'HF transformers output: {repr(text)}')
print(f'Token IDs: {outputs[0].tolist()}')