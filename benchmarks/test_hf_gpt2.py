#!/usr/bin/env python3
"""Check what HF transformers produces for gpt2 'Hello' prompt."""
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained('gpt2', torch_dtype=torch.float16)
model = model.to('cuda')
tokenizer = AutoTokenizer.from_pretrained('gpt2')

inputs = tokenizer('Hello', return_tensors='pt').to('cuda')
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=5, do_sample=False)
text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f'HF gpt2 "Hello": {repr(text)}')
print(f'Token IDs: {outputs[0].tolist()}')

# Also try with the exact same token IDs vLLM would use
input_ids = torch.tensor([[464]], device='cuda')  # 'Hello' in gpt2
with torch.no_grad():
    logits = model(input_ids).logits
next_token = logits[0, -1].argmax().item()
print(f'Next token after "Hello" (id=464): {next_token} = {repr(tokenizer.decode([next_token]))}')