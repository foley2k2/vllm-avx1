#!/usr/bin/env python
import torch
print(f'CUDA capability: {torch.cuda.get_device_capability(0)}')
print(f'Device name: {torch.cuda.get_device_name(0)}')