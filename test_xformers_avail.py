import xformers
print('xformers', xformers.__version__)
from xformers.ops import memory_efficient_attention
print('memory_efficient_attention available')