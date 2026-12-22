import sys, dataclasses
sys.path.insert(0, '/home/jarvis/vllm-avx1')
from vllm.multimodal.processing.dummy_inputs import ProcessorInputs
print('ProcessorInputs fields:', [f.name for f in dataclasses.fields(ProcessorInputs)])