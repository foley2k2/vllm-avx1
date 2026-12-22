import sys
sys.path.insert(0, '/home/jarvis/vllm-avx1')
# Check which ProcessorInputs class the model's dummy builder returns
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.multimodal.processing.dummy_inputs import ProcessorInputs as PI_dummy
import vllm.multimodal.profiling as prof
PI_prof = prof.ProcessorInputs

# MRO of the model builder
print("Qwen3VLDummyInputsBuilder MRO:")
for c in Qwen3VLDummyInputsBuilder.__mro__:
    print("  ", c.__module__ + "." + c.__name__)

# Which get_dummy_processor_inputs does it use?
m = Qwen3VLDummyInputsBuilder.get_dummy_processor_inputs
print("\nget_dummy_processor_inputs defined in:", m.__func__.__code__.co_filename if hasattr(m,'__func__') else m)

print("\nPI_dummy fields:", [f for f in dir(PI_dummy) if not f.startswith('_')])
print("PI_prof fields:", [f for f in dir(PI_prof) if not f.startswith('_')])