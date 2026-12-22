import inspect
from vllm.model_executor.custom_op import CustomOp
src = inspect.getsource(CustomOp.dispatch_forward)
print('has hasattr guard:', 'hasattr(self.__class__, "name")' in src)