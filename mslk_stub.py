"""Comprehensive stub for mslk package to satisfy xformers imports.

Provides dummy implementations of all classes and functions that xformers 
expects from mslk, allowing it to import without the actual mslk package.
"""
import sys
import types
import importlib.machinery


def install_mslk_stub():
    """Install a comprehensive mslk stub."""
    if 'mslk' in sys.modules:
        return  # Already installed
    
    # Create base module structure
    mslk = types.ModuleType('mslk')
    mslk.__spec__ = importlib.machinery.ModuleSpec('mslk', None)
    sys.modules['mslk'] = mslk
    
    attention = types.ModuleType('mslk.attention')
    attention.__spec__ = importlib.machinery.ModuleSpec('mslk.attention', None)
    sys.modules['mslk.attention'] = attention
    setattr(mslk, 'attention', attention)
    
    fmha = types.ModuleType('mslk.attention.fmha')
    fmha.__spec__ = importlib.machinery.ModuleSpec('mslk.attention.fmha', None)
    sys.modules['mslk.attention.fmha'] = fmha
    setattr(attention, 'fmha', fmha)
    
    # Create attn_bias submodule
    attn_bias = types.ModuleType('mslk.attention.fmha.attn_bias')
    attn_bias.__spec__ = importlib.machinery.ModuleSpec('mslk.attention.fmha.attn_bias', None)
    sys.modules['mslk.attention.fmha.attn_bias'] = attn_bias
    setattr(fmha, 'attn_bias', attn_bias)
    
    # Create dispatch submodule  
    dispatch = types.ModuleType('mslk.attention.fmha.dispatch')
    dispatch.__spec__ = importlib.machinery.ModuleSpec('mslk.attention.fmha.dispatch', None)
    sys.modules['mslk.attention.fmha.dispatch'] = dispatch
    setattr(fmha, 'dispatch', dispatch)
    
    # Create attn_bias_utils submodule
    attn_bias_utils = types.ModuleType('mslk.attention.fmha.attn_bias_utils')
    attn_bias_utils.__spec__ = importlib.machinery.ModuleSpec('mslk.attention.fmha.attn_bias_utils', None)
    sys.modules['mslk.attention.fmha.attn_bias_utils'] = attn_bias_utils
    
    # Add dummy classes and functions to attn_bias
    class DummyClass:
        pass
    
    # All the bias classes that xformers imports
    bias_classes = [
        '_GappySeqInfo', '_PaddedSeqLenInfo', '_SeqLenInfo', 'AttentionBias',
        'BlockDiagonalCausalFromBottomRightMask', 
        'BlockDiagonalCausalLocalAttentionFromBottomRightMask',
        'BlockDiagonalCausalLocalAttentionMask',
        'BlockDiagonalCausalLocalAttentionPaddedKeysMask',
        'BlockDiagonalCausalMask',
        'BlockDiagonalCausalWithOffsetGappyKeysMask',
        'BlockDiagonalCausalWithOffsetPaddedKeysMask',
        'BlockDiagonalGappyKeysMask',
        'BlockDiagonalLocalAttentionFromBottomRightGappyKeysMask',
        'BlockDiagonalLocalAttentionPaddedKeysMask',
        'BlockDiagonalMask',
        'BlockDiagonalPaddedKeysMask',
        'LocalAttentionFromBottomRightMask',
        'LowerTriangularFromBottomRightLocalAttentionMask',
        'LowerTriangularFromBottomRightMask',
        'LowerTriangularMask',
        'LowerTriangularMaskWithTensorBias',
        'PagedBlockDiagonalCausalLocalPaddedKeysMask',
        'PagedBlockDiagonalCausalWithOffsetGappyKeysMask',
        'PagedBlockDiagonalCausalWithOffsetPaddedKeysMask',
        'PagedBlockDiagonalGappyKeysMask',
        'PagedBlockDiagonalPaddedKeysMask',
        'VARLEN_BIASES'
    ]
    
    for cls_name in bias_classes:
        setattr(attn_bias, cls_name, DummyClass)
    
    # Add dummy functions to fmha
    def _dummy_func(*args, **kwargs):
        raise NotImplementedError("mslk stub function")
    
    fmha_funcs = [
        '_deserialize_bias', '_detect_lse_packed_or_raise', '_fMHA',
        '_memory_efficient_attention', '_memory_efficient_attention_backward',
        '_memory_efficient_attention_forward', '_memory_efficient_attention_forward_requires_grad',
        '_memory_efficient_attention_forward_torch_wrapper', 
        '_memory_efficient_attention_forward_torch_wrapper_meta',
        '_memory_efficient_attention_forward_torch_wrapper_with_bias',
        '_memory_efficient_attention_forward_torch_wrapper_with_bias_meta',
        '_OPS_LOOKUP', '_serialize_op', '_unserialize_op',
        'ALL_BW_OPS', 'ALL_FW_OPS', 'dispatch', 'Inputs',
        'memory_efficient_attention', 'memory_efficient_attention_backward',
        'memory_efficient_attention_forward', 'memory_efficient_attention_forward_requires_grad',
        'memory_efficient_attention_partial', 'merge_attentions'
    ]
    
    for func_name in fmha_funcs:
        setattr(fmha, func_name, _dummy_func)
    
    # Add classes that xformers imports directly from mslk.attention.fmha
    fmha_classes = [
        'AttentionBias', 'BlockDiagonalMask', 'LowerTriangularMask',
        'AttentionBwOpBase', 'AttentionFwOpBase', 'AttentionOp', 'AttentionOpBase',
    ]
    for cls_name in fmha_classes:
        setattr(fmha, cls_name, DummyClass)
    
    # Add operation classes
    op_classes = [
        'MemoryEfficientAttentionCkOp',
        'MemoryEfficientAttentionCutlassBlackwellOp',
        'MemoryEfficientAttentionCutlassFwdFlashBwOp',
        'MemoryEfficientAttentionCutlassOp',
        'MemoryEfficientAttentionFlashAttentionOp',
        'MemoryEfficientAttentionSplitKCkOp',
        'AttentionBwOpBase', 'AttentionFwOpBase', 'AttentionOp', 'AttentionOpBase'
    ]
    
    for cls_name in op_classes:
        setattr(fmha, cls_name, DummyClass)
    
    # Add dispatch functions
    dispatch_funcs = ['_dispatch_bw', '_dispatch_fw', '_ensure_op_supports_or_raise', 
                      '_get_use_fa3', '_set_use_fa3']
    for func_name in dispatch_funcs:
        setattr(dispatch, func_name, _dummy_func)


# Auto-install on import
install_mslk_stub()