#!/usr/bin/env python3
"""Comprehensive attention trace: compare prefill vs decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook into the Attention layer to capture full details
attn_layer = model_runner.model.transformer.h[0].attn.attn
original_attn_forward = attn_layer.forward

call_count = [0]
traces = []

def trace_attention_detailed(*args, **kwargs):
    call_count[0] += 1
    
    trace = {
        'call': call_count[0],
        'args': [],
        'kwargs': {},
    }
    
    # Capture args
    for i, arg in enumerate(args):
        if isinstance(arg, torch.Tensor):
            trace['args'].append({
                'index': i,
                'shape': arg.shape,
                'dtype': str(arg.dtype),
                'device': str(arg.device),
                'mean': arg.float().mean().item() if arg.numel() > 0 else None,
                'std': arg.float().std().item() if arg.numel() > 0 else None,
            })
    
    # Capture kwargs
    for key, val in kwargs.items():
        if isinstance(val, torch.Tensor):
            trace['kwargs'][key] = {
                'shape': val.shape,
                'dtype': str(val.dtype),
                'device': str(val.device),
                'mean': val.float().mean().item() if val.numel() > 0 else None,
                'std': val.float().std().item() if val.numel() > 0 else None,
            }
        elif hasattr(val, '__len__') and len(val) < 20:
            trace['kwargs'][key] = val
    
    # Check if this is prefill or decode by looking at seq_lens
    if 'seq_lens' in kwargs:
        seq_lens = kwargs['seq_lens']
        if hasattr(seq_lens, 'tolist'):
            seq_lens_list = seq_lens.tolist()
        else:
            seq_lens_list = seq_lens
        trace['phase'] = 'PREFILL' if len(seq_lens_list) > 1 or seq_lens_list[0] > 1 else 'DECODE'
    
    result = original_attn_forward(*args, **kwargs)
    
    # Capture output
    if isinstance(result, torch.Tensor):
        trace['output'] = {
            'shape': result.shape,
            'dtype': str(result.dtype),
            'mean': result.float().mean().item() if result.numel() > 0 else None,
            'std': result.float().std().item() if result.numel() > 0 else None,
        }
    
    traces.append(trace)
    return result

attn_layer.forward = trace_attention_detailed

print("\n=== Generating ===")
out = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"\nFinal output: {repr(out[0].outputs[0].text)}")
print(f"Final tokens: {out[0].outputs[0].token_ids}")

attn_layer.forward = original_attn_forward

# Print detailed comparison
print("\n=== Attention Trace Comparison ===")
for trace in traces:
    print(f"\n--- Call #{trace['call']} ({trace.get('phase', 'UNKNOWN')}) ---")
    
    if trace['args']:
        print("Args:")
        for arg in trace['args']:
            print(f"  [{arg['index']}] shape={arg['shape']}, mean={arg['mean']:.6f}, std={arg['std']:.6f}")
    
    if trace['kwargs']:
        print("Kwargs:")
        for key, val in trace['kwargs'].items():
            if isinstance(val, dict):
                print(f"  {key}: shape={val['shape']}, mean={val['mean']:.6f}, std={val['std']:.6f}")
            else:
                print(f"  {key}: {val}")
    
    if 'output' in trace:
        out = trace['output']
        print(f"Output: shape={out['shape']}, mean={out['mean']:.6f}, std={out['std']:.6f}")