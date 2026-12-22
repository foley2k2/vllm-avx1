#!/usr/bin/env python3
"""Check what's different between manual generation and engine decode."""
import torch
from vllm import LLM, SamplingParams

print("Loading vLLM...")
llm = LLM(model='gpt2', dtype=torch.float16, gpu_memory_utilization=0.3,
          max_model_len=128, enforce_eager=True, disable_log_stats=True,
          enable_chunked_prefill=False)

worker = llm.llm_engine.model_executor.driver_worker
model_runner = worker.model_runner

# Hook execute_model to capture the full model_input for decode steps
call_count = [0]
captured_inputs = []
original_execute = model_runner.execute_model

def capture_decode_input(model_input, kv_caches, *args, **kwargs):
    call_count[0] += 1
    
    # Capture decode inputs (skip prefill)
    if hasattr(model_input, 'attn_metadata') and model_input.attn_metadata:
        meta = model_input.attn_metadata
        is_prefill = meta.prefill_metadata is not None
        
        if not is_prefill:
            # This is a decode step - capture everything
            captured_inputs.append({
                'step': call_count[0],
                'input_tokens': model_input.input_tokens.clone(),
                'input_positions': model_input.input_positions.clone() if hasattr(model_input, 'input_positions') else None,
                'seq_lens': meta.decode_metadata.seq_lens_tensor.clone() if hasattr(meta.decode_metadata, 'seq_lens_tensor') else None,
                'block_tables': meta.decode_metadata.block_tables.clone() if hasattr(meta.decode_metadata, 'block_tables') else None,
                'slot_mapping': meta.decode_metadata.slot_mapping.clone() if hasattr(meta.decode_metadata, 'slot_mapping') else None,
            })
    
    result = original_execute(model_input, kv_caches, *args, **kwargs)
    return result

model_runner.execute_model = capture_decode_input

# Generate using engine
print("\n=== Engine generation ===")
out_engine = llm.generate(['Hello'], SamplingParams(temperature=0.0, max_tokens=2))
print(f"Engine output: {repr(out_engine[0].outputs[0].text)}")
print(f"Engine tokens: {out_engine[0].outputs[0].token_ids}")

# Now manually replay the decode steps
print("\n=== Manual replay of decode steps ===")
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('gpt2')

for i, cap in enumerate(captured_inputs):
    print(f"\nDecode step {cap['step']}:")
    print(f"  Input tokens: {cap['input_tokens'].tolist()}")
    print(f"  Input positions: {cap['input_positions'].tolist() if cap['input_positions'] is not None else 'N/A'}")
    print(f"  Seq lens: {cap['seq_lens'].tolist() if cap['seq_lens'] is not None else 'N/A'}")
    print(f"  Block tables: {cap['block_tables'].tolist() if cap['block_tables'] is not None else 'N/A'}")
    print(f"  Slot mapping: {cap['slot_mapping'].tolist() if cap['slot_mapping'] is not None else 'N/A'}")

model_runner.execute_model = original_execute