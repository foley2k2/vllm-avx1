#!/usr/bin/env python3
"""
Qwen3.5-9B Vision Capability Benchmark
Tests vision understanding with 5 diverse images
"""

import torch
from vllm import LLM, SamplingParams
from vllm.multimodal.inputs import MultiModalDataDict
from PIL import Image
import time

# Model configuration
MODEL_PATH = "InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128"

# Test images
TEST_IMAGES = [
    "/home/jarvis/vllm-avx1/test_images/image1.jpg",  # Random landscape
    "/home/jarvis/vllm-avx1/test_images/image2.jpg",  # Nature scene
    "/home/jarvis/vllm-avx1/test_images/image3.jpg",  # Urban/city scene
    "/home/jarvis/vllm-avx1/test_images/image4.jpg",  # Portrait/people
    "/home/jarvis/vllm-avx1/test_images/image5.jpg",  # Food/object
]

# Prompts for each image
PROMPTS = [
    "Describe what you see in this image in detail.",
    "What is happening in this scene?",
    "Describe the environment and any notable features.",
    "What do you observe about the person or subject in this image?",
    "Describe the food or object shown in this image.",
]

# Sampling parameters
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=500,  # Reasonable length for image descriptions
)

# Initialize LLM with vision support
print("Initializing Qwen3.5-9B with vision support...")
llm = LLM(
    model=MODEL_PATH,
    dtype=torch.float16,
    gpu_memory_utilization=0.90,
    max_model_len=8192,  # Reduced for vision tasks
    disable_async_output_proc=True,
    enforce_eager=False,
    limit_mm_per_prompt={"image": 1},  # Limit to 1 image per prompt
)

print(f"Model initialized. Testing vision capability with {len(TEST_IMAGES)} images...")
print("=" * 80)

# Test each image
results = []
for i, (image_path, prompt) in enumerate(zip(TEST_IMAGES, PROMPTS), 1):
    print(f"\n{'='*80}")
    print(f"Test {i}: {image_path}")
    print(f"Prompt: {prompt}")
    print("=" * 80)
    
    try:
        # Load image
        image = Image.open(image_path).convert("RGB")
        print(f"Image size: {image.size}")
        
        # Prepare multimodal input
        multi_modal_data = MultiModalDataDict({
            "image": [image]
        })
        
        # Generate response
        start_time = time.time()
        outputs = llm.generate(
            prompts=[prompt],
            sampling_params=sampling_params,
            multi_modal_data=multi_modal_data,
        )
        end_time = time.time()
        
        # Extract result
        output = outputs[0]
        generated_text = output.outputs[0].text
        generation_time = end_time - start_time
        
        print(f"\nGenerated description ({generation_time:.2f}s):")
        print("-" * 80)
        print(generated_text)
        print("-" * 80)
        
        results.append({
            "image": image_path,
            "prompt": prompt,
            "description": generated_text,
            "time": generation_time,
            "success": True
        })
        
    except Exception as e:
        print(f"\n❌ Error processing image {i}: {e}")
        results.append({
            "image": image_path,
            "prompt": prompt,
            "error": str(e),
            "success": False
        })

# Summary
print("\n" + "=" * 80)
print("VISION BENCHMARK SUMMARY")
print("=" * 80)

successful = sum(1 for r in results if r["success"])
failed = len(results) - successful

print(f"\nTotal tests: {len(results)}")
print(f"Successful: {successful}")
print(f"Failed: {failed}")

if successful > 0:
    avg_time = sum(r["time"] for r in results if r["success"]) / successful
    print(f"Average generation time: {avg_time:.2f}s")
    
    print("\nSuccessful descriptions:")
    for i, result in enumerate(results, 1):
        if result["success"]:
            print(f"\n{i}. {result['image']}")
            print(f"   {result['description'][:200]}...")

if failed > 0:
    print("\nFailed tests:")
    for i, result in enumerate(results, 1):
        if not result["success"]:
            print(f"\n{i}. {result['image']}")
            print(f"   Error: {result['error']}")

print("\n" + "=" * 80)
print("Vision benchmark complete!")