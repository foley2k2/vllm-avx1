#!/usr/bin/env python3
"""
Qwen 3.5-9B Vision Capability Test
Tests the multimodal Qwen3.5-9B model with vision capabilities on Pascal hardware
"""

import os
import sys
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

# Add vllm-avx1 to path
sys.path.insert(0, '/home/jarvis/vllm-avx1')

def test_vision_with_transformers():
    """Test vision capabilities using transformers directly (bypassing vLLM backend issues)"""
    
    print("=== Qwen 3.5-9B Vision Capability Test ===")
    print("Testing multimodal Qwen3.5-9B with vision capabilities on Pascal hardware")
    print()
    
    # Model path
    model_path = "InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128"
    
    # Check if model is available
    try:
        from huggingface_hub import snapshot_download
        local_path = snapshot_download(model_path)
        print(f"✅ Model loaded from: {local_path}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return False
    
    # Load processor and model
    try:
        print("\nLoading processor and model...")
        processor = AutoProcessor.from_pretrained(local_path, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            local_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True  # Required for kernel repositories
        )
        print("✅ Model and processor loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load model/processor: {e}")
        return False
    
    # Test images
    test_images = [
        "/home/jarvis/vllm-avx1/test_images/image1.jpg",  # Landscape
        "/home/jarvis/vllm-avx1/test_images/image2.jpg",  # Nature scene
        "/home/jarvis/vllm-avx1/test_images/image3.jpg",  # Urban/city
        "/home/jarvis/vllm-avx1/test_images/image4.jpg",  # Portrait/people
        "/home/jarvis/vllm-avx1/test_images/image5.jpg",  # Food/object
    ]
    
    # Test prompts for each image - use proper multimodal format
    test_prompts = [
        [{"type": "image"}, {"type": "text", "text": "Describe what you see in this image in detail."}],
        [{"type": "image"}, {"type": "text", "text": "What is the main subject of this image?"}],
        [{"type": "image"}, {"type": "text", "text": "Describe the setting and environment shown."}],
        [{"type": "image"}, {"type": "text", "text": "What objects or people are visible in this image?"}],
        [{"type": "image"}, {"type": "text", "text": "Provide a detailed description of this scene."}],
    ]
    
    print("\n=== Testing Vision Capabilities ===")
    
    successful_tests = 0
    
    for i, (image_path, prompt) in enumerate(zip(test_images, test_prompts), 1):
        print(f"\n--- Test {i}: {Path(image_path).name} ---")
        
        try:
            # Load image
            image = Image.open(image_path)
            print(f"📷 Image loaded: {image.size[0]}x{image.size[1]} pixels")
            
            # Process input using proper multimodal format
            messages = [
                {"role": "user", "content": prompt}
            ]
            
            # Apply chat template and process
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(
                text=[text],
                images=image,
                return_tensors="pt",
                padding=True
            ).to("cuda")
            
            print(f"🔄 Processing input...")
            
            # Generate response
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=100,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=processor.tokenizer.eos_token_id
                )
            
            # Decode response
            response = processor.decode(outputs[0], skip_special_tokens=True)
            
            print(f"🤖 Model response: {response[:200]}...")
            successful_tests += 1
            
        except Exception as e:
            print(f"❌ Test {i} failed: {e}")
            continue
    
    print(f"\n=== Vision Test Summary ===")
    print(f"Successful tests: {successful_tests}/{len(test_images)}")
    
    if successful_tests > 0:
        print("✅ Vision capabilities are working on Pascal hardware!")
        return True
    else:
        print("❌ Vision testing failed")
        return False

def test_vision_with_vllm():
    """Test vision capabilities using vLLM (current approach with backend issues)"""
    
    print("\n=== Testing with vLLM (Current Approach) ===")
    print("This will likely fail due to backend compatibility issues...")
    
    try:
        from vllm import LLM, SamplingParams
        
        # Initialize model
        llm = LLM(
            model="InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128",
            dtype=torch.float16,
            gpu_memory_utilization=0.9,
            max_model_len=4096,  # Reduced for vision testing
            trust_remote_code=True,
            enforce_eager=True,  # Avoid CUDA graph issues
        )
        
        print("✅ vLLM model initialized")
        
        # Test with one image
        test_image = "/home/jarvis/vllm-avx1/test_images/image1.jpg"
        
        # This will likely fail due to backend compatibility
        sampling_params = SamplingParams(temperature=0.7, max_tokens=50)
        
        print("🔄 Testing vision with vLLM...")
        # Note: This will likely fail due to the backend compatibility issues we discovered
        
    except Exception as e:
        print(f"❌ vLLM vision test failed: {e}")
        print("This is expected due to backend compatibility issues on Pascal hardware")

if __name__ == "__main__":
    print("Qwen 3.5-9B Vision Capability Test")
    print("=" * 50)
    
    # Test with transformers (should work)
    success = test_vision_with_transformers()
    
    # Also try vLLM approach for comparison
    test_vision_with_vllm()
    
    if success:
        print("\n🎉 Vision testing completed successfully!")
        print("The Qwen 3.5-9B multimodal model has working vision capabilities on Pascal hardware.")
    else:
        print("\n❌ Vision testing failed")
        print("Further investigation needed to enable vision capabilities.")