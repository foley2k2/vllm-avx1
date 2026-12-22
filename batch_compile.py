#!/usr/bin/env python3
"""Batch compile FA2 kernels using the remote compilation endpoint."""

import json
import time
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ENDPOINT = "http://192.168.1.245:10000"
SOURCE_DIR = Path.home() / "vllm-avx1/.deps/vllm-flash-attn-src/csrc/flash_attn/src"
BUILD_DIR = Path.home() / "vllm-avx1/build/temp.linux-x86_64-cpython-313/vllm-flash-attn/CMakeFiles/_vllm_fa2_C.dir/csrc/flash_attn/src"

def submit_kernel(kernel_name: str) -> str:
    """Submit a kernel for compilation and return job ID."""
    source_file = SOURCE_DIR / f"{kernel_name}.cu"
    
    if not source_file.exists():
        raise FileNotFoundError(f"Source file not found: {source_file}")
    
    cuda_code = source_file.read_text()
    
    resp = requests.post(
        f"{ENDPOINT}/compile",
        json={"cuda_code": cuda_code},
        timeout=30
    )
    
    if resp.status_code == 423:
        # Queue full - wait and retry
        time.sleep(5)
        return submit_kernel(kernel_name)
    
    resp.raise_for_status()
    data = resp.json()
    return data["consumer_job_id"]

def poll_status(job_id: str, timeout: int = 300) -> dict:
    """Poll for job status until complete or timeout."""
    start = time.time()
    while time.time() - start < timeout:
        resp = requests.get(f"{ENDPOINT}/status/{job_id}", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        
        if data["status"] in ["complete", "failed"]:
            return data
        
        time.sleep(0.5)
    
    raise TimeoutError(f"Job {job_id} timed out after {timeout}s")

def get_output(job_id: str) -> dict:
    """Retrieve compilation output."""
    resp = requests.get(f"{ENDPOINT}/output/{job_id}", timeout=10)
    if resp.status_code == 200:
        return resp.json()
    return None

def compile_kernel(kernel_name: str) -> tuple[str, bool, str]:
    """Compile a single kernel and return (name, success, message)."""
    try:
        job_id = submit_kernel(kernel_name)
        status = poll_status(job_id)
        
        if status["status"] == "complete":
            output = get_output(job_id)
            msg = output.get("output", "No output message") if output else "No output"
            return (kernel_name, True, msg)
        else:
            return (kernel_name, False, f"Status: {status['status']}")
            
    except Exception as e:
        return (kernel_name, False, str(e))

def main():
    # Read pending kernels
    with open("/tmp/pending_kernels.txt") as f:
        kernels = [line.strip() for line in f if line.strip()]
    
    print(f"Compiling {len(kernels)} kernels using remote endpoint...")
    print(f"Endpoint: {ENDPOINT}")
    print()
    
    results = []
    
    # Use ThreadPoolExecutor for parallel submission (max 24 concurrent as per user)
    with ThreadPoolExecutor(max_workers=24) as executor:
        futures = {executor.submit(compile_kernel, k): k for k in kernels}
        
        for i, future in enumerate(as_completed(futures), 1):
            kernel_name, success, message = future.result()
            status = "✓" if success else "✗"
            print(f"[{i}/{len(kernels)}] {status} {kernel_name}: {message[:80]}")
            results.append((kernel_name, success))
    
    # Summary
    successful = sum(1 for _, s in results if s)
    failed = len(results) - successful
    
    print()
    print("=" * 60)
    print(f"Completed: {successful}/{len(results)} kernels compiled successfully")
    if failed > 0:
        print(f"Failed: {failed} kernels")
        for name, success in results:
            if not success:
                print(f"  - {name}")

if __name__ == "__main__":
    main()