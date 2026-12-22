#!/usr/bin/env python3
"""Benchmark llama-server with multiple prompts to get realistic MTP throughput."""
import json
import time
import urllib.request

PROMPTS = [
    "Write a short poem about the ocean.",
    "Explain how photosynthesis works in 3 sentences.",
    "What are the main differences between Python and Rust?",
    "Describe a futuristic city in detail.",
    "The history of computing started",
]

def bench(url, prompt, n_predict=128):
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.7,
        "cache_prompt": False,
    }).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req) as resp:
        d = json.loads(resp.read())
    t1 = time.perf_counter()
    
    timings = d.get("timings", {})
    pn = timings.get("predicted_n", 0)
    pms = timings.get("predicted_ms", 0)
    dn = timings.get("draft_n_accepted", 0)
    dt = timings.get("draft_n", 0)
    
    return {
        "wall_tps": pn / (t1 - t0) if t1 > t0 else 0,
        "decode_tps": pn / (pms / 1000) if pms else 0,
        "acceptance": dn / dt if dt else 0,
        "draft_accepted": dn,
        "draft_total": dt,
        "tokens": pn,
    }

url = "http://localhost:8081/completion"
print(f"{'Prompt':<45} {'Decode tok/s':>12} {'Accept%':>8} {'Draft':>10}")
print("-" * 80)

results = []
for p in PROMPTS:
    r = bench(url, p)
    results.append(r)
    print(f"{p[:44]:<45} {r['decode_tps']:>12.1f} {r['acceptance']*100:>7.0f}% {r['draft_accepted']:>4}/{r['draft_total']:<4}")

avg_tps = sum(r['decode_tps'] for r in results) / len(results)
avg_acc = sum(r['acceptance'] for r in results) / len(results)
print("-" * 80)
print(f"{'AVERAGE':<45} {avg_tps:>12.1f} {avg_acc*100:>7.0f}%")