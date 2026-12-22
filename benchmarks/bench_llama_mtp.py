#!/usr/bin/env python3
"""Benchmark llama-server single-stream token rate with MTP."""
import json
import time
import urllib.request

url = "http://localhost:8081/completion"
payload = json.dumps({
    "prompt": "The capital of France is",
    "n_predict": 128,
    "temperature": 0.0,
    "cache_prompt": False,
}).encode()

req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
with urllib.request.urlopen(req) as resp:
    d = json.loads(resp.read())
t1 = time.perf_counter()

predicted = d.get("tokens_predicted", 0)
timings = d.get("timings", {})

print(f"Wall time: {t1-t0:.3f} s")
print(f"Tokens predicted: {predicted}")
print(f"Wall throughput: {predicted/(t1-t0):.1f} tok/s")

if timings:
    pn = timings.get("predicted_n", 0)
    pms = timings.get("predicted_ms", 0)
    if pn and pms:
        print(f"Server decode speed: {pn/(pms/1000):.1f} tok/s ({pn} tokens in {pms:.0f} ms)")
    dn = timings.get("draft_n_accepted", 0)
    dt = timings.get("draft_n", 0)
    if dt:
        print(f"MTP draft: {dn}/{dt} accepted ({100*dn/dt:.0f}% acceptance)")

print(f"\nText: {d.get('content', '')[:200]}")