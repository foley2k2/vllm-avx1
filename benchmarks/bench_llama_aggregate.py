#!/usr/bin/env python3
"""Benchmark llama-server aggregate performance: 4 parallel requests, MTP enabled.

Measures both per-stream and aggregate token throughput for edge AI scenarios.
"""
import json
import time
import threading
import urllib.request

URL = "http://localhost:8081/completion"
N_PARALLEL = 4
N_PREDICT = 256

PROMPTS = [
    "Write a detailed explanation of how neural networks learn from data.",
    "Describe the process of photosynthesis in a tropical rainforest ecosystem.",
    "Explain the history of the internet from ARPANET to modern web services.",
    "What are the challenges and opportunities of renewable energy adoption?",
]


def single_request(prompt, results, idx):
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": N_PREDICT,
        "temperature": 0.7,
        "cache_prompt": False,
    }).encode()
    req = urllib.request.Request(URL, data=payload,
                                headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        d = json.loads(resp.read())
    t1 = time.perf_counter()

    timings = d.get("timings", {})
    pn = timings.get("predicted_n", 0)
    pms = timings.get("predicted_ms", 0)
    dn = timings.get("draft_n_accepted", 0)
    dt = timings.get("draft_n", 0)

    results[idx] = {
        "wall_s": t1 - t0,
        "tokens": pn,
        "decode_ms": pms,
        "decode_tps": pn / (pms / 1000) if pms else 0,
        "wall_tps": pn / (t1 - t0) if t1 > t0 else 0,
        "draft_accepted": dn,
        "draft_total": dt,
        "acceptance": dn / dt if dt else 0,
    }


def main():
    print(f"Benchmarking: {N_PARALLEL} parallel requests, {N_PREDICT} tokens each")
    print(f"MTP draft-mtp n-max=2, context 30k")
    print("=" * 70)

    # Warmup with a short request
    warmup_payload = json.dumps({
        "prompt": "Hi", "n_predict": 8, "temperature": 0.0, "cache_prompt": False,
    }).encode()
    req = urllib.request.Request(URL, data=warmup_payload,
                                headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=60)

    # Run parallel requests
    results = [None] * N_PARALLEL
    threads = []
    t_start = time.perf_counter()

    for i in range(N_PARALLEL):
        t = threading.Thread(target=single_request, args=(PROMPTS[i], results, i))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    t_total = time.perf_counter() - t_start

    # Report per-stream
    print(f"\n{'Stream':<8} {'Tokens':>7} {'Decode tok/s':>12} {'Wall tok/s':>10} {'Accept%':>8}")
    print("-" * 50)
    total_tokens = 0
    for i, r in enumerate(results):
        if r is None:
            print(f"{i:<8} FAILED")
            continue
        total_tokens += r["tokens"]
        print(f"{i:<8} {r['tokens']:>7} {r['decode_tps']:>12.1f} {r['wall_tps']:>10.1f} {r['acceptance']*100:>7.0f}%")

    # Aggregate
    print("-" * 50)
    avg_decode = sum(r["decode_tps"] for r in results if r) / N_PARALLEL
    agg_tps = total_tokens / t_total
    avg_accept = sum(r["acceptance"] for r in results if r) / N_PARALLEL
    print(f"Aggregate:  {total_tokens} tokens in {t_total:.2f}s = {agg_tps:.1f} tok/s total")
    print(f"Avg/stream: {avg_decode:.1f} tok/s decode, {avg_accept*100:.0f}% MTP acceptance")
    print(f"Wall time:  {t_total:.2f}s for all {N_PARALLEL} streams")


if __name__ == "__main__":
    main()