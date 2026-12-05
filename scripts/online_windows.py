#!/usr/bin/env python3
"""Per-window scores of one continuous replay (requests grouped by the window they arrived in).

  online_windows.py <requests.jsonl> --window-s 3600 --speedup 3.0
"""
import argparse
import json


def per_window(path, window_s, speedup):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("ttft_ms") is None:
            continue
        k = int(r["arrival_time_ms"] / 1000.0 * speedup // window_s)
        w = out.setdefault(k, {"n": 0, "good": 0, "e2e": 0.0, "ttft": [], "prompt": 0, "reused": 0})
        w["n"] += 1
        w["good"] += r["ttft_ms"] <= 2000 and (r.get("itl_ms") is None or r["itl_ms"] <= 50)
        w["e2e"] += r["e2e_latency_ms"]
        w["ttft"].append(r["ttft_ms"])
        w["prompt"] += r["input_length"]
        w["reused"] += min(r.get("first_admission_reused_input_tokens") or 0, r["input_length"])
    res = {}
    for k, w in sorted(out.items()):
        t = sorted(w["ttft"])
        res[k] = {"requests": w["n"], "goodput": 100 * w["good"] / w["n"], "latency": w["e2e"] / w["n"],
                  "p99": t[min(len(t) - 1, int(0.99 * len(t)))], "hit": 100 * w["reused"] / w["prompt"]}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("requests")
    ap.add_argument("--window-s", type=float, default=3600)
    ap.add_argument("--speedup", type=float, required=True)
    a = ap.parse_args()
    for k, w in per_window(a.requests, a.window_s, a.speedup).items():
        print(f"window {k}: requests {w['requests']}, goodput {w['goodput']:.1f}%, mean latency {w['latency']:,.0f} ms, p99 first token {w['p99'] / 1000:.1f} s, hit ratio {w['hit']:.1f}%")
