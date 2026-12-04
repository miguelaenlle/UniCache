#!/usr/bin/env python3
"""Compare a simulator replay with a GPU replay of the same trace window.

  compare_runs.py --sim runs/x/requests.jsonl --gpu runs/gpu/replay-N/requests.jsonl

Requests are matched by (session_id, turn_index). Only requests that completed
on both sides are compared. Goodput = TTFT <= 2 s and mean ITL <= 50 ms.
"""
import argparse
import gzip
import json


def load(path):
    out = {}
    for line in (gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)):
        r = json.loads(line)
        if r.get("terminal_status", "completed") != "completed" or r.get("ttft_ms") is None:
            continue
        out[(r.get("session_id"), r.get("turn_index", 0))] = r
    return out


def pct(values, q):
    values = sorted(values)
    return values[int(q * (len(values) - 1))] if values else float("nan")


def stats(rows):
    n = len(rows)
    ttft = [r["ttft_ms"] for r in rows]
    itl = [r["itl_ms"] for r in rows if r.get("itl_ms") is not None]
    prompt = sum(r["input_length"] for r in rows)
    reused = sum(min(r.get("first_admission_reused_input_tokens") or 0, r["input_length"]) for r in rows)
    good = sum(1 for r in rows if r["ttft_ms"] <= 2000 and (r.get("itl_ms") is None or r["itl_ms"] <= 50))
    return {"requests": n, "goodput_pct": 100 * good / n, "hit_ratio_pct": 100 * reused / prompt,
            "ttft_mean_ms": sum(ttft) / n, "ttft_p50_ms": pct(ttft, 0.5), "ttft_p90_ms": pct(ttft, 0.9),
            "itl_mean_ms": sum(itl) / len(itl) if itl else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    sim, gpu = load(args.sim), load(args.gpu)
    keys = sorted(set(sim) & set(gpu), key=str)
    s, g = stats([sim[k] for k in keys]), stats([gpu[k] for k in keys])
    print(f"{args.label}  matched {len(keys)} requests (sim {len(sim)}, gpu {len(gpu)})")
    print(f"{'metric':16s} {'sim':>10s} {'gpu':>10s} {'error':>9s}")
    for key in ("goodput_pct", "hit_ratio_pct", "ttft_mean_ms", "ttft_p50_ms", "ttft_p90_ms", "itl_mean_ms"):
        if key.endswith("_pct"):
            err = f"{s[key] - g[key]:+.1f} pp"
        else:
            err = f"{100 * (s[key] - g[key]) / g[key]:+.0f}%"
        print(f"{key:16s} {s[key]:10.1f} {g[key]:10.1f} {err:>9s}")
    print(json.dumps({"label": args.label, "matched": len(keys), "sim": s, "gpu": g}))


if __name__ == "__main__":
    main()
