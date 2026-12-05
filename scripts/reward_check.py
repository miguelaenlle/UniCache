#!/usr/bin/env python3
"""Who pays for a policy's goodput gain? GPU runs, policy against the LRU run of the same job.

  reward_check.py [--out results/reward-check.md]      (run from scripts/)

Per job: the gain under several objectives, how the first-token-time distribution moves,
how many requests gain or lose the latency target, and the same split by task and by prompt length.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import stage3_table as st

JOBS = [("3723269", "T#2 held-out, 8,000 blocks, 1.0x"), ("3723474", "T#2 held-out, 8,000 blocks, 1.0x"),
        ("3723683", "T#2 tune, 8,000 blocks, 0.9x"), ("3723909", "T#1 held-out, 13,000 blocks, 0.6x"),
        ("3724016", "T#1 held-out, 13,000 blocks, 0.6x"), ("3724142", "T#1 tune, 13,000 blocks, 0.5x"),
        ("3723599", "T#3 tune, 13,000 blocks, 1.365x")]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def good(r, ttft=2000.0):
    return r["ttft_ms"] <= ttft and (r.get("itl_ms") is None or r["itl_ms"] <= 50)


def measures(rows, keys):
    rs = [rows[k] for k in keys]
    tok = sum(r["input_length"] + r["output_length"] for r in rs)
    return {"goodput": 100 * sum(good(r) for r in rs) / len(rs),
            "goodput1": 100 * sum(good(r, 1000) for r in rs) / len(rs),
            "goodput4": 100 * sum(good(r, 4000) for r in rs) / len(rs),
            "tokgood": 100 * sum((r["input_length"] + r["output_length"]) for r in rs if good(r)) / tok,
            "ttft": sum(r["ttft_ms"] for r in rs) / len(rs), "e2e": sum(r["e2e_latency_ms"] for r in rs) / len(rs),
            "p50": pct([r["ttft_ms"] for r in rs], 0.5), "p90": pct([r["ttft_ms"] for r in rs], 0.9),
            "p99": pct([r["ttft_ms"] for r in rs], 0.99), "e2e99": pct([r["e2e_latency_ms"] for r in rs], 0.99)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=st.ROOT / "results/reward-check.md")
    args = ap.parse_args()
    obj, dist, task_rows, len_rows = [], [], [], []
    for job, label in JOBS:
        runs = []
        for d in sorted((st.ROOT / "runs/gpu").glob(f"replay-{job}-*")):
            meta = json.loads((d / "run.json").read_text())
            name, _, _, is_opaque = st.describe(meta["trace"])
            runs.append((meta["policy"], st.load(d / "requests.jsonl", name, is_opaque), name, is_opaque))
        lru = next(r for r in runs if r[0] == "lru")
        keys = set.intersection(*[set(r[1]) for r in runs])
        # task of a request: the part of the session id before "/" (read from the LRU run, whose ids are not opaque)
        task = {}
        for (sid, turn), r in lru[1].items():
            task[(sid, turn)] = None
        for line in open(next((st.ROOT / "runs/gpu").glob(f"replay-{job}-1")) / "requests.jsonl"):
            r = json.loads(line)
            if r.get("session_id"):
                task[(st.opaque(lru[2], r["session_id"]), r.get("turn_index", 0))] = r["session_id"].split("/")[0]
        base = measures(lru[1], keys)
        for policy, rows, _, _ in runs:
            if policy == "lru":
                continue
            m = measures(rows, keys)
            who = f"{label}: {policy}"
            obj.append(f"| {who} | {m['goodput'] - base['goodput']:+.1f} | {m['goodput1'] - base['goodput1']:+.1f} | "
                       f"{m['goodput4'] - base['goodput4']:+.1f} | {m['tokgood'] - base['tokgood']:+.1f} | "
                       f"{100 * (m['ttft'] / base['ttft'] - 1):+.0f}% | {100 * (m['e2e'] / base['e2e'] - 1):+.0f}% |")
            gained = sum(good(rows[k]) and not good(lru[1][k]) for k in keys)
            lost = sum(good(lru[1][k]) and not good(rows[k]) for k in keys)
            worse = sum(rows[k]["ttft_ms"] > lru[1][k]["ttft_ms"] + 1000 for k in keys)
            better = sum(rows[k]["ttft_ms"] < lru[1][k]["ttft_ms"] - 1000 for k in keys)
            n = len(keys)
            dist.append(f"| {who} | {base['p50']:,.0f} → {m['p50']:,.0f} | {base['p90']:,.0f} → {m['p90']:,.0f} | "
                        f"{base['p99']:,.0f} → {m['p99']:,.0f} | {base['e2e99']:,.0f} → {m['e2e99']:,.0f} | "
                        f"{100 * gained / n:.1f}% | {100 * lost / n:.1f}% | {100 * better / n:.1f}% | {100 * worse / n:.1f}% |")
            groups = defaultdict(list)
            for k in keys:
                groups[task.get(k) or "?"].append(k)
            for t, ks in sorted(groups.items()):
                a, b = measures(lru[1], ks), measures(rows, ks)
                task_rows.append(f"| {who} | {t} | {len(ks):,} | {a['goodput']:.1f}% → {b['goodput']:.1f}% | {b['goodput'] - a['goodput']:+.1f} | "
                                 f"{100 * (b['ttft'] / a['ttft'] - 1):+.0f}% | {100 * (b['e2e'] / a['e2e'] - 1):+.0f}% |")
            groups = defaultdict(list)
            for k in keys:
                L = lru[1][k]["input_length"]
                groups["1: under 500" if L < 500 else "2: 500 to 2,000" if L < 2000 else "3: 2,000 to 8,000" if L < 8000 else "4: 8,000 and over"].append(k)
            for t, ks in sorted(groups.items()):
                a, b = measures(lru[1], ks), measures(rows, ks)
                len_rows.append(f"| {who} | {t[3:]} | {len(ks):,} | {a['goodput']:.1f}% → {b['goodput']:.1f}% | {b['goodput'] - a['goodput']:+.1f} | "
                                f"{100 * (b['ttft'] / a['ttft'] - 1):+.0f}% | {100 * (b['e2e'] / a['e2e'] - 1):+.0f}% |")
    out = ["# Who pays for the goodput gain? GPU runs, policy against the LRU run of the same job", "",
           "Requests completed in every run of the job. Goodput = first token within 2 s and mean token gap within 50 ms.", "",
           "## Gain over LRU under different objectives", "",
           "| Job and policy | Goodput (2 s) pp | Goodput with a 1 s target, pp | with a 4 s target, pp | Token-weighted goodput, pp | Mean first-token time | Mean latency |",
           "|---|---:|---:|---:|---:|---:|---:|", *obj, "",
           "## First-token time distribution (LRU → policy, ms) and requests that change side", "",
           "| Job and policy | p50 | p90 | p99 | p99 latency | Gained the target | Lost the target | First token over 1 s sooner | over 1 s later |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|", *dist, "",
           "## By task", "", "| Job and policy | Task | Requests | Goodput LRU → policy | Change, pp | Mean first-token time | Mean latency |",
           "|---|---|---:|---:|---:|---:|---:|", *task_rows, "",
           "## By prompt length (tokens)", "", "| Job and policy | Prompt tokens | Requests | Goodput LRU → policy | Change, pp | Mean first-token time | Mean latency |",
           "|---|---|---:|---:|---:|---:|---:|", *len_rows, ""]
    args.out.write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
