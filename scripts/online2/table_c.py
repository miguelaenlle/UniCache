#!/usr/bin/env python3
"""Table C: the closed loop on one period, every arm one continuous replay scored over all its hours.

  table_c.py <period> [--reps 1 2 3] [--tag x]        prints markdown

Arms: default; tuned once (w0-r<rep> kept); library switch only (runs/online2/loop/<period>-library<tag>-r<rep>);
full loop (…-full<tag>-r<rep>). Mean ± sample SD over repeats (repeat r starts from the tuned-once policy w0-r<r>).
"""
import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def f(xs, fmt=".1f", unit=""):
    if not xs:
        return "—"
    return f"{st.mean(xs):{fmt}} ± {st.stdev(xs):{fmt.lstrip('+')}}{unit}" if len(xs) > 1 else f"{xs[0]:{fmt}}{unit}"


def score(hours, base=None):
    n = sum(h["n"] for h in hours.values())
    out = {"n": n, "goodput": 100 * sum(h["good"] for h in hours.values()) / n, "latency": sum(h["e2e_ms"] for h in hours.values()) / n}
    if base:
        p99 = lambda h: h["ttft"][min(len(h["ttft"]) - 1, int(0.99 * len(h["ttft"])))]
        out["tail_hours"] = sum(1 for k, h in hours.items() if k in base and p99(h) > 1.10 * p99(base[k]))
        out["worse_hours"] = sum(1 for k, h in hours.items() if k in base and 100 * h["good"] / h["n"] <= 100 * base[k]["good"] / base[k]["n"] - 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("period")
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cont = ROOT / "runs/online2/cont" / args.period
    load = lambda p: json.loads(p.read_text()) if p.exists() else None
    base = load(cont / "default/hours.json")
    b = score(base)
    arms = {"Tuned once (the week-0 policy, kept)": [(r, load(cont / f"w0-r{r}/hours.json"), None) for r in args.reps]}
    for mode, label in (("library", "Library switch only (hourly check, best library policy, no agent)"), ("full", "Full loop (hourly check, switch, team re-tune with experience, gate)"),
                        ("full-noexp", "Full loop, team re-tune without experience")):
        rows = []
        for r in args.reps:
            d = ROOT / "runs/online2/loop" / f"{args.period}-{mode}{args.tag}-r{r}"
            rows.append((r, load(d / "replay/hours.json"), load(d / "schedule.json")))
        if any(h for _, h, _ in rows):
            arms[label] = rows
    once = {r: score(h)["goodput"] for r, h, _ in arms["Tuned once (the week-0 policy, kept)"] if h}
    print(f"| Arm | n | Goodput over the period | Lead over default | Lead over tuned once | Mean latency against default | Hours at least 1 pp below default | Hours with p99 first-token time over 1.10x default's | Policy swaps | Team re-tunes | Accepted by the gate | Team hours |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(f"| Default throughout (LRU, first come first served) | 1 | {b['goodput']:.1f}% | | | | | | 0 | 0 | | 0 |")
    for label, rows in arms.items():
        rows = [(r, score(h, base), s) for r, h, s in rows if h]
        if not rows:
            continue
        acc, mins = [], []
        for r, _, s in rows:
            a = m = 0
            for name in (s or {}).get("runs", []):
                res = load(ROOT / "runs/online2/agents" / name / "online2-result.json") or {}
                m += res.get("agent_minutes") or 0
            if s:
                logp = ROOT / "runs/online2/loop" / f"{args.period}-{'full' if 'Full loop (' in label else 'full-noexp' if 'without' in label else 'library'}{args.tag}-r{r}" / "log.jsonl"
                a = sum(1 for line in open(logp) if json.loads(line).get("accepted")) if logp.exists() else 0
            acc.append(a)
            mins.append(m / 60)
        print(f"| {label} | {len(rows)} | {f([s['goodput'] for _, s, _ in rows], '.1f', '%')} | {f([s['goodput'] - b['goodput'] for _, s, _ in rows], '+.1f', ' pp')} | "
              f"{f([s['goodput'] - once[r] for r, s, _ in rows if r in once], '+.1f', ' pp') if 'Tuned once' not in label else ''} | "
              f"{f([100 * (s['latency'] / b['latency'] - 1) for _, s, _ in rows], '+.0f', '%')} | {f([s['worse_hours'] for _, s, _ in rows], '.1f')} | {f([s['tail_hours'] for _, s, _ in rows], '.1f')} | "
              f"{f([len(s['schedule']) - 1 if s else 0 for _, _, s in rows], '.1f')} | {f([len(s['runs']) if s else 0 for _, _, s in rows], '.1f')} | {f(acc, '.1f') if 'Full' in label else ''} | {f(mins, '.1f') if 'Full' in label else '0'} |")


if __name__ == "__main__":
    main()
