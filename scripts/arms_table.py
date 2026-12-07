#!/usr/bin/env python3
"""Experiment 1 table: what the agent may edit (eviction, scheduling, both) x the score it optimises.

  arms_table.py [--runs runs/arms] [--out results/arms.md] [--jobs 3]

Every finished run's selected policy (best tune score) is replayed on the held-out window at the
loads in EVAL. Gains are against LRU eviction with first come, first served admission on the same
window and load; mean +- sample SD over the repeats of a cell. "Worst class" is the largest loss of
goodput in any prompt-length or turn class, the place a policy that trades some requests for
others shows up.
"""
import argparse
import json
import re
import statistics as st
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))
from submit import policy_flags  # noqa: E402

PY = ROOT / "aisim/python/aisim/.venv/bin/python"
TIMING = ROOT / "models/gh200-qwen3-32b-fp8-v4.json"
EVAL = {"t1": ("unicache-t1.heldout.w240.jsonl", 12999, (0.5, 0.6), "T#1 held-out, 13,000 blocks"),
        "t2": ("unicache-t2.heldout.w420.jsonl", 7999, (1.0,), "T#2 held-out, 8,000 blocks"),
        "t3": ("unicache-t3.heldout.w420.jsonl", 12999, (1.365,), "T#3 held-out, 13,000 blocks"),
        "t7": ("unicache-t7.heldout.jsonl", 12999, (0.5, 0.6), "T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks"),
        "fi": ("fi.heldout.jsonl", 12999, (3.0, 3.5), "FreeInference held-out (coding agents, next hour), 13,000 blocks"),
        "ch": ("ch.heldout.jsonl", 12999, (11.0,), "Chutes held-out (chat, next 90 minutes), 13,000 blocks"),
        "bc": ("bc.heldout.jsonl", 12999, (0.12, 0.13), "Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks"),
        "bt": ("bt.heldout.jsonl", 12999, (0.14, 0.16), "Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks"),
        "mt": ("mt.heldout.jsonl", 12999, (0.2, 0.22), "Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks")}
ARM_LABEL = {"kv": "Eviction only", "sched": "Scheduling only", "both": "Both"}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def classes(r):
    n, turn = r["input_length"], r.get("turn_index", 0)
    return ("prompt<512" if n < 512 else "prompt 512-2k" if n < 2048 else "prompt 2k-4k" if n < 4096 else "prompt>=4k",
            "turn 1" if turn == 0 else "turns 2-5" if turn < 5 else "turns 6-20" if turn < 20 else "turns 21+")


def measure(path):
    rs = [json.loads(line) for line in open(path)]
    rs = [r for r in rs if r.get("ttft_ms") is not None]
    good = lambda r: r["ttft_ms"] <= 2000 and (r.get("itl_ms") is None or r["itl_ms"] <= 50)
    by = defaultdict(lambda: [0, 0])
    for r in rs:
        for c in classes(r):
            by[c][0] += 1
            by[c][1] += good(r)
    prompt = sum(r["input_length"] for r in rs)
    return {"n": len(rs), "goodput": 100 * sum(map(good, rs)) / len(rs),
            "e2e": sum(r["e2e_latency_ms"] for r in rs) / len(rs), "ttft": sum(r["ttft_ms"] for r in rs) / len(rs),
            "p99": pct([r["ttft_ms"] for r in rs], 0.99), "max": max(r["ttft_ms"] for r in rs),
            "hit": 100 * sum(min(r.get("first_admission_reused_input_tokens") or 0, r["input_length"]) for r in rs) / prompt,
            "classes": {c: [n, 100 * g / n] for c, (n, g) in by.items()},
            "sess": sessions(rs)}


def sessions(rs):
    """Per-session times. completion = first arrival to last token of the last turn (think time included);
    server = sum of the session's request latencies (think time excluded). Per-session values are kept, sorted by
    session id, so two replays of one trace can be compared session by session."""
    by = defaultdict(list)
    for i, r in enumerate(rs):
        by[r.get("session_id") or f"request_{i}"].append(r)
    ids = sorted(by)
    done = [max(r["terminal_time_ms"] for r in by[s]) - min(r["arrival_time_ms"] for r in by[s]) for s in ids]
    server = [sum(r["e2e_latency_ms"] for r in by[s]) for s in ids]
    turns = [len(by[s]) for s in ids]
    multi = [i for i, t in enumerate(turns) if t > 1]
    out = {"n": len(ids), "multi": len(multi), "turns": turns,
           "completion": [round(v) for v in done], "server": [round(v) for v in server]}
    for name, xs in (("completion", done), ("server", server)):
        out[name + "_mean"] = sum(xs) / len(xs)
        out[name + "_p50"], out[name + "_p95"], out[name + "_p99"] = pct(xs, 0.5), pct(xs, 0.95), pct(xs, 0.99)
        if multi:
            ys = [xs[i] for i in multi]
            out["multi_" + name + "_mean"], out["multi_" + name + "_p95"] = sum(ys) / len(ys), pct(ys, 0.95)
    return out


def replay(job):
    out, trace, blocks, speedup, flags = job
    cache = out / "measure.json"
    if not cache.exists() or '"sess"' not in cache.read_text():
        cmd = [str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(ROOT / "traces" / trace), "--blocks", str(blocks),
               "--speedup", str(speedup), "--timing-model", str(TIMING), "--out", str(out), "--keep-requests", "--sched-build", *flags]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return None
        cache.write_text(json.dumps(measure(out / "requests.jsonl")))
        for name in ("requests.jsonl", "execution-events.jsonl", "prediction.json"):
            (out / name).unlink(missing_ok=True)
    return json.loads(cache.read_text())


def ms(xs, unit=" pp", plus=True):
    if not xs:
        return "—"
    f = "+.1f" if plus else ".1f"
    return f"{st.mean(xs):{f}} ± {st.stdev(xs):.1f}{unit}" if len(xs) > 1 else f"{xs[0]:{f}}{unit}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs/arms")
    ap.add_argument("--out", type=Path, default=ROOT / "results/arms.md")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    ev = ROOT / "runs/arms-eval"
    jobs, meta = [], {}
    for fam, (trace, blocks, loads, _) in EVAL.items():
        for x in loads:
            for name, flags in (("lru", ["--policy", "lru"]), ("output_first", ["--policy", "output_first"])):
                key = (fam, x, name)
                jobs.append((ev / f"{fam}-x{x}-{name}", trace, blocks, x, flags))
                meta[len(jobs) - 1] = key
    for run in sorted(args.runs.iterdir()):
        m = re.fullmatch(r"(t\d|fi|ch|bc|bt|mt)-(kv|sched|both)-(goodput|latency_guard2|latency_guard|latency|session)(-data)?-r(\d+)", run.name)
        if not m or not (run / "result.json").exists():
            continue
        fam, arm, obj, data, rep = m.groups()
        res = json.loads((run / "result.json").read_text())
        if res.get("policy_check") != "ok":
            continue
        policy = run / "submissions" / f"{res['selected_submission']:03d}" / "policy.py"
        trace, blocks, loads, _ = EVAL[fam]
        for x in loads:
            jobs.append((ev / f"{run.name}-x{x}", trace, blocks, x, policy_flags(arm, policy)))
            meta[len(jobs) - 1] = (fam, x, (arm, obj, bool(data), int(rep), res["submissions"], res["selected_submission"]))
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(replay, jobs))
    base, cells, failed = {}, defaultdict(list), []
    for i, m in enumerate(results):
        fam, x, who = meta[i]
        if m is None:
            failed.append(jobs[i][0].name)  # never drop a run from its cell without saying so
            continue
        if isinstance(who, str):
            base[(fam, x, who)] = m
        else:
            cells[(fam, x, who[0], who[1], who[2])].append((who[3], m, who[4], who[5]))
    lines = ["# Experiment 1: what the agent may edit, and which score it optimises", "",
             "Simulator, held-out window, whole replay. Each cell: identical repeats of one single-agent run (30 submissions,",
             "60 minutes), policy selected by its own tune score. Gains are against LRU eviction with first come, first served",
             "admission; mean ± sample SD over runs. Worst class: the largest goodput loss in any prompt-length or turn class.", ""]
    for fam, (trace, blocks, loads, label) in EVAL.items():
        for x in loads:
            lru, of = base.get((fam, x, "lru")), base.get((fam, x, "output_first"))
            if lru is None:
                continue
            lines += [f"## {label}, {x}x", "",
                      f"LRU with first come, first served: goodput {lru['goodput']:.1f}%, mean latency {lru['e2e']:,.0f} ms, "
                      f"p99 first-token time {lru['p99'] / 1000:.1f} s, worst {lru['max'] / 1000:.1f} s. "
                      f"Output first: {of['goodput'] - lru['goodput']:+.1f} pp goodput, {100 * (of['e2e'] / lru['e2e'] - 1):+.0f}% latency.", "",
                      "| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |",
                      "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for arm in ("kv", "sched", "both"):
                for obj in ("goodput", "latency", "latency_guard", "latency_guard2", "session"):
                    for data in (False, True):
                        runs = sorted(cells.get((fam, x, arm, obj, data), []))
                        if not runs:
                            continue
                        ms_ = [m for _, m, _, _ in runs]
                        worst = [min(m["classes"][c][1] - lru["classes"][c][1] for c in lru["classes"] if c in m["classes"] and lru["classes"][c][0] >= 30)
                                 for m in ms_]
                        lines.append(
                            f"| {ARM_LABEL[arm]} | {obj} | {'yes' if data else 'no'} | {len(runs)} | {ms([m['goodput'] - lru['goodput'] for m in ms_])} | "
                            f"{ms([100 * (m['e2e'] / lru['e2e'] - 1) for m in ms_], '%')} | "
                            f"{ms([m['p99'] / 1000 for m in ms_], ' s', False)} | {ms([m['max'] / 1000 for m in ms_], ' s', False)} | "
                            f"{ms(worst)} | {ms([m['hit'] - lru['hit'] for m in ms_])} | {ms([s for _, _, s, _ in runs], '', False)} |")
            lines.append("")
    if failed:
        lines += ["", "**Replays that failed and are missing from the tables above:** " + ", ".join(failed)]
        print("FAILED REPLAYS:", failed, file=sys.stderr)
    args.out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
