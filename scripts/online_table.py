#!/usr/bin/env python3
"""Online serving table: one continuous replay per arm and repeat, policy swapped at hour boundaries.

  online_table.py [--speedup 2.9] [--reps 1 2 3] [--out results/online.md]

Trace: FreeInference hours 48-55 (traces/online/fi-h48-55.jsonl), 13,000 blocks. A policy tuned on hour w_i is
active during hour w_(i+2); hours 48 and 49 always run the default (LRU, first come first served).
Arms: default throughout; tuned once (the hour-48 policy kept for hours 50-55); re-tuned every hour from the
default; re-tuned every hour starting from the previous run's policy and notes. Runs: runs/online-agents/.
"""
import argparse
import json
import statistics as st
import subprocess
from pathlib import Path

from online_windows import per_window

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
HOURS = list(range(48, 56))


def selected(run):
    res = json.loads((run / "result.json").read_text())
    return str(run / "submissions" / f"{res['selected_submission']:03d}" / "policy.py"), res


def replay(name, schedule, x):
    out = ROOT / "runs/online/table" / f"{name}-x{x}"
    if not (out / "windows.json").exists():
        cmd = [str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(ROOT / "traces/online/fi-h48-55.jsonl"), "--blocks", "12999",
               "--speedup", str(x), "--timing-model", str(ROOT / "models/gh200-qwen3-32b-fp8-v4.json"), "--out", str(out), "--keep-requests",
               "--policy", "scheduled", "--params", json.dumps({"schedule": schedule}), "--joint"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{name}: {proc.stderr[-800:]}")
        w = per_window(out / "requests.jsonl", 3600, x)
        rs = [json.loads(line) for line in open(out / "requests.jsonl")]
        deploy = [r for r in rs if r.get("ttft_ms") is not None and r["arrival_time_ms"] / 1000.0 * x >= 7200]
        w["all"] = {"latency": sum(r["e2e_latency_ms"] for r in deploy) / len(deploy),
                    "over30": 100 * sum(r["ttft_ms"] > 30000 for r in deploy) / len(deploy),
                    "goodput": 100 * sum(r["ttft_ms"] <= 2000 and (r.get("itl_ms") is None or r["itl_ms"] <= 50) for r in deploy) / len(deploy)}
        (out / "windows.json").write_text(json.dumps(w))
        (out / "requests.jsonl").unlink()
    return json.loads((out / "windows.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speedup", type=float, default=2.9)
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", type=Path, default=ROOT / "results/online.md")
    args = ap.parse_args()
    x = args.speedup
    start = lambda k: k * 3600.0 / x * 1000.0  # engine clock (ms) at which hour 48 + k begins
    runs = ROOT / "runs/online-agents"
    arms = {"Default throughout (LRU, first come first served)": [("default", [[0, "lru_fcfs"]])]}
    notes = []
    for label, mode, static in (("Tuned once on hour 48 at the serving rate, kept for hours 50 to 55", "retune", True),
                                ("Re-tuned every hour at the serving rate, from the default", "retune", False),
                                ("Re-tuned every hour at that hour's knee load, from the default", "stress", False),
                                ("Re-tuned every hour at that hour's knee load, from the previous policy and notes", "experience", False)):
        reps = []
        for rep in args.reps:
            sched, ok = [[0, "lru_fcfs"]], True
            for k in range(2, 8):
                run = runs / f"fi-{mode}-w{0 if static else k - 2}-r{rep}"
                if not (run / "result.json").exists():
                    ok = False
                    break
                policy, res = selected(run)
                if res.get("policy_check") != "ok" or res["selected_submission"] == 0:
                    policy = "lru_fcfs"  # the run kept the default
                sched.append([start(k), policy])
            if ok:
                reps.append((f"{'static' if static else mode}-r{rep}", sched))
        if reps:
            arms[label] = reps
    offline = []
    for rep in args.reps:  # reference, not an online arm: tuned on hour 50 itself, which is inside the period it is scored on
        run = ROOT / f"runs/arms/fi-both-latency-r{rep}"
        if (run / "result.json").exists():
            offline.append((f"offline-h50-r{rep}", [[0, "lru_fcfs"], [start(2), selected(run)[0]]]))
    if offline:
        arms["Reference, not online: tuned once on hour 50 at its knee load, active from hour 50"] = offline
    lines = [f"# Online serving on eight continuous hours of FreeInference (simulator), {x}x, 13,000 blocks", "",
             "A policy tuned on hour w is active two hours later; hours 48 and 49 run the default in every arm. Agents edit",
             "eviction and scheduling, are scored on mean latency, and have 21 minutes (one hour of server time). Serving rate",
             "is the same in every hour. \"Knee load\": the lowest rate on a fixed grid at which LRU goodput on that hour, replayed",
             "alone, is under 80% (hours 48 to 53: 14x, 4.5x, 3.5x, 3.0x, 5.5x, 7x); only the tuning replay uses it.",
             "Cells: goodput in that hour, mean ± sample SD over repeats (one continuous replay per repeat).", "",
             "| Arm | n | " + " | ".join(f"Hour {h}" for h in HOURS[2:]) + " | Goodput, hours 50 to 55 | Mean latency, hours 50 to 55 | Requests waiting over 30 s |",
             "|---|---:|" + "---:|" * 9]
    f = lambda xs, unit="%", d=1: (f"{st.mean(xs):.{d}f} ± {st.stdev(xs):.{d}f}{unit}" if len(xs) > 1 else f"{xs[0]:.{d}f}{unit}")
    for label, reps in arms.items():
        ws = [replay(name, sched, x) for name, sched in reps]
        cells = [f([w[str(k)]["goodput"] for w in ws if str(k) in w]) for k in range(2, 8)]
        lines.append(f"| {label} | {len(ws)} | " + " | ".join(cells) + f" | {f([w['all']['goodput'] for w in ws])} | "
                     f"{f([w['all']['latency'] / 1000 for w in ws], ' s')} | {f([w['all']['over30'] for w in ws])} |")
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
