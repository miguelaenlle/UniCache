#!/usr/bin/env python3
"""Closed loop with an hourly drift check (table C): one continuous replay of a period with policy swaps.

  loop.py --period E --rep 1 --start w0-r1 --mode library|full --interval 1 --persist 3 --window 1 --lookback 3
          [--max-retunes 3] [--no-experience]                                       (run from scripts/online2/)

Hour by hour. A check at the end of hour t - 1 (scripts/online2/detect.py) scores the deployed policy, the default and
every library policy on the last --window hours. After --persist degraded checks in a row drift is confirmed and:
  library  the loop switches to the best tail-safe library policy on that window (no agent)
  full     the same switch, and a team re-tune starts on the last --lookback hours (scripts/online2/tune_setup.py, one
           hour cap, experience pack unless --no-experience). The team works during hour t; its policy must pass a gate
           on hour t, replayed from an empty cache: p99 first-token time at most 1.10x the larger of the default's and
           the current policy's, and goodput at
           least 0.5 pp above the policy the loop switched to, or mean latency at least 2% lower with goodput not more
           than 0.5 pp lower. A policy that passes serves from hour t + 1 and joins the library; otherwise the switch stays.
One re-tune at a time, at most --max-retunes per run. Decisions use hourly scores of each policy replayed
continuously on its own (what a shadow replay of the log gives); the reported result is one continuous replay of the
whole period with the policies swapped at the hours decided (kvpolicy/policies/scheduled.py).
Full mode must be started from a shell where the Claude CLI is logged in. Log: runs/online2/loop/<name>/log.jsonl.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import detect
import hourly
import lib

ROOT = lib.ROOT
GATE_PP, GATE_LAT = 0.5, 0.02


def gate(cand, cur, default):
    if cand is None:
        return False
    tail = cand["ttft_p99_ms"] <= detect.GUARD * max(default["ttft_p99_ms"], cur["ttft_p99_ms"])
    better = cand["goodput_pct"] >= cur["goodput_pct"] + GATE_PP or \
        (cand["latency_mean_ms"] <= (1 - GATE_LAT) * cur["latency_mean_ms"] and cand["goodput_pct"] >= cur["goodput_pct"] - GATE_PP)
    return tail and better


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="E")
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--mode", required=True, choices=["library", "full"])
    ap.add_argument("--interval", type=int, required=True)
    ap.add_argument("--persist", type=int, required=True)
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--lookback", type=int, default=3)
    ap.add_argument("--max-retunes", type=int, default=3)
    ap.add_argument("--no-experience", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rule", default="floor", choices=["design", "lead", "floor"])
    ap.add_argument("--any-tail", action="store_true", help="a library policy may be switched to whatever its p99 (default: do no harm to the tail)")
    args = ap.parse_args()
    period = args.period
    name = f"{period}-{args.mode}{'-noexp' if args.no_experience else ''}{args.tag}-r{args.rep}"
    out = ROOT / "runs/online2/loop" / name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "w")
    m, hours = detect.load(period)
    avail = detect.AVAILABLE[period]
    cur, schedule, streak, retunes, runs = args.start, [[0, args.start]], 0, 0, []
    say = lambda e: (log.write(json.dumps(e) + "\n"), log.flush(), print(time.strftime("%T"), name, json.dumps(e), flush=True))
    for t in range(args.interval, hours, args.interval):
        c = detect.check(m, period, args.start, cur, t, args.window, args.rule, detect.FLOOR, not args.any_tail)
        if not c or not c["degraded"]:
            streak = 0
            continue
        streak += 1
        if streak < args.persist:
            continue
        streak = 0
        old, switch = cur, c["best"]
        e = {"hour": t, "why": c["why"], "lead": round(c["lead"], 2), "regret": round(c["regret"], 2), "old": old, "switch": switch}
        if switch != cur:
            cur = switch
            schedule.append([t, cur])
        if args.mode == "full" and retunes < args.max_retunes and t + 1 < hours and not (ROOT / "runs/online2/STOP").exists():
            retunes += 1
            cmd = [str(lib.PY), "tune_setup.py", "--period", period, "--t", str(t), "--deployed", old, "--switch", switch, "--lookback", str(min(args.lookback, t)),
                   "--reps", str(args.rep), f"--tag=-loop{args.tag}", "--library", *detect.library(m, period, args.start, t)]
            if runs:
                cmd += ["--prior-runs", *[str(r) for r in runs]]
            if args.no_experience:
                cmd.append("--no-experience")
            made = subprocess.run(cmd, capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip().splitlines()
            run = Path(made[-1]) if made and not made[-1].startswith("FAILED") else None
            e["run"] = run.name if run else None
            if run:
                subprocess.run([str(ROOT / "scripts/online2/run_tune.sh"), str(run)], cwd=ROOT)
                runs.append(run)
                res = json.loads((run / "online2-result.json").read_text()) if (run / "online2-result.json").exists() else None
                if res and res["policy"]:
                    g = res["gate"]
                    e["gate"] = {k: g[k] and {x: g[k][x] for x in ("goodput_pct", "latency_mean_ms", "ttft_p99_ms")} for k in ("default", "switch", "candidate")}
                    e["accepted"] = gate(g["candidate"], g["switch"], g["default"])
                    if e["accepted"]:
                        new = run.name
                        lib.RUNS[new], lib.ORIGIN[new] = run, f"team re-tune of this loop at hour {t}, on hours {t - min(args.lookback, t)} to {t - 1}"
                        (run / "result.json").write_text(json.dumps({"selected_submission": res["selected_submission"]}))  # so lib.policy() finds it
                        h = hourly.replay(ROOT / f"traces/online2/ch-{period}.jsonl", ROOT / "runs/online2/cont" / period / new, res["policy"])
                        m[new] = [h.get(str(i)) for i in range(hours)]
                        avail[new] = t + 1
                        cur = new
                        schedule.append([t + 1, cur])
                else:
                    e["accepted"] = False
        e["serving"] = cur
        say(e)
    sched = [[s * 3600000.0, "lru_fcfs" if p == "default" else str(lib.policy(p))] for s, p in schedule]
    (out / "schedule.json").write_text(json.dumps({"schedule": schedule, "files": sched, "retunes": retunes, "runs": [r.name for r in runs]}, indent=1))
    if len(schedule) == 1:  # no swap: the continuous replay of the starting policy is the result
        (out / "replay").mkdir(exist_ok=True)
        (out / "replay/hours.json").write_text((ROOT / "runs/online2/cont" / period / args.start / "hours.json").read_text())
    h = hourly.replay(ROOT / f"traces/online2/ch-{period}.jsonl", out / "replay", None, schedule=sched)
    n = sum(v["n"] for v in h.values())
    print(time.strftime("%T"), name, f"finished: {len(schedule) - 1} swaps, {retunes} re-tunes, goodput {100 * sum(v['good'] for v in h.values()) / n:.1f}%", flush=True)


if __name__ == "__main__":
    main()
