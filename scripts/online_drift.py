#!/usr/bin/env python3
"""Online serving with a drift check, a deploy gate and memory, on the whole Chutes trace (19 weekly windows).

  online_drift.py --rep 1 --speedup 8.0 [--minutes 30] [--last 17] [--tuner team|existing]     (run from scripts/)

Week 0 runs the default (LRU, first come first served). At the end of week k (k = 0..17) the loop looks at that
week's slice (traces/online/chw-t<k>.jsonl: the busiest 3,000 consecutive requests before day 6; week 17 has only
1,294, split 2:1 like the others) and decides which
policy serves week k+1. All thresholds are fixed here, before any run:

  1. Drift check: replay the slice under the default and under the deployed policy.
       harm       deployed goodput at least HARM_PP below the default's, or its p99 first-token time over
                  GUARD x the default's            -> fall back to the default at once
       no lead    deployed goodput less than LEAD_PP above the default's while the default is under HEADROOM %
                                                    -> look for a better policy (step 2)
       otherwise  keep the deployed policy; no agent runs
  2. Memory first: every policy deployed earlier is replayed on the gate part of the slice (its last 1,000
     requests). The best one that passes the gate is deployed again, with no agent run.
  3. Otherwise re-tune: the team (agent/run_glia.sh; eviction and scheduling, mean latency with the p99 limit,
     --minutes each, the cap is in its task text) tunes on the first 2,000 requests of the slice, starting from
     the deployed policy (after a fall-back: the policy just dropped; with nothing deployed: the last accepted one)
     and the notes of the last tuning run. A policy dropped by a fall-back is not reused in the same step.
  4. Deploy gate, on the last 1,000 requests, which the tuner never saw: the candidate replaces the current policy
     only if it is tail-safe (p99 at most GUARD x the default's) and better: goodput at least GATE_PP higher, or
     mean latency at least GATE_LAT lower with goodput not more than GATE_PP lower.

Every decision is appended to runs/online-drift/r<rep>/log.jsonl; a restarted run continues after the last entry.
--tuner existing replaces step 3 by the policy an earlier single-agent run tuned on the same slice
(runs/online-agents/chw-retune-w<k>-r<rep>): a dry run of the loop with no agent runs.
The team tuner must be started from a shell where the Claude CLI is logged in.
Whole weeks are scored by scripts/online_drift_table.py.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
TIMING = ROOT / "models/gh200-qwen3-32b-fp8-v4.json"
ONLINE = ROOT / "traces/online"
BLOCKS = 12999
HARM_PP, LEAD_PP, HEADROOM, GUARD = 1.0, 1.0, 90.0, 1.10
GATE_PP, GATE_LAT = 0.5, 0.02
TUNE_N, GATE_N = 2000, 1000
KEYS = ("requests", "goodput_pct", "latency_mean_ms", "ttft_p99_ms")


def split(k):
    """The slice of week k, its first TUNE_N requests (tuning) and its last GATE_N (gate), times restarted at 0."""
    whole = ONLINE / f"chw-t{k}.jsonl"
    a, b = ONLINE / f"chw-t{k}-tune.jsonl", ONLINE / f"chw-t{k}-gate.jsonl"
    if not (a.exists() and b.exists()):
        rows = [json.loads(line) for line in open(whole)]
        cut = TUNE_N if len(rows) == TUNE_N + GATE_N else 2 * len(rows) // 3  # a short last slice: same 2:1 split
        for path, part in ((a, rows[:cut]), (b, rows[cut:])):
            t0 = part[0]["timestamp"]
            with open(path, "w") as f:
                for r in part:
                    f.write(json.dumps({**r, "timestamp": r["timestamp"] - t0}, separators=(",", ":")) + "\n")
    link = ROOT / "traces" / b.name  # agent/finalize.py looks for the held-out file by name under traces/
    if not link.is_symlink():
        link.symlink_to(Path("online") / b.name)
    return whole, a, b


def shadow(out: Path, trace: Path, x: float, policy):
    """Replay `trace` under `policy` (None: the default) -> summary; cached in `out`."""
    if not (out / "summary.json").exists():
        flags = ["--policy", "native"] if policy is None else ["--policy", str(policy), "--joint"]
        subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(trace), "--blocks", str(BLOCKS),
                        "--speedup", str(x), "--timing-model", str(TIMING), "--out", str(out), *flags], capture_output=True)
    if not (out / "summary.json").exists():
        return None
    s = json.loads((out / "summary.json").read_text())
    return {k: s[k] for k in KEYS}


def passes(m, cur, d):
    """The deploy gate: tail-safe against the default `d` and better than the current policy `cur`."""
    if m is None:
        return False
    tail = m["ttft_p99_ms"] <= GUARD * d["ttft_p99_ms"]
    better = m["goodput_pct"] >= cur["goodput_pct"] + GATE_PP or \
        (m["latency_mean_ms"] <= (1 - GATE_LAT) * cur["latency_mean_ms"] and m["goodput_pct"] >= cur["goodput_pct"] - GATE_PP)
    return tail and better


def selected(run: Path):
    """-> the run's selected policy, or None if it kept the default or did not finish."""
    if not (run / "result.json").exists():
        return None
    res = json.loads((run / "result.json").read_text())
    if res.get("policy_check") != "ok" or res["selected_submission"] == 0:
        return None
    return run / "submissions" / f"{res['selected_submission']:03d}" / "policy.py"


def tune(k, rep, x, minutes, tune_trace, gate_trace, start, notes, tuner, tag=""):
    """-> (candidate policy or None, run folder). The team tunes on `tune_trace`; `gate_trace` is its held-out file.
    A run that leaves no result (a crash) is started once more; it continues inside its own time cap."""
    if tuner == "existing":
        run = ROOT / "runs/online-agents" / f"chw-retune-w{k}-r{rep}"
        return selected(run), run
    run = ROOT / "runs/online-agents" / f"chw-drift{tag}-w{k}-r{rep}"
    if not (run / "run.json").exists():
        cmd = [str(PY), str(ROOT / "agent/make_run.py"), "--name", "ch", "--tune", str(tune_trace), "--heldout", str(gate_trace),
               "--speedup", str(x), "--blocks", str(BLOCKS), "--arm", "both", "--objective", "latency_guard", "--minutes", str(minutes), "--out", str(run)]
        if start is not None:
            cmd += ["--start-policy", str(start)]
        if notes is not None and Path(notes).exists():
            cmd += ["--notes", str(notes)]
        subprocess.run(cmd, capture_output=True, cwd=ROOT)
    for _ in range(2):
        if not (run / "result.json").exists():
            subprocess.run([str(ROOT / "agent/run_one_glia.sh"), str(run)], cwd=ROOT)
    return selected(run), run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--speedup", type=float, required=True)
    ap.add_argument("--minutes", type=int, default=30)
    ap.add_argument("--last", type=int, default=17)
    ap.add_argument("--tuner", default="team", choices=["team", "existing"])
    ap.add_argument("--tag", default="", help="suffix of the output folder (dry runs)")
    args = ap.parse_args()
    x = args.speedup
    out = ROOT / "runs/online-drift" / f"r{args.rep}{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "log.jsonl"
    entries = [json.loads(line) for line in open(log)] if log.exists() else []
    deployed, library, notes = None, [], None  # deployed: policy path, or None for the default
    for e in entries:  # rebuild the state of a restarted run
        deployed = e["serves_next_week"]
        library = e["library"]
        notes = e.get("notes") or notes
    rep = lambda trace, name, policy: shadow(out / "replays" / name, trace, x, policy)
    pid = lambda p: "default" if p is None else Path(p).parents[2].name
    for k in range(len(entries), args.last + 1):
        t0 = time.time()
        whole, a, b = split(k)
        d = rep(whole, f"w{k}-slice-default", None)
        p = d if deployed is None else rep(whole, f"w{k}-slice-{pid(deployed)}", deployed)
        e = {"week": k, "deployed": deployed, "slice_default": d, "slice_deployed": p, "action": "keep", "agent_run": None}
        if p is None:  # the deployed policy failed to replay: treat as harm
            p = {"goodput_pct": -1e9, "ttft_p99_ms": 1e18, "latency_mean_ms": 1e18}
        lead = p["goodput_pct"] - d["goodput_pct"]
        e["lead_pp"] = round(lead, 2) if deployed is not None else 0.0
        dropped = None  # the policy a fall-back just removed: not reused in the same step, and the next run's start
        if deployed is not None and (lead <= -HARM_PP or p["ttft_p99_ms"] > GUARD * d["ttft_p99_ms"]):
            e["action"], e["harm"] = "fall back", ("goodput" if lead <= -HARM_PP else "tail")
            dropped, deployed, lead = deployed, None, 0.0
        if lead < LEAD_PP and d["goodput_pct"] < HEADROOM:
            e["trigger"] = True
            db = rep(b, f"w{k}-gate-default", None)
            cur = db if deployed is None else rep(b, f"w{k}-gate-{pid(deployed)}", deployed)
            cur = cur or db  # a deployed policy that fails on the gate part is compared as the default
            e["gate_default"], e["gate_current"] = db, cur
            reuse = []
            for pol in library:
                if pol in (deployed, dropped):
                    continue
                m = rep(b, f"w{k}-gate-{pid(pol)}", pol)
                if passes(m, cur, db):
                    reuse.append((m["latency_mean_ms"], pol, m))
            if reuse:
                _, deployed, m = min(reuse)
                e["action"] = ("fall back, " if e["action"] == "fall back" else "") + "reuse"
                e["gate_candidate"] = m
            else:
                start = deployed or dropped or (library[-1] if library else None)
                cand, run = tune(k, args.rep, x, args.minutes, a, b, start, notes, args.tuner, args.tag)
                e["agent_run"], e["start"] = run.name, pid(start)
                if (run / "ws/NOTES.md").exists():
                    notes = str(run / "ws/NOTES.md")
                m = rep(b, f"w{k}-gate-{pid(cand)}", cand) if cand is not None else None
                e["gate_candidate"] = m
                ok = cand is not None and passes(m, cur, db)
                verdict = "re-tune, accepted" if ok else "re-tune, rejected" if (run / "result.json").exists() else "re-tune, no result"
                e["action"] = ("fall back, " if e["action"] == "fall back" else "") + verdict
                if ok:
                    deployed = str(cand)
                    library = library + [deployed]
        e.update(serves_next_week=deployed, library=library, notes=notes, seconds=round(time.time() - t0))
        with open(log, "a") as f:
            f.write(json.dumps(e) + "\n")
        print(f"{time.strftime('%H:%M:%S')} r{args.rep} week {k}: default {d['goodput_pct']:.1f}%, lead {e['lead_pp']:+.1f} pp -> {e['action']}"
              f" -> week {k + 1} served by {pid(deployed)}", flush=True)
    (out / "finished").write_text(time.strftime("%F %T") + "\n")


if __name__ == "__main__":
    main()
