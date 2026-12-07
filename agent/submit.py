#!/usr/bin/env python3
"""Host side of `./bin/submit`: score the workspace's policy.py on the tune replay.

Called by the agent through the wrapper in its workspace. Everything it needs
is in <run>/run.json; nothing about the held-out window is read here.
"""
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))
from policy_check import check  # noqa: E402

PY = ROOT / "aisim/python/aisim/.venv/bin/python"
SANDBOX = "(version 1)(allow default)(deny network*)"


GUARD = 1.10  # latency_guard: p99 time to first token may be at most this multiple of the starting policy's
STRESS = 1.3  # latency_guard2: the same limit must also hold with arrivals this much faster than on the tune replay


def timing_flags(cfg: dict) -> list:
    """Flags for the fitted timing model; none when the run uses the simulator's untuned tables (timing_model: null)."""
    return ["--timing-model", cfg["timing_model"]] if cfg.get("timing_model") else []


def ranker(objective: str, baseline: dict):
    """-> key function over submission reports; larger is better. `baseline` is submission 0's report."""
    if objective == "latency":
        return lambda r: (-(r.get("latency_mean_ms") or 1e18), -r["submission"])
    if objective == "session":
        return lambda r: (-(r.get("multi_session_mean_ms") or 1e18), -r["submission"])
    if objective == "latency_guard":
        limit = GUARD * (baseline.get("ttft_p99_ms") or 1e18)
        return lambda r: ((r.get("ttft_p99_ms") or 1e18) <= limit, -(r.get("latency_mean_ms") or 1e18), -r["submission"])
    if objective == "latency_guard2":
        limit = GUARD * (baseline.get("ttft_p99_ms") or 1e18)
        limit2 = GUARD * (baseline.get("stress_ttft_p99_ms") or 1e18)
        return lambda r: ((r.get("ttft_p99_ms") or 1e18) <= limit and (r.get("stress_ttft_p99_ms") or 1e18) <= limit2,
                          -(r.get("latency_mean_ms") or 1e18), -r["submission"])
    return lambda r: (r.get("goodput_pct", -1), -r["submission"])


def policy_flags(arm: str, policy: Path) -> list[str]:
    """run_replay.py flags that put `policy` in charge of what the arm lets the agent change."""
    if arm == "sched":
        return ["--policy", "lru", "--sched", str(policy)]
    if arm == "both":
        return ["--policy", str(policy), "--joint"]
    return ["--policy", str(policy)]


def breakdown(requests_path: Path) -> dict:
    """Goodput and hit ratio by prompt length and by turn, to show where a policy wins or loses."""
    buckets = {}
    for line in open(requests_path):
        r = json.loads(line)
        if r.get("ttft_ms") is None:
            continue
        n = r["input_length"]
        size = "prompt<512" if n < 512 else "prompt 512-2k" if n < 2048 else "prompt 2k-4k" if n < 4096 else "prompt>=4k"
        turn = r.get("turn_index", 0)
        turns = "turn 1" if turn == 0 else "turns 2-5" if turn < 5 else "turns 6-20" if turn < 20 else "turns 21+"
        good = r["ttft_ms"] <= 2000 and (r.get("itl_ms") is None or r["itl_ms"] <= 50)
        reused = min(r.get("first_admission_reused_input_tokens") or 0, n)
        for key in (size, turns):
            b = buckets.setdefault(key, [0, 0, 0, 0])
            b[0] += 1; b[1] += good; b[2] += n; b[3] += reused
    return {k: {"requests": b[0], "goodput_pct": round(100 * b[1] / b[0], 1), "hit_ratio_pct": round(100 * b[3] / b[2], 1)}
            for k, b in sorted(buckets.items())}


def session_times(requests_path: Path) -> dict:
    """Time each session spends in the server: the sum of its requests' arrival-to-last-token times."""
    by = {}
    for i, line in enumerate(open(requests_path)):
        r = json.loads(line)
        if r.get("e2e_latency_ms") is None:
            continue
        s = by.setdefault(r.get("session_id") or f"request_{i}", [0, 0.0])
        s[0] += 1; s[1] += r["e2e_latency_ms"]
    multi = [t for n, t in by.values() if n > 1]
    single = [t for n, t in by.values() if n == 1]
    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None
    return {"multi_sessions": len(multi), "multi_session_mean_ms": mean(multi),
            "single_sessions": len(single), "single_session_mean_ms": mean(single)}


def main():
    run = Path(sys.argv[1]).resolve()
    cfg = json.loads((run / "run.json").read_text())
    ws = run / "ws"
    done = sorted((run / "submissions").glob("[0-9][0-9][0-9]"))
    n = len(done)
    remaining_s = cfg["deadline"] - time.time()
    if n > cfg["max_submissions"]:
        print(f"No submissions left ({cfg['max_submissions']} used). Stop here; your best submission is kept.")
        return 2
    if remaining_s <= 0:
        print("The time limit has passed. Stop here; your best submission is kept.")
        return 2
    if n > cfg.get("pause_at", 10 ** 9):  # multi-agent runs hand out submissions in blocks (agent/run_glia.sh)
        print("This block of submissions is used up. Finish the Outcome lines in LEDGER.md, update NOTES.md and stop; "
              "you will be called again.")
        return 2
    if cfg.get("ledger") and n > 0:
        ledger = (ws / "LEDGER.md").read_text() if (ws / "LEDGER.md").exists() else ""
        if not any(line.strip().lower().rstrip(":") == f"## submission {n}" for line in ledger.splitlines()):
            print(f"No ledger entry for this submission. Add '## Submission {n}' to LEDGER.md (Hypothesis, Change, Prediction) "
                  "and run ./bin/submit again. Nothing was submitted.")
            return 2
    source = (ws / "policy.py").read_text()
    sub = run / "submissions" / f"{n:03d}"
    sub.mkdir(parents=True)
    (sub / "policy.py").write_text(source)
    report = {"submission": n}
    arm = cfg.get("arm", "kv")
    from make_run import ARM
    problems = check(source, ARM[arm]["classes"], ARM[arm]["methods"])
    if problems:
        report.update(status="rejected", problems=problems)
    else:
        cmd = ["/usr/bin/sandbox-exec", "-p", SANDBOX, str(PY), str(ROOT / "scripts/run_replay.py"),
               "--trace", cfg["tune_trace"], "--blocks", str(cfg["blocks"]),
               "--speedup", str(cfg["speedup"]), *timing_flags(cfg), "--out", str(sub / "replay"),
               "--keep-requests", *policy_flags(arm, sub / "policy.py")]
        t0 = time.time()
        stress = None
        if cfg.get("objective") == "latency_guard2":  # second replay, faster arrivals, only its tail is used
            stress = subprocess.Popen(
                ["/usr/bin/sandbox-exec", "-p", SANDBOX, str(PY), str(ROOT / "scripts/run_replay.py"),
                 "--trace", cfg["tune_trace"], "--blocks", str(cfg["blocks"]), "--speedup", str(round(cfg["speedup"] * STRESS, 6)),
                 *timing_flags(cfg), "--out", str(sub / "stress"), *policy_flags(arm, sub / "policy.py")],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg.get("replay_timeout_s", 300))
            ok, err = proc.returncode == 0, (proc.stderr or proc.stdout)[-1500:]
        except subprocess.TimeoutExpired:
            ok, err = False, f"the replay did not finish in {cfg.get('replay_timeout_s', 300)} s: the policy is too slow"
        stress_summary = None
        if stress is not None:
            try:
                stress.wait(timeout=cfg.get("replay_timeout_s", 300))
                stress_summary = json.loads((sub / "stress/summary.json").read_text())
            except (subprocess.TimeoutExpired, OSError, ValueError):
                stress.kill()
        if not ok:
            report.update(status="failed", error=err)
        else:
            s = json.loads((sub / "replay/summary.json").read_text())
            hook = s.get("hook", {})
            report.update(
                status="ok",
                goodput_pct=s["goodput_pct"],
                hit_ratio_pct=s["hit_ratio_pct"],
                recomputed_after_eviction_pct=s.get("recomputed_after_eviction_pct"),
                ttft_mean_ms=s["ttft_mean_ms"], ttft_p50_ms=s["ttft_p50_ms"], ttft_p90_ms=s["ttft_p90_ms"],
                ttft_p99_ms=s.get("ttft_p99_ms"), ttft_max_ms=s.get("ttft_max_ms"),
                itl_mean_ms=s["itl_mean_ms"],
                latency_mean_ms=s.get("latency_mean_ms"),
                sched_hook=s.get("sched_hook"),
                evictions=hook.get("evictions"), invalid_victims=hook.get("invalid_victims"),
                lru_fallbacks=hook.get("lru_fallbacks"),
                replay_seconds=round(time.time() - t0, 1),
                policy_stats=s.get("policy_stats", {}),
                breakdown=breakdown(sub / "replay/requests.jsonl"),
                **session_times(sub / "replay/requests.jsonl"),
            )
            if stress is not None:  # a stress replay that did not finish counts as over the limit
                report.update(stress_ttft_p99_ms=(stress_summary or {}).get("ttft_p99_ms"),
                              stress_goodput_pct=(stress_summary or {}).get("goodput_pct"),
                              stress_latency_mean_ms=(stress_summary or {}).get("latency_mean_ms"))
            for name in ("requests.jsonl", "execution-events.jsonl", "prediction.json"):
                (sub / "replay" / name).unlink(missing_ok=True)  # keep the run folder small
    (sub / "report.json").write_text(json.dumps(report, indent=1))
    (ws / "reports").mkdir(exist_ok=True)
    shutil.copy(sub / "report.json", ws / "reports" / f"{n:03d}.json")
    history = ws / "history.csv"
    new = not history.exists()
    with open(history, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["submission", "status", "goodput_pct", "hit_ratio_pct", "ttft_mean_ms", "latency_mean_ms"])
        w.writerow([n, report["status"], report.get("goodput_pct", ""), report.get("hit_ratio_pct", ""), report.get("ttft_mean_ms", ""),
                    report.get("latency_mean_ms", "")])
    objective = cfg.get("objective", "goodput")
    latency = objective in ("latency", "latency_guard", "latency_guard2")
    reports = [json.loads(p.read_text()) for p in sorted((run / "submissions").glob("*/report.json"))]
    limit = GUARD * (reports[0].get("ttft_p99_ms") or 0)
    best = max(reports, key=ranker(objective, reports[0]))
    left = cfg["max_submissions"] - n
    print(f"Submission {n}: {report['status']}")
    if report["status"] == "ok":
        lead = f"mean latency {report['latency_mean_ms']:.0f} ms   " if latency else ""
        if objective == "session":
            lead = (f"multi-turn session time {report['multi_session_mean_ms']:.0f} ms ({report['multi_sessions']} sessions)   "
                    f"single-request sessions {report['single_session_mean_ms']:.0f} ms   mean latency {report['latency_mean_ms']:.0f} ms   ")
        print(f"  {lead}goodput {report['goodput_pct']:.2f}%   hit ratio {report['hit_ratio_pct']:.2f}%   "
              f"TTFT mean {report['ttft_mean_ms']:.0f} ms, p99 {report['ttft_p99_ms']:.0f} ms, worst {report['ttft_max_ms']:.0f} ms   "
              f"invalid victims {report['invalid_victims']}")
    elif report["status"] == "rejected":
        print("  " + "\n  ".join(problems))
    else:
        print("  " + report["error"].strip().replace("\n", "\n  "))
    if objective == "latency_guard" and report["status"] == "ok":
        ok = report["ttft_p99_ms"] <= limit
        print(f"  p99 time to first token {report['ttft_p99_ms']:.0f} ms against a limit of {limit:.0f} ms: "
              + ("within the limit, this submission counts." if ok else "OVER the limit, this submission does not count."))
    if objective == "latency_guard2" and report["status"] == "ok":
        limit2 = GUARD * (reports[0].get("stress_ttft_p99_ms") or 0)
        p2 = report.get("stress_ttft_p99_ms")
        ok = report["ttft_p99_ms"] <= limit and p2 is not None and p2 <= limit2
        print(f"  p99 time to first token {report['ttft_p99_ms']:.0f} ms against a limit of {limit:.0f} ms; with arrivals {STRESS}x faster "
              f"{'no result' if p2 is None else format(p2, '.0f') + ' ms'} against a limit of {limit2:.0f} ms: "
              + ("within both limits, this submission counts." if ok else "OVER a limit, this submission does not count."))
    if objective == "session":
        print(f"Best so far: submission {best['submission']} at {best.get('multi_session_mean_ms') or float('nan'):.0f} ms multi-turn session time.")
    elif latency:
        print(f"Best so far: submission {best['submission']} at {best.get('latency_mean_ms') or float('nan'):.0f} ms mean latency.")
    else:
        print(f"Best so far: submission {best['submission']} at {best.get('goodput_pct', float('nan')):.2f}% goodput.")
    print(f"Full report: reports/{n:03d}.json.  Submissions left: {left}.  Minutes left: {max(0, remaining_s) / 60:.0f}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
