#!/usr/bin/env python3
"""Close out an agent run: pick its best tune submission, score it once on the
held-out window, check the transcript, and optionally queue it for the GPU.

  finalize.py <run-dir> [--queue-gpu] [--gpu-time 00:15:00]

Selection uses the tune score only. The held-out window is replayed here for
the first time, once, with the selected policy.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))
from policy_check import check  # noqa: E402

PY = ROOT / "aisim/python/aisim/.venv/bin/python"
DSSH = ROOT / "scripts/delta/dssh"
REMOTE = "maenlle2@gh-login01.delta.ncsa.illinois.edu:/work/hdd/bcjw/maenlle2/kvsim"
SOCKET = "ssh -o ControlPath=" + str(Path.home() / ".ssh/cm/%r@%h:%p") + " -o BatchMode=yes"


def replay(cfg, trace, policy, out):
    from submit import policy_flags, timing_flags
    flags = ["--policy", "lru"] if policy == "lru" else policy_flags(cfg.get("arm", "kv"), Path(policy))
    cmd = [str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", trace, *flags,
           "--blocks", str(cfg["blocks"]), "--speedup", str(cfg["speedup"]), *timing_flags(cfg),
           "--out", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return json.loads((out / "summary.json").read_text())


def transcript_flags(run: Path) -> dict:
    """List what the agent did besides editing its workspace and calling ./bin/submit."""
    ws = str(run / "ws")
    reads_outside, other_bash, tools = [], [], {}
    path = run / "agent.jsonl"
    if not path.exists():
        return {"transcript": "missing"}
    for line in open(path):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") != "assistant":
            continue
        for part in event.get("message", {}).get("content", []):
            if part.get("type") != "tool_use":
                continue
            name, args = part["name"], part.get("input", {})
            tools[name] = tools.get(name, 0) + 1
            target = args.get("file_path") or args.get("path") or ""
            if name in ("Read", "Edit", "Write") and target.startswith("/") and not target.startswith(ws):
                reads_outside.append(f"{name} {target}")
            if name == "Bash" and args.get("command", "").strip() != "./bin/submit":
                other_bash.append(args.get("command", "")[:160])
    return {"tool_calls": tools, "file_access_outside_workspace": reads_outside[:20],
            "bash_other_than_submit": other_bash[:20]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--queue-gpu", action="store_true")
    ap.add_argument("--gpu-time", default="00:15:00")
    args = ap.parse_args()
    run = args.run.resolve()
    cfg = json.loads((run / "run.json").read_text())
    reports = [json.loads(p.read_text()) for p in sorted((run / "submissions").glob("*/report.json"))]
    ok = [r for r in reports if r["status"] == "ok"]
    from submit import ranker
    best = max(ok, key=ranker(cfg.get("objective", "goodput"), reports[0]))
    if cfg.get("final_submission") is not None:  # multi-agent runs name their policy themselves (agent/run_glia.sh)
        best = next(r for r in ok if r["submission"] == cfg["final_submission"])
    lru_tune = reports[0]
    policy = run / "submissions" / f"{best['submission']:03d}" / "policy.py"
    from make_run import ARM
    arm = cfg.get("arm", "kv")
    problems = check(policy.read_text(), ARM[arm]["classes"], ARM[arm]["methods"])

    if not Path(cfg["heldout_trace"]).exists():
        # The held-out window is kept out of the run folder while the agent works.
        from make_run import relabel
        relabel(ROOT / "traces" / cfg["heldout_source"], Path(cfg["heldout_trace"]), cfg["name"])
    held_lru = replay(cfg, cfg["heldout_trace"], "lru", run / "heldout/lru")
    held_agent = replay(cfg, cfg["heldout_trace"], policy, run / "heldout/agent")
    result = {
        "run": run.name, "name": cfg["name"], "tune_source": cfg["tune_source"], "heldout_source": cfg["heldout_source"],
        "speedup": cfg["speedup"], "blocks": cfg["blocks"], "objective": cfg.get("objective", "goodput"), "arm": arm,
        "submissions": len(reports) - 1, "ok_submissions": len(ok) - 1,
        "rejected_or_failed": len(reports) - len(ok),
        "selected_submission": best["submission"], "best_submission": cfg.get("best_submission"),
        "research_submissions": cfg.get("research_submissions"), "variant": cfg.get("variant", "single"),
        "tune": {"lru_goodput_pct": lru_tune["goodput_pct"], "agent_goodput_pct": best["goodput_pct"],
                 "gain_pp": round(best["goodput_pct"] - lru_tune["goodput_pct"], 3),
                 "curve": [r.get("goodput_pct") for r in reports]},
        "heldout": {"lru_goodput_pct": held_lru["goodput_pct"], "agent_goodput_pct": held_agent["goodput_pct"],
                    "gain_pp": round(held_agent["goodput_pct"] - held_lru["goodput_pct"], 3),
                    "lru_hit_ratio_pct": held_lru["hit_ratio_pct"], "agent_hit_ratio_pct": held_agent["hit_ratio_pct"],
                    "agent_ttft_mean_ms": held_agent["ttft_mean_ms"], "lru_ttft_mean_ms": held_lru["ttft_mean_ms"],
                    "agent_latency_mean_ms": held_agent.get("latency_mean_ms"), "lru_latency_mean_ms": held_lru.get("latency_mean_ms"),
                    "agent_ttft_p99_ms": held_agent.get("ttft_p99_ms"), "lru_ttft_p99_ms": held_lru.get("ttft_p99_ms"),
                    "agent_ttft_max_ms": held_agent.get("ttft_max_ms"), "lru_ttft_max_ms": held_lru.get("ttft_max_ms"),
                    "agent_invalid_victims": (held_agent.get("hook") or {}).get("invalid_victims")},
        "policy_check": problems or "ok",
        "transcript": transcript_flags(run),
    }
    module = "agent_" + run.name.replace("-", "_")
    if not problems:
        shutil.copy(policy, ROOT / ("kvpolicy/sched" if arm == "sched" else "kvpolicy/policies") / f"{module}.py")
        result["policy_module"] = module
    (run / "result.json").write_text(json.dumps(result, indent=1))
    t, h = result["tune"], result["heldout"]
    print(f"{run.name}: selected submission {best['submission']} of {result['submissions']}")
    print(f"  tune      LRU {t['lru_goodput_pct']:.1f}%  agent {t['agent_goodput_pct']:.1f}%  ({t['gain_pp']:+.1f} pp)")
    print(f"  held-out  LRU {h['lru_goodput_pct']:.1f}%  agent {h['agent_goodput_pct']:.1f}%  ({h['gain_pp']:+.1f} pp)")
    flags = result["transcript"]
    if flags.get("file_access_outside_workspace"):
        print("  NOTE: the agent touched files outside its workspace:", flags["file_access_outside_workspace"][:3])

    if args.queue_gpu and not problems:
        trace_name = f"{module}.heldout.jsonl"
        subprocess.run(["rsync", "-a", "-e", SOCKET, cfg["heldout_trace"], f"{REMOTE}/traces/{trace_name}"], check=True)
        subprocess.run(["rsync", "-a", "--exclude", "__pycache__", "-e", SOCKET, str(ROOT / "kvpolicy"), f"{REMOTE}/"], check=True)
        prefix = "" if args.gpu_time == "00:15:00" else f"time={args.gpu_time} "
        line = f"{prefix}gpu/replay.sbatch {trace_name} {cfg['speedup']} 0 {module} 13000"
        # Put the agent's policy at the head of the queue: it is the result that matters most.
        remote = (f"cd /work/hdd/bcjw/maenlle2/kvsim && grep -qxF '{line}' queue.txt || "
                  f"{{ printf '%s\\n' '{line}' | cat - queue.txt > queue.tmp && mv queue.tmp queue.txt; }}; head -3 queue.txt")
        out = subprocess.run([str(DSSH), remote], capture_output=True, text=True)
        result["gpu_queue_line"] = line
        (run / "result.json").write_text(json.dumps(result, indent=1))
        print("  queued for the GPU:", line, "|", out.stdout.strip().replace("\n", " / ")[:200], out.stderr.strip()[:200])


if __name__ == "__main__":
    main()
