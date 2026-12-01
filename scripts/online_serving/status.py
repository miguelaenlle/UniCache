"""Progress of the online-serving agent runs: tune trajectory, selection and deploy-window score.

Usage: python scripts/online_serving/status.py [label prefix ...]   (default: chutes-6h bailian-a)
"""
import glob, json, os, sys, time

prefixes = sys.argv[1:] or ["chutes-6h", "bailian-a"]
for pre in prefixes:
    runs = {}
    for d in sorted(glob.glob(f"result/policy-agent/*/*-{pre}-p*")):
        if os.path.exists(d + "/baseline-results.json"):
            runs[d.rsplit("-p", 1)[1]] = d                      # latest run per index
    for i in sorted(runs, key=int):
        d = runs[i]
        base = json.load(open(d + "/baseline-results.json"))["LRU"]
        hist = d + "/submissions.jsonl"
        rows = [json.loads(x) for x in open(hist)] if os.path.exists(hist) else []
        ok = [r for r in rows if r["status"] == "ok"]
        if not ok or "tune" not in base:
            print(f"{pre}-p{i}: starting"); continue
        lt, le = base["tune"]["ttft_mean_s"], base.get("eval", {}).get("ttft_mean_s")
        best = min(ok, key=lambda r: (r["tune"]["ttft_mean_s"], r["submission"]))
        traj = " ".join(f"{100 * (r['tune']['ttft_mean_s'] / lt - 1):+.0f}" if r["status"] == "ok" else "X" for r in rows[1:])
        stop = json.load(open(d + "/stop.json"))["reason"] if os.path.exists(d + "/stop.json") else None
        done = stop is not None and "eval" in best
        hours = (os.path.getmtime(hist) - os.path.getmtime(d + "/run.json")) / 3600
        line = (f"{pre}-p{i}: {len(rows) - 1} submissions ({len(rows) - len(ok)} failed), {hours:.1f} h | "
                f"tune LRU {lt:.3f}s, best {100 * (best['tune']['ttft_mean_s'] / lt - 1):+.1f}% (sub {best['submission']})")
        if "eval" in best and le:
            line += f" | deploy LRU {le:.3f}s, agent {100 * (best['eval']['ttft_mean_s'] / le - 1):+.1f}%"
        print(line + (" | DONE" if done else " | running"))
        print(f"    tune % vs LRU: {traj}")
        if stop:
            print(f"    stop: {stop[:200]}")
