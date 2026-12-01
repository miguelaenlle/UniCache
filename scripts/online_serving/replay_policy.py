"""Replay a saved agent policy.py on one converted window, through the agent runner's own replay.

Used for the cross-window cells of the online-serving experiment: the tuned-once policy on later
windows, and the no-lag reference. The engine settings are read from the agent run that produced
the policy (its run.json), so the replay matches that run's tune and eval replays; only the window
changes. Writes <out>/score.json and prints it.

Usage: python scripts/online_serving/replay_policy.py <agent run dir | LRU> <window dir> <out dir>
           [--run-json <run.json to take settings from, required with LRU>]
`LRU` replays the unchanged v2 starting policy (the parity check against the built-in LRU).
"""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from policy_agent import runner  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("source"); p.add_argument("window"); p.add_argument("out")
p.add_argument("--run-json")
p.add_argument("--timeout-s", type=int, help="replay wall-clock limit for this scoring replay (runner default 1800)")
p.add_argument("--worker-cpu-s", type=int, help="policy worker CPU limit for this scoring replay (default 600)")
a = p.parse_args()
if a.timeout_s:                       # long continuous replays; agents' own replays keep the default
    _run = runner.subprocess.run
    runner.subprocess.run = lambda *x, **k: _run(*x, **{**k, "timeout": a.timeout_s if k.get("timeout") == 1800 else k.get("timeout")})
if a.worker_cpu_s:
    import os
    os.environ["UNICACHE_POLICY_CPU_SECONDS"] = str(a.worker_cpu_s)
out, window = Path(a.out).resolve(), Path(a.window).resolve()
if (out / "score.json").is_file():
    print((out / "score.json").read_text()); sys.exit(0)
out.mkdir(parents=True, exist_ok=True)

run_json = Path(a.run_json) if a.run_json else Path(a.source) / "run.json"
args = SimpleNamespace(**json.loads(run_json.read_text())["args"])
if a.source == "LRU":
    from policy_agent.v2_policies import source_for_policy
    (out / "policy.py").write_text(source_for_policy("LRU"))
elif Path(a.source).is_file():       # a policy.py file, e.g. a schedule from make_schedule_policy.py
    (out / "policy.py").write_text(Path(a.source).read_text())
else:
    (out / "policy.py").write_text((Path(a.source) / "policy.py").read_text())

tasks = yaml.safe_load((window / "tasks_config.yaml").read_text())
for t in tasks["tasks"]:                                 # the same load scaling as the runner
    t["frozen_arrivals"] = {k: v * args.arrival_scale / args.load for k, v in t["frozen_arrivals"].items()}
(out / "window.yaml").write_text(yaml.safe_dump(tasks))
expected = {}
with open(window / "sessions.jsonl") as f:
    for line in f:
        for sid, d in json.loads(line).items():
            expected[f"id_{sid}_turn_1"] = (len(d["turn_1"]["input_ids"]), len(d["turn_1"]["response_ids"]))

ev = runner.Evaluator(args, out, {"eval": out / "window.yaml"}, {"eval": expected})
score, _ = ev.replay(args.start_policy, "eval", out / "replay", out / "policy.py")
score.update(window=window.name, source=str(a.source), load=args.load)
(out / "score.json").write_text(json.dumps(score, indent=2))
print(json.dumps(score, indent=2))
