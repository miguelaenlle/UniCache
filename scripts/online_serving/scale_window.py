"""Write a load-normalized copy of a converted window.

    python scale_window.py <src window dir> <dst window dir> <prompt|output> <target tokens per second>

Every recorded arrival time is divided by one factor so the window offers the target rate of prompt
(or output) tokens per second. Requests, tokens and their order are unchanged; sessions.jsonl is
shared with the source window. The factor is recorded in the manifest.
"""
import json, os, sys
from pathlib import Path
import yaml

src, dst, kind, target = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3], float(sys.argv[4])
man = json.loads((src / "manifest.json").read_text())
span = man["window_s"][1] - man["window_s"][0]
load = target / (man[f"{kind}_tokens"] / span)
cfg = yaml.safe_load((src / "tasks_config.yaml").read_text())
for t in cfg["tasks"]:
    t["frozen_arrivals"] = {k: v / load for k, v in t["frozen_arrivals"].items()}
dst.mkdir(parents=True, exist_ok=True)
(dst / "tasks_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
if not (dst / "sessions.jsonl").exists():
    os.symlink(src / "sessions.jsonl", dst / "sessions.jsonl")
man.update(load_factor=round(load, 4), normalized_to=f"{target:g} {kind} tokens/s", replay_span_s=round(span / load, 1))
(dst / "manifest.json").write_text(json.dumps(man, indent=2))
print(f"{dst.name}: load x{load:.3f}, {man['requests']} requests in {span / load:.0f} s")
