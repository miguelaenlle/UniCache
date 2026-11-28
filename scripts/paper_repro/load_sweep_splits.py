#!/usr/bin/env python3
"""QTTFT vs load on the tune and eval halves of the Hybrid traces (simulator only).

Each cell is (config, trace half, load). Load k time-compresses a half the same way as
split_check.py: frozen session starts are divided by k and the lognormal think-time mu
drops by ln k (when sigma > 0). Policies: LRU, SimpleHYBRID (= UniCache), NONE (no
caching; also writes the future-use map) and OPT (Belady on hit ratio, seeded with the
NONE map, then refined to a fixed point with refine_opt.py).

    # Stage 1 (LRU knee search) and stage 2 (dense grid, all policies), resumable:
    .venv-sim312/bin/python scripts/paper_repro/load_sweep_splits.py run --stage 1
    .venv-sim312/bin/python scripts/paper_repro/load_sweep_splits.py run --stage 2
    # Ad-hoc cells (other configs get their own directory beside seqs32):
    .venv-sim312/bin/python scripts/paper_repro/load_sweep_splits.py run \\
        --units T2-tune T2-eval --loads 2 3 --policies LRU SimpleHYBRID --max-num-seqs 256
    # Tables (load-sweep.csv, capacity.csv) from whatever has finished:
    .venv-sim312/bin/python scripts/paper_repro/load_sweep_splits.py collect

Units are T<n>-tune, T<n>-eval (agent splits) and T<n>-full (whole trace, as run_table5.py).
Finished cells are skipped. Raw runs go to
result/paper-repro/load-sweep/<model cfg>/<engine cfg>/<unit>/x<load>/<POLICY>/.
"""
import argparse
import csv
import json
import math
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper_qttft"))
from run_table5 import simulate, latest_result, trace_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "result/paper-repro/load-sweep"
SPLITS = "TaskData/Hybrid/test{n}/agent-splits/hybrid-t{n}"
MODELS = {"a100-3b": "models/Llama-3.2-3B-Instruct", "a100-8b": "models/Llama-3.1-8B-Instruct"}
DEFAULT_BLOCKS = {"a100-3b": 66355, "a100-8b": 49766}
STAGE1_LOADS = [0.5, 1, 1.5, 2, 2.5, 3, 4]
# Stage 2 grids, chosen from the stage 1 knees (see docs/qttft-load-sweep.md).
# A trace's tune and eval halves share one grid so they can be compared load by load.
STAGE2_LOADS = {
    "T2": [1.5, 2, 2.25, 2.5, 2.75, 3, 3.5],
    "T3": [2, 2.5, 2.75, 3, 3.25, 3.5, 4],
    "T1": [1, 1.25, 1.5, 1.75, 2, 2.25, 2.5],
}
ORDER = ["T2", "T3", "T1"]
# Memory weights: at most 3 T#1 replays, or 5 T#2/T#3 replays, at once (budget 15).
WEIGHT = {"T1": 5, "T2": 3, "T3": 3}
BUDGET = 15
TOL = 0.001


def fmt_load(k):
    return f"x{k:g}"


def config_dirs(args):
    model_cfg = args.config
    eng = f"seqs{args.max_num_seqs}"
    if args.blocks != DEFAULT_BLOCKS[model_cfg]:
        eng += f"-blocks{args.blocks}"
    return model_cfg, eng


def has_result(run_dir: Path) -> bool:
    return any((d / "latency_requests.csv").is_file() for d in run_dir.glob("*/")
               if (d / "summary.json").is_file())


def cell_config(unit: str, load: float, cell: Path) -> Path:
    """Write the run-local, load-scaled task config for one cell."""
    trace, split = unit.split("-")
    n = trace[1:]
    path = cell / "tasks.yaml"
    if path.is_file():
        return path
    cell.mkdir(parents=True, exist_ok=True)
    if split == "full":
        return trace_config(f"test{n}", cell, 1.0, load).rename(path)
    c = yaml.safe_load((ROOT / SPLITS.format(n=n) / f"{split}.yaml").read_text())
    for t in c["tasks"]:
        t["frozen_arrivals"] = {k: v / load for k, v in t["frozen_arrivals"].items()}
        if load != 1.0 and float(t.get("sigma") or 0) > 0:
            t["mu"] = float(t["mu"]) - math.log(load)
    path.write_text(yaml.safe_dump(c))
    return path


class Slots:
    """Weighted semaphore so heavy and light replays share one memory budget.

    Waiters are served in priority order (earlier cells first); a lower-priority job
    may start only if no higher-priority waiter fits in the free budget (backfilling).
    """

    def __init__(self, budget):
        self.free = budget
        self.waiting = []  # (priority, seq, weight)
        self.seq = 0
        self.cv = threading.Condition()

    def take(self, w, priority):
        with self.cv:
            me = (priority, self.seq, w)
            self.seq += 1
            self.waiting.append(me)

            def my_turn():
                if self.free < w:
                    return False
                return all(o[2] > self.free for o in self.waiting if o[:2] < me[:2])
            self.cv.wait_for(my_turn)
            self.waiting.remove(me)
            self.free -= w

    def give(self, w):
        with self.cv:
            self.free += w
            self.cv.notify_all()


class Sweep:
    def __init__(self, args, cells):
        self.args = args
        self.cells = cells  # list of (unit, load, policies)
        self.slots = Slots(BUDGET)
        self.lock = threading.Lock()
        self.status_lock = threading.Lock()
        self.running, self.done, self.failed = {}, [], []
        self.model_cfg, self.eng = config_dirs(args)
        self.base = OUT / self.model_cfg / self.eng
        self.started = time.time()

    def job(self, label, unit, fn, priority):
        w = WEIGHT[unit.split("-")[0]]
        self.slots.take(w, priority)
        t0 = time.time()
        with self.lock:
            self.running[label] = t0
        self.status()
        ok = True
        try:
            fn()
        except Exception as e:  # keep the sweep going; failures are listed in STATUS
            ok = False
            print(f"FAILED {label}: {e}", flush=True)
        finally:
            self.slots.give(w)
            dt = time.time() - t0
            with self.lock:
                self.running.pop(label, None)
                (self.done if ok else self.failed).append(label)
                with (OUT / "jobs.jsonl").open("a") as f:
                    f.write(json.dumps({"label": label, "ok": ok, "seconds": round(dt, 1),
                                        "finished": datetime.now().isoformat(timespec="seconds")})
                            + "\n")
            print(f"{datetime.now():%H:%M:%S} {'done' if ok else 'FAIL'} {label} ({dt / 60:.1f} min)",
                  flush=True)
            self.status()
        return ok

    def run_cell(self, unit, load, policies, prio):
        cell = self.base / unit / fmt_load(load)
        cfg = cell_config(unit, load, cell)
        tag = f"{self.eng} {unit} {fmt_load(load)}"
        threads = []
        for pol in [p for p in policies if p in ("LRU", "SimpleHYBRID")]:
            if has_result(cell / pol):
                continue
            t = threading.Thread(target=self.job, args=(
                f"{tag} {pol}", unit, lambda pol=pol: simulate(pol, cfg, cell / pol, self.args), prio + 0.5))
            threads.append(t)
        if "OPT" in policies or "NONE" in policies:
            threads.append(threading.Thread(target=self.opt_chain,
                                            args=(unit, cell, cfg, tag, "OPT" in policies, prio)))
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def opt_chain(self, unit, cell, cfg, tag, want_opt, prio):
        if not has_result(cell / "NONE"):
            if not self.job(f"{tag} NONE", unit, lambda: simulate("NONE", cfg, cell / "NONE", self.args), prio):
                return
        if not want_opt:
            return
        if not has_result(cell / "OPT"):
            use_map = latest_result(cell / "NONE") / "use_map.json"
            if not self.job(f"{tag} OPT", unit,
                            lambda: simulate("OPT", cfg, cell / "OPT", self.args, use_map), prio):
                return
        if not (cell / "OPT-refined").is_dir() or not (cell / "opt_refinement.json").is_file():
            cmd = [sys.executable, str(ROOT / "scripts/paper_qttft/refine_opt.py"),
                   "--opt-dir", str(cell / "OPT"), "--iterations", str(self.args.opt_iterations),
                   "--tol", str(TOL)]

            def refine():
                with (cell / "refine.log").open("w") as log:
                    if subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT):
                        raise RuntimeError(f"refine failed: {cell / 'refine.log'}")
            self.job(f"{tag} OPT-refine(<= {self.args.opt_iterations} passes)", unit, refine, prio)

    def status(self):
        with self.status_lock:  # snapshot and write together, so writes can't go stale
            self._status()

    def _status(self):
        with self.lock:
            now = time.time()
            running = [f"- {k} ({(now - t0) / 60:.0f} min)" for k, t0 in self.running.items()]
            done, failed = len(self.done), list(self.failed)
        notes = OUT / "STATUS-notes.md"
        lines = [f"# Load sweep status", "",
                 f"Last updated: {datetime.now():%Y-%m-%d %H:%M:%S}", "",
                 notes.read_text().strip() if notes.is_file() else "", "",
                 f"## Current driver invocation ({self.model_cfg}/{self.eng}; started "
                 f"{datetime.fromtimestamp(self.started):%H:%M}, "
                 f"{(now - self.started) / 60:.0f} min before this update)", "",
                 "Cells in this invocation, in priority order (finished cells are skipped):", ""]
        lines += [f"- {u} {fmt_load(k)}: {' '.join(pols)}" for u, k, pols in self.cells]
        lines += ["",
                 f"Jobs finished this invocation: {done}; failed: {len(failed)}", ""]
        lines += ["Running:"] + (running or ["- (none)"]) + [""]
        if failed:
            lines += ["Failed:"] + [f"- {f}" for f in failed] + [""]
        tmp = OUT / ".STATUS.md.tmp"
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(OUT / "STATUS.md")

    def go(self):
        threads = [threading.Thread(target=self.run_cell, args=(*c, i)) for i, c in enumerate(self.cells)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.status()


# ---------------------------------------------------------------- collect

def run_metrics(result: Path):
    q = np.array([float(r["ttft_s"]) for r in csv.DictReader(open(result / "latency_requests.csv"))])
    hits = json.loads((result / "summary.json").read_text()).get("hit_rate_summary")
    return {"qttft_mean_s": q.mean(), "qttft_p50_s": np.percentile(q, 50),
            "qttft_p90_s": np.percentile(q, 90), "qttft_p99_s": np.percentile(q, 99),
            "frac_over_0p5s": float((q > 0.5).mean()),
            "hit_ratio": hits["global_hit_rate"] if hits else 0.0, "requests": len(q)}


def opt_info(cell: Path):
    log = cell / "opt_refinement.json"
    if not (cell / "OPT-refined").is_dir() or not log.is_file():
        return cell / "OPT", {"opt_converged": False, "opt_passes": 0,
                              "opt_last_delta_hit_pp": "", "opt_last_delta_qttft_pct": ""}
    h = json.loads(log.read_text())
    last, prev = h[-1], h[-2]
    d_hit = abs(last["hit_rate"] - prev["hit_rate"])
    d_q = (last["qttft_s"] - prev["qttft_s"]) / prev["qttft_s"] * 100 if prev["qttft_s"] else 0.0
    return cell / "OPT-refined", {
        "opt_converged": bool(len(h) >= 3 and d_hit < TOL), "opt_passes": last["iteration"],
        "opt_last_delta_hit_pp": round(d_hit * 100, 4), "opt_last_delta_qttft_pct": round(d_q, 2) + 0.0}


FIELDS = ["config", "trace", "split", "load", "policy", "qttft_mean_s", "qttft_p50_s",
          "qttft_p90_s", "qttft_p99_s", "frac_over_0p5s", "hit_ratio", "requests",
          "opt_converged", "opt_passes", "opt_last_delta_hit_pp", "opt_last_delta_qttft_pct",
          "run_dir"]
POLICY_NAME = {"LRU": "LRU", "SimpleHYBRID": "UniCache", "OPT": "OPT", "NONE": "NONE"}


def collect():
    rows = []
    for unit_dir in sorted(OUT.glob("*/*/T*-*")):
        config = f"{unit_dir.parent.parent.name}/{unit_dir.parent.name}"
        trace, split = unit_dir.name.split("-")
        for cell in unit_dir.glob("x*"):
            load = float(cell.name[1:])
            for pol, name in POLICY_NAME.items():
                run_dir, extra = (opt_info(cell) if pol == "OPT" else
                                  (cell / pol, {k: "" for k in FIELDS[12:16]}))
                if not has_result(run_dir):
                    continue
                result = latest_result(run_dir)
                rows.append({"config": config, "trace": trace, "split": split, "load": load,
                             "policy": name, **run_metrics(result), **extra,
                             "run_dir": str(result.relative_to(ROOT))})
    rows.sort(key=lambda r: (r["config"], r["trace"], r["split"], r["load"],
                             list(POLICY_NAME.values()).index(r["policy"])))
    with open(OUT / "load-sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) and k != "load" else v)
                        for k, v in r.items()})
    # Capacity: load where mean QTTFT crosses 0.5 s, log-QTTFT interpolation.
    cap = []
    groups = {}
    for r in rows:
        groups.setdefault((r["config"], r["trace"], r["split"], r["policy"]), []).append(r)
    for (config, trace, split, pol), g in sorted(groups.items()):
        g.sort(key=lambda r: r["load"])
        knee = next((r["load"] for r in g if r["qttft_mean_s"] > 0.5), None)
        capacity, bound = None, ""
        if knee is None:
            capacity, bound = g[-1]["load"], "lower_bound"
        else:
            i = next(i for i, r in enumerate(g) if r["qttft_mean_s"] > 0.5)
            if i == 0:
                capacity, bound = g[0]["load"], "upper_bound"
            else:
                (x0, y0), (x1, y1) = [(g[j]["load"], math.log(g[j]["qttft_mean_s"])) for j in (i - 1, i)]
                capacity = x0 + (math.log(0.5) - y0) / (y1 - y0) * (x1 - x0)
        cap.append({"config": config, "trace": trace, "split": split, "policy": pol,
                    "knee_load": "" if knee is None else knee,
                    "capacity_at_0p5s": round(capacity, 3), "capacity_bound": bound,
                    "loads_swept": " ".join(f"{r['load']:g}" for r in g)})
    with open(OUT / "capacity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cap[0]))
        w.writeheader()
        w.writerows(cap)
    print(f"{len(rows)} runs -> {OUT / 'load-sweep.csv'}; {len(cap)} rows -> {OUT / 'capacity.csv'}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--stage", type=int, nargs="+", choices=[1, 2],
                   help="'1 2' runs stage 2 cells first (traces with a grid), then stage 1")
    r.add_argument("--traces", nargs="+", default=ORDER, help="with --stage")
    r.add_argument("--stage1-first", action="store_true",
                   help="with --stage 1 2: give the knee search priority over the dense grids")
    r.add_argument("--units", nargs="+", help="e.g. T2-tune T2-eval T1-full")
    r.add_argument("--loads", nargs="+", type=float)
    r.add_argument("--policies", nargs="+", default=["NONE", "LRU", "SimpleHYBRID", "OPT"])
    r.add_argument("--config", choices=list(MODELS), default="a100-3b")
    r.add_argument("--blocks", type=int)
    r.add_argument("--max-num-seqs", type=int, default=32)
    r.add_argument("--opt-iterations", type=int, default=6)
    sub.add_parser("collect")
    a = p.parse_args()
    if a.cmd == "collect":
        return collect()
    a.model = str(ROOT / MODELS[a.config])
    a.blocks = a.blocks or DEFAULT_BLOCKS[a.config]
    a.block_size, a.timing, a.system, a.calibration = 8, "aic", "a100_sxm", None
    cells = []
    if a.stage and 2 in a.stage:
        cells += [(f"{t}-{s}", k, a.policies) for t in a.traces for s in ("tune", "eval")
                  for k in STAGE2_LOADS[t]]
    if a.stage and 1 in a.stage:
        seen = {(u, k) for u, k, _ in cells}  # stage 2 already runs LRU at these
        cells += [(f"{t}-{s}", k, ["LRU"]) for t in a.traces for s in ("tune", "eval")
                  for k in STAGE1_LOADS if (f"{t}-{s}", k) not in seen]
    if a.stage1_first:
        cells.sort(key=lambda c: c[2] != ["LRU"])  # stable: knee search before dense grids
    if not a.stage:
        cells = [(u, k, a.policies) for u in a.units for k in a.loads]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(cells)} cells", flush=True)
    Sweep(a, cells).go()
    collect()


if __name__ == "__main__":
    main()
