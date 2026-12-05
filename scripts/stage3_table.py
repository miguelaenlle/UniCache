#!/usr/bin/env python3
"""Stage 3 table: for each GPU replay, the simulator's numbers for the same run,
and each policy's gain over LRU on both sides.

  stage3_table.py [--gpu-dir runs/gpu] [--out results/stage3.md]

A GPU replay is identified by its run.json (trace, speedup, policy). Its
simulator twin is replayed here if missing (tuned timing, 12,999 blocks). Agent
runs use copies of the window with opaque session ids; rows are matched to the
labelled window by applying the same id mapping, and every number in a group
is computed over the requests that completed in all of that group's runs.
"""
import argparse
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
MODEL = ROOT / "models/gh200-qwen3-32b-fp8-v4.json"
WINDOWS = {"t1": ("unicache-t1.train.w240.jsonl", "unicache-t1.heldout.w240.jsonl"),
           "t2": ("unicache-t2.train.w420.jsonl", "unicache-t2.heldout.w420.jsonl"),
           "t3": ("unicache-t3.train.w420.jsonl", "unicache-t3.heldout.w420.jsonl")}


def opaque(name, session):
    return "s" + hashlib.blake2b((name + session).encode(), digest_size=6).hexdigest()


def describe(trace):
    """-> (family name, window file, local trace path, policy file or None, opaque ids already?)"""
    m = re.match(r"agent_(t\d)_(\w+?)_([a-z])\.(tune|heldout)\.jsonl", trace)
    if m:
        name, variant, rnd, half = m.groups()
        run = ROOT / f"runs/agents/{name}-{variant}-{rnd}"
        return name, WINDOWS[name][0 if half == "tune" else 1], run / f"private/{half}.jsonl", True
    for name, files in WINDOWS.items():
        if trace in files:
            return name, trace, ROOT / "traces" / trace, False
    return None, trace, ROOT / "traces" / trace, False


def load(path, name, already_opaque):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("ttft_ms") is None or r.get("terminal_status", "completed") != "completed":
            continue
        sid = r.get("session_id") or ""
        key = (sid if already_opaque or name is None else opaque(name, sid), r.get("turn_index", 0))
        rows[key] = r
    return rows


def stats(rows, keys):
    n = len(keys)
    good = prompt = reused = 0
    ttft = e2e = 0.0
    for k in keys:
        r = rows[k]
        good += r["ttft_ms"] <= 2000 and (r.get("itl_ms") is None or r["itl_ms"] <= 50)
        prompt += r["input_length"]
        reused += min(r.get("first_admission_reused_input_tokens") or 0, r["input_length"])
        ttft += r["ttft_ms"]
        e2e += r["e2e_latency_ms"]
    return {"goodput": 100 * good / n, "hit": 100 * reused / prompt, "ttft": ttft / n, "e2e": e2e / n}


def sim_rows(run, blocks, speedup):
    """Simulator replay of a GPU run's trace and policy at another load (cached)."""
    suffix = "" if blocks == 13000 else f"-b{blocks}"
    out = ROOT / "runs/stage3-sim/matched" / f"{run['trace'].replace('.jsonl', '')}-x{speedup}-{run['sim_policy']}{suffix}"
    if not (out / "requests.jsonl").exists():
        subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(run["local"]), "--policy", run["sim_policy"],
                        "--blocks", str(blocks - 1), "--speedup", str(speedup), "--timing-model", str(MODEL),
                        "--out", str(out)], check=True, capture_output=True)
    return load(out / "requests.jsonl", run["name"], run["opaque"])


def match_load(lru, blocks, speedup, keys, target):
    """Load, within -10% to +15% of nominal in 1% steps, at which simulated LRU goodput is closest to `target`."""
    best = None
    for step in range(-10, 16):
        x = round(speedup * (1 + step / 100), 4)
        rows = sim_rows(lru, blocks, x)
        if not keys <= set(rows):
            continue
        miss = abs(stats(rows, keys)["goodput"] - target)
        if best is None or (miss, abs(step)) < (best[0], abs(best[1])):
            best = (miss, step, x)
    return best[2], best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-dir", type=Path, default=ROOT / "runs/gpu")
    ap.add_argument("--out", type=Path, default=ROOT / "results/stage3.md")
    args = ap.parse_args()

    # Runs of one multi-replay job share a node and are compared with each other
    # (group = that job). Single-replay jobs are grouped by window and rate, and
    # only their levels are compared with the simulator: nodes differ in speed.
    groups = defaultdict(list)
    for run_json in sorted(args.gpu_dir.glob("replay-*/run.json")):
        meta = json.loads(run_json.read_text())
        req = run_json.parent / "requests.jsonl"
        if not req.exists() or not str(meta.get("blocks") or "").isdigit():
            continue
        blocks = int(meta["blocks"])
        name, window, local, is_opaque = describe(meta["trace"])
        policy = meta["policy"]
        sim_policy = "lru" if policy == "native" else policy
        suffix = "" if blocks == 13000 else f"-b{blocks}"
        sim_dir = ROOT / "runs/stage3-sim" / f"{meta['trace'].replace('.jsonl', '')}-x{meta['speedup']}-{sim_policy}{suffix}"
        if not (sim_dir / "requests.jsonl").exists():
            subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(local), "--policy", sim_policy,
                            "--blocks", str(blocks - 1), "--speedup", str(meta["speedup"]), "--timing-model", str(MODEL),
                            "--out", str(sim_dir), "--keep-requests"], check=True, capture_output=True)
        hook = run_json.parent / "steplog.jsonl.kvhook.json"
        job = str(meta["job"])
        paired = "-" in job
        groups[(window, blocks, meta["speedup"], job.split("-")[0] if paired else "")].append({
            "job": job, "order": meta.get("order", 0), "node": meta.get("node", "?"), "policy": policy, "name": name,
            "gpu": load(req, name, is_opaque), "sim": load(sim_dir / "requests.jsonl", name, is_opaque),
            "local": local, "opaque": is_opaque, "sim_policy": sim_policy, "trace": meta["trace"],
            "label": policy + ("" if meta.get("hook") == "kv_hook2" or policy in ("lru", "native") else " (first hook)"),
            "hook": json.loads(hook.read_text()) if hook.exists() else None})

    head = ["| Window | Rate | Job | Node | Policy | Requests | Goodput sim | Goodput GPU | Hit ratio sim | Hit ratio GPU | Policy CPU on GPU |",
            "|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|"]
    paired_rows, single_rows, gains, matched = [], [], [], []
    for (window, blocks, speedup, base_job), runs in sorted(groups.items()):
        keys = None
        for run in runs:
            common = set(run["gpu"]) & set(run["sim"])
            keys = common if keys is None else keys & common
        if not keys:
            continue
        for run in runs:
            run["s"], run["g"] = stats(run["sim"], keys), stats(run["gpu"], keys)
        runs.sort(key=lambda r: (r["order"], r["job"]))
        w = window.replace(".jsonl", "") + ("" if blocks == 13000 else f", {blocks:,} blocks")
        for run in runs:
            s, g = run["s"], run["g"]
            cpu = f"{run['hook']['policy_seconds']:.2f} s" if run["hook"] else "—"
            row = (f"| {w} | {speedup} | {run['job']} | {run['node']} | {run['label']} | {len(keys):,} | {s['goodput']:.1f}% | "
                   f"{g['goodput']:.1f}% | {s['hit']:.1f}% | {g['hit']:.1f}% | {cpu} |")
            (paired_rows if base_job else single_rows).append(row)
        if not base_job:
            continue
        lrus = [r for r in runs if r["policy"] in ("lru", "native")]
        if not lrus:
            continue
        # Baseline = mean of the job's LRU runs (they bracket the other policies, so slow drift cancels).
        base = {side: {m: sum(r[side][m] for r in lrus) / len(lrus) for m in ("goodput", "hit", "e2e")} for side in ("s", "g")}
        entries = [(r["label"], r["s"], r["g"]) for r in runs if r not in lrus]
        for label, s_, g_ in entries:
            gains.append((w, speedup, runs[0]["node"], label,
                          s_["goodput"] - base["s"]["goodput"], g_["goodput"] - base["g"]["goodput"],
                          s_["hit"] - base["s"]["hit"], g_["hit"] - base["g"]["hit"],
                          100 * (s_["e2e"] / base["s"]["e2e"] - 1), 100 * (g_["e2e"] / base["g"]["e2e"] - 1)))
        # Same comparison with the simulator's load set so that its LRU goodput equals this job's.
        x, step = match_load(lrus[0], blocks, float(speedup), keys, base["g"]["goodput"])
        m_lru = stats(sim_rows(lrus[0], blocks, x), keys)
        for r in runs:
            if r in lrus:
                continue
            m = stats(sim_rows(r, blocks, x), keys)
            matched.append((w, speedup, runs[0]["node"], f"{x:g} ({step:+d}%)", m_lru["goodput"], base["g"]["goodput"], r["label"],
                            m["goodput"] - m_lru["goodput"], r["g"]["goodput"] - base["g"]["goodput"],
                            m["hit"] - m_lru["hit"], r["g"]["hit"] - base["g"]["hit"],
                            100 * (m["e2e"] / m_lru["e2e"] - 1), 100 * (r["g"]["e2e"] / base["g"]["e2e"] - 1)))
        if len(lrus) > 1:
            a, b = lrus[0], lrus[-1]
            gains.append((w, speedup, runs[0]["node"], "LRU last minus LRU first (noise)",
                          b["s"]["goodput"] - a["s"]["goodput"], b["g"]["goodput"] - a["g"]["goodput"],
                          b["s"]["hit"] - a["s"]["hit"], b["g"]["hit"] - a["g"]["hit"],
                          100 * (b["s"]["e2e"] / a["s"]["e2e"] - 1), 100 * (b["g"]["e2e"] / a["g"]["e2e"] - 1)))

    lines = ["# Stage 3: predicted against measured", "",
             "Tuned simulator (timing v4) against one GH200, 13,000 KV blocks unless a row says otherwise (the simulator uses one fewer). Goodput = share of requests with",
             "first token within 2 s and mean gap between tokens within 50 ms. Hit ratio = share of prompt tokens served from cache.",
             "Every number in a group uses the requests that completed in all of that group's runs, on both sides.", "",
             "## 1. Does the gain over LRU transfer", "",
             "Each row compares a policy with the mean of the LRU runs of the same job (same node, back to back;",
             "LRU runs first and last). The noise row is the last LRU run minus the first: differences that small are noise.", "",
             "Mean latency = mean time from sending a request to its last token; negative is better.",
             "\"(first hook)\": the run used gpu/kv_hook.py, which passed vLLM's reused block ids to the policy. That changes",
             "the behaviour of policies that keep per-id state across evictions (agent_t2_multi_a: yes; LFU and the single",
             "agents: no, checked in the simulator). Runs without the mark used gpu/kv_hook2.py.", "",
             "| Window | Rate | Node | Policy | Goodput gain sim | Goodput gain GPU | Hit ratio gain sim | Hit ratio gain GPU | Mean latency change sim | Mean latency change GPU |",
             "|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for w, speedup, node, label, gs, gg, hs, hg, es, eg in gains:
        lines.append(f"| {w} | {speedup} | {node} | {label} | {gs:+.1f} pp | {gg:+.1f} pp | {hs:+.1f} pp | {hg:+.1f} pp | {es:+.1f}% | {eg:+.1f}% |")
    if not gains:
        lines.append("| (no paired job has finished yet) | | | | | | | | | |")
    lines += ["", "## 1b. The same gains with the simulator's load matched to the job", "",
              "Near the load knee a 1 to 3% difference in node speed moves goodput by several points, so the simulator",
              "at the nominal rate can sit at a different point of the curve than the node did. Here the simulator's",
              "arrival rate is moved (1% steps, -10% to +15%) until its LRU goodput is closest to the job's own LRU runs.",
              "Only LRU is used to pick the rate; the other policies' gains are then predictions.", "",
              "| Window | Rate | Node | Matched sim rate | LRU goodput sim | LRU goodput GPU | Policy | Goodput gain sim | Goodput gain GPU | Hit ratio gain sim | Hit ratio gain GPU | Mean latency change sim | Mean latency change GPU |",
              "|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for w, speedup, node, rate, ls, lg, label, gs, gg, hs, hg, es, eg in matched:
        lines.append(f"| {w} | {speedup} | {node} | {rate} | {ls:.1f}% | {lg:.1f}% | {label} | {gs:+.1f} pp | {gg:+.1f} pp | {hs:+.1f} pp | {hg:+.1f} pp | {es:+.1f}% | {eg:+.1f}% |")
    lines += ["", "## 2. Paired runs, levels", ""] + head + paired_rows
    lines += ["", "## 3. Single-replay jobs, levels", "",
              "Each job landed on whatever node was free, so differences between these rows include node speed", 
              "(same window, same LRU policy: 69.7% on gh018, 78.5% on gh065). Do not read gains from this table.", ""] + head + single_rows
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
