"""Four metrics per loop, pooled over the served windows: {mean, p99} x {QTTFT, KV hit ratio}.

Usage: python scripts/online_serving/summarize_loops.py <run label base> <loops out dir> [--served 3 4 5 6]
  e.g. python scripts/online_serving/summarize_loops.py chutes-test-x8-cap45 result/online-serving/loops

Every number is read from the deploy replays' own files: per-request QTTFT from
latency_requests.csv and per-request hit and prompt tokens from simulator_data.pkl (trusted
simulator output). Loops, and which policy serves window w<k> (stagger of two windows):

  LRU                         built-in LRU                       <out>/lru-w<k>/
  naive                       the w1 run's policy on every k     its own deploy replay (w3), <out>/naive-p1-on-w<k>/
  basic                       run <base>-p<k-2>
  basic, all previous         run <base>-all-p<k-2>
  experiential                run <base>-exp-p<k-2>
  experiential, all previous  run <base>-all-exp-p<k-2>
The first served window (w3) is served by the w1 run's policy in every loop: w1 has no earlier
window and no experience. A loop with a missing run is reported as incomplete.
Writes <out>/loops-summary.csv and prints markdown tables.
"""
import argparse, csv, glob, hashlib, json, pickle, sys
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("base"); p.add_argument("out")
p.add_argument("--served", type=int, nargs="+", default=[3, 4, 5, 6])
a = p.parse_args()
OUT = Path(a.out)


def run_dir(label):
    d = sorted(glob.glob(f"result/policy-agent/*/*-{label}"))
    return Path(d[-1]) if d else None


def replay_dir(folder):
    """The simulator result folder under a replay folder (holds latency_requests.csv)."""
    hits = sorted(Path(folder).glob("**/latency_requests.csv")) if folder and Path(folder).exists() else []
    return hits[-1].parent if hits else None


def lru_dir(k):
    return replay_dir(OUT / f"lru-w{k}")


def deployed(run, k):
    """Result folder of the run's deployed policy on its deploy window, and what it deployed."""
    if run is None or not (run / "selection.json").exists():
        return None, None
    sel = json.loads((run / "selection.json").read_text())["submission"]
    d = replay_dir(run / f"internal/submission-{sel:04d}/eval")
    if d is None and sel == 0:
        d = lru_dir(k)            # submission 0 is the unchanged LRU start; its replay was reused
    info = {"submission": sel}
    dec = run / "sandbox/experience_out/decision.json"
    prev = run / "sandbox/experience/previous_policy.py"
    if prev.exists():
        cur = (run / f"internal/submission-{sel:04d}/policy.py").read_bytes()
        info["kept_previous"] = hashlib.sha256(cur).digest() == hashlib.sha256(prev.read_bytes()).digest()
        info["decision"] = json.loads(dec.read_text()) if dec.exists() else None
    return d, info


def requests(d):
    """Per-request (ttft_s, hit tokens, prompt tokens) from one replay's result folder."""
    ttft = {r["request_id"]: float(r["ttft_s"]) for r in csv.DictReader(open(d / "latency_requests.csv"))}
    with open(d / "simulator_data.pkl", "rb") as f:
        meta = pickle.load(f)                      # trusted simulator output
    conv = meta["request_id_2_conv_key_map"]
    rows = []
    for rid, (hit, prompt) in meta["request_id_2_hit_count_map"].items():
        key = conv.get(rid, rid)
        t = ttft.get(key, ttft.get(rid))
        if t is not None:
            rows.append((t, hit, prompt))
    if len(rows) != len(ttft):
        raise SystemExit(f"{d}: {len(rows)} hit records for {len(ttft)} latency rows")
    return np.array(rows, dtype=float)


first = run_dir(f"{a.base}-p1")
loops = {
    "LRU": lambda k: (lru_dir(k), None),
    "Naive loop": lambda k: (deployed(first, k)[0] if k == a.served[0] else replay_dir(OUT / f"naive-p1-on-w{k}/replay"), None),
    "Basic loop": lambda k: deployed(run_dir(f"{a.base}-p{k - 2}"), k),
    "Basic loop, all previous": lambda k: deployed(first if k == a.served[0] else run_dir(f"{a.base}-all-p{k - 2}"), k),
    "Experiential loop": lambda k: deployed(first if k == a.served[0] else run_dir(f"{a.base}-exp-p{k - 2}"), k),
    "Experiential loop, all previous": lambda k: deployed(first if k == a.served[0] else run_dir(f"{a.base}-all-exp-p{k - 2}"), k),
}
table, per_window, notes = {}, {}, []
for name, where in loops.items():
    parts, miss = [], []
    for k in a.served:
        d, info = where(k)
        if d is None:
            miss.append(f"w{k}"); continue
        r = requests(d); parts.append(r)
        per_window[(name, k)] = (r[:, 0].mean(), r[:, 1].sum() / r[:, 2].sum())
        if info and "kept_previous" in info:
            why = (info["decision"] or {}).get("reason", "no decision file; best tune submission deployed")
            notes.append(f"{name}, w{k}: {'kept the deployed policy' if info['kept_previous'] else 'deployed a new policy'} "
                         f"(submission {info['submission']}). {str(why)[:220]}")
    if miss:
        table[name] = {"missing": miss}; continue
    r = np.concatenate(parts); ratio = r[:, 1] / r[:, 2]
    table[name] = {"requests": len(r), "ttft_mean_s": r[:, 0].mean(), "ttft_p99_s": np.percentile(r[:, 0], 99),
                   "hit_mean": r[:, 1].sum() / r[:, 2].sum(), "hit_p99": np.percentile(ratio, 99), "no_hit_share": (ratio == 0).mean()}

lru = table.get("LRU", {})
print(f"Pooled over w{a.served[0]} to w{a.served[-1]} ({lru.get('requests', '?')} requests). Changes are against LRU on the same requests.\n")
print("| Loop | Mean QTTFT | vs LRU | p99 QTTFT | vs LRU | Mean hit ratio | vs LRU | p99 hit ratio | Requests with no hit |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
out_rows = []
for name, t in table.items():
    if "missing" in t:
        print(f"| {name} | incomplete: no deploy replay for {', '.join(t['missing'])} | | | | | | | |"); continue
    ref = name != "LRU" and "ttft_mean_s" in lru
    vs = lambda key: f"{100 * (t[key] / lru[key] - 1):+.1f} %" if ref else ""
    pp = f"{100 * (t['hit_mean'] - lru['hit_mean']):+.1f} pp" if ref else ""
    print(f"| {name} | {t['ttft_mean_s']:.3f} s | {vs('ttft_mean_s')} | {t['ttft_p99_s']:.2f} s | {vs('ttft_p99_s')} | "
          f"{100 * t['hit_mean']:.1f} % | {pp} | {100 * t['hit_p99']:.0f} % | {100 * t['no_hit_share']:.1f} % |")
    out_rows.append({"loop": name, **{k: (round(float(v), 5) if k != "requests" else v) for k, v in t.items()},
                     "ttft_mean_vs_lru_pct": round(100 * (t["ttft_mean_s"] / lru["ttft_mean_s"] - 1), 2) if ref else 0.0,
                     "ttft_p99_vs_lru_pct": round(100 * (t["ttft_p99_s"] / lru["ttft_p99_s"] - 1), 2) if ref else 0.0,
                     "hit_mean_vs_lru_pp": round(100 * (t["hit_mean"] - lru["hit_mean"]), 2) if ref else 0.0,
                     **{f"w{k}_ttft_mean_s": round(float(per_window[(name, k)][0]), 4) for k in a.served},
                     **{f"w{k}_hit": round(float(per_window[(name, k)][1]), 4) for k in a.served}})
print("\nPer window: mean QTTFT, its change against LRU, and hit ratio\n")
print("| Loop | " + " | ".join(f"w{k}" for k in a.served) + " |"); print("|---|" + "---:|" * len(a.served))
for name in table:
    cells = []
    for k in a.served:
        if (name, k) not in per_window:
            cells.append("missing"); continue
        q, h = per_window[(name, k)]
        d = f" ({100 * (q / per_window[('LRU', k)][0] - 1):+.1f} %)" if name != "LRU" and ("LRU", k) in per_window else ""
        cells.append(f"{q:.3f} s{d}, {100 * h:.1f} %")
    print(f"| {name} | " + " | ".join(cells) + " |")
if notes:
    print("\nDeploy decisions in the experiential loops\n"); [print("* " + n) for n in notes]
if out_rows:
    with open(OUT / "loops-summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
    print(f"\nwrote {OUT / 'loops-summary.csv'}")
