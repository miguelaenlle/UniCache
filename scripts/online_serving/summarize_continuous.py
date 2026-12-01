"""One table for the continuous-replay experiment: every row is one replay of the same trace.

Usage: python scripts/online_serving/summarize_continuous.py <out dir> --from-s 5400 [--window-s 2700]
           <label>=<replay folder> [...] [--lru LRU] [--opt OPT]
Requests are scored if they arrive at or after --from-s (simulated seconds). Every number is read
from the replay's own latency_requests.csv and simulator_data.pkl (trusted simulator output).
Columns: mean and p99 QTTFT, token-weighted hit ratio, share of requests with no hit, change in
mean QTTFT against the --lru row, and the share of the LRU-to-OPT gap closed. Also prints mean QTTFT
per window of --window-s. Writes <out dir>/continuous-summary.csv.
"""
import argparse, csv, pickle
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("rows", nargs="+")
p.add_argument("--from-s", type=float, default=5400.0); p.add_argument("--window-s", type=float, default=2700.0)
p.add_argument("--lru", default="LRU"); p.add_argument("--opt", default="OPT")
a = p.parse_args()


def load(folder):
    """Array of (arrival_s, ttft_s, hit tokens, prompt tokens), one row per request."""
    d = sorted(Path(folder).glob("**/latency_requests.csv"))[-1].parent
    lat = {r["request_id"]: (float(r["arrival_s"]), float(r["ttft_s"])) for r in csv.DictReader(open(d / "latency_requests.csv"))}
    with open(d / "simulator_data.pkl", "rb") as f:
        meta = pickle.load(f)                      # trusted simulator output
    conv = meta["request_id_2_conv_key_map"]
    rows = [(*lat[conv.get(rid, rid)], hit, prompt) for rid, (hit, prompt) in meta["request_id_2_hit_count_map"].items()
            if conv.get(rid, rid) in lat]
    if len(rows) != len(lat):
        raise SystemExit(f"{d}: {len(rows)} hit records for {len(lat)} latency rows")
    return np.array(rows, dtype=float)


data = {}
for spec in a.rows:
    label, folder = spec.split("=", 1)
    data[label] = load(folder)
served = {k: r[r[:, 0] >= a.from_s] for k, r in data.items()}
mean = {k: r[:, 1].mean() for k, r in served.items()}
lru, opt = mean.get(a.lru), mean.get(a.opt)
print(f"Requests arriving from {a.from_s:g} s: {len(next(iter(served.values())))}. Changes are against LRU on the same requests.\n")
print("| | Mean QTTFT | vs LRU | p99 QTTFT | vs LRU | Mean hit ratio | vs LRU | Requests with no hit | LRU-to-OPT gap closed |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
out_rows = []
p99 = {k: float(np.percentile(r[:, 1], 99)) for k, r in served.items()}
hit = {k: r[:, 2].sum() / r[:, 3].sum() for k, r in served.items()}
for k, r in served.items():
    ratio = r[:, 2] / r[:, 3]
    ref = lru is not None and k != a.lru
    vs = f"{100 * (mean[k] / lru - 1):+.1f} %" if ref else ""
    vs99 = f"{100 * (p99[k] / p99[a.lru] - 1):+.1f} %" if ref else ""
    pp = f"{100 * (hit[k] - hit[a.lru]):+.1f} pp" if ref else ""
    gap = f"{100 * (lru - mean[k]) / (lru - opt):.0f} %" if ref and opt and lru != opt and mean[k] <= lru else ""
    print(f"| {k} | {mean[k]:.3f} s | {vs} | {p99[k]:.2f} s | {vs99} | {100 * hit[k]:.1f} % | {pp} | "
          f"{100 * (ratio == 0).mean():.1f} % | {gap} |")
    out_rows.append({"row": k, "requests": len(r), "ttft_mean_s": round(mean[k], 5), "ttft_p99_s": round(p99[k], 4),
                     "hit_mean": round(hit[k], 5), "hit_p99": round(float(np.percentile(ratio, 99)), 4),
                     "no_hit_share": round(float((ratio == 0).mean()), 5),
                     "ttft_mean_vs_lru_pct": round(100 * (mean[k] / lru - 1), 2) if ref else 0.0,
                     "ttft_p99_vs_lru_pct": round(100 * (p99[k] / p99[a.lru] - 1), 2) if ref else 0.0,
                     "hit_mean_vs_lru_pp": round(100 * (hit[k] - hit[a.lru]), 2) if ref else 0.0})
edges = np.arange(0, max(r[:, 0].max() for r in data.values()) + a.window_s, a.window_s)
print("\nBy arrival window: mean QTTFT, its change against LRU, and hit ratio\n")
print("| | " + " | ".join(f"T{i + 1}" for i in range(len(edges) - 1)) + " |"); print("|---|" + "---:|" * (len(edges) - 1))
def window_mean(r, lo, hi):
    w = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]
    return (w[:, 1].mean(), 100 * w[:, 2].sum() / w[:, 3].sum()) if len(w) else None
for k, r in data.items():
    cells = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m, base = window_mean(r, lo, hi), window_mean(data[a.lru], lo, hi) if a.lru in data else None
        if m is None:
            cells.append(""); continue
        d = f" ({100 * (m[0] / base[0] - 1):+.1f} %)" if base and k != a.lru else ""
        cells.append(f"{m[0]:.3f} s{d}, {m[1]:.1f} %")
    print(f"| {k} | " + " | ".join(cells) + " |")
Path(a.out).mkdir(parents=True, exist_ok=True)
with open(Path(a.out) / "continuous-summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
