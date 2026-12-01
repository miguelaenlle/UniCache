"""Compare two replays of the same trace request by request.

Usage: python scripts/online_serving/compare_replays.py <replay folder A> <replay folder B> [--boundary-s 2700]
Each folder is searched for latency_requests.csv and simulator_data.pkl. Prints how many requests
have identical QTTFT and hit tokens, split by arrival before or after the boundary, and the pooled
mean QTTFT and token-weighted hit ratio on each side.
"""
import argparse, csv, pickle
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("a"); p.add_argument("b"); p.add_argument("--boundary-s", type=float, default=2700.0)
args = p.parse_args()


def load(folder):
    d = sorted(Path(folder).glob("**/latency_requests.csv"))[-1].parent
    lat = {r["request_id"]: (float(r["arrival_s"]), float(r["ttft_s"])) for r in csv.DictReader(open(d / "latency_requests.csv"))}
    with open(d / "simulator_data.pkl", "rb") as f:
        meta = pickle.load(f)                      # trusted simulator output
    conv = meta["request_id_2_conv_key_map"]
    out = {}
    for rid, (hit, prompt) in meta["request_id_2_hit_count_map"].items():
        key = conv.get(rid, rid)
        if key in lat:
            out[key] = (*lat[key], hit, prompt)
    return out


A, B = load(args.a), load(args.b)
keys = sorted(set(A) & set(B))
print(f"requests: A {len(A)}, B {len(B)}, common {len(keys)}")
for name, side in (("before", lambda t: t < args.boundary_s), ("after", lambda t: t >= args.boundary_s)):
    ks = [k for k in keys if side(A[k][0])]
    if not ks:
        continue
    a, b = np.array([A[k] for k in ks]), np.array([B[k] for k in ks])
    same = int(((a[:, 1] == b[:, 1]) & (a[:, 2] == b[:, 2])).sum())
    print(f"arrived {name} {args.boundary_s:g} s: {len(ks)} requests, identical QTTFT and hits: {same}; "
          f"mean QTTFT A {a[:, 1].mean():.4f} s, B {b[:, 1].mean():.4f} s; "
          f"hit ratio A {100 * a[:, 2].sum() / a[:, 3].sum():.2f} %, B {100 * b[:, 2].sum() / b[:, 3].sum():.2f} %")
