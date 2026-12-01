"""Build the online-serving results sheet from finished runs. Reads only; every number comes from a
run's own files.

Usage: python scripts/online_serving/collect_results.py <run label prefix> <baselines dir> [--cross <dir>] [--out <csv>]
  e.g. python scripts/online_serving/collect_results.py chutes-6h-const-x8-cap180 result/online-serving/baselines-x8

One row per agent run P<i> (tuned on w<i>, deployed on a later window). Sources:
  agent runs   result/policy-agent/<date>/<time>-<prefix>-p<i>/   (the latest finished run per i)
  baselines    <baselines dir>/<trace>-w<k>/sweep.csv             (sweep_window.py; built-in policies and refined OPT)
  cross cells  <cross dir>/p<j>-on-w<k>/score.json                (replay_policy.py; tuned-once and no-lag)
All percentages are mean QTTFT against LRU on the same window; negative is faster.
"""
import argparse, csv, glob, json, os
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("prefix"); p.add_argument("baselines")
p.add_argument("--cross"); p.add_argument("--out")
a = p.parse_args()
HEUR = ["LRU", "LFU", "ARC", "LeCaR", "FIFO"]


def pct(x, ref):
    return "" if x is None or not ref else round(100 * (x / ref - 1), 1)


def baselines(k):
    """policy -> (mean QTTFT, hit ratio) on window k, from the sweep; {} if missing."""
    out = {}
    for f in glob.glob(f"{a.baselines}/*-w{k}/sweep.csv"):
        for r in csv.DictReader(open(f)):
            out[r["policy"]] = (float(r["qttft_mean_s"]), float(r["hit_ratio"]))
    return out


def cross(j, k):
    f = Path(a.cross or "") / f"p{j}-on-w{k}" / "score.json"
    return json.loads(f.read_text())["ttft_mean_s"] if a.cross and f.is_file() else None


runs = {}
for d in sorted(glob.glob(f"result/policy-agent/*/*-{a.prefix}-p*")):
    if os.path.exists(d + "/stop.json") and os.path.exists(d + "/selection.json"):
        runs[int(d.rsplit("-p", 1)[1])] = Path(d)
first = min(runs) if runs else None
rows = []
for i, d in sorted(runs.items()):
    meta = json.loads((d / "run.json").read_text())
    args, trace = meta["args"], meta["trace"]
    tune_w, dep_w = Path(trace["configs"]["tune"]["path"]).parent.name, Path(trace["configs"]["eval"]["path"]).parent.name
    k_t, k_d = int(tune_w[1:]), int(dep_w[1:])
    base = json.loads((d / "baseline-results.json").read_text())["LRU"]
    subs = [json.loads(x) for x in (d / "submissions.jsonl").read_text().splitlines()]
    sel = json.loads((d / "selection.json").read_text())["submission"]
    kept = next(r for r in subs if r["submission"] == sel)
    tl = json.loads((d / "time_limit.json").read_text()) if (d / "time_limit.json").exists() else {}
    used = (os.path.getmtime(d / "claude.log") - tl["agent_started_unix"]) / 60 if tl and (d / "claude.log").exists() else None
    bt, bd = baselines(k_t), baselines(k_d)
    lt, ld = base["tune"]["ttft_mean_s"], base["eval"]["ttft_mean_s"]
    pick = min((h for h in HEUR if h in bt), key=lambda h: bt[h][0], default=None)   # best heuristic on the tune window
    row = {
        "Run": f"P{i}", "Tune window": tune_w, "Deploy window": dep_w, "Multiplier": f"x{args['load']:g}",
        "Time limit (min)": tl.get("time_limit_min", ""), "Submission budget": args["max_submissions"],
        "Deploy requests": trace["deploy_window"]["requests"],
        "LRU tune QTTFT (s)": round(lt, 3), "Agent tune vs LRU (%)": pct(kept["tune"]["ttft_mean_s"], lt),
        "Submissions used": len(subs) - 1, "Failed": sum(r["status"] != "ok" for r in subs), "Kept submission": sel,
        "Agent minutes used": round(used, 1) if used else "",
        "LRU deploy QTTFT (s)": round(ld, 3), "LRU deploy hit (%)": round(100 * base["eval"]["token_weighted_hit_ratio"], 1),
        "Agent online deploy vs LRU (%)": pct(kept.get("eval", {}).get("ttft_mean_s"), ld),
        "Agent online deploy hit vs LRU (pp)": round(100 * (kept["eval"]["token_weighted_hit_ratio"] - base["eval"]["token_weighted_hit_ratio"]), 1) if "eval" in kept else "",
        "Best heuristic on tune window": pick or "",
        "Best heuristic deploy vs LRU (%)": pct(bd[pick][0], bd["LRU"][0]) if pick and pick in bd and "LRU" in bd else "",
    }
    for h in HEUR[1:] + ["OPT"]:
        row[f"{h} deploy vs LRU (%)"] = pct(bd[h][0], bd["LRU"][0]) if h in bd and "LRU" in bd else ""
    row["Tuned once (first run's policy) deploy vs LRU (%)"] = (row["Agent online deploy vs LRU (%)"] if i == first
                                                              else pct(cross(first, k_d), ld))
    row["No-lag reference (tuned on previous window) deploy vs LRU (%)"] = pct(cross(k_d - 1, k_d), ld)
    row["Stop reason"] = json.loads((d / "stop.json").read_text())["reason"][:120]
    rows.append(row)

if not rows:
    raise SystemExit("no finished runs for this prefix")
out = Path(a.out or f"result/online-serving/results-{a.prefix}.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
show = ["Run", "Tune window", "Deploy window", "Agent tune vs LRU (%)", "Submissions used", "Agent minutes used",
        "LRU deploy QTTFT (s)", "Agent online deploy vs LRU (%)", "Best heuristic on tune window",
        "Best heuristic deploy vs LRU (%)", "OPT deploy vs LRU (%)", "Tuned once (first run's policy) deploy vs LRU (%)",
        "No-lag reference (tuned on previous window) deploy vs LRU (%)"]
print("| " + " | ".join(show) + " |"); print("|" + "---|" * len(show))
for r in rows:
    print("| " + " | ".join(str(r[c]) for c in show) + " |")
print(f"\nwrote {out}")
