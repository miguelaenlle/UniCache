#!/usr/bin/env python3
"""Table B: team re-tunes at one confirmed drift point, by lookback and with or without the experience pack.

  table_b.py <period> <t>          prints markdown; reads runs/online2/agents/<period>-t<t>-lb*-{exp,noexp}-r*/online2-result.json

Held-out: the six server-hours after the hour the team works in, replayed once from an empty cache. Gains in goodput
percentage points, mean ± sample SD over identical repeats of the team run.
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def f(xs, fmt="+.1f", unit=" pp"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "—"
    return f"{st.mean(xs):{fmt}} ± {st.stdev(xs):{fmt.lstrip('+')}}{unit}" if len(xs) > 1 else f"{xs[0]:{fmt}}{unit}"


def rows(period, t, part="held"):
    groups = {}
    for p in sorted((ROOT / "runs/online2/agents").glob(f"{period}-t{t}-lb*-r*/online2-result.json")):
        r = json.loads(p.read_text())
        if "smoke" in r["run"]:
            continue
        groups.setdefault((r["lookback"], r["experience"]), []).append(r)
    return groups


def main():
    period, t = sys.argv[1], int(sys.argv[2])
    groups = rows(period, t)
    if not groups:
        print("no finished runs")
        return
    any_r = next(iter(groups.values()))[0]
    out = []
    for part, title in (("held", f"hours {t + 1} to {t + 6} (after the team's hour; never in a run folder)"), ("gate", f"hour {t} (the hour that passes while the team works)")):
        d = any_r[part]
        base = lambda k: f"{d[k]['goodput_pct']:.1f}%, {d[k]['latency_mean_ms'] / 1000:.1f} s, p99 {d[k]['ttft_p99_ms'] / 1000:.1f} s"
        out += [f"**Scored on {title}**: {d['default']['requests']:,} requests. Default (LRU, first come first served): {base('default')}. "
                f"Old deployed policy ({any_r['deployed']}): {base('deployed')}. Library switch ({any_r['switch']}): {base('switch')}.", "",
                "| Lookback | Experience pack | n | Tuning requests | Tune: mean latency against default | Goodput gain over default | Over the old deployed policy | Over the library switch | Mean latency against default | Against the library switch | p99 first-token time against default's | Runs inside the p99 limit | Kept the default or failed the check | Team wall time, min |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for (lb, exp), rs in sorted(groups.items(), key=lambda kv: (not kv[0][1], kv[0][0])):
            c = [r[part]["candidate"] for r in rs]
            g = lambda k: [x["goodput_pct"] - r[part][k]["goodput_pct"] for x, r in zip(c, rs)]
            lat = lambda k: [100 * (x["latency_mean_ms"] / r[part][k]["latency_mean_ms"] - 1) for x, r in zip(c, rs)]
            p99 = [x["ttft_p99_ms"] / r[part]["default"]["ttft_p99_ms"] for x, r in zip(c, rs)]
            tune = [100 * (r["tune"]["selected"]["latency_mean_ms"] / r["tune"]["default"]["latency_mean_ms"] - 1) for r in rs]
            out.append(f"| {lb} h | {'yes' if exp else 'no (control)'} | {len(rs)} | {rs[0]['tune_requests']:,} | {f(tune, '+.0f', '%')} | {f(g('default'))} | {f(g('deployed'))} | {f(g('switch'))} | "
                       f"{f(lat('default'), '+.0f', '%')} | {f(lat('switch'), '+.0f', '%')} | {f(p99, '.2f', 'x')} | {sum(x <= 1.10 for x in p99)} of {len(rs)} | "
                       f"{sum(r['policy'] is None for r in rs)} | {f([r['agent_minutes'] for r in rs], '.0f', '')} |")
        out.append("")
    out += ["Per run (held-out goodput gain over default, pp; submissions used; selected submission; policy lines):", ""]
    for (lb, exp), rs in sorted(groups.items(), key=lambda kv: (not kv[0][1], kv[0][0])):
        out.append(f"- lookback {lb} h, {'with' if exp else 'without'} experience: " + "; ".join(
            f"{r['run'].rsplit('-', 1)[1]} {r['held']['candidate']['goodput_pct'] - r['held']['default']['goodput_pct']:+.1f} ({r['submissions']} submissions, selected {r['selected_submission']}, {r['policy_lines']} lines)" for r in rs))
    print("\n".join(out))


if __name__ == "__main__":
    main()
