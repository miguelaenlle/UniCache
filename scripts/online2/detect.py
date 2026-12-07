#!/usr/bin/env python3
"""Drift detector on hourly scores, and the detector grid (table A). Replays only, no agents.

  detect.py grid <period> [--rule design|lead|floor] [--floor 80] [deployed ...]     prints the grid as markdown
  detect.py rules <period>                                                          the three rules side by side
  detect.py hours <period> <deployed> [--rule ...]                                  hour by hour

Input: runs/online2/cont/<period>/<name>/hours.json (scripts/online2/hourly.py): each policy replayed continuously
over the whole period and scored per server-hour. A check at the end of hour t - 1 looks at the last W hours:
  lead    = deployed goodput - default goodput              (same hours, same traffic; default = LRU, first come first served)
  regret  = best allowed library policy's goodput - deployed goodput
An hour window is degraded under
  design  lead < LEAD_PP while the default is under HEADROOM %, or regret >= REGRET_PP, or the deployed policy's p99
          first-token time is over GUARD x the default's           (the rule of the hand-off)
  lead    the same without the p99 clause
  floor   as `lead`, or the deployed policy's goodput is under FLOOR %      (sustained low goodput, whatever the default does)
Checks run every I hours; drift is confirmed after K degraded checks in a row, so a one-hour load spike alone never
confirms with K >= 2.
A library policy may replace the deployed one only if its p99 on the window is at most GUARD x the larger of the
default's and the deployed policy's (do no harm to the tail). The library of a run is the default, the policy the
run started from, and policies tuned elsewhere on this service, each from the hour it exists (AVAILABLE); other
repeats of the starting policy's own tuning run are not in it.
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEAD_PP, HEADROOM, REGRET_PP, GUARD, FLOOR = 1.0, 90.0, 1.0, 1.10, 80.0
WEEK_H = 21  # server-hours per trace week at 8.0x
# period -> {library policy: first hour it exists}. Weekly policies were tuned on a slice that ends before day 6 of
# their week; they count as available from the start of the next week.
AVAILABLE = {"D": {"default": 0, "w0-r1": 0, "w0-r2": 0, "w0-r3": 0, "ch-r1": 0, "w1-r1": WEEK_H, "w2-r1": 2 * WEEK_H, "w3-r1": 3 * WEEK_H},
             "E": {"default": 0, "w0-r1": 0, "w0-r2": 0, "w0-r3": 0, "ch-r1": 0, "w1-r1": 0, "w2-r1": 0, "w3-r1": 0, "w4-r1": 0}}


def load(period, names=None):
    """-> ({name: [hour dict or None, ...]}, hours) for the policies that have finished replaying."""
    out = {}
    for d in sorted((ROOT / "runs/online2/cont" / period).iterdir()):
        if (d / "hours.json").exists() and (names is None or d.name in names):
            out[d.name] = json.loads((d / "hours.json").read_text())
    hours = max(int(k) for h in out.values() for k in h) + 1
    return {name: [h.get(str(i)) for i in range(hours)] for name, h in out.items()}, hours


def library(m, period, start, t):
    """Names in the library of a run that started from `start`, at hour t."""
    return [p for p, first in AVAILABLE[period].items() if p in m and first <= t and not (p.startswith("w0-") and start.startswith("w0-") and p != start)]


def window(rows, t, w):
    """Score of hours [t - w, t): goodput %, p99 first-token ms, mean latency ms, requests."""
    hs = [r for r in rows[max(0, t - w):t] if r]
    n = sum(h["n"] for h in hs)
    if not n:
        return None
    ttft = sorted(x for h in hs for x in h["ttft"])
    return {"n": n, "goodput": 100 * sum(h["good"] for h in hs) / n, "p99": ttft[min(len(ttft) - 1, int(0.99 * len(ttft)))],
            "latency": sum(h["e2e_ms"] for h in hs) / n}


def check(m, period, start, deployed, t, w, rule="floor", floor=FLOOR, tailsafe=True):
    """A check at the end of hour t - 1 -> None if the window is empty, else degraded, why, lead, regret, best (switch target)."""
    d, lru = window(m[deployed], t, w), window(m["default"], t, w)
    if not d or not lru:
        return None
    lib = {p: window(m[p], t, w) for p in library(m, period, start, t)}
    limit = GUARD * max(lru["p99"], d["p99"])
    ok = {p: s for p, s in lib.items() if s and (s["p99"] <= limit or not tailsafe)}
    ok[deployed] = d
    best = max(ok, key=lambda p: (ok[p]["goodput"], p == deployed, p == "default"))
    lead, regret = d["goodput"] - lru["goodput"], ok[best]["goodput"] - d["goodput"]
    why = []
    if lead < LEAD_PP and lru["goodput"] < HEADROOM:
        why.append("no lead")
    if regret >= REGRET_PP:
        why.append("regret")
    if rule == "design" and d["p99"] > GUARD * lru["p99"]:
        why.append("tail")
    if rule == "floor" and d["goodput"] < floor:
        why.append("low goodput")
    return {"degraded": bool(why), "why": why, "lead": lead, "regret": regret, "best": best, "lru": lru["goodput"], "deployed": d["goodput"]}


def spike_hours(m, hours):
    """Hours whose request count is at least 1.5 times the median of the six hours before."""
    n = [(h or {"n": 0})["n"] for h in m["default"]]
    return {t for t in range(6, hours) if n[t] >= 1.5 * st.median(n[t - 6:t]) and n[t] > 0}


def run(m, hours, period, start, interval, persist, w, switch, rule="floor", floor=FLOOR, tailsafe=True):
    """Walk the period from `start`. switch=False: the deployed policy stays (counts confirmations; after one, the
    detector re-arms at the next check that is not degraded). switch=True: on a confirmed drift the best allowed
    library policy on the window is deployed (library-switch loop).
    -> (confirmations [(hour, why, best)], policy serving each hour)."""
    serving, fires, streak, armed, cur = [], [], 0, True, start
    for t in range(hours + 1):
        if t and t % interval == 0:
            c = check(m, period, start, cur, t, w, rule, floor, tailsafe)
            if c and c["degraded"]:
                streak += 1
                if streak >= persist and armed:
                    fires.append((t, c["why"], c["best"]))
                    if switch:
                        cur, streak = c["best"], 0
                    else:
                        armed = False
            elif c:
                streak, armed = 0, True
        if t < hours:
            serving.append(cur)
    return fires, serving


def total(m, serving):
    n = sum(m["default"][t]["n"] for t in range(len(serving)) if m["default"][t])
    return 100 * sum((m[p][t] or {"good": 0})["good"] for t, p in enumerate(serving)) / n


def stretches(m, hours, period, start, rule, floor):
    """Maximal runs of degraded hours of the starting policy, judged hour by hour -> [(first, last)]."""
    bad = [bool((c := check(m, period, start, start, t + 1, 1, rule, floor)) and c["degraded"]) for t in range(hours)]
    out, t = [], 0
    while t < hours:
        if bad[t]:
            e = t
            while e + 1 < hours and bad[e + 1]:
                e += 1
            out.append((t, e))
            t = e + 1
        else:
            t += 1
    return out


def f(xs, d=1):
    return f"{st.mean(xs):.{d}f} ± {st.stdev(xs):.{d}f}" if len(xs) > 1 else f"{xs[0]:.{d}f}"


def measure(m, hours, period, starts, interval, persist, w, rule, floor):
    spikes = spike_hours(m, hours)
    keys = ("fires", "retune", "wasted", "wasted_spike", "ahead", "share", "loop", "kept", "switches", "loop_any")
    acc = {k: [] for k in keys}
    delays = []
    for start in starts:
        fires, _ = run(m, hours, period, start, interval, persist, w, False, rule, floor)
        runs_ = stretches(m, hours, period, start, rule, floor)
        degraded_hours = sum(b - a + 1 for a, b in runs_)
        wasted = wspike = ahead = 0
        for ft, _, _ in fires:  # the check ran at the end of hour ft - 1; a re-tuned policy could serve from hour ft + 1
            cur = next(((a, b) for a, b in runs_ if a <= ft - 1 <= b), None)
            left = max(0, cur[1] - ft) if cur else 0
            ahead += left
            if cur:
                delays.append(ft - cur[0])
            if left == 0:
                wasted += 1
                wspike += bool(cur) and cur[1] - cur[0] + 1 <= 2 and any(h in spikes for h in range(cur[0], cur[1] + 1))
        f2, serving = run(m, hours, period, start, interval, persist, w, True, rule, floor)
        _, serving_any = run(m, hours, period, start, interval, persist, w, True, rule, floor, False)
        for k, v in zip(keys, (len(fires), sum(1 for _, _, b in fires if b == start), wasted, wspike, ahead, 100 * ahead / max(1, degraded_hours),
                               total(m, serving), total(m, [start] * hours), sum(1 for _, _, b in f2 if b != start), total(m, serving_any))):
            acc[k].append(v)
    return acc, delays


HEAD = ["| Check every | Degraded checks to confirm | Window | Confirmed drifts | With no better library policy (a re-tune is the only move) | Hours from the start of the degraded stretch to confirmation | Confirmed too late (stretch over before a new policy could serve) | Of those, on a 1 to 2 hour load spike | Degraded hours still ahead when a new policy is ready | Share of all degraded hours | Library-switch loop: goodput | Its lead over the starting policy kept | The same loop without the tail condition on the switch | Checks |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]


def row(m, hours, period, starts, interval, persist, w, rule, floor):
    a, delays = measure(m, hours, period, starts, interval, persist, w, rule, floor)
    return (f"| {interval} h | {persist} | {w} h | {f(a['fires'])} | {f(a['retune'])} | {f'{st.median(delays):.0f}' if delays else '—'} | {f(a['wasted'])} | {f(a['wasted_spike'])} | "
            f"{f(a['ahead'])} | {f(a['share'], 0)}% | {f(a['loop'])}% | {st.mean(x - y for x, y in zip(a['loop'], a['kept'])):+.1f} pp | {f(a['loop_any'])}% ({st.mean(x - y for x, y in zip(a['loop_any'], a['kept'])):+.1f} pp) | {hours // interval} |")


def grid(period, starts, rule="floor", floor=FLOOR):
    m, hours = load(period)
    lines = [f"Default over the period: {total(m, ['default'] * hours):.1f}%. Starting policies kept for the whole period: "
             + ", ".join(f"{d} {total(m, [d] * hours):.1f}%" for d in starts) + ". Degraded stretches of the starting policy (hour by hour): "
             + "; ".join(f"{d}: {len(s)} stretches, {sum(b - a + 1 for a, b in s)} hours, {sum(1 for a, b in s if b - a >= 2)} of 3 hours or more"
                         for d in starts for s in [stretches(m, hours, period, d, rule, floor)]) + ".", "", *HEAD]
    for interval in (1, 2, 4):
        for persist in (1, 2, 3):
            for w in (1, 2):
                lines.append(row(m, hours, period, starts, interval, persist, w, rule, floor))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["grid", "hours", "rules"])
    ap.add_argument("period")
    ap.add_argument("deployed", nargs="*", default=["w0-r1", "w0-r2", "w0-r3"])
    ap.add_argument("--rule", default="floor", choices=["design", "lead", "floor"])
    ap.add_argument("--floor", type=float, default=FLOOR)
    args = ap.parse_args()
    if args.mode == "grid":
        print("\n".join(grid(args.period, args.deployed, args.rule, args.floor)))
        return
    m, hours = load(args.period)
    if args.mode == "rules":
        print("\n".join(["| Rule | " + HEAD[0].split("|", 1)[1].strip(), "|---" + HEAD[1]]))
        for rule, floor, label in (("design", 0, "design: no lead, regret or tail"), ("lead", 0, "no lead or regret"), ("floor", 70.0, "no lead, regret, or goodput under 70%"),
                                   ("floor", 80.0, "no lead, regret, or goodput under 80%"), ("floor", 90.0, "no lead, regret, or goodput under 90%")):
            print(f"| {label} " + row(m, hours, args.period, args.deployed, 1, 3, 1, rule, floor))
        return
    dep = args.deployed[0]
    spikes = spike_hours(m, hours)
    print("hour requests default% deployed% lead regret best why")
    for t in range(1, hours + 1):
        c = check(m, args.period, dep, dep, t, 1, args.rule, args.floor)
        if c:
            print(f"{t - 1:3d} {m['default'][t - 1]['n']:5d} {c['lru']:5.1f} {c['deployed']:5.1f} {c['lead']:+6.1f} {c['regret']:+6.1f} {c['best']:8s} {','.join(c['why'])}{' SPIKE' if t - 1 in spikes else ''}")


if __name__ == "__main__":
    sys.exit(main())
