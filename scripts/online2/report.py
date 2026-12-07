#!/usr/bin/env python3
"""Assemble results/online-hourly.md from the study's tables.

  report.py            (run from scripts/online2/)

The prose lives in runs/online2/report-text.json ({"summary": [...], "a": [...], "b": [...], "c": [...], "limits": [...]},
lists of markdown lines written after reading the tables); the tables are generated here, so re-running after a run
finishes updates the numbers without touching the text.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import detect
import table_b
import table_c

ROOT = detect.ROOT
B_PERIOD, B_T = "D", 27


def capture(fn, *argv):
    old, buf = sys.argv, io.StringIO()
    sys.argv = [fn.__module__, *map(str, argv)]
    try:
        with contextlib.redirect_stdout(buf):
            fn()
    except Exception as exc:  # a table whose inputs are not there yet
        buf.write(f"(not available: {exc})\n")
    finally:
        sys.argv = old
    return buf.getvalue().rstrip().splitlines()


def main():
    text = json.loads((ROOT / "runs/online2/report-text.json").read_text()) if (ROOT / "runs/online2/report-text.json").exists() else {}
    t = lambda k: text.get(k, [])
    m, hours = detect.load("D")
    starts = ["w0-r1", "w0-r2", "w0-r3"]
    out = ["# Online serving with an hourly drift check: which settings, and does a one-hour team re-tune help? (simulator)", "",
           *t("summary"), "",
           "## Setup", "",
           "- **Trace and load:** the whole Chutes chat trace (131 days) at one arrival-rate multiplier, 8.0x, 13,000 KV blocks,",
           "  timing model fitted to the GH200 (`models/gh200-qwen3-32b-fp8-v4.json`). One server-hour is 3,600 s of server time,",
           "  which is eight trace-hours. Simulator only; no GPU run.",
           "- **Periods:** D = trace weeks 1 to 4 (84 server-hours, 161,694 served requests): every setting below was chosen here.",
           "  E = trace weeks 5 to 8 (84 server-hours, 96,941 served requests): table C is reported here. Week 0 is where the",
           "  starting policies were tuned.",
           "- **Default:** LRU eviction, first come first served. **Goodput:** share of requests with first token within 2 s and",
           "  mean gap between tokens within 50 ms. Gains are percentage points (pp) over the default on the same hours.",
           "- **Starting (tuned-once) policies:** w0-r1, w0-r2, w0-r3: three repeats of one agent tuning on the busiest 3,000",
           "  requests of trace week 0 (`runs/online-agents/chw-retune-w0-r*`). n = 3 below means these three starting policies.",
           "- **Library:** the default, the starting policy, a policy tuned on a 6-minute window of the same service (ch-r1), and",
           "  the weekly single-agent policies w1-r1 to w4-r1, each from the hour it exists.",
           "- **Hourly scores:** each policy is replayed continuously over the whole period on its own and scored per",
           "  server-hour by request arrival (`scripts/online2/hourly.py`). The drift check reads these; they stand in for a",
           "  shadow replay of the last hour of the log.",
           "- **Drift check:** at the end of every I-th hour, on the last W hours: lead = deployed - default goodput; regret =",
           "  best allowed library policy - deployed. Degraded if lead < 1 pp while the default is under 90%, or regret >= 1 pp,",
           "  or (rule \"floor\") the deployed policy's goodput is under 80%. Drift is confirmed after K degraded checks in a row.",
           "- **Team re-tune:** researcher, supervisor, ablator (`agent/run_glia.sh`), eviction and scheduling, mean latency with",
           "  the p99 limit (p99 first-token time at most 1.10x the default's on the tuning traffic), 30 submissions and a hard",
           "  60-minute cap stated in the task text. Hours after the drift point never enter a run folder.", "",
           "## Table A. Drift check: how often, how many degraded checks, which window (period D, replays only)", "",
           *t("a"), "",
           "### A1. The three rules at an hourly check, three degraded checks, one-hour window", "",
           *capture(detect.main, "rules", "D", *starts), "",
           "### A2. Grid for the rule \"no lead, regret, or goodput under 80%\"", "",
           *detect.grid("D", starts, "floor"), "",
           "Columns: a confirmation is \"too late\" when the degraded stretch it belongs to is over before a re-tuned policy could",
           "serve (the team needs the hour after the confirmation). \"Degraded hours still ahead\": hours of that stretch left from",
           "then on, summed over confirmations; the share is of all degraded hours of the starting policy. Counts are with the",
           "starting policy kept (the detector re-arms at the first check that is not degraded). The library-switch loop deploys",
           "the best allowed library policy at each confirmation, estimated from the hourly scores. Mean ± sample SD over the",
           "three starting policies.", "",
           "### A3. The same grid on period E (not used to choose anything)", "",
           *(detect.grid("E", starts, "floor") if (ROOT / "runs/online2/cont/E/w0-r3/hours.json").exists() else ["(period E replays not finished)"]), "",
           "## Table B. Team re-tune at a confirmed drift point: lookback and experience (period D, hour 27)", "",
           *t("b"), "",
           *capture(table_b.main, B_PERIOD, B_T), "",
           "## Table C. Closed loop on period E", "",
           *t("c"), "",
           *capture(table_c.main, "E"), "",
           "## Recommended settings, and what this does not cover", "",
           *t("limits"), "",
           "## Files", "",
           "- Scripts: `scripts/online2/` (`hourly.py`, `detect.py`, `tune_setup.py`, `score_tune.py`, `loop.py`, `table_b.py`, `table_c.py`, `report.py`).",
           "- Hourly scores: `runs/online2/cont/<period>/<policy>/hours.json`. Team runs: `runs/online2/agents/`. Loop logs: `runs/online2/loop/`.",
           "- Rebuild this file: `cd scripts/online2 && ../../aisim/python/aisim/.venv/bin/python report.py`."]
    (ROOT / "results/online-hourly.md").write_text("\n".join(out) + "\n")
    print(f"results/online-hourly.md: {len(out)} lines")


if __name__ == "__main__":
    main()
