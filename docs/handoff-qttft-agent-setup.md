# Handoff: choosing a setup for QTTFT-objective agent policy optimization

Written 2026-11-27 for an agent that will help Miguel think through the next step. Read
this first, then `AGENTS.md` (project context and rules). This is a thinking aid. No
decision has been made.

## The problem in one paragraph

We want a coding agent to write a KV-cache eviction policy that lowers **QTTFT** (arrival
to first token, including queueing), not just hit ratio. To be worth doing, the setup
needs a workload where (a) requests actually queue, so the eviction policy moves QTTFT,
(b) the policies spread visibly, with OPT well below the best heuristic, and (c) there is
a **tune** split and a disjoint **eval** split, and both saturate. So far the only
configuration that satisfies (a) and (b) at the paper's load is the full **Trace #1 at ×1
on our A100-3B simulator config, with a batch cap of 256**, and it cannot be split into
two saturated halves. Miguel's current leaning: tune the agent on T#1, then have a friend
with A100s do the real-GPU side. The open question is whether we've exhausted the
alternatives.

## Background you need

* **Paper.** UniCache (xsyslab). Table 5 reports QTTFT for 8 policies on 3 mixed traces,
  measured on **one real A100 with Llama-3.2-3B**. The KV budget is 0.9 × 63 GiB = 66,355
  blocks of 8 tokens. Its 1B results (Fig. 1, Table 1) are hit ratio only. As far as our
  notes record, the paper has no 1B QTTFT; the PDF isn't in the repo, so this is unconfirmed.
* **Simulator.** UniCache (the vLLM V0 scheduler on a laptop CPU, virtual clock, no weights).
  Step time comes from one of two sources:
  * **A100-3B:** aiconfigurator `a100_sxm` tables, **uncalibrated**. Kernel time only,
    with no per-step or per-request overhead.
  * **GH200-1B:** our v8 calibration (`calibrations/gh200-llama-3.2-1b-v8.json`), a direct
    step model fitted on a synthetic GH200 sweep. Against held-out real GH200 runs: TTFT
    median error 13 %, ITL 3 %, hit ratio 0.12 pp. Block size 16, because 8-token blocks
    need xformers, which has no Arm build.
* **Traces.** `TaskData/Hybrid/test1-3` correspond to the paper's T#1–T#3. Session starts
  are a seeded Poisson process at 1/s for about 30 minutes; follow-up turns arrive after
  the previous turn ends plus a lognormal think time. **ToolBench is missing locally and
  was dropped everywhere.** ALFRED comes from the paper's scale_5000 set; we re-tokenized
  only the first 600 sessions (`prepare_alfred_scale.py`), and the UUIDs it inserts make
  the content match only statistically.

  | Trace | Composition (ToolBench dropped) | Requests | Multi-turn share |
  |---|---|---:|---:|
  | T#1 | APPS, CodeParrot, MASH-QA ×1800 each; ALFRED ×500 (~40 turns); ShareGPT ×500 | 27,049 | 80 % |
  | T#2 | Same, ALFRED ×100 (~42 turns) | 11,188 | 52 % |
  | T#3 | No ALFRED | 6,965 | 22 % |

* **Load ×k.** Session starts are k× faster, and the think-time lognormal mu drops by
  ln k. **Knee k\*** is the smallest load at which LRU QTTFT exceeds 3× its lowest-load
  value. The knee is a cliff: QTTFT goes from ~15–30 ms to seconds in one load step.
* **Batch cap.** `max_num_seqs` is 32 in every upstream script; vLLM's default is 256. The
  paper doesn't state its value.
* **OPT.** Bélády on hit ratio, refined to a fixed point with `refine_opt.py`, because the
  no-cache future map goes stale once hits change step times. It is not QTTFT-optimal, so
  "headroom" is an indicator, not a strict bound.

## What has been tried, and what happened

Simulator only unless noted. QTTFT is the mean in seconds. "×LRU" means the policy's
QTTFT divided by LRU's.

### 1. Paper reproduction at ×1 (A100-3B, cap 32)

| Trace | LRU, ours vs paper | Spearman ρ vs paper | Same side of LRU | OPT vs best online |
|---|---|---:|---:|---:|
| T#1 | 10.67 s vs 4.94 s | 0.52 | 5/7 | 78 % |
| T#2 | 0.018 s vs 0.28 s | 1.00 | 7/7 | 10 % |
| T#3 | 0.018 s vs 0.13 s | 0.93 | 7/7 | 11 % |

Only T#1 queues. On T#2 and T#3 the ordering matches, but QTTFT is 7–15× below the paper.
Writeup: `docs/table5-paper-load-repro.md`.

### 2. Knee sweep and Table 5 at 0.8 k\* and k\* (cap 32)

| Config | k\* for T#1 / T#2 / T#3 |
|---|---|
| A100-3B | ×1 / ×2 / ×2 |
| GH200-1B | ×2 / ×3 / ×4 |

At k\*, A100-3B reproduces T#2 and T#3 (ρ 0.83–0.88, 6/7). OPT is 23–31 % below the best
online policy (UniCache), against 12 % / 20 % in the paper. Example at k\*: T#2 LRU
3.45 s, UniCache 0.89×, OPT 0.62×, LFU 2.33×.

On GH200-1B, headroom is smaller (OPT vs best online 10–13 %), and **no caching beats LRU
on T#1 and T#3**. v8 charges 0.057 ms per evicted block, which with a 1B model outweighs
the prefill a hit saves. That effect is not validated on the GPU. Full tables:
`docs/qttft-headroom-and-agents.md`.

### 3. First agent run: T#2 at ×2, cap 32, tune/eval halves

* Run: `result/policy-agent/2026-11-27/101830-972745-hybrid-t2`
* The agent stopped at 16 submissions; submission 16 scored best on tune.

| | Tune | Eval |
|---|---:|---:|
| Agent | 0.2281 s | 0.0215 s |
| UniCache | 0.2313 s | 0.0218 s |
| LRU | 0.2469 s | 0.0243 s |

The agent is 1.4 % better than UniCache on both splits, a negligible gain. **Eval barely
queues.** Halving the trace halves ALFRED concurrency, and the halves (each replayed from a
cold cache starting at t = 0) are lighter than the full trace. Peak waiting: tune 14, eval
0 (peak 31 of 32 slots busy), full T#2 at ×2 151.

### 4. Batch cap 256 at ×1 (A100-3B)

* **T#1 now resembles the paper more closely:**

  | Policy | QTTFT | ×LRU |
  |---|---:|---:|
  | LRU | 2.50 s | 1.00 |
  | UniCache | 1.97 s | 0.79 (paper: 0.78) |
  | WA | 3.08 s | 1.23 |
  | No caching | 5.81 s | 2.32 |

  ρ 0.67, 6/7 on the same side of LRU. OPT has not converged (0.057 s, with the hit ratio
  still rising each iteration), so ignore it.
* **T#2 and T#3 are unchanged:** 0.017 s and 0.018 s, no queueing.
* Tables: `result/paper-repro/a2/a100-3b/x1-seqs256/` (not committed).

### 5. Whole trace vs split

T#2 and T#3 don't saturate at ×1 even as whole traces, so their problem is the
simulator's speed (uncalibrated tables plus the missing ToolBench), not the split.

### 6. T#1 halves at ×1, cap 256

| Policy | Split | Mean QTTFT | p90 | Minutes queued |
|---|---|---:|---:|---:|
| LRU | Tune | 0.020 s | 0.033 s | 0 |
| LRU | Eval | 0.015 s | 0.028 s | 0 |
| SimpleHYBRID | Tune | 0.017 s | 0.028 s | 0 |
| SimpleHYBRID | Eval | 0.014 s | 0.025 s | 0 |

Each half has about 250 ALFRED sessions, below the knee. File:
`result/paper-repro/t1-split-check-seqs256.md`.

### 7. Llama-3.1-8B on A100, ×1, cap 256 (budget estimated at 54 GiB = 49,766 blocks)

| Trace | LRU | UniCache | No caching | ρ vs paper | Same side of LRU |
|---|---:|---:|---:|---:|---:|
| T#2 | 0.046 s | 0.041 s (0.89×) | 1.83 s | 1.00 | 6/6 |
| T#3 | 0.044 s | 0.040 s | 0.060 s | 0.75 | 5/6 |

QTTFT is about 2.5× the 3B runs, but there's still no queueing. OPT was not run. Tables:
`result/paper-repro/a2/a100-8b/x1-seqs256-{2,3}/` (not committed).

### 8. Dropped

A screen of the other `TaskData/Hybrid/test4–9` traces was stopped on Miguel's
instruction ("dont do hybrids"). Single-workload traces are a single 1 session/s stream,
lighter than the composites, so they won't saturate at ×1 either.

## Options on the table

Costs are rough. "Laptop" means CPU only, at most about 3 heavy replays in parallel (48 GB RAM).

| # | Option | Saturated tune and eval? | Held-out quality | Cost | Status / risk |
|---|---|---|---|---|---|
| A | **Miguel's leaning: tune on T#1 (A100-3B, ×1, cap 256), then real A100 runs via a friend** | Tune: yes (full T#1). Eval: needs one of B–E | Depends on the eval choice | Agent run ~1–2 h laptop; A100 time is the friend's | "The friend tunes on his A100s" is ambiguous. It could mean (i) calibrating our A100-3B timing with the sweep-only method, as done for GH200, (ii) replaying the agent's frozen policy and the baselines on a real A100 as a sim2real check, or (iii) running the agent loop against a real A100. Clarify with Miguel |
| B | T#1 halves at **×2** (cap 256) | Untested. ×2 should restore ALFRED concurrency | Disjoint sessions (good) | ~10 min check (`split_check.py --load 2`) | Off the paper's ×1, and the two halves may differ in saturation |
| C | Tune on the full T#1; eval is T#1 with a **different arrival seed and order** | Probably both | Weak: same sessions, new arrivals only | ~10 min check | Tests generalization over arrival patterns, not content |
| D | **Re-tokenize more ALFRED sessions** (scale_5000 suggests up to 5,000 exist; we used 600), so two disjoint full-size T#1 traces can be built | Likely both, at the paper's ×1 | Disjoint (good) | ~1 h prep + checks | Check how many sessions the source holds. The UUID insertion means each copy is a statistical match anyway |
| E | T#2 or T#3 at **k\* (×2) with cap 256**, as halves | Unknown. At cap 32 the full trace saturated but the eval half didn't | Disjoint | ~20 min check | T#2/T#3 have the best ρ to the paper, so this is the most paper-faithful if it saturates |
| F | **Calibrate A100-3B timing on the friend's A100s** (sweep-only method, like GH200 v8), then redo the knee | Unknown until calibrated; adding the missing overhead should raise QTTFT, which helps saturation | n/a (a fidelity fix, not a split fix) | Friend's GPU: ~0.5–1 h sweep + ~0.5 h validation replays; ~1 h fitting on the laptop | Fixes the root cause behind T#2/T#3 not queueing. Needs the friend's time and the sweep scripts working on his machine |
| G | **Calibrate GH200-3B** on DeltaAI | Unknown | n/a | ~1–1.5 GPU-h; half a day with queue wait. Miguel does the login and Duo | The GH200 is faster than an A100, so it moves away from the paper; the sweep must cover larger prefill batches than v8 (≤ 4 prompts per step). Validated hardware we already have access to |
| H | **GH200-1B at k\*** (calibrated; ×2–4) | T#2 at ×3 and T#3 at ×4 queue as whole traces; halves untested | Disjoint | ~20 min check | Headroom only 10–13 %, and no caching beats LRU on T#1/T#3 (unvalidated eviction cost) |
| I | Obtain **ToolBench** and rebuild the traces | Adds load to all three traces | n/a | Unknown | It's the one paper task we don't have |

Combinations are natural. For example: A + D (two disjoint saturated T#1 copies) + F (A100
calibration with the friend). Or A + B now, with F to validate later.

## Questions worth settling

1. What exactly would the friend do with the A100s: calibrate, validate, or run the loop?
   How many GPU-hours, which vLLM version, and does his setup allow 8-token blocks?
2. Is a reshuffled-arrival eval (C) acceptable for the claim we want to make, or do we need
   disjoint sessions (B, D, E)?
3. Is it acceptable to run off the paper's ×1? Under uncalibrated timing, ×1 isn't
   meaningful anyway; the knee is what matters.
4. Does the claim need paper-faithful traces (T#2/T#3 have the best ρ), or is any
   saturated, policy-sensitive workload enough?
5. Should the agent's objective be mean QTTFT, or something less dominated by the queueing
   cliff (p50, or the share of requests under an SLO)? On T#1 at 0.8 k\*, a 6 pp hit-ratio
   difference made a 7× QTTFT gap, so the mean is very sensitive near the cliff.

## Rules (from AGENTS.md; keep them)

* Eval traces, eval scores and the OPT oracle never enter the agent's workspace. Select by
  tune score; score eval once.
* Report tune and eval separately, against both LRU and the best heuristic on tune.
* Pre-register predictions before real-GPU runs.
* Public fork: no credentials, trace data or local absolute paths in commits.
* DeltaAI: Miguel types the password and Duo; don't store credentials. Be sparing with GPU hours.

## Where things are

| What | Path |
|---|---|
| Branch | `experiment/paper-repro` (pushed up to `c138b51`). Uncommitted: `--load` and `--max-num-seqs` in `policy_agent/runner.py`; `--max-num-seqs` in `scripts/paper_qttft/run_table5.py` and `scripts/paper_repro/a2_grid.sh` (`MAX_NUM_SEQS` env); new `scripts/paper_repro/split_check.py` and `plot_split_load.py` |
| Headroom doc (A1, A2, knee, agent plan) | `docs/qttft-headroom-and-agents.md` |
| ×1 paper-load writeup | `docs/table5-paper-load-repro.md` |
| Timing design, aiconfigurator, calibration | `docs/aic-timing.md`, `docs/gh200-calibration-plan.md`, `docs/sim2real-gpu-runlog.md` (v8 fit and GPU spend) |
| Table 5 runner and OPT refinement | `scripts/paper_qttft/run_table5.py`, `scripts/paper_qttft/refine_opt.py`, `scripts/paper_repro/a2_grid.sh` |
| Split saturation check | `scripts/paper_repro/split_check.py <split dir> <policies…> --load k --max-num-seqs 256` |
| Agent runner (Hybrid traces: `hybrid-t1/t2/t3`, serving model `llama-3.2-3b-instruct`) | `policy_agent/runner.py`, `./policy-agent` |
| Results | `result/paper-repro/a2/<cfg>/{knee,08kstar,kstar,x1,x1-seqs256}/`, `result/paper-repro/t1-split-check-seqs256.md`, `result/policy-agent/2026-11-27/` |
