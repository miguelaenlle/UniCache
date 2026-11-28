# QTTFT vs load on the Hybrid trace halves

Status (2026-11-27): main sweep done (A100-3B, batch cap 32; 186 policy × load cells, all OPT
points converged). **T#1 qualifies for the QTTFT agent experiment; T#2 and T#3 do not.** At ×2,
UniCache cuts mean QTTFT by 45 % (tune) and 19 % (eval) relative to LRU, and refined OPT is
another 26 % / 21 % below UniCache. No fallback configuration was needed.

## Question

For the tune and eval halves of each Hybrid trace, at which loads do requests queue, and how
far apart are LRU, UniCache and OPT there? The goal is a trace and load where an agent
starting from LRU can show a QTTFT gain on both halves. The success criterion (Miguel,
2026-11-27): LRU mean QTTFT > 0.5 s on both halves, and UniCache about 10 % or more below LRU
on both. The OPT gap to UniCache is reported as extra headroom.

## Design

| Item | Choice |
|---|---|
| Simulator config "A100-3B" | `--model models/Llama-3.2-3B-Instruct --block-size 8 --blocks 66355 --timing aic --system a100_sxm --max-num-seqs 32` (uncalibrated aiconfigurator tables) |
| Units | T#1–T#3 × tune, eval: the agent splits in `TaskData/Hybrid/test{1,2,3}/agent-splits/hybrid-t{1,2,3}/`, each replayed from a cold cache at t = 0 |
| Load ×k | Frozen session starts divided by k; lognormal think-time mu lowered by ln k (as in `split_check.py`) |
| Policies | LRU, UniCache (`SimpleHYBRID`), OPT (Bélády on hit ratio, seeded with the NONE future map and refined with `refine_opt.py`, ≤ 6 passes, tol 0.1 pp hit ratio), NONE (no prefix caching; also the floor) |
| QTTFT | Arrival to first token including queueing (`ttft_s`); mean, p50/p90/p99 and the share > 0.5 s from `latency_requests.csv` |
| Stage 1 | LRU only at ×0.5, 1, 1.5, 2, 2.5, 3, 4. Knee = smallest load with LRU mean QTTFT > 0.5 s |
| Stage 2 | All four policies on a shared tune/eval grid around each trace's knees: T#1 ×1–2.5, T#2 ×1.5–3.5, T#3 ×2–4 (steps of 0.25, plus 0.5 at the high end) |
| Capacity | Load at which mean QTTFT crosses 0.5 s, interpolated on log QTTFT between the bracketing loads |

Reproduce (about 2 h 50 min on an 18-core, 48 GB laptop, at most 3 T#1 or 5 T#2/T#3 replays at once):

```bash
.venv-sim312/bin/python scripts/paper_repro/load_sweep_splits.py run --stage 1
.venv-sim312/bin/python scripts/paper_repro/load_sweep_splits.py run --stage 2
.venv-sim312/bin/python scripts/paper_repro/load_sweep_splits.py run --units T2-eval T1-tune \
    --loads 2.5 --policies LRU --blocks 2000000                   # unlimited-cache check
.venv-sim312/bin/python scripts/paper_repro/load_sweep_plot.py
.venv-sim312/bin/python scripts/paper_repro/load_sweep_report.py   # needs report-text.html
```

The driver skips finished cells. Outputs are in `result/paper-repro/load-sweep/`: `load-sweep.csv`,
`capacity.csv`, `figures/`, `report.html`. The two CSVs and the figures are committed. The
per-cell replays and `report.html` are not.

## Results

### Knees and capacity

| Half | LRU knee (stage 1 grid) | LRU knee (full grid) | Capacity at 0.5 s: NONE / LRU / UniCache / OPT |
|---|---:|---:|---|
| T#1 tune | ×1.5 | ×1.5 | ≤ 1.0 / 1.48 / 1.53 / 1.58 |
| T#1 eval | ×2 | ×2 | ≤ 1.0 / 1.84 / 1.89 / 1.94 |
| T#2 tune | ×2.5 | ×2.25 | 1.51 / 2.20 / 2.22 / 2.23 |
| T#2 eval | ×2.5 | ×2.5 | 1.75 / 2.49 / 2.52 / 2.52 |
| T#3 tune | ×3 | ×2.75 | 2.43 / 2.60 / 2.64 / 2.64 |
| T#3 eval | ×3 | ×3 | 2.67 / 2.84 / 2.85 / 2.85 |

Because QTTFT rises as a cliff, policy barely moves the capacity: UniCache adds 0.2–3 % and OPT
0.2–7 %. At a fixed load past the knee, though, policy changes QTTFT by tens of percent. Across
all six halves the eval half's knee is at or above the tune half's.

### Policy gaps at each load

Negative is better. "Both queue" means LRU mean QTTFT > 0.5 s on tune and on eval.

| Trace | Load | LRU tune / eval (s) | UniCache vs LRU, tune / eval | OPT vs UniCache, tune / eval | Both queue |
|---|---:|---:|---:|---:|---|
| T#1 | ×1.5 | 0.572 / 0.040 | −21.1 % / −20.4 % | −19.7 % / −24.2 % | no |
| T#1 | ×1.75 | 1.839 / 0.324 | −34.8 % / −22.7 % | −21.9 % / −20.3 % | no |
| **T#1** | **×2** | **5.007 / 1.074** | **−44.8 % / −19.2 %** | **−25.5 % / −21.0 %** | **yes** |
| T#1 | ×2.25 | 6.855 / 2.238 | −31.5 % / −18.4 % | −17.1 % / −16.7 % | yes |
| T#1 | ×2.5 | 8.054 / 3.675 | −19.6 % / −17.4 % | −11.5 % / −15.7 % | yes |
| T#2 | ×2.5 | 1.302 / 0.522 | −7.2 % / −11.8 % | −4.3 % / −2.5 % | yes |
| T#2 | ×2.75 | 3.779 / 1.576 | −13.0 % / −8.9 % | −9.0 % / −2.8 % | yes |
| T#2 | ×3 | 8.091 / 3.047 | −10.0 % / −8.9 % | −11.6 % / −2.1 % | yes |
| T#2 | ×3.5 | 16.417 / 8.200 | −1.5 % / −10.1 % | −9.4 % / −5.4 % | yes |
| T#3 | ×3 | 2.911 / 1.372 | −26.8 % / −5.3 % | −5.3 % / −0.2 % | yes |
| T#3 | ×3.25 | 10.240 / 3.227 | −14.2 % / −6.6 % | −7.4 % / −0.2 % | yes |
| T#3 | ×3.5 | 17.095 / 6.086 | −9.2 % / −11.1 % | −4.1 % / −0.7 % | yes |
| T#3 | ×4 | 28.355 / 16.233 | −6.3 % / −10.2 % | −2.3 % / −2.4 % | yes |

The other loads, including those below the knees, are in `load-sweep.csv`. Below a half's knee,
UniCache is also 4–30 % below LRU, but absolute QTTFT is mostly 15–100 ms (up to 0.6 s just
under the knee).

T#1 at ×2 in detail (QTTFT in seconds):

| Split | Policy | Mean | p50 | p90 | p99 | Share > 0.5 s | Hit ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| Tune | NONE | 12.12 | 8.20 | 25.04 | 28.26 | 0.90 | 0 |
| Tune | LRU | 5.01 | 3.93 | 13.00 | 16.87 | 0.66 | 0.814 |
| Tune | UniCache | 2.77 | 2.48 | 6.29 | 11.87 | 0.67 | 0.892 |
| Tune | OPT | 2.06 | 1.42 | 5.75 | 11.12 | 0.63 | 0.919 |
| Eval | NONE | 9.23 | 9.54 | 16.49 | 17.68 | 0.85 | 0 |
| Eval | LRU | 1.07 | 0.24 | 3.48 | 4.58 | 0.45 | 0.884 |
| Eval | UniCache | 0.87 | 0.06 | 3.23 | 4.15 | 0.37 | 0.899 |
| Eval | OPT | 0.69 | 0.02 | 2.94 | 3.83 | 0.30 | 0.926 |

### OPT refinement

Every OPT point converged (last-pass hit-ratio change < 0.1 pp; the largest was 0.05 pp), and
mean QTTFT also stopped changing at the last pass (0.0 % change). Passes used: T#3 2, T#2 2–3,
T#1 4–6. On the full T#1 trace, OPT had not converged after 5–8 passes. The halves are lighter,
and they converge.

OPT's hit ratio is nearly constant across load. On T#2 eval, for example, it scores exactly
6,161,264 of 7,265,523 prompt tokens at every load. A check
with an effectively unlimited cache (LRU with 2,000,000 blocks, config `seqs32-blocks2000000`)
shows why. On T#2 eval at ×2.5, it matches OPT exactly: hit ratio 0.848014, mean QTTFT 0.449 s.
On T#1 tune at ×2.5, it reaches 93.2 % hit ratio and 5.57 s, against OPT's 92.5 % and 5.73 s.
So OPT is at, or within 0.7 pp of, the compulsory-miss ceiling. The QTTFT headroom over UniCache
in this note is therefore the gain from no capacity misses at all, and no eviction policy can do
better than that.

### Sanity checks

* The T#2 halves reproduce the earlier runs: LRU 0.2469 s / 0.0243 s at ×2, and LRU 8.09 s / 3.05 s
  and UniCache 7.28 s / 2.78 s at ×3 (tune / eval).
* NONE ran without `--enable-prefix-caching`, so its hit ratio is 0.
* In every cell, OPT has the highest hit ratio and the lowest mean QTTFT, UniCache's mean QTTFT is
  at or below LRU's, and every policy completes the same number of requests.

## Takeaways

1. **Use T#1 at ×2 (A100-3B, cap 32) for the QTTFT agent experiment.** Both halves queue, and
   UniCache's gain over LRU is −45 % on tune and −19 % on eval. It is not one lucky point: at ×2.25
   the gain is −32 % / −18 %, and at ×2.5 −20 % / −17 %. At ×1.75, eval no longer queues (0.32 s),
   but the gain is still −35 % / −23 %. The smaller of the two halves' gains is 17–19 % at every
   load in ×2–2.5, and ×2 is the largest. If eval should queue more deeply, use ×2.25 (eval LRU
   2.2 s instead of 1.1 s), which costs little gap.
2. On T#1, OPT is another 12–26 % below UniCache, so there is room for an agent to beat UniCache
   as well as LRU.
3. T#2 and T#3 do not qualify. Where both halves queue, UniCache's gain on the weaker half never
   reaches 10 % (best: 9.2 % at T#3 ×3.5; 8.9 % at T#2 ×2.75 and ×3). The gains are also
   lopsided (T#3 at ×3 is −27 % on tune but −5 % on eval), and on T#3 eval OPT is within
   0.2–2.4 % of UniCache.
   T#3 has no ALFRED, and T#2 has only 100 ALFRED sessions. Eviction matters most for the long
   multi-turn ALFRED contexts.
4. On T#1, the tune half queues earlier than the eval half (knee ×1.5 vs ×2). An agent
   tuned at ×2 is therefore scored on an eval half that is less congested than its tune half. Say
   so in the agent writeup.
5. Mean QTTFT past the knee is dominated by queueing, so small hit-ratio differences produce large
   QTTFT differences. On T#1 tune at ×2, going from LRU to UniCache adds 7.8 pp of hit ratio
   and nearly halves mean QTTFT (5.0 s → 2.8 s).

## Caveats

* Timing comes from uncalibrated aiconfigurator A100 tables (kernel time only). Absolute QTTFT and
  the knee loads are not GPU predictions; only the relative ordering is likely to transfer.
* OPT is Bélády on hit ratio, not on QTTFT. It is a strong reference, not a QTTFT bound.
* Each half is replayed from an empty cache at t = 0, and its load profile is not the same as the
  full trace's.
* Above the knee, LRU's hit ratio on T#1 tune is not monotone in load: 81 % at ×2–2.25, 87–89 %
  at ×3–4. Under overload, which sessions overlap changes. The ×3 and ×4 cells were stage-1 (LRU
  only) and are not used for the conclusions.
* No cap-256, full-trace, smaller-budget or 8B fallbacks were run, because T#1 met the criterion.
