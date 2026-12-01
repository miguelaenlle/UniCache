# A100 KV cache results

Full methods and limitations: [experiment guide](../../docs/a100-kv-sim2real.md). Results are conditional on shared-GPU activity.

## Initial default timing pilots

These use Miguel bundled A1 policies, the original supplied arrival configurations, and the smaller pilot cache. GPU runs are single shared-device observations. T3 GPU values were transcribed from earlier validated results; see provenance in `initial-default/gpu-results.json`.

| Trace | Policy | Default sim TTFT s | GPU TTFT s | Default sim ITL ms | GPU ITL ms |
|---|---|---:|---:|---:|---:|
| T1 | LRU | 9.211 | 63.097 | 22.45 | 52.83 |
| T1 | UniCache | 9.154 | 62.011 | 22.29 | 52.28 |
| T1 | Miguel_A1 | 8.526 | 74.191 | 21.77 | 62.63 |
| T3 | LRU | 2.460 | 241.525 | 9.94 | 30.36 |
| T3 | UniCache | 2.313 | 168.317 | 9.88 | 27.80 |
| T3 | Miguel_A1 | 2.103 | 208.512 | 9.75 | 34.03 |

## Agent simulator results

| Run | Policy | Tune TTFT s | Eval TTFT s | Tune hit ratio | Eval hit ratio |
|---|---|---:|---:|---:|---:|
| hybrid-t1, relative 1x | LRU | 104.039 | 88.192 | 4.61% | 13.07% |
| hybrid-t1, relative 1x | LFU | 104.042 | not measured | 5.26% | not measured |
| hybrid-t1, relative 1x | UniCache | 104.045 | not measured | 4.75% | not measured |
| hybrid-t1, relative 1x | Agent | 107.453 | 91.485 | 4.74% | 12.94% |
| hybrid-t2, relative 1x | LRU | 181.698 | 161.315 | 26.16% | 28.58% |
| hybrid-t2, relative 1x | LFU | 181.528 | 161.428 | 24.75% | 28.36% |
| hybrid-t2, relative 1x | UniCache | 181.682 | not measured | 26.23% | not measured |
| hybrid-t2, relative 1x | Agent | 185.770 | 165.405 | 25.17% | 31.81% |
| hybrid-t3, relative 1x | LRU | 286.700 | 257.204 | 10.46% | 15.11% |
| hybrid-t3, relative 1x | LFU | 286.789 | not measured | 10.99% | not measured |
| hybrid-t3, relative 1x | UniCache | 286.682 | 256.970 | 11.74% | 16.92% |
| hybrid-t3, relative 1x | Agent | 288.320 | 258.796 | 22.76% | 25.92% |
| hybrid-t1, relative 0.5x | LRU | 73.436 | 57.470 | 4.62% | 13.35% |
| hybrid-t1, relative 0.5x | LFU | 73.143 | 57.083 | 5.18% | 13.30% |
| hybrid-t1, relative 0.5x | UniCache | 73.353 | not measured | 4.88% | not measured |
| hybrid-t1, relative 0.5x | Agent | 75.608 | 59.205 | 6.54% | 15.10% |
| hybrid-t2, relative 0.25x | LRU | 26.291 | 20.115 | 19.50% | 13.43% |
| hybrid-t2, relative 0.25x | LFU | 25.360 | 19.341 | 22.91% | 20.52% |
| hybrid-t2, relative 0.25x | UniCache | 25.967 | 19.689 | 21.34% | 16.26% |
| hybrid-t2, relative 0.25x | Agent | 27.141 | 19.765 | 29.57% | 35.56% |

UniCache eval at T2 0.25x was added in a separate fixed-policy replay after the agent batch. Other empty eval cells indicate unmeasured policies for that configuration.

## T2 0.25x simulator and GPU eval

All 5593 requests completed. GPU fields are from validated runs; raw archive coverage is described in [GPU summary](gpu/t2-rate025-results.json).

| Policy | Sim TTFT s | GPU TTFT s | Sim ITL ms | GPU ITL ms | Sim hit ratio | GPU hit ratio |
|---|---:|---:|---:|---:|---:|---:|
| LRU | 20.115 | 9.419 | 48.47 | 25.94 | 13.43% | 31.19% |
| LFU | 19.341 | 0.901 | 48.22 | 17.86 | 20.52% | 24.39% |
| UniCache | 19.689 | 0.887 | 48.08 | 16.95 | 16.26% | 31.26% |
| Agent | 19.765 | 3.033 | 48.41 | 24.82 | 35.56% | 33.47% |

The agent does not beat native heuristics on tune. Worker-baseline tune improvements are separate: about 1.21% for T1 0.5x and 3.89% for T2 0.25x. GPU0 contention changed between sequential runs; UniCache ran on GPU7. Observed GPU differences are not controlled policy speedups.

## Timing calibration diagnostics

| T3 relative rate | V2 TTFT error | V3 TTFT error | V2 ITL error | V3 ITL error |
|---|---:|---:|---:|---:|
| t3-rate0.25 | 72.3% | 43.2% | 17.1% | 9.8% |
| t3-rate0.5 | 16.4% | 2.7% | 9.6% | 2.1% |
| t3-rate1 | 19.2% | 8.9% | 13.2% | 6.0% |

Errors above are absolute percentage errors on retrospective T3 GPU references. V3 development was informed by diagnostics; this is not fresh untouched validation. New T2 errors are much larger. No matched default-versus-v3 T2 replay has been completed.

## Evidence layout

- `agent-runs/`: five experiments, 150 candidate submissions plus five submission-0 worker controls; selected policies, per-submission source/rationale, tune histories, native baseline scores and final eval.
- `initial-default/`: original-rate uncalibrated pilots using Miguel bundled A1 policies; these are not the newly optimized policies.
- `calibration/`: synthetic checks, v3 fit report, frozen predictions and T3 v2/v3 diagnostics.
- `rate-sweep/`: tune-only load plan, 30 cases, transition selections and heuristic/worker comparisons.
- `gpu/`: compact validated T2 observations, initial source provenance and discrepancy analysis.
- `diagnostics/`: original-rate agent audit and capacity-matched OPT diagnostics. OPT is not a TTFT upper bound.
- `manifest.json`: exported file sizes and SHA-256 values. Local filesystem paths in metadata are replaced with `$REPO` or `$SERVER_HOME`. Policy source bytes are unchanged.

Large trace/model files and full raw server logs are excluded from Git. No request-scheduling experiments are included.
