# Shared-A100 calibration v2: fresh validation and frozen trace predictions

Scope: KV-cache timing calibration. Native FCFS scheduling is fixed. No agent
policy selection or optimization is performed. The GPU checkout is the pristine
pilot source; local scheduling extensions are not used.

## Development and fresh synthetic checks

V1's fixed prefill overhead overpredicted low-load prefill. V2 instead uses the
existing `Calibration.linear` interface: nonnegative costs for prompt count,
new/cached tokens, decode sequence count, and total decode context. Fits use
relative error and equal run influence. The old synthetic load cases are now
explicitly development data, not untouched holdouts. No trace data fitted costs.

Fresh validation uses seed 9500 (development grid seed 8100), new token content,
and 4/16 requests/s rather than development rates 2/8/32. All 12 GPU runs passed
request/length validation on shared GPU 6, completing at 16:47:40 CST on Nov 29.
Reference probes bracket the runs; worker-LRU/native-LRU pairs alternate order.
The model was frozen before these measurements.

| Fresh case | Prefill median step error | Decode median step error |
|---|---:|---:|
| Grid | 9.1% | 5.4% |
| 4 requests/s | 3.8% | 6.7% |
| 16 requests/s | 4.2% | 7.8% |

Direct runtime RPC measurements were 0.1029–0.1056 ms per call across three
reference-LRU runs. This includes communication and reference worker computation,
not arbitrary agent-policy compute. Request admission was separately instrumented
and fitted **only** on the labeled admission-fit run, outside engine step timing.
Both measurements use an external wrapper; core cache/scheduling code is unchanged.
Full measured engine-step wall time already contains native engine costs, so no
additional simulator CPU multiplier is charged.

| Fresh case | Sim mean TTFT, admission included | GPU mean TTFT | Sim mean ITL | GPU mean ITL |
|---|---:|---:|---:|---:|
| Grid | 0.7961 s | 0.7616 s | 24.52 ms | 26.23 ms |
| 4 requests/s | 0.0748 s | 0.0999 s | 29.40 ms | 30.64 ms |
| 16 requests/s | 1.9932 s | 2.0618 s | 36.48 ms | 35.39 ms |

The 4 requests/s mean TTFT remains about 25% low. These results show improvement,
not universal validation. T3's max recorded prompt is 20,474 tokens and max
prompt+output is 21,155; original grid contexts were shorter. A longer-context
coverage check is included before replay-rate tests to expose extrapolation.

## Frozen predictions before new GPU trace runs

Same pilot model/cache/batch setup as T1/T3: 3B architecture, dummy weights,
recorded outputs, block size 16, 4096 GPU blocks (~7 GiB), zero CPU blocks,
max_num_seqs=32, max_model_len=131072. Run LRU on **all 3,496 T3 eval requests**
at each rate. Relative load divides first-turn frozen timestamps; think-time
parameters and session contents remain unchanged. T3's bundled starting load is x3.
Previous T3 GPU outcomes are already known, so this is out-of-fit diagnostic
validation, not a blinded experiment. New rate outcomes do not fit coefficients.

| Case | Requests | Mean TTFT (s) | p99 TTFT (s) | Mean ITL (ms) | Makespan (min) |
|---|---:|---:|---:|---:|---:|
| context-coverage | 54 | 3.113547 | 3.216981 | 31.426404 | 2.0870 |
| t3-rate0.25 | 3496 | 6.711508 | 29.196415 | 31.862533 | 20.9127 |
| t3-rate0.5 | 3496 | 129.048955 | 206.085201 | 34.746286 | 22.5379 |
| t3-rate1 | 3496 | 227.988906 | 453.548936 | 34.358636 | 27.1284 |

Calibration SHA-256: `224e7ac009b3fc158179f68ccb17e06cdd53ff907ecfbfdd6cd9bbde26a7ab2c`.

Request-admission coefficients (ms): `{"const": 0.6266238841373415, "per_1k": 1.8221340128140489}`.
Reference worker RPC charge: `0.1037197911036034` ms/call.

Artifacts: `result/a100-shared-validation-v2/` (GPU and shape-only sim),
`result/a100-shared-validation-admission-v2/` (admission-included synthetic sim),
`result/a100-trace-validation-v2/` (frozen trace predictions and new validation).
The corresponding server workdirs are `$SERVER_HOME/<same final directory name>`.
Calibration: `calibrations/a100-shared-3b-shape-admission-v2.json`.
Results are conditional on shared-device activity. GPU monitoring and per-run
device metadata are retained. No new agent loop should start until the trace
and policy-cost checks are assessed; frozen-policy ranking remains unvalidated.

## Completed T3 rate validation

All four GPU checks completed at 18:47:45 CST on November 29. Every T3 rate
replayed and validated all 3,496 requests; the context check validated 54.
The collection is no longer running. No agent optimization has been launched.

| Relative load | Sim mean TTFT (s) | GPU mean TTFT (s) | Sim TTFT error | Sim mean ITL (ms) | GPU mean ITL (ms) |
|---|---:|---:|---:|---:|---:|
| 0.25x | 6.71 | 24.23 | -72.3% | 31.86 | 38.43 |
| 0.5x | 129.05 | 154.45 | -16.4% | 34.75 | 38.44 |
| 1x | 227.99 | 282.28 | -19.2% | 34.36 | 39.60 |

Errors use `(sim/GPU - 1) * 100`; negative values are underprediction. The
long-context check's mean TTFT was 3.11 s simulated versus 3.05 s on GPU, but
its mean agreement does not establish per-shape or tail accuracy.

The refined model is substantially closer to real full-load latency than the
uncalibrated model, yet trace validation still underpredicts TTFT and ITL,
especially TTFT at the lowest tested rate. No universal accuracy or policy-ranking
validation claim is supported. The shared load and timing differences must be
analyzed further before using this model to choose a new agent policy.

Local evidence: `result/a100-trace-validation-v2/gpu-results-summary.json`
and `frozen-predictions.json`. Full per-step/admission and monitoring records
remain in the server workdir.
