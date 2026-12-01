# Why calibrated T3 latency still differs from the shared A100

Analysis uses only existing GPU and simulator logs. No new GPU workload or
parameter-fitting replay was launched for this analysis. Raw GPU logs were
retrieved from `a100-trace-validation-v2/gpu`, including step timings,
request-admission measurements, device metadata and monitoring records.

## 1. Decode is systematically underpriced on the actual trace batches

To separate timing-model error from changed scheduling/batching, evaluate the
frozen calibration on the **GPU's recorded batch shapes**, not step-index pairs
from independently scheduled simulation and GPU runs.

| T3 relative load | GPU prefill time | Prefill prediction error | GPU decode time | Decode prediction error | Missing engine time on identical GPU shapes |
|---|---:|---:|---:|---:|---:|
| 0.25x | 216.93 s | -3.1% | 1030.03 s | -13.6% | 146.91 s |
| 0.5x | 200.22 s | +4.0% | 939.47 s | -9.7% | 82.61 s |
| 1x | 205.38 s | +0.4% | 1019.84 s | -12.0% | 121.33 s |

Errors are predicted/actual minus one. The 0.25x case alone is missing 140.24 s
of decode cost. Batches of 25–32 requests dominate the missing time. At 1x,
batches of 25–32 with mean context <=1024 tokens take 32.02 ms on average,
versus 26.61 ms predicted; this group accounts for 116.13 s of underprediction.

The fitted `per_seq` coefficient is zero. Batch size therefore has no independent
cost beyond its effect on summed context. Existing synthetic grids already show
underprediction in several batch-32 cases; reporting a single median across all
batch sizes obscured it. Validation must report batch/phase strata, cumulative
execution-time bias and queue behavior, not just median per-step error.

This identifies where the model fails, not a unique causal explanation for the
remaining cost. Context-length distributions, batch-specific kernel behavior,
CPU costs within engine.step, and changing shared-device contention are not
fully separated by the aggregate step columns. Per-sequence context extrema and
variance were not recorded, so they cannot be reconstructed from these CSVs.

## 2. Queueing amplifies modest execution errors

| Relative load | Mean TTFT sim / GPU | Max waiting requests sim / GPU |
|---|---:|---:|
| 0.25x | 6.71 / 24.23 s | 114 / 201 |
| 0.5x | 129.05 / 154.45 s | 872 / 1052 |
| 1x | 227.99 / 282.28 s | 1908 / 2076 |

The 72.3% TTFT underprediction at 0.25x does not mean GPU execution is 72.3%
slower. At that rate, total replay makespans nearly agree (1254.76 versus
1255.92 s), while the queue dynamics differ substantially. Similar total runtime
can conceal different batching: at 0.25x, simulation executes 41,701 decode steps
with mean batch 19.08, versus 34,805 GPU steps with mean batch 22.96. Simulation
prices the GPU's realized shapes too cheaply, but its own different batch mixture
produces approximately the same total engine time. Correcting TTFT with a single
multiplier would hide this mechanism.

## 3. GPU and CPU simulation use different output-processing behavior

The CPU platform disables async output processing; CUDA permits it when eager
execution is off. The replay launcher leaves the default enabled. This is visible
in the logs: all 3496 GPU first-token timestamps follow a prefill step one
iteration earlier; at 1x, 3083 of them are reported during a decode step. The
CPU simulation reports every first token during its current prefill step.
At 1x, scheduled decode sequence-token steps also differ: 798,940 on GPU versus
795,820 in simulation, despite matching completed output lengths. These are
consistent with additional pipelined work, and show why completion validation
alone does not establish identical execution behavior.

Sources: `vllm/platforms/cpu.py:is_async_output_supported`,
`vllm/platforms/cuda.py:is_async_output_supported`,
`vllm/config.py:verify_async_output_proc`, and `LLMEngine.step`'s async callback
and output-queue handling. This is output processing, not a change in FCFS
request-selection policy.

The recorded GPU first-token delivery is, on average, about 34.5–36.5 ms after
the preceding prefill ends. This is relevant to millisecond-scale low-load TTFT,
but cannot explain tens or hundreds of seconds of queue delay. The inferred
per-request decomposition assumes that one-iteration lag; step CSVs do not log
request membership. Do not silently retimestamp historical results as if they
were client-side measurements.

Use matched synchronous output processing as a diagnostic control, or model the
GPU output-processing delay and completion behavior explicitly in simulation.
Disabling async changes the GPU execution configuration, so its timing must be
checked rather than assumed identical to these measurements.

## 4. Aggregate prefill accuracy hides a cache-specific error

At 1x, the 200 short-new-token prefill steps with >=90% cached tokens take
38.46 ms on average; the model predicts 66.79 ms, an overestimate of 73.6%.
At 0.5x, the corresponding 149 steps are overestimated by 73.9%.

This matters directly to eviction-policy optimization: the model can underprice
the benefit of a cache hit even while total prefill time is approximately right.
The current cached-token linear term does not account for its interaction with
the number of newly computed query tokens. The initial synthetic cached-prefix
cases did not cover near-full hits and very short new suffixes adequately.
Do not rerun the optimization agent until this sensitivity is checked.

## 5. Admission is not the main missing cost

Measured request admission totals 5.72–5.82 s per replay. The separately fitted
model predicts 6.34 s, slightly overcharging it rather than omitting a large cost.
When the previous engine step had queued requests, gaps outside engine.step
average only about 0.28–0.29 ms. These gaps include some admission work and must
not be added to admission a second time.

The 146/533 s total outside-engine gaps at 0.5x/1x include intentional idle waits;
the largest gaps follow an empty queue and precede a new request. They are not
all missing CPU overhead. By contrast, at 0.25x the entire outside-engine budget
is only 8.96 s, including 5.82 s measured admission. Adding a large constant
outside-step overhead would address the wrong source of error.

## What to do without another broad GPU sweep

1. Refit or compare batch-aware decode models offline using existing synthetic
   measurements, retaining device/session labels and observed variability.
   Report performance on batch-32 strata separately. Do not fit to trace TTFT.
2. Align output-processing semantics before selecting final timing coefficients.
3. Add an interaction-aware cached-prefill model; use the observed high-hit trace
   error as diagnostic evidence, not as a held-out score after modifying the model.
4. Run a small targeted GPU check covering batch-32 decode, short cached suffixes,
   and matched output processing. Existing logs cannot validate a changed GPU mode
   or supply all missing per-sequence context information.
5. Only after those checks, validate frozen policy differences and consider an
   agent loop. Another full multi-rate tuning sweep is not the next step.

Existing data is sufficient for the immediate diagnosis and offline model work.
Some new **targeted validation** is necessary after changing execution semantics
or adding previously unmeasured cache-hit shapes; a complete GPU recalibration
from scratch is unnecessary.

Reproduce the analysis:

```bash
.venv-sim312/bin/python scripts/aic_timing/analyze_a100_trace_gap.py \
  --workdir result/a100-trace-validation-v2 \
  --calibration calibrations/a100-shared-3b-shape-admission-v2.json \
  --out result/a100-trace-validation-v2/gap-analysis.json
```

Machine-readable evidence: `gap-analysis.json`; detailed console report:
`gap-analysis.log`. The analysis does not modify raw results or calibration files.
