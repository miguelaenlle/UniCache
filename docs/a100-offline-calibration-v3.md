# Offline A100 calibration v3

Scope: offline KV-cache timing calibration only. No new GPU collection, GPU
validation, or agent optimization is authorized or launched in this pass.
Request scheduling remains native FCFS. Old GPU measurements are reused with
explicit development/diagnostic labels; no claim of fresh validation is made.

## Changes

- Decode now has a positive per-sequence cost instead of the v2 zero coefficient.
  It is refitted using the existing GPU 6 synthetic reference grid, avoiding
  silent pooling of GPU 1 and GPU 6 speed conditions.
- The cached-prefill model uses `new_tokens * cached_tokens`, a quadratic new-token
  term, and fixed cached-path cost. A linear charge on cached tokens alone was
  too expensive for almost fully cached prompts.
- Applying the interaction model to all prefills degraded ordinary-prefill
  accuracy. The candidate therefore retains v2 ordinary prefill and selects the
  new branch only when **every prompt in the batch is >=90% cached**. This branch
  choice was informed by previously observed diagnostic errors. The threshold is
  a development choice, not an established GPU-kernel boundary.
- `Calibration.linear_ms` evaluates interactions per sequence, including unequal
  prompt lengths. Existing configurations without these fields behave as before.
  Old aggregate CSVs cannot reconstruct all per-sequence moments; diagnostics
  explicitly omit ambiguous multi-prompt high-hit batches.
- The external instrumentation wrapper now supports a synchronous-output control
  and records actual output mode. It has **not** been run on GPU. Historical GPU
  data remains async; CPU simulation remains sync. Do not claim this mismatch is
  resolved by the offline coefficients or rewrite old timestamps.

Coefficients were fitted on synthetic step measurements only, not trace TTFT.
Admission/RPC coefficients are inherited from the separately instrumented v2 runs.

## Offline diagnostics on existing T3 GPU shapes

| Relative load | V2 decode total-time error | V3 decode total-time error | V3 prefill total-time error |
|---|---:|---:|---:|
| 0.25x | -13.6% | -7.0% | -3.7% |
| 0.5x | -9.7% | -2.2% | +2.3% |
| 1x | -12.0% | -5.3% | -1.9% |

Prefill diagnostics cover all unambiguous batch shapes; decode diagnostics cover
all recorded steps. These compare costs on the actual GPU batch shapes, not
step indices from separately scheduled runs. Negative errors are underprediction.

For single-prompt near-full hits at 1x, mean cost changes from roughly 67 ms in
v2 to 43.31 ms in v3, versus 38.40 ms measured (about 13% overprediction, versus
about 74% before). At 0.25x the same branch still overpredicts by about 23%.
This is an improvement on known data, not proof of generalization.

Residual shared-device variability, within-batch context heterogeneity, and
output-processing mode remain limitations. A new optimization agent should not
be selected using these diagnostic trace comparisons.

## Artifacts and checks

- Candidate: `calibrations/a100-shared-3b-offline-v3.json`.
- Fit/diagnostic report: `result/a100-trace-validation-v2/offline-v3-analysis.json`.
- CPU-only replay outputs: `result/a100-offline-v3-sim/`.
- CPU engine: pristine pilot commit plus the updated timing module, isolated
  under `result/a100-offline-v3-engine`; no scheduling extensions copied.
- Seven timing/fit tests pass, including per-sequence interaction units,
  high-hit/mixed-batch branch behavior, and backward-compatible ordinary costs.

Candidate SHA-256: `e9a5835be76bccc36014ef9df049674ecb25db792862d43b2809f7ef64c5cd85`.

CPU replay results will be compared with already collected GPU results as
retrospective diagnostics. Those GPU results use a different output-processing
mode and are not new validation of v3. No additional GPU tuning sweep is needed
to produce this offline candidate. A future short matched-mode/cache-shape check
would be validation work, separate from this pass.

## Completed CPU-only full-trace diagnostics

All three CPU replays completed and validated all 3,496 requests each. These
reuse historical T3 GPU results as retrospective diagnostics; no GPU was run.

| T3 load | V2 sim TTFT (s) | V3 sim TTFT (s) | Historical GPU TTFT (s) | V3 error |
|---|---:|---:|---:|---:|
| 0.25x | 6.71 | 13.76 | 24.23 | -43.2% |
| 0.5x | 129.05 | 158.59 | 154.45 | +2.7% |
| 1x | 227.99 | 257.20 | 282.28 | -8.9% |

Accuracy is not uniform. At 0.5x, mean TTFT improves, but replay makespan
worsens from 1352.28 s (v2) to 1511.36 s (v3), versus 1286.02 s measured.
At 0.25x, mean TTFT remains 43.2% low. Keep v3 as a candidate rather than
promoting it as a validated model or launching an agent against it. The
output-processing mismatch and shared-state variability remain unresolved.

15 available unit checks passed (StepBatch, Calibration, LatencyRecorder,
and calibration-fitting tests). The broader Rust-estimator integration setup
could not run because the local 1B/8B model configurations are absent; no
network download was attempted for those fixtures. Actual 3B CPU replays passed.

Ordinary-prefill coefficients remain inherited from v2 (which used mixed
GPU1/GPU6 synthetic development measurements). Only the new decode and high-hit
coefficients are fitted solely on the GPU6 synthetic reference grid.

Full metric comparison: `result/a100-offline-v3-sim/comparison.json`.
