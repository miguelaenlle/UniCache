# A100 timing calibration: KV-cache policies

This experiment calibrates execution time for **KV-cache eviction** experiments.
Request scheduling remains native FCFS. It uses the pristine GPU pilot checkout,
not the local request-scheduling extensions. No agent policy is optimized until
calibration has been checked on held-out measurements.

## Fixed setup

Llama-3.2-3B-Instruct architecture, dummy weights and recorded output tokens,
real CUDA wall time, block size 16, batch cap 32, max model length 131072.
Main KV budget is 4096 blocks (~7 GiB), zero CPU cache blocks. IPC controls use
512 blocks deliberately to force eviction. A100 GPU 1 on the shared lab server is shared;
measurements are conditional on observed contention, not an exclusive-A100 model.
The collection samples activity on all GPUs every 10 seconds.

## Data separation and sequence

1. Generate a frozen, relocatable plan and hash every input before GPU runs.
2. Fit on two synthetic grids with different token seeds. They vary prompt
   length (128–8192), shared prefixes (including 1024/6144 tokens), decode
   batch size (1/8/16/32), and context (128/1024).
3. Measure three paired built-in LRU / sandboxed reference LRU eviction runs,
   alternating order. Estimate per-call overhead only when all three pairs
   match actual step shapes, eviction/queue counts, and total cache-hit tokens,
   and all three estimates are positive. Otherwise report overhead unresolved.
4. Hold out a third token seed/repetition and artificial 2/8/32 requests/s
   workloads. These never participate in coefficient fitting. The load cases
   reuse the same prompts and seeded Poisson realization across rates.
5. Freeze the synthetic-only calibration, then validate LRU on the full T3
   eval at 0.25x/0.5x/1x its current replay load. Divide frozen first-turn
   timestamps by the relative load. Preserve think-time parameters, seeds,
   sessions, and token sequences. Record actual request throughput separately
   from session admission rate. T3 already has x3 load in its bundled YAML.
6. Compare uncalibrated/calibrated simulator TTFT, ITL, makespan, hit ratio,
   queue depth, and offered/completed request rates with GPU measurements.
   Traces remain validation data; do not fit to their latency scores.
7. Only after validation, compare frozen LRU/UniCache/A1 at selected rates and
   consider a new agent loop on tune data with eval hidden.

The existing T1/T3 GPU runs are diagnostic evidence, not calibration inputs.
No rerun may be used to choose an eviction policy using eval results.

## Fitting and interpretation

`fit_a100_calibration.py` fits nonnegative per-phase slope and intercept against
raw aiconfigurator A100 predictions. Measurements are full `engine.step()`
wall times, so they already include native engine CPU cost; `cpu_scale` stays
zero to avoid double counting. The paired worker-LRU term includes worker
computation and communication, so `policy_cpu_scale` also stays zero.

This first model does not isolate request-admission cost outside engine steps
or the incremental computation of arbitrary agent policies. Missing overhead,
unstable repeated measurements, or poor held-out accuracy must be reported,
not hidden by fitting a multiplier to trace TTFT. A low step error alone does
not establish useful end-to-end latency or policy-ranking accuracy. Retain the
uncalibrated model for comparisons. No coefficients should be called validated
before trace/load checks pass.

## Commands and artifacts

Local preparation (Python 3.12 simulator environment):

```bash
.venv-sim312/bin/python scripts/aic_timing/a100_calibration.py prepare \
  --repo result/a100-hybrid-pilot --workdir result/a100-calibration-gpu1-v1
```

The workdir contains `plan.json` and hashed `inputs/`. Transfer them and the
runner to the pristine server checkout. GPU collection uses the existing GPU
environment and an explicit `CUDA_VISIBLE_DEVICES=1`:

```bash
python scripts/aic_timing/a100_calibration.py run \
  --repo $SERVER_HOME/a100-hybrid-pilot \
  --workdir $SERVER_HOME/a100-calibration-gpu1-v1 --mode gpu \
  --roles fit ipc heldout-grid heldout-load
```

Retrieve results preserving subdirectories, then fit locally:

```bash
.venv-sim312/bin/python scripts/aic_timing/fit_a100_calibration.py \
  --workdir result/a100-calibration-gpu1-v1 \
  --model result/a100-hybrid-pilot/models/Llama-3.2-3B-Instruct \
  --out calibrations/a100-shared-3b-synthetic-v1.json
```

The runner accepts `--roles heldout-trace`, `--names t3-rate0.25`, and
`--mode sim --calibration <JSON>`. Use a separate workdir (copy the same plan
and inputs) for calibrated simulator results so uncalibrated runs are retained.
It refuses incomplete existing output directories, verifies input hashes before
execution, and validates every request's prompt/output length and completion.

Server collection log/status: `$SERVER_HOME/a100-calibration-gpu1-v1/`.
GPU outputs: `gpu/<job>/steps.csv`, nested latency/cache summaries,
`validation.txt`, `command.json`, and `validated.json`.

GPU 7 collection was stopped at the user's request. Its partial data is retained
in the original server workdir and excluded. GPU 1 collection starts afresh
in `a100-calibration-gpu1-v1`; all subsequent measurements use GPU 1.

## Shared-GPU continuation, November 29

GPU 1 collection stopped at 14:56 CST after seven validated runs. The third
native-LRU overhead run failed during vLLM's startup memory-profile assertion
when total device usage decreased during profiling. This was a startup failure,
not a completed timing observation. None of its data participates in fitting.

At the user's request, collection resumed on GPU 6 at 15:48 CST in
`$SERVER_HOME/a100-calibration-gpu6-cont-v1`, preserving copies of the seven
validated GPU 1 runs. The original directory is unchanged. A repeat of
`grid-r0` on GPU 6 is a held-out reference, not fitting data. Both halves of the
third overhead pair and the remaining load measurements run on GPU 6.

Device/session provenance is retained per run. New measurements record GPU UUIDs,
free memory and utilization before and after each replay; monitoring continues
during collection. Prior GPU 1 device labels are retrospective and explicitly
marked as such. A free-memory check is an allocation safeguard, not a requirement
for low utilization or exclusive access. Known startup memory failures may be
retried up to three times, with failed outputs archived; unexpected failures stop.

Fit reports retain the mixed-device provenance and report the GPU 6 reference
separately. Shared-device differences must be assessed before treating the timing
correction as transferable. The eventual fit remains provisional until held-out
step and replay-rate validation are complete.

## First fit, November 29, 16:23 CST

Collection completed at 15:55:33 CST with 13 validated measurements, including
seven retained GPU 1 runs, a held-out GPU 6 reference grid, the completed third
policy-overhead pair, and three synthetic load cases. No collection process
remained at the 16:23 status check. Results were retrieved locally and fitted
in `calibrations/a100-shared-3b-synthetic-v1.json`.

The provisional per-phase correction is:

- Prefill: `2.6383 * raw_aic_ms + 59.2892 ms`.
- Decode: `2.2749 * raw_aic_ms + 14.5445 ms`.

On the held-out GPU 1 grid, median absolute percentage error fell from
73.9% to 16.7% for prefill and 77.3% to 7.1% for decode. On the GPU 6 reference,
calibrated median errors were 34.3% and 23.4%, respectively.
However, held-out 2/8 requests/s prefill errors worsened from about 69% to
about 95%. This simple two-coefficient correction therefore **has not passed
load generalization** and must not be presented as a validated timing model.

All three LRU overhead pairs matched recorded shapes and hit totals. Their
extra time per worker call was 0.3587, 0.0569 and 0.1592 ms, a greater than 6x
range. The fitted median 0.1592 ms is provisional; this variation does not
isolate worker overhead from changing contention. The JSON's `identifiable`
flag records positive, shape-matched paired deltas, not causal identification
or demonstrated stability.

Trace-rate validation and a new agent loop have not started. Refining the
shape-dependent model and checking measurement variability takes priority over
using this correction to optimize a new policy. Existing held-out results used
for model revision become development evidence; fresh measurements are needed
for a final validation claim.


## Offline v3 refinement

See [offline v3 report](a100-offline-calibration-v3.md) for the next candidate.
It improves batch decode and near-full-cache pricing using existing synthetic
measurements. All additional replays in that pass ran on CPU only; no new GPU
collection was performed. Full-trace TTFT improves on the historical comparisons,
but low-load error and a makespan regression remain, so agent optimization is
still deferred.
