# Shared-A100 Hybrid T1 pilot results

All three full GPU replays completed successfully. The simulator predicted that
the frozen A1 agent policy would reduce mean TTFT by 7.43% versus LRU; on the
shared A100, A1 increased mean TTFT by 17.58%. A1 retained the highest cache hit
ratio, but its cache advantage did not translate into lower latency in this run.

## Experiment

- Completed November 29, 2026 at 00:38:40 CST; started November 28 at 22:19:10 CST.
- Miguel's frozen Hybrid T1 **eval** split at x2 load: 13,621 requests across
  3,200 sessions, 26,208,484 prompt tokens, approximately 1 million output tokens.
- Model architecture: Llama-3.2-3B-Instruct. The GPU replay uses dummy weights
  and recorded output tokens, executing real CUDA inference kernels with wall
  time. It does not assess generated-text quality.
- GPU: one shared NVIDIA A100-SXM4-80GB, device 7 on `the shared lab server`.
  A concurrent process occupied approximately 41.4 GiB; our process occupied
  approximately 18.7 GiB in the observed snapshot.
- Cache: 4,096 blocks x 16 tokens = 65,536 token slots, approximately 7 GiB KV;
  zero CPU cache blocks. Batch cap 32, maximum model length 131,072, native FCFS.
- Policies: LRU, UniCache (`SimpleHYBRID`), and the frozen bundled T1 A1 policy,
  run sequentially in that order. No policy was selected or changed using these
  GPU eval results. This experiment tests eviction policies, not scheduling policies.
- GPU source base: `9edbf9b62fd803d27688c9f6218ccc555c32d169`.
  Simulator: uncalibrated aiconfigurator A100 timing with matching pilot settings.
- Each replay passed validation for all **13,621 requests**, prompt/output
  lengths, and latency coverage. No repeated measurements were performed.

This is a smaller-cache pilot, not an exact reproduction of Miguel's original
66,355-block x 8-token configuration. Predictions were saved before the full
GPU runs but remained **uncommitted**; see the
[prediction record](a100-hybrid-small-pilot-preregistration.md).

## Simulator versus real GPU

All numbers below are from the eval split. TTFT includes waiting for service.

| Policy | Sim mean TTFT (s) | GPU mean TTFT (s) | Sim p99 TTFT (s) | GPU p99 TTFT (s) | Sim mean ITL (ms) | GPU mean ITL (ms) |
|---|---:|---:|---:|---:|---:|---:|
| LRU | 9.21 | 63.10 | 17.55 | 232.21 | 22.45 | 52.83 |
| UniCache | 9.15 | 62.01 | 17.51 | 308.29 | 22.29 | 52.28 |
| A1 agent | 8.53 | 74.19 | 16.40 | 347.52 | 21.77 | 62.63 |

| Policy | Sim mean TTFT change vs LRU | GPU mean TTFT change vs LRU | Sim hit ratio | GPU hit ratio | Sim replay makespan (min) | GPU replay makespan (min) |
|---|---:|---:|---:|---:|---:|---:|
| LRU | baseline | baseline | 17.70% | 12.25% | 22.34 | 43.58 |
| UniCache | -0.62% | -1.72% | 18.54% | 13.62% | 22.35 | 42.96 |
| A1 agent | -7.43% | +17.58% | 21.95% | 16.25% | 21.96 | 50.47 |

Negative TTFT changes indicate improvement. GPU A1 was also 19.64% slower in
mean TTFT than UniCache, the stronger measured heuristic baseline here.
UniCache slightly improved mean TTFT versus LRU but worsened p99 TTFT.
Makespans exclude some setup/validation overhead; the three-job sequence took
2 hours 19 minutes 30 seconds in total.

## What the evidence explains

The latency gap grows through queueing. LRU's GPU makespan was about 1.95x its
simulated makespan, while mean TTFT was 6.85x higher. Its recorded waiting queue
reached 1,683 requests. Slower processing under the same initial arrival load
can produce a much larger increase in waiting time than in total replay time.

The simulator's default calibration charges zero additional time for engine CPU
work, request processing, eviction costs, and policy-worker communication.
Real execution includes those costs. A1 recorded **1,425,322 policy-worker
calls**. This makes policy communication a plausible contributor to its
regression, but its isolated wall-time cost was not measured. The zero-valued
policy CPU counter does not establish that communication was free.

GPU contention is another plausible contributor. The shared device and
sequential policy runs do not provide controlled, identical contention across
policies. The available logs cannot separate contention, kernel-model error,
and CPU/policy overhead into causal shares.

Follow-up arrivals depend on prior-turn completion, so different execution
timings also change request interleaving and cache reuse. The hit-ratio ranking
survived, but absolute hit ratios fell on GPU. These are the same sessions and
arrival rules, not identical realized arrival timestamps for every turn.

The result is evidence that the current uncalibrated simulator did not predict
latency or preserve the winning policy in this shared-GPU pilot. It does not
establish A1's performance on an exclusive A100 or the original cache capacity.
Before stronger transfer claims, measure policy communication and engine costs,
calibrate on separate workloads, and validate on held-out runs with controlled
GPU contention and repeated frozen-policy measurements.

## Artifacts

Server root: `$SERVER_HOME/a100-hybrid-pilot`.

- GPU outputs: `results/gpu-full-t1-eval-{lru,unicache,a1}-1/`, including
  `validation.txt`, `steps.csv`, `run.log`, and nested `summary.json`.
- Queue status and sampled GPU activity: `results/full-t1-eval-1/`.
- Local simulator outputs: `result/a100-hybrid-pilot/results/sim16-eval-{lru,unicache,a1}/`.
- Retrieved GPU validation summaries:
  `result/a100-hybrid-pilot/results/gpu-full-t1-eval-{lru,unicache,a1}-1-validation.txt`.

The result directories are gitignored; this document records the main results.
