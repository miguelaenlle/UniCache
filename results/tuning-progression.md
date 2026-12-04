# Timing model: how the values changed from untuned to v4

All on 2026-12-03, one GH200, Qwen3-32B-FP8, vLLM 0.33.0. `scripts/fit_timing.sh`
rebuilds v1 to v4 from the measurements in `data/gpu/` and reproduces the
step-time errors below exactly. Results elsewhere use the frozen
`models/gh200-qwen3-32b-fp8-v4.json`; a rebuilt v4 gives the same errors but is
not the same file byte for byte (not investigated).

## 1. What each version is

| Version | Pass-time source | Sweep data fitted on | Hidden CPU time subtracted per pass | KV blocks in the simulator |
|---|---|---|---|---:|
| untuned | AISim's H200 tables | none | none | 26,434 in Stage 1; 12,999 in the rows below |
| v1 | fitted | async-mode grid, pass times read naively (job 3720745) | none | 12,999 |
| v2 | fitted | one-pass-at-a-time grid (job 3720817) | none | 12,999 |
| v3 | fitted | v2 + 200 randomized mixed cases (job 3720927) | none | 12,999 |
| v4 | fitted | same as v3 | 1.05 ms + 0.017 ms × requests in the pass | 12,999 |

The GPU serves with 13,000 blocks by override, one of which vLLM reserves.

## 2. Step time on held-out sweep cases (mean error / median error)

Each version is scored on the held-out third of the cases it was fitted on, so
v1 and v2 are scored on fewer and different passes than v3 and v4.

| Version | Decode only | Prefill only | Mixed | Held-out passes |
|---|---:|---:|---:|---:|
| v1 | 12.2% / 2.2% | 1,817% / 10.6% | 53.8% / 74.0% | 2,016 |
| v2 | 4.4% / 0.9% | 7.9% / 1.6% | 45.5% / 66.4% | 1,932 |
| v3 | 1.9% / 0.8% | 7.6% / 2.2% | 2.7% / 1.8% | 8,448 |
| v4 | 2.0% / 0.9% | 7.9% / 2.5% | 2.8% / 1.9% | 8,448 |

v3 and v4 fit their own data equally well. They differ in what the data means:
v3's pass times include CPU work that normal serving hides.

## 3. End to end against the GPU (simulator minus GPU)

Same two 7-minute trace windows, LRU, requests that completed on both sides.
GPU values: T#2 goodput 69.7%, TTFT mean 1,709 ms, ITL 24.1 ms; T#3 goodput
94.5%, TTFT mean 326 ms, ITL 19.2 ms.

| Version | T#2 goodput | T#2 TTFT mean | T#2 ITL | T#3 goodput | T#3 TTFT mean | T#3 ITL |
|---|---:|---:|---:|---:|---:|---:|
| untuned | +23.5 pp | −76% | −17% | +1.9 pp | −37% | −4% |
| v1 | +30.3 pp | −97% | −40% | +5.5 pp | −88% | −26% |
| v2 | +14.6 pp | −34% | −9% | −1.3 pp | +20% | −1% |
| v3 | −14.7 pp | +111% | +4% | −5.8 pp | +63% | +5% |
| v4 | −0.7 pp | +15% | −3% | +0.3 pp | −13% | −4% |

Hit ratio is within 0.4 to 0.9 pp of the GPU for every version, including
untuned: eviction behaviour does not depend on the timing model at these loads.

## 4. Why each step was taken

- **untuned → v1.** First fit, on a sweep run in vLLM's default async mode. It
  made things worse than untuned: in async mode the engine sees a pass's
  results only after the next queued pass has run, so a pass's logged time
  often belongs to its neighbour. Many prefill passes were logged at 0.4 ms.
- **v1 → v2.** Reran the sweep with async scheduling off, one pass at a time.
  Decode and prefill step times became clean. Mixed passes stayed bad because
  the grid had only 9 mixed cases.
- **v2 → v3.** Added a sweep of 200 randomized mixed cases. All three kinds of
  pass now fit. End to end, though, the simulator became too slow, because v2's
  weak mixed model had been hiding the same bias.
- **v3 → v4.** One-pass-at-a-time timings are 6 to 16% slower than async
  serving for the same decode batch (13.65 ms against 12.6 ms at batch 1).
  Subtracting that hidden CPU time, estimated from the two grid sweeps, brought
  goodput within 1 pp on both windows.

Which rows are blind: the v4 row for T#3 was predicted before its GPU replay
ran (`results/stage2-predictions.json`). Everything for T#2, and the rows for
earlier versions, were computed after the GPU data existed.
