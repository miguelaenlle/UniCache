# Stage 2 results: simulator timing tuned to one GH200

Run 2026-12-03. Real side: upstream vLLM 0.33.0, Qwen3-32B-FP8, one GH200 on
DeltaAI, 32 running sequences, 8,192 tokens per pass, 16-token blocks, default
async scheduling, vLLM's own LRU eviction. Simulator: our AISim v0.14.0 fork.
About 1.5 GPU-hours were used, including four failed start-ups.

Frozen timing model: `models/gh200-qwen3-32b-fp8-v4.json`
(sha256 `e45a4bd152ab09bd…`).

## What was changed in the simulator

| Setting | Before | After |
|---|---|---|
| KV cache size | 26,434 blocks (placeholder) | 13,000 blocks, pinned on both sides (vLLM's default gave 13,083 and 13,122 on two starts) |
| Time of one pass | AISim's H200 tables | A model fitted to 25,704 passes measured on the GH200 |
| CPU time between passes | not modeled | folded into the pass time (see "How the fit was made") |

Nothing else was changed: scheduler, cache logic and policies are as in Stage 1.

## 2a. Timing fit: step time on held-out sweep cases

Verdict: decode and mixed passes pass the 7% bar; prefill-only passes are just over it.

Error of the fitted model on sweep cases that were never used for fitting (8,448 passes).

| Kind of pass | Passes | Mean error | Median error | Bar (mean) | Pass? |
|---|---:|---:|---:|---:|---|
| Decode only | 7,448 | 2.0% | 0.9% | 7% | yes |
| Decode + prefill (mixed) | 618 | 2.8% | 1.9% | 7% | yes |
| Prefill only | 382 | 7.9% | 2.5% | 7% | no, by 0.9 points |

## 2b. End to end: simulator against the GPU on trace windows

Verdict: goodput within 1 pp and hit ratio within 1 pp on both windows; TTFT mean within 15%.

Each row replays the first 7 minutes of sessions of a UniCache mix at its
recorded arrival rate, under LRU, and compares the requests that completed on
both sides.

| Trace window | Requests | Simulator | Goodput | Hit ratio | TTFT mean | TTFT p90 | ITL mean |
|---|---:|---|---:|---:|---:|---:|---:|
| T#2 (at the knee) | 3,866 | GPU | 69.7% | 73.3% | 1,709 ms | 6,122 ms | 24.1 ms |
| | | untuned | 93.2% (+23.5 pp) | 72.6% (−0.7 pp) | 419 ms (−76%) | 1,042 ms (−83%) | 20.0 ms (−17%) |
| | | tuned v4 | 69.0% (−0.7 pp) | 72.4% (−0.9 pp) | 1,963 ms (+15%) | 7,168 ms (+17%) | 23.3 ms (−3%) |
| T#3 (light load) | 1,975 | GPU | 94.5% | 23.0% | 326 ms | 591 ms | 19.2 ms |
| | | untuned | 96.5% (+1.9 pp) | 22.6% (−0.4 pp) | 207 ms (−37%) | 174 ms (−71%) | 18.5 ms (−4%) |
| | | tuned v4 | 94.8% (+0.3 pp) | 22.5% (−0.5 pp) | 285 ms (−13%) | 457 ms (−23%) | 18.4 ms (−4%) |

Goodput = share of requests with TTFT ≤ 2 s and mean ITL ≤ 50 ms.

How blind each row is:

- **T#3 is a blind test.** The model was frozen and its prediction written to
  `results/stage2-predictions.json` before the GPU replay ran.
- **T#2 is not.** An earlier fit (v3) was off by 14.7 pp of goodput on this
  window; that error is what led to the correction below. The correction's
  size was taken from sweep data only, but the decision to add it came from
  this replay.

## How the fit was made

1. **Measure.** A scheduler subclass in vLLM (`gpu/steplog.py`) logs every
   pass: how many requests prefill and decode, their new and already-cached
   tokens, and timestamps. Three sweeps of synthetic cases ran on the GPU: a
   grid of pure prefill and pure decode cases, and 200 randomized mixed cases.
2. **Fit.** The passes are converted to the per-pass records AISim's own
   trainer reads (`scripts/steplog_to_fpm.py`), and the trainer fits one model
   per kind of pass. One third of the sweep cases are held out.
3. **Correct for async scheduling.** The clean measurements come from running
   vLLM one pass at a time. In normal (async) serving the engine does its CPU
   work for the next pass while the current one is on the GPU, so the same
   decode pass is 6 to 16% faster. Comparing the two grid sweeps gives the
   hidden CPU time as about 1.05 ms + 0.017 ms per request in the pass; this is
   subtracted from every measured pass before fitting.

## Things found on the way

- **A miss is expensive here.** One cold 2,048-token prompt takes 266 ms to
  first token; the same prompt cached takes 26 ms.
- **Small prefills cost a flat 58 ms.** A cold prefill of 112 to 512 tokens
  takes about 58 ms regardless of size, then time grows by about 0.086 ms per
  token; 64 tokens or fewer take 18 ms.
- **Async-mode logs cannot be fitted directly.** With async scheduling the
  engine sees a pass's results only after the next queued pass has run, so
  per-pass times read from the scheduler are shifted between neighbours.
- **vLLM start-up on DeltaAI** takes 90 to 130 s once caches exist (363 s the
  first time). The Python environment has to be unpacked onto node-local disk;
  importing it from `/work/hdd` took over 5 minutes.

## Not done yet

- The eviction hook for real vLLM (`gpu/kv_hook.py`) is written but has not
  run on a GPU.
- CPU cost per evicted block was not isolated. The T#2 window evicts heavily
  and still matches, so it is not a large term at this cache size.
- Only LRU has been compared. Policy gains (Stage 3) are untested.
- One run per window: no repeat to measure GPU run-to-run spread.
- Prefill-only step error is 0.9 points over its bar.
