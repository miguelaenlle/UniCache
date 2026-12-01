# KV-agent loop audit and tune-only arrival sweep

The audit is read-only and checks live, completed artifacts. Each trace history
is captured separately; this is not an atomic snapshot of the whole batch.

## Audit findings

The captured audit passed: frozen calibration and engine timing hashes match,
and scheduler, prefix cache, engine and launcher match the pristine GPU-pilot
base commit except the separately recorded timing module. Native FCFS is fixed.
Completed candidate commands use CPU, 3B model, 4096 x 16-token blocks, zero CPU
blocks, max_num_seqs 32, max_model_len 131072 and the frozen offline v3 file.

Tune config/data hashes match the recorded manifest. Request and prompt-token
totals match across native baselines and candidates. Candidate source hashes
match immutable snapshots, scores match latency JSONs, submission numbers are
consecutive, no completed candidate sources are duplicates, and selection uses
minimum tune mean TTFT. Starting-policy parity checks passed at zero extra RPC
charge. No per-submission eval replay directories were found.

| Trace | Completed attempts captured | Tune requests | Tune prompt tokens | Audit errors |
|---|---:|---:|---:|---:|
| hybrid-t1 | 29 | 13,428 | 26,264,058 | 0 |
| hybrid-t2 | 30 | 5,595 | 7,777,235 | 0 |
| hybrid-t3 | 25 | 3,469 | 2,222,062 | 0 |

Eval is handled only after policy freeze, outside the proposal context. Audit
checks do not send any eval score, OPT map or raw trace to the coding agent.

Important qualifications:

- Native heuristics avoid worker RPC cost; submitted policies pay it. Native
  comparisons quantify end-to-end cost, not pure eviction-algorithm quality.
  Compare against worker controls as well.
- Existing replay command files omit an independent worker-executed source digest
  and candidate environment manifest. Immutable snapshots and trusted host launch
  code support source provenance, but stronger per-replay manifests are now added
  for new processes. Already running controllers retain their loaded code.
- Codex prompts/responses are not fully retained; feedback isolation is checked
  through the prompt builder, whitelist, OS allowlist, tool restrictions and
  actual output artifacts, not a forensic copy of every model input.
- Arbitrary policy compute is not fully priced. V3 remains provisional, and GPU
  asynchronous output differs from CPU simulation.

## Rate sweep protocol

Run **native LRU** on all full tune traces at 0.125x, 0.25x, 0.5x and 1x the
existing arrival load. The 1x measurements are reused from audited baselines;
others are new CPU-only replays. Divide frozen first-turn timestamps by the
multiplier. Preserve mu/sigma/seed, session contents, tokenizer/model, cache,
batch cap and calibration. This is a session-admission-rate change: follow-ups
remain completion-relative. Measure actual offered request RPS and throughput
rather than assuming they scale proportionally.

The queue-transition diagnostic point is predeclared: choose the first tested
rate above the minimum whose LRU tune mean TTFT is at least twice the minimum-rate
mean. If none qualifies, use 1x and label transition undetected. This is a
comparison-point rule, not proof that the chosen rate maximizes headroom.

At that point run all five native heuristics (LRU, LFU, FIFO, LeCaR, UniCache),
then worker-LRU and the worker port of the native-selected heuristic. Report
native heuristic gains separately from matched-worker gains. Do not call the
latter a best-of-all-worker selector. Record TTFT/p99, hit ratio, ITL, queue depth,
actual request RPS and completion throughput.

Only one low-priority diagnostic replay runs at a time. Current agent loops
continue at their original frozen rates and 30-attempt budgets. No new coding
calls, eval selection, model tuning, or GPU work is part of the sweep. Memory
pressure was checked before launch: the 32-GiB Mac reported 50% free memory.

Any future optimization load must be selected using tune data, frozen and labeled
as a separate experiment before eval. Do not change the current optimization
configuration midway or claim generalization after choosing a rate on eval.

Artifacts:

- Audit: `result/headroom-offline-v3-private/loop-audit.json`.
- Frozen sweep plan/configs: `result/rate-sweep-offline-v3-tune/2026-11-30/plan.json`.
- Live status/log: `status.json`, `run.log` in that sweep directory.
- Checkpoints/results: `runs/`, `results.json`, final `results.csv`.
- Per-trace selected comparison points: `selections/<trace>/selection.json`.
- Native/worker headroom: `selections/<trace>/headroom.json`.

Four guard tests pass for feedback redaction, tune-only eval exclusion, preserving
think-time parameters during rate scaling, and the LRU-only point-selection rule.
