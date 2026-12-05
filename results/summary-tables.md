# Summary tables (simulator, held-out windows)

Built from the cached replays behind `results/arms.md` and `results/baselines.md`. Agents: identical repeats of one
single-agent run per cell, policy selected by its own tune score. SD is the sample SD over runs.

Loads: every row of a trace is scored at the load shown. Agents and the Continuum cost weight were tuned on the
tune window at a load that differs on some traces: T#1 tuned at 0.5x; T#7 (multi-turn only) tuned at 0.5x; FreeInference (coding agents) tuned at 3.5x; Bailian coder tuned at 0.14x; Bailian thinking tuned at 0.1x.
OPT replays Belady's rule on block-use times recorded under LRU; later turns arrive when earlier answers end,
so that record goes stale and agents can exceed it. The p99 limit of the guarded objective is enforced on the
tune window only.

## A. Eviction only: agents against every baseline (held-out, simulator, goodput gain over LRU in pp)

| Trace, load | LRU goodput | OPT (hit-maximizing; a reference, not a bound) | Output first | Best hand-written, no labels | Best of the policies written for task labels | Agent, eviction only (mean ± SD, n) | Agent gain as a share of OPT's | Agent lead over best hand-written | Runs that beat it |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T#2, 1.0x | 61.7% | +28.0 | +7.5 | +11.5 (LFU) | +15.0 (UniCache port) | +16.3 ± 0.7 pp (3) | 58 ± 2% | +1.3 ± 0.7 pp | 3 of 3 |
| T#1, 0.6x | 55.1% | +37.3 | +2.4 | +2.4 (output first) | +9.2 (UniCache port) | +10.4 ± 4.6 pp (3) | 28 ± 12% | +1.2 ± 4.6 pp | 2 of 3 |
| T#3, 1.365x | 33.9% | +15.1 | +3.1 | +3.1 (output first) | +3.3 (task-aware) | +2.7 ± 0.2 pp (3) | 18 ± 1% | -0.6 ± 0.2 pp | 0 of 3 |
| T#7 (multi-turn only), 0.6x | 67.6% | +28.1 | -1.2 | -1.2 (output first) | +3.0 (UniCache port + output first) | +0.6 ± 0.8 pp (3) | 2 ± 3% | -2.4 ± 0.8 pp | 0 of 3 |
| FreeInference (coding agents), 3.0x | 52.2% | +34.3 | +0.7 | +1.7 (LeCaR) | +0.4 (task-aware; this trace has no task labels, so it runs with one task) | +1.0 ± 0.7 pp (3) | 3 ± 2% | -0.7 ± 0.7 pp | 1 of 3 |
| Chutes (chat), 11.0x | 59.6% | +7.1 | +1.6 | +2.7 (LeCaR) | -1.3 (task-aware; this trace has no task labels, so it runs with one task) | +3.9 ± 0.6 pp (3) | 55 ± 8% | +1.2 ± 0.6 pp | 3 of 3 |
| Bailian coder, 0.13x | 46.1% | +7.2 | +0.2 | +4.4 (LFU) | -2.3 (UniCache port + output first; this trace has no task labels, so it runs with one task) | +8.6 ± 1.2 pp (3) | 120 ± 16% | +4.2 ± 1.2 pp | 3 of 3 |
| Bailian thinking, 0.16x | 60.3% | +3.0 | +0.7 | +0.7 (output first) | +0.4 (UniCache port + output first; this trace has no task labels, so it runs with one task) | +1.6 ± 0.5 pp (3) | 53 ± 15% | +0.9 ± 0.5 pp | 3 of 3 |
| Mooncake toolagent, 0.22x | 54.2% | +1.9 | -0.3 | +0.9 (LFU) | -0.0 (task-aware; this trace has no task labels, so it runs with one task) | +1.1 ± 0.3 pp (3) | 58 ± 17% | +0.2 ± 0.3 pp | 2 of 3 |

## B. Does exposing scheduling help? Agents by what they edit and how they are scored (held-out, simulator)

Each cell: goodput gain over LRU with first come first served, mean latency change, p99 first-token time. LRU's p99 is in the second column.

| Trace, load | LRU p99 | Eviction only, goodput-scored | Scheduling only, goodput-scored | Both, goodput-scored | Both, latency-scored | Scheduling only, latency with p99 limit | Both, latency with p99 limit | Continuum-style baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T#2, 1.0x | 9.8 s | +16.3 ± 0.7 pp, -27 ± 1%, p99 5.6 ± 0.3 s | +36.3 ± 0.6 pp, -2 ± 15%, p99 95.9 ± 108.7 s | +36.7 ± 0.4 pp, +11 ± 37%, p99 176.1 ± 109.5 s | +29.7 ± 3.9 pp, -22 ± 3%, p99 24.0 ± 8.5 s | +18.3 ± 3.9 pp, -9 ± 11%, p99 12.0 ± 2.5 s | +22.2 ± 5.7 pp, -28 ± 4%, p99 8.0 ± 2.5 s | +14.2 pp, +21%, p99 22.7 s |
| T#1, 0.6x | 10.1 s | +10.4 ± 4.6 pp, -31 ± 8%, p99 5.4 ± 1.3 s | +41.5 ± 1.1 pp, +521 ± 548%, p99 924.5 ± 545.4 s | +34.3 ± 6.5 pp, +122 ± 262%, p99 302.2 ± 471.6 s | +8.7 ± 1.4 pp, -32 ± 2%, p99 6.5 ± 1.8 s | +1.3 ± 0.7 pp, -16 ± 9%, p99 8.5 ± 0.4 s | +8.2 ± 1.9 pp, -30 ± 2%, p99 5.9 ± 1.0 s | +8.3 pp, -9%, p99 27.6 s |
| T#3, 1.365x | 15.9 s | +2.7 ± 0.2 pp, -8 ± 0%, p99 14.3 ± 0.1 s | +61.9 ± 0.2 pp, +59 ± 81%, p99 342.9 ± 264.5 s | +62.1 ± 1.0 pp, +69 ± 72%, p99 431.3 ± 243.1 s | +47.5 ± 5.3 pp, -24 ± 1%, p99 64.4 ± 7.3 s | +30.9 ± 1.4 pp, -18 ± 16%, p99 13.2 ± 4.0 s | +9.6 ± 4.8 pp, -11 ± 2%, p99 16.5 ± 4.0 s | +11.5 pp, +2%, p99 20.7 s |
| T#7 (multi-turn only), 0.6x | 5.8 s | +0.6 ± 0.8 pp, -7 ± 2%, p99 4.5 ± 0.4 s | — | — | +7.4 ± 10.2 pp, -21 ± 11%, p99 3.2 ± 0.6 s | — | +5.9 ± 8.7 pp, -24 ± 9%, p99 2.9 ± 0.7 s | -1.5 pp, -5%, p99 6.3 s |
| FreeInference (coding agents), 3.0x | 42.7 s | +1.0 ± 0.7 pp, -2 ± 1%, p99 40.8 ± 0.6 s | — | — | +9.4 ± 4.4 pp, -19 ± 6%, p99 50.7 ± 13.3 s | — | +4.5 ± 1.2 pp, -11 ± 3%, p99 39.7 ± 3.5 s | +6.8 pp, +36%, p99 172.2 s |
| Chutes (chat), 11.0x | 5.0 s | +3.9 ± 0.6 pp, -5 ± 1%, p99 4.7 ± 0.8 s | — | — | +9.7 ± 4.6 pp, -8 ± 2%, p99 3.3 ± 0.1 s | — | +7.1 ± 0.2 pp, -6 ± 1%, p99 3.4 ± 0.1 s | +1.2 pp, -0%, p99 4.5 s |
| Bailian coder, 0.13x | 77.0 s | +8.6 ± 1.2 pp, -10 ± 1%, p99 68.5 ± 2.4 s | — | — | — | — | +18.0 ± 5.9 pp, -14 ± 4%, p99 66.8 ± 0.8 s | +10.4 pp, +1%, p99 109.9 s |
| Bailian thinking, 0.16x | 214.2 s | +1.6 ± 0.5 pp, -3 ± 1%, p99 206.6 ± 1.3 s | — | — | — | — | +12.6 ± 5.7 pp, -14 ± 6%, p99 340.8 ± 37.2 s | +0.5 pp, +1%, p99 227.4 s |
| Mooncake toolagent, 0.22x | 22.9 s | +1.1 ± 0.3 pp, -5 ± 1%, p99 20.7 ± 0.7 s | — | — | — | — | +6.3 ± 0.7 pp, -14 ± 1%, p99 15.9 ± 5.9 s | +0.9 pp, +1%, p99 31.7 s |

## C. Does handing the agent heuristic sweep data help? (held-out, simulator, mean ± SD over 3 runs)

| Trace, load | Cell | Without the data: goodput gain, latency, submissions | With the data |
|---|---|---:|---:|
| T#2, 1.0x | Eviction only, goodput-scored | +16.3 ± 0.7 pp, -27 ± 1%, 25 ± 1 submissions | +16.2 ± 0.6 pp, -26 ± 0%, 19 ± 5 submissions |
| T#2, 1.0x | Both, latency-scored | +29.7 ± 3.9 pp, -22 ± 3%, 27 ± 2 submissions | +32.9 ± 4.3 pp, -36 ± 13%, 27 ± 2 submissions |
| T#1, 0.6x | Eviction only, goodput-scored | +10.4 ± 4.6 pp, -31 ± 8%, 27 ± 1 submissions | +9.8 ± 0.7 pp, -26 ± 2%, 25 ± 2 submissions |
| T#1, 0.6x | Both, latency-scored | +8.7 ± 1.4 pp, -32 ± 2%, 25 ± 1 submissions | +11.3 ± 6.5 pp, -33 ± 6%, 26 ± 3 submissions |
| T#3, 1.365x | Eviction only, goodput-scored | +2.7 ± 0.2 pp, -8 ± 0%, 22 ± 4 submissions | +3.0 ± 1.0 pp, -8 ± 2%, 20 ± 3 submissions |
| T#3, 1.365x | Both, latency-scored | +47.5 ± 5.3 pp, -24 ± 1%, 27 ± 2 submissions | +33.7 ± 27.0 pp, -19 ± 9%, 23 ± 5 submissions |
