# Simulator tune headroom from LRU

Existing measurements use frozen offline v3, native FCFS, 4096 x 16-token blocks and zero CPU blocks.
No eval data is used. These diagnostics are not supplied to the coding agents.

| Trace | LRU mean TTFT (s) | Best heuristic mean TTFT (s) | Best heuristic | Observed TTFT gain vs LRU |
|---|---:|---:|---|---:|
| hybrid-t1 | 104.039 | 104.039 | LRU | 0.0000% |
| hybrid-t2 | 181.698 | 181.528 | LFU | 0.0938% |
| hybrid-t3 | 286.700 | 286.682 | UniCache | 0.0062% |

The five heuristic comparisons show very little observed TTFT improvement beyond LRU.
This is not evidence of zero inherent headroom: capacity-matched OPT has not yet been measured.
A private tune-only OPT queue starts after a trace finishes or fails, using one freed CPU slot.
It profiles future use, iterates OPT with its own future map, and labels headroom as converged only if the maps match exactly.
OPT here is a hit-ratio reference on the resulting stream, not a global TTFT oracle under closed-loop timing.

Agent comparisons include policy-worker communication costs; native heuristics do not.
In T3, the current best-TTFT candidate has 23.49% hits versus LRU 10.46% (+13.04 pp), yet remains slower in TTFT.
Thus hit-ratio gains are not sufficient evidence of latency gains.

The static reuse ceiling in `result/headroom-offline-v3-private/2026-11-30/headroom.json` is deliberately optimistic: it removes capacity and relaxes provider chronology.
It is not OPT, not achievable headroom, and not a TTFT upper bound. Do not substitute it for OPT-LRU.

Private OPT status: `result/headroom-offline-v3-private/opt-capacity-matched/status.json`.
Private results when ready: `result/headroom-offline-v3-private/opt-capacity-matched/opt-headroom.json`.
