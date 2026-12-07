# Policies that hold requests back, and whether they carry over to other traces (simulator, held-out)

Cell: eviction and scheduling, mean latency with the p99 limit; six single-agent runs per trace. Each entry: goodput
gain over LRU with first come, first served; mean latency change; p99 first-token time as a multiple of LRU's.
Hold-back: the queue-order policy may leave a waiting request out of its answer, which keeps it waiting.
Carried-over policies run unchanged (constants included) on a trace they were not tuned on.

| Trace, load | Tuned agents, mean ± SD (n) | Tuned runs that hold back | Best tuned run | fi-both-latency_guard-r6, unchanged | t1-both-latency_guard-r4, unchanged |
|---|---:|---:|---:|---:|---:|
| T#2, 1.0x | +19.4 ± 4.9 pp (6) | 0 of 6 | r3: +28.5 pp, -32%, p99 1.05x | +8.1 pp, -17%, p99 0.76x | -3.2 pp, -7%, p99 0.90x |
| T#1, 0.6x | +10.9 ± 5.5 pp (6) | 2 of 6 (r2, r4) | r4 (holds back): +20.9 pp, -48%, p99 0.33x | +4.5 pp, -27%, p99 0.67x | (tuned here) |
| T#3, 1.365x | +15.3 ± 7.2 pp (6) | 0 of 6 | r5: +24.3 pp, -14%, p99 0.92x | +4.3 pp, -8%, p99 0.90x | -12.3 pp, +11%, p99 1.05x |
| T#7 (multi-turn only), 0.6x | +4.8 ± 5.7 pp (6) | 2 of 6 (r2, r3) | r2 (holds back): +15.9 pp, -34%, p99 0.62x | -0.1 pp, -14%, p99 0.55x | +11.1 pp, -32%, p99 0.45x |
| FreeInference (coding agents), 3.0x | +12.3 ± 13.4 pp (6) | 2 of 6 (r3, r6) | r6 (holds back): +38.9 pp, -65%, p99 0.21x | (tuned here) | +2.7 pp, -8%, p99 0.95x |
| Chutes (chat), 11.0x | +8.8 ± 3.8 pp (6) | 1 of 6 (r4) | r4 (holds back): +16.6 pp, -11%, p99 0.67x | +6.1 pp, -4%, p99 0.71x | +13.0 pp, -8%, p99 0.76x |
| Bailian coder, 0.13x | +17.9 ± 4.1 pp (6) | 3 of 6 (r2, r3, r5) | r3 (holds back): +22.5 pp, -18%, p99 0.86x | -3.5 pp, +3%, p99 1.08x | -26.2 pp, +10%, p99 1.10x |
| Bailian thinking, 0.16x | +11.3 ± 5.2 pp (6) | 1 of 6 (r4) | r1: +16.7 pp, -16%, p99 1.71x | +0.0 pp, +0%, p99 1.01x | -8.8 pp, +0%, p99 0.99x |
| Mooncake toolagent, 0.22x | +5.5 ± 2.0 pp (6) | 0 of 6 | r6: +7.4 pp, -15%, p99 0.59x | +1.7 pp, -9%, p99 0.81x | +0.2 pp, -5%, p99 0.98x |
