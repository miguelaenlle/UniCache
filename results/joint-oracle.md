# A clairvoyant joint reference (simulator, held-out)

Each cell: goodput gain over LRU with first come first served, mean latency change, p99 first-token time against
LRU's. "Belady": offline eviction oracle on block-use times recorded under LRU, first come first served.
"Oracle order": shortest output first with the true output lengths, LRU eviction. "Joint oracle": that order
plus Belady on block-use times recorded under that order, refined five times (pass k uses the times recorded in
pass k - 1); the last pass is reported and the goodput gain of every pass is listed, because the refinement need
not settle. The joint oracle is a reference built from two greedy rules that see the future, not an upper bound:
where an agent cell is above it, the agents found something neither rule does.
Agents: eviction and scheduling, mean latency with the p99 limit; mean ± sample SD.

| Trace, load | LRU goodput | Belady alone | Oracle order alone | Joint oracle (pass 5) | Joint oracle goodput gain, passes 1 to 5 | Single agents | Team |
|---|---:|---|---|---|---|---|---|
| T#2, 1.0x | 61.7% | +28.0 pp, -39%, 0.30x | +28.2 pp, -5%, 3.06x | +34.7 pp, -40%, 0.75x | +34.9, +34.8, +34.8, +34.7, +34.7 | +19.4 ± 4.9 pp, -25 ± 4%, 0.85 ± 0.37x (n = 6) | +18.9 ± 6.3 pp, -27 ± 3%, 0.75 ± 0.25x (n = 3) |
| T#1, 0.6x | 55.1% | +37.3 pp, -60%, 0.29x | +2.0 pp, +3%, 2.76x | +40.8 pp, -62%, 0.14x | +35.3, +40.6, +41.2, +41.2, +40.8 | +10.9 ± 5.5 pp, -34 ± 7%, 0.52 ± 0.12x (n = 6) | +10.3 ± 0.9 pp, -34 ± 2%, 0.51 ± 0.05x (n = 3) |
| T#3, 1.365x | 33.9% | +15.1 pp, -24%, 0.74x | +52.9 pp, -29%, 3.97x | +56.0 pp, -40%, 2.19x | +56.0, +56.0, +56.0, +56.0, +56.0 | +15.3 ± 7.2 pp, -12 ± 2%, 1.01 ± 0.18x (n = 6) | +14.2 ± 10.3 pp, -12 ± 3%, 1.00 ± 0.17x (n = 3) |
| T#7 (multi-turn only), 0.6x | 67.6% | +28.1 pp, -56%, 0.11x | -0.7 pp, -5%, 1.01x | +29.5 pp, -58%, 0.08x | +28.1, +29.4, +29.4, +29.1, +29.5 | +4.8 ± 5.7 pp, -23 ± 6%, 0.46 ± 0.10x (n = 6) | +1.1 ± 1.8 pp, -18 ± 4%, 0.50 ± 0.17x (n = 3) |
| FreeInference (coding agents), 3.0x | 52.2% | +34.3 pp, -60%, 0.26x | +9.7 pp, -14%, 1.57x | +43.2 pp, -67%, 0.04x | +26.9, +41.0, +43.2, +43.2, +43.2 | +12.3 ± 13.4 pp, -23 ± 21%, 0.82 ± 0.30x (n = 6) | +7.2 ± 2.6 pp, -15 ± 6%, 0.99 ± 0.03x (n = 3) |
| Chutes (chat), 11.0x | 59.6% | +7.1 pp, -10%, 0.67x | -0.6 pp, -4%, 0.71x | +0.7 pp, -12%, 0.75x | +0.9, +0.7, +0.7, +0.7, +0.7 | +8.8 ± 3.8 pp, -8 ± 2%, 0.68 ± 0.03x (n = 6) | +6.1 ± 0.9 pp, -5 ± 2%, 0.70 ± 0.05x (n = 3) |
| Bailian coder, 0.13x | 46.1% | +7.2 pp, -7%, 0.92x | +11.8 pp, -11%, 1.55x | +17.4 pp, -17%, 1.10x | +16.7, +17.2, +16.7, +20.7, +17.4 | +17.9 ± 4.1 pp, -13 ± 3%, 0.90 ± 0.04x (n = 6) | +16.4 ± 3.8 pp, -12 ± 2%, 0.86 ± 0.02x (n = 3) |
| Bailian thinking, 0.16x | 60.3% | +3.0 pp, -5%, 0.94x | +8.7 pp, -16%, 1.44x | +9.9 pp, -18%, 1.36x | +8.9, +11.2, +10.4, +10.5, +9.9 | +11.3 ± 5.2 pp, -14 ± 5%, 1.63 ± 0.22x (n = 6) | +7.1 ± 6.0 pp, -3 ± 12%, 2.03 ± 0.72x (n = 3) |
| Mooncake toolagent, 0.22x | 54.2% | +1.9 pp, -6%, 0.93x | +6.1 pp, -9%, 0.97x | +8.3 pp, -15%, 0.78x | +7.6, +7.2, +7.8, +7.9, +8.3 | +5.5 ± 2.0 pp, -12 ± 4%, 0.74 ± 0.21x (n = 6) | +4.6 ± 0.2 pp, -11 ± 1%, 0.84 ± 0.07x (n = 3) |
