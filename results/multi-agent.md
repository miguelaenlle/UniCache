# Single agent against a Glia-style team at an equal budget (simulator, held-out)

Cell: eviction and scheduling, mean latency with the p99 limit, 30 submissions and 60 minutes in total per run.
Team: a researcher (blocks of 6 submissions, one ledger entry before each), a supervisor (questions after each
block, reads no code, proposes no ideas) and an ablator (last 6 submissions: removes mechanisms that do not pay,
writes EXPLAIN.md). The team's policy is the ablator's last submission within 1% of the best mean latency and
inside the p99 limit, else the best. Multi-context: three single agents with 10 submissions each, best by tune
score (from the first 10 submissions of single-agent runs r1 to r3, so one value per trace). Mean ± sample SD over runs.

| Trace, load | Arm | n | Goodput gain | Mean latency | p99 first-token time against LRU's | Sessions 2x slower | Policy, lines of code |
|---|---|---:|---:|---:|---:|---:|---:|
| T#2, 1.0x | Single agent | 6 | +19.4 ± 4.9 pp | -25 ± 4% | 0.85 ± 0.37x | 0.4 ± 1.0% | 132 ± 37 |
| T#2, 1.0x | Team, final policy (after ablation) | 3 | +18.9 ± 6.3 pp | -27 ± 3% | 0.75 ± 0.25x | 0.0 ± 0.0% | 48 ± 4 |
| T#2, 1.0x | Team, best submission before ablation | 3 | +18.6 ± 6.4 pp | -27 ± 4% | 0.72 ± 0.22x | 0.0 ± 0.0% | 124 ± 62 |
| T#2, 1.0x | Team without the supervisor (researcher with ledger, ablator) | 3 | +19.2 ± 5.0 pp | -28 ± 3% | 0.81 ± 0.24x | 0.0 ± 0.1% | 51 ± 17 |
| T#2, 1.0x | Team without the ablator (researcher with ledger, supervisor; 30 submissions of research) | 3 | +18.9 ± 5.7 pp | -28 ± 3% | 0.71 ± 0.24x | 0.0 ± 0.0% | 81 ± 15 |
| T#2, 1.0x | Multi-context, 3 x 10 submissions | 1 | +13.2 pp | -24% | 0.63x | 0.1% | 103 |
| T#1, 0.6x | Single agent | 6 | +10.9 ± 5.5 pp | -34 ± 7% | 0.52 ± 0.12x | 0.1 ± 0.1% | 125 ± 39 |
| T#1, 0.6x | Team, final policy (after ablation) | 3 | +10.3 ± 0.9 pp | -34 ± 2% | 0.51 ± 0.05x | 0.6 ± 1.1% | 91 ± 11 |
| T#1, 0.6x | Team, best submission before ablation | 3 | +10.2 ± 1.1 pp | -33 ± 1% | 0.50 ± 0.05x | 0.6 ± 1.1% | 162 ± 54 |
| T#1, 0.6x | Multi-context, 3 x 10 submissions | 1 | +5.2 pp | -28% | 0.63x | 0.2% | 99 |
| T#3, 1.365x | Single agent | 6 | +15.3 ± 7.2 pp | -12 ± 2% | 1.01 ± 0.18x | 0.1 ± 0.1% | 128 ± 12 |
| T#3, 1.365x | Team, final policy (after ablation) | 3 | +14.2 ± 10.3 pp | -12 ± 3% | 1.00 ± 0.17x | 0.1 ± 0.1% | 57 ± 39 |
| T#3, 1.365x | Team, best submission before ablation | 3 | +16.0 ± 7.5 pp | -12 ± 3% | 1.01 ± 0.16x | 0.1 ± 0.1% | 83 ± 26 |
| T#3, 1.365x | Team without the supervisor (researcher with ledger, ablator) | 3 | +14.3 ± 11.0 pp | -11 ± 3% | 1.07 ± 0.27x | 0.1 ± 0.1% | 46 ± 11 |
| T#3, 1.365x | Team without the ablator (researcher with ledger, supervisor; 30 submissions of research) | 3 | +20.0 ± 24.1 pp | -20 ± 19% | 0.82 ± 0.13x | 0.1 ± 0.1% | 208 ± 90 |
| T#3, 1.365x | Multi-context, 3 x 10 submissions | 1 | +3.5 pp | -9% | 0.89x | 0.0% | 75 |
| T#7 (multi-turn only), 0.6x | Single agent | 6 | +4.8 ± 5.7 pp | -23 ± 6% | 0.46 ± 0.10x | 0.0 ± 0.0% | 128 ± 29 |
| T#7 (multi-turn only), 0.6x | Team, final policy (after ablation) | 3 | +1.1 ± 1.8 pp | -18 ± 4% | 0.50 ± 0.17x | 0.0 ± 0.0% | 70 ± 48 |
| T#7 (multi-turn only), 0.6x | Team, best submission before ablation | 3 | +1.4 ± 1.4 pp | -18 ± 3% | 0.49 ± 0.15x | 0.0 ± 0.0% | 82 ± 46 |
| T#7 (multi-turn only), 0.6x | Multi-context, 3 x 10 submissions | 1 | -1.2 pp | -14% | 0.53x | 0.0% | 114 |
| FreeInference (coding agents), 3.0x | Single agent | 6 | +12.3 ± 13.4 pp | -23 ± 21% | 0.82 ± 0.30x | 0.1 ± 0.2% | 130 ± 23 |
| FreeInference (coding agents), 3.0x | Team, final policy (after ablation) | 3 | +7.2 ± 2.6 pp | -15 ± 6% | 0.99 ± 0.03x | 0.0 ± 0.0% | 56 ± 6 |
| FreeInference (coding agents), 3.0x | Team, best submission before ablation | 3 | +7.1 ± 2.7 pp | -15 ± 6% | 0.99 ± 0.03x | 0.0 ± 0.0% | 152 ± 34 |
| FreeInference (coding agents), 3.0x | Multi-context, 3 x 10 submissions | 1 | +4.7 pp | -10% | 0.97x | 0.0% | 75 |
| Chutes (chat), 11.0x | Single agent | 6 | +8.8 ± 3.8 pp | -8 ± 2% | 0.68 ± 0.03x | 0.3 ± 0.3% | 94 ± 44 |
| Chutes (chat), 11.0x | Team, final policy (after ablation) | 3 | +6.1 ± 0.9 pp | -5 ± 2% | 0.70 ± 0.05x | 0.6 ± 0.6% | 33 ± 9 |
| Chutes (chat), 11.0x | Team, best submission before ablation | 3 | +7.2 ± 0.3 pp | -6 ± 1% | 0.69 ± 0.04x | 0.6 ± 0.4% | 88 ± 61 |
| Chutes (chat), 11.0x | Multi-context, 3 x 10 submissions | 1 | +7.0 pp | -6% | 0.64x | 0.2% | 48 |
| Bailian coder, 0.13x | Single agent | 6 | +17.9 ± 4.1 pp | -13 ± 3% | 0.90 ± 0.04x | 0.5 ± 0.2% | 152 ± 35 |
| Bailian coder, 0.13x | Team, final policy (after ablation) | 3 | +16.4 ± 3.8 pp | -12 ± 2% | 0.86 ± 0.02x | 0.4 ± 0.2% | 81 ± 36 |
| Bailian coder, 0.13x | Team, best submission before ablation | 3 | +16.4 ± 3.8 pp | -12 ± 2% | 0.86 ± 0.02x | 0.4 ± 0.2% | 148 ± 88 |
| Bailian coder, 0.13x | Team without the supervisor (researcher with ledger, ablator) | 3 | +16.8 ± 1.8 pp | -12 ± 1% | 0.87 ± 0.05x | 0.4 ± 0.2% | 77 ± 21 |
| Bailian coder, 0.13x | Team without the ablator (researcher with ledger, supervisor; 30 submissions of research) | 3 | +22.3 ± 7.0 pp | -16 ± 5% | 1.03 ± 0.33x | 0.9 ± 0.7% | 191 ± 60 |
| Bailian coder, 0.13x | Multi-context, 3 x 10 submissions | 1 | +17.7 pp | -12% | 0.90x | 0.5% | 133 |
| Bailian thinking, 0.16x | Single agent | 6 | +11.3 ± 5.2 pp | -14 ± 5% | 1.63 ± 0.22x | 1.5 ± 0.6% | 121 ± 17 |
| Bailian thinking, 0.16x | Team, final policy (after ablation) | 3 | +7.1 ± 6.0 pp | -3 ± 12% | 2.03 ± 0.72x | 2.8 ± 1.8% | 69 ± 26 |
| Bailian thinking, 0.16x | Team, best submission before ablation | 3 | +6.7 ± 5.5 pp | -3 ± 18% | 2.10 ± 0.83x | 3.4 ± 3.0% | 129 ± 89 |
| Bailian thinking, 0.16x | Multi-context, 3 x 10 submissions | 1 | +9.5 pp | -12% | 1.84x | 2.5% | 112 |
| Mooncake toolagent, 0.22x | Single agent | 6 | +5.5 ± 2.0 pp | -12 ± 4% | 0.74 ± 0.21x | 1.6 ± 0.1% | 93 ± 25 |
| Mooncake toolagent, 0.22x | Team, final policy (after ablation) | 3 | +4.6 ± 0.2 pp | -11 ± 1% | 0.84 ± 0.07x | 1.7 ± 0.2% | 32 ± 5 |
| Mooncake toolagent, 0.22x | Team, best submission before ablation | 3 | +5.0 ± 0.5 pp | -12 ± 1% | 0.79 ± 0.05x | 1.6 ± 0.2% | 117 ± 14 |
| Mooncake toolagent, 0.22x | Team without the supervisor (researcher with ledger, ablator) | 3 | +6.2 ± 0.7 pp | -13 ± 1% | 0.63 ± 0.13x | 1.9 ± 0.5% | 45 ± 13 |
| Mooncake toolagent, 0.22x | Team without the ablator (researcher with ledger, supervisor; 30 submissions of research) | 3 | +4.8 ± 0.2 pp | -12 ± 0% | 0.81 ± 0.07x | 1.5 ± 0.3% | 74 ± 22 |
| Mooncake toolagent, 0.22x | Multi-context, 3 x 10 submissions | 1 | +5.9 pp | -14% | 0.67x | 1.3% | 67 |

## What the team's files show

| Trace | Variant | Run | Submissions (research + ablation) | Ledger entries | Predictions confirmed / refuted / unclear / no outcome | Mechanisms kept / removed by the ablator | Final policy differs from best | Lines of code, best -> final |
|---|---|---|---:|---:|---:|---:|---|---:|
| T#2 | full team | r1 | 24 + 4 | 28 | 16 / 12 / 0 / 0 | 7 / 3 | yes | 155 -> 52 |
| T#2 | full team | r2 | 24 + 4 | 28 | 10 / 18 / 0 / 0 | 7 / 2 | yes | 52 -> 45 |
| T#2 | full team | r3 | 24 + 5 | 29 | 15 / 12 / 2 / 0 | 4 / 2 | yes | 164 -> 48 |
| T#2 | no supervisor | r1 | 24 + 6 | 30 | 8 / 13 / 9 / 0 | 2 / 5 | yes | 80 -> 49 |
| T#2 | no supervisor | r2 | 24 + 6 | 30 | 14 / 12 / 4 / 0 | 6 / 2 | yes | 92 -> 36 |
| T#2 | no supervisor | r3 | 24 + 6 | 30 | 10 / 17 / 3 / 0 | 7 / 5 | no | 69 -> 69 |
| T#2 | no ablator | r1 | 30 + 0 | 30 | 17 / 13 / 0 / 0 | — / — | no | 66 -> 66 |
| T#2 | no ablator | r2 | 30 + 0 | 30 | 17 / 11 / 2 / 0 | — / — | no | 95 -> 95 |
| T#2 | no ablator | r3 | 29 + 1 | 30 | 15 / 14 / 1 / 0 | 5 / 2 | no | 83 -> 83 |
| T#1 | full team | r1 | 24 + 6 | 30 | 14 / 14 / 1 / 1 | 7 / 3 | yes | 192 -> 95 |
| T#1 | full team | r2 | 24 + 5 | 29 | 16 / 10 / 3 / 0 | 7 / 2 | no | 99 -> 99 |
| T#1 | full team | r3 | 24 + 3 | 28 | 16 / 8 / 4 / 0 | 7 / 1 | yes | 194 -> 78 |
| T#3 | full team | r1 | 24 + 5 | 29 | 11 / 10 / 8 / 0 | 7 / 2 | no | 102 -> 102 |
| T#3 | full team | r2 | 24 + 5 | 29 | 15 / 10 / 4 / 0 | 3 / 4 | yes | 54 -> 39 |
| T#3 | full team | r3 | 24 + 4 | 28 | 16 / 11 / 1 / 0 | 4 / 3 | yes | 93 -> 31 |
| T#3 | no supervisor | r1 | 24 + 5 | 29 | 12 / 10 / 7 / 0 | 6 / 5 | yes | 192 -> 59 |
| T#3 | no supervisor | r2 | 16 + 7 | 23 | 9 / 14 / 0 / 0 | 4 / 2 | yes | 100 -> 42 |
| T#3 | no supervisor | r3 | 23 + 4 | 27 | 7 / 17 / 3 / 0 | 5 / 2 | yes | 59 -> 38 |
| T#3 | no ablator | r1 | 30 + 0 | 30 | 18 / 12 / 0 / 0 | — / — | no | 145 -> 145 |
| T#3 | no ablator | r2 | 30 + 0 | 30 | 16 / 8 / 6 / 0 | — / — | no | 311 -> 311 |
| T#3 | no ablator | r3 | 29 + 1 | 30 | 16 / 13 / 1 / 0 | 1 / 4 | no | 169 -> 169 |
| T#7 (multi-turn only) | full team | r1 | 24 + 5 | 29 | 11 / 17 / 1 / 0 | 5 / 2 | no | 44 -> 44 |
| T#7 (multi-turn only) | full team | r2 | 24 + 5 | 29 | 14 / 14 / 1 / 0 | 5 / 2 | yes | 133 -> 126 |
| T#7 (multi-turn only) | full team | r3 | 24 + 5 | 29 | 11 / 13 / 5 / 0 | 4 / 3 | yes | 68 -> 41 |
| FreeInference (coding agents) | full team | r1 | 24 + 4 | 28 | 14 / 14 / 0 / 0 | 8 / 3 | yes | 160 -> 50 |
| FreeInference (coding agents) | full team | r2 | 24 + 3 | 27 | 13 / 13 / 1 / 0 | 7 / 5 | yes | 114 -> 55 |
| FreeInference (coding agents) | full team | r3 | 24 + 4 | 28 | 15 / 10 / 3 / 0 | 6 / 3 | yes | 181 -> 62 |
| Chutes (chat) | full team | r1 | 24 + 5 | 29 | 13 / 16 / 0 / 0 | 5 / 4 | yes | 158 -> 32 |
| Chutes (chat) | full team | r2 | 24 + 6 | 30 | 14 / 10 / 6 / 0 | 3 / 5 | yes | 65 -> 25 |
| Chutes (chat) | full team | r3 | 24 + 6 | 30 | 21 / 5 / 4 / 0 | 5 / 4 | yes | 42 -> 42 |
| Bailian coder | full team | r1 | 24 + 5 | 29 | 17 / 10 / 2 / 0 | 6 / 2 | yes | 124 -> 50 |
| Bailian coder | full team | r2 | 24 + 5 | 29 | 15 / 11 / 3 / 0 | 5 / 3 | yes | 74 -> 72 |
| Bailian coder | full team | r3 | 24 + 6 | 30 | 18 / 12 / 0 / 0 | 8 / 3 | yes | 245 -> 121 |
| Bailian coder | no supervisor | r1 | 24 + 5 | 29 | 15 / 9 / 5 / 0 | 5 / 5 | no | 64 -> 64 |
| Bailian coder | no supervisor | r2 | 24 + 4 | 28 | 10 / 12 / 6 / 0 | 6 / 3 | yes | 168 -> 67 |
| Bailian coder | no supervisor | r3 | 24 + 5 | 29 | 14 / 10 / 5 / 0 | 5 / 4 | yes | 144 -> 101 |
| Bailian coder | no ablator | r1 | 30 + 0 | 30 | 18 / 12 / 0 / 0 | — / — | no | 256 -> 256 |
| Bailian coder | no ablator | r2 | 30 + 0 | 30 | 14 / 15 / 1 / 0 | — / — | no | 180 -> 180 |
| Bailian coder | no ablator | r3 | 30 + 0 | 30 | 16 / 14 / 0 / 0 | — / — | no | 137 -> 137 |
| Bailian thinking | full team | r1 | 24 + 6 | 30 | 15 / 14 / 1 / 0 | 7 / 3 | yes | 226 -> 94 |
| Bailian thinking | full team | r2 | 24 + 4 | 28 | 12 / 15 / 1 / 0 | 4 / 2 | yes | 109 -> 72 |
| Bailian thinking | full team | r3 | 24 + 5 | 29 | 17 / 11 / 1 / 0 | 4 / 4 | yes | 52 -> 42 |
| Mooncake toolagent | full team | r1 | 24 + 5 | 29 | 18 / 10 / 1 / 0 | 4 / 4 | yes | 127 -> 38 |
| Mooncake toolagent | full team | r2 | 24 + 5 | 29 | 16 / 12 / 1 / 0 | 4 / 3 | yes | 101 -> 29 |
| Mooncake toolagent | full team | r3 | 24 + 5 | 29 | 15 / 9 / 5 / 0 | 4 / 2 | yes | 123 -> 30 |
| Mooncake toolagent | no supervisor | r1 | 24 + 6 | 30 | 16 / 12 / 2 / 0 | 6 / 3 | yes | 160 -> 59 |
| Mooncake toolagent | no supervisor | r2 | 24 + 6 | 30 | 11 / 16 / 3 / 0 | 5 / 3 | yes | 39 -> 33 |
| Mooncake toolagent | no supervisor | r3 | 24 + 6 | 30 | 10 / 19 / 1 / 0 | 3 / 4 | yes | 89 -> 42 |
| Mooncake toolagent | no ablator | r1 | 30 + -1 | 30 | 10 / 17 / 3 / 0 | — / — | no | 94 -> 94 |
| Mooncake toolagent | no ablator | r2 | 30 + 0 | 30 | 18 / 11 / 1 / 0 | — / — | no | 78 -> 78 |
| Mooncake toolagent | no ablator | r3 | 30 + 0 | 30 | 10 / 17 / 3 / 0 | — / — | no | 50 -> 50 |
