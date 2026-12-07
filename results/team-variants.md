# The team under a raw goodput score, and the team tuned in the untuned simulator (simulator, held-out)

Team: researcher, supervisor, ablator; 30 submissions and 60 minutes shared. Single agent: the same budget.
Gains are against LRU with first come first served on the same replay; mean ± sample SD over n identical runs.

## 2A. T#3, 1.365x: does the team structure alone keep the tail in check?

LRU: goodput 33.9%, mean latency 10.1 s, p99 first-token time 15.9 s, worst 16.3 s.
Raw goodput: the score is the share of requests inside the targets, with no condition on the tail. The ablator
keeps a removal if goodput stays within 0.5 pp of the best submission's.

| Arm | n | Goodput gain | Mean latency | p99 first-token time against LRU's | Worst first-token time | Policy, lines of code |
|---|---:|---:|---:|---:|---:|---:|
| Single agent, raw goodput | 3 | +62.1 ± 1.0 pp | +69 ± 72% | 27.14 ± 15.30x | 555 ± 303 s | 42 ± 11 |
| Team, raw goodput | 3 | +61.8 ± 0.2 pp | +41 ± 83% | 19.08 ± 17.84x | 412 ± 317 s | 27 ± 4 |
| Single agent, mean latency with the p99 limit | 6 | +15.3 ± 7.2 pp | -12 ± 2% | 1.01 ± 0.18x | 20 ± 9 s | 128 ± 12 |
| Team, mean latency with the p99 limit | 3 | +14.2 ± 10.3 pp | -12 ± 3% | 1.00 ± 0.17x | 21 ± 10 s | 57 ± 39 |

## 2B. T#2, 1.0x: tuning in the simulator without our timing fit

Fitted simulator, held-out LRU: goodput 61.7%, mean latency 5.3 s, p99 first-token time 9.8 s.
The untuned simulator is the same engine with its stock timing tables; it is too fast, so the same load is
lighter there. The last three columns are what the run itself saw on its tune window, in its own simulator.

| Arm | n | Goodput gain | Mean latency | p99 first-token time against LRU's | Worst first-token time | Policy, lines of code | LRU goodput on its tune window | Its tune goodput gain | Its tune latency change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Team tuned in the fitted simulator | 3 | +18.9 ± 6.3 pp | -27 ± 3% | 0.75 ± 0.25x | 8 ± 3 s | 48 ± 4 | 69.0% | +14.6 ± 4.2 pp | -34 ± 1% |
| Team tuned in the untuned simulator, replayed in the fitted one | 3 | +22.7 ± 7.0 pp | -20 ± 1% | 1.65 ± 1.22x | 89 ± 121 s | 65 ± 23 | 91.4% | +7.4 ± 0.4 pp | -16 ± 1% |

