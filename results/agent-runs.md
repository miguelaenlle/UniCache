# Spread across agent runs (simulator, whole replay)

Goodput of each agent run's selected policy, then gain over LRU and lead over the best hand-written policy as mean ± sample SD.

## Each run

| Configuration | LRU | Best hand-written | single a | multi a | single b | multi b | n | Mean | SD | Min to max | single, latency-scored |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T#2 held-out, 8,000 blocks, 1.0x | 61.7% | 73.2% (lfu) | 76.4% | 79.3% | 77.8% | 77.3% | 4 | 77.7% | 1.2 | 76.4 to 79.3% | 78.1% |
| T#1 held-out, 13,000 blocks, 0.6x | 55.1% | 59.6% (task_aware) | 64.8% | 58.6% | 65.2% | 61.7% | 4 | 62.6% | 3.1 | 58.6 to 65.2% | 64.4% |
| T#3 held-out, 13,000 blocks, 1.365x | 33.9% | 37.2% (task_aware) | 37.0% | 37.0% | 35.6% | — | 3 | 36.5% | 0.8 | 35.6 to 37.0% | — |
| T#2 tune, 8,000 blocks, 0.9x | 90.0% | 95.9% (lfu) | 96.2% | 97.1% | 96.6% | 96.7% | 4 | 96.6% | 0.4 | 96.2 to 97.1% | — |
| T#1 tune, 13,000 blocks, 0.5x | 54.3% | 57.9% (task_aware) | 64.7% | 62.9% | 68.2% | 64.1% | 4 | 65.0% | 2.3 | 62.9 to 68.2% | 66.5% |
| T#3 tune, 13,000 blocks, 1.365x | 63.7% | 69.6% (task_aware) | 68.7% | 68.7% | 70.0% | — | 3 | 69.1% | 0.8 | 68.7 to 70.0% | — |

## Gain over LRU and lead over the best hand-written policy, across runs

| Configuration | n | Headroom (OPT − LRU), pp | Goodput gain over LRU, pp | Share of headroom captured | Best hand-written − LRU, pp | Lead over best hand-written, pp | Runs that beat it | Hit ratio gain, pp | Mean latency change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T#2 held-out, 8,000 blocks, 1.0x | 4 | +28.0 | +16.0 ± 1.2 | 57 ± 4% | +11.5 (41%) | +4.5 ± 1.2 | 4 of 4 | +7.3 ± 1.5 | -25.9 ± 2.0% |
| T#1 held-out, 13,000 blocks, 0.6x | 4 | +37.3 | +7.5 ± 3.1 | 20 ± 8% | +4.4 (12%) | +3.0 ± 3.1 | 3 of 4 | +3.9 ± 1.1 | -27.1 ± 3.3% |
| T#3 held-out, 13,000 blocks, 1.365x | 3 | +15.1 | +2.6 ± 0.8 | 17 ± 5% | +3.3 (22%) | -0.7 ± 0.8 | 0 of 3 | +4.4 ± 1.0 | -7.5 ± 1.7% |
| T#2 tune, 8,000 blocks, 0.9x | 4 | +8.2 | +6.6 ± 0.4 | 81 ± 4% | +5.9 (72%) | +0.7 ± 0.4 | 4 of 4 | +6.2 ± 0.5 | -16.7 ± 1.0% |
| T#1 tune, 13,000 blocks, 0.5x | 4 | +39.9 | +10.6 ± 2.3 | 27 ± 6% | +3.5 (9%) | +7.1 ± 2.3 | 4 of 4 | +2.4 ± 0.9 | -21.0 ± 3.7% |
| T#3 tune, 13,000 blocks, 1.365x | 3 | +10.8 | +5.4 ± 0.8 | 50 ± 7% | +5.9 (55%) | -0.5 ± 0.8 | 1 of 3 | +4.4 ± 0.3 | -6.5 ± 0.6% |

## Across loads (held-out, runs scored at every load shown)

| Trace | Load | LRU goodput | n | Goodput gain over LRU, pp | Lead over best hand-written, pp | Runs that beat it |
|---|---:|---:|---:|---:|---:|---:|
| T#2 held-out, 8,000 blocks | 0.9x | 97.7% | 4 | +2.2 ± 0.0 | +0.3 ± 0.0 | 4 of 4 |
| T#2 held-out, 8,000 blocks | 1.0x | 61.7% | 4 | +16.0 ± 1.2 | +4.5 ± 1.2 | 4 of 4 |
| T#2 held-out, 8,000 blocks | 1.075x | 52.7% | 4 | +7.8 ± 1.6 | +2.6 ± 1.6 | 4 of 4 |
| T#1 held-out, 13,000 blocks | 0.5x | 81.8% | 4 | +2.1 ± 1.5 | +0.8 ± 1.5 | 3 of 4 |
| T#1 held-out, 13,000 blocks | 0.55x | 69.6% | 4 | +5.8 ± 3.0 | +1.3 ± 3.0 | 3 of 4 |
| T#1 held-out, 13,000 blocks | 0.6x | 55.1% | 4 | +7.5 ± 3.1 | +3.0 ± 3.1 | 3 of 4 |

## What the runs are

- The four runs per trace are not identical repeats. They differ in harness (one agent, or a multi-agent team) and in round:
  round a was written on the simulator before the oversize-request fix and at other settings (T#1 at 0.45x; T#2 at 13,000
  blocks and 1.075x), round b on the fixed simulator at the settings shown (T#1 0.5x; T#2 8,000 blocks, 1.0x; T#3 1.365x).
  So the SD mixes harness, tune setting and simulator version with plain run-to-run variation. There is one run per
  (harness, round), so pure run-to-run variation is not measured.
- T#3: single a and multi a both selected the same policy (generated-token blocks first), so there are two distinct policies, not three.
- Each run's policy is the submission with the best score on its own tune replay. Held-out was not used to choose anything in this table.
- The latency-scored run is listed for reference and left out of n, mean and SD.
