# Online serving with a drift check, a deploy gate and memory: whole Chutes trace (simulator), 8.0x, 13,000 blocks

131 days of real chat traffic in 19 weekly windows; one arrival-rate multiplier throughout. Week 0 runs the default
(LRU, first come first served). At the end of each week the loop replays that week's slice (its busiest 3,000
consecutive requests before day 6) under the default and under the deployed policy, and then:
falls back to the default if the deployed policy is at least 1 pp of goodput below it or its p99 first-token
time is over 1.10x the default's; looks for a better policy if the deployed one leads the default by less than
1 pp while the default is under 90% goodput; otherwise keeps it without an agent run. Looking for a better policy:
first every policy deployed earlier is tried on the last 1,000 requests of the slice (memory); if none passes the
gate, the team (researcher, supervisor, ablator; eviction and scheduling; mean latency with the p99 limit; 30
minutes) tunes on the first 2,000 requests, starting from the deployed policy and the notes of the last run. The
gate, on the last 1,000 requests, which the tuner never saw: p99 at most 1.10x the default's, and goodput at least
0.5 pp higher than the current policy's or mean latency at least 2% lower with goodput not more than 0.5 pp lower.
All thresholds were fixed before the first run. Each week is scored on all of its requests, replayed on its own from
an empty cache. Mean ± sample SD over repeats; totals weighted by requests.

Weeks in the totals: 1 to 18 (18 weeks, 374,623 requests); n = 3 repeats of the loop.

| Arm | n | Agent runs | Goodput | Gain over default | Mean latency | Change | Weeks better than default by 1 pp or more | Weeks worse by 1 pp or more | Weeks with p99 first-token time over 1.10x the default's |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default throughout (LRU, first come first served) | 1 | 0 | 80.2% | | 89.9 s | | | | |
| Static: the loop's first deployed policy, kept | 3 | 2.3 ± 1.5 | 82.3 ± 1.5% | +2.0 ± 1.5 pp | 80.9 ± 12.3 s | -10 ± 14% | 5.3 ± 2.1 | 0.0 ± 0.0 | 0.3 ± 0.6 |
| Drift loop: check, gate, memory (team re-tunes on a trigger) | 3 | 6.7 ± 3.1 | 81.6 ± 1.0% | +1.4 ± 1.0 pp | 87.3 ± 1.3 s | -3 ± 1% | 5.0 ± 2.6 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Re-tuned every week by one agent, from the default, no gate | 3 | 18.0 ± 0.0 | 83.2 ± 0.3% | +3.0 ± 0.3 pp | 68.8 ± 13.8 s | -23 ± 15% | 6.7 ± 0.6 | 0.0 ± 0.0 | 2.0 ± 1.0 |

## By week: goodput gain over the default, pp (mean over repeats)

| | W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | W9 | W10 | W11 | W12 | W13 | W14 | W15 | W16 | W17 | W18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Requests | 29,874 | 43,223 | 39,548 | 49,049 | 28,454 | 28,558 | 20,749 | 19,180 | 20,797 | 21,417 | 13,751 | 17,766 | 12,075 | 12,885 | 9,470 | 3,812 | 1,642 | 2,373 |
| Default goodput, % | 73.3 | 42.2 | 79.5 | 90.6 | 71.0 | 81.3 | 81.5 | 89.0 | 92.2 | 89.7 | 93.9 | 95.3 | 93.2 | 91.2 | 90.6 | 93.4 | 90.7 | 94.4 |
| Static: the loop's first deployed policy, kept | +2.6 | +7.6 | +1.8 | +1.4 | +1.7 | +4.4 | +1.3 | +0.2 | +0.3 | +0.5 | -0.1 | +0.1 | -0.0 | +0.0 | +0.0 | +0.1 | +0.0 | -0.0 |
| Drift loop: check, gate, memory (team re-tunes on a trigger) | +2.6 | +3.6 | +1.6 | +1.3 | +1.5 | +3.1 | +1.4 | +0.0 | +0.2 | +0.4 | -0.1 | +0.1 | +0.0 | +0.1 | +0.1 | +0.0 | +0.0 | +0.0 |
| Re-tuned every week by one agent, from the default, no gate | +9.6 | +10.8 | +2.0 | +1.0 | +1.7 | +3.6 | +1.7 | +0.5 | +0.6 | +0.5 | +0.1 | +0.3 | +0.3 | +0.5 | +0.6 | +0.4 | +0.3 | +0.1 |

## By week: p99 first-token time against the default's (mean over repeats)

| | W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | W9 | W10 | W11 | W12 | W13 | W14 | W15 | W16 | W17 | W18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static: the loop's first deployed policy, kept | 0.98 | 1.22 | 0.75 | 0.33 | 0.43 | 0.52 | 0.43 | 0.75 | 0.93 | 0.49 | 1.00 | 0.98 | 1.01 | 0.99 | 1.00 | 1.00 | 0.99 | 1.00 |
| Drift loop: check, gate, memory (team re-tunes on a trigger) | 0.98 | 1.00 | 0.74 | 0.33 | 0.70 | 0.65 | 0.32 | 1.00 | 0.98 | 0.65 | 1.00 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |
| Re-tuned every week by one agent, from the default, no gate | 1.32 | 1.35 | 0.66 | 0.50 | 0.98 | 1.04 | 0.74 | 0.80 | 0.93 | 1.01 | 1.00 | 0.98 | 1.00 | 0.98 | 0.99 | 1.00 | 0.99 | 0.99 |

## What the loop did at the end of each week

"keep": no agent run. "tune: rejected": the team ran and its policy did not pass the gate, so the current policy stayed.

| Repeat | W0 | W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | W9 | W10 | W11 | W12 | W13 | W14 | W15 | W16 | W17 | Agent runs | Accepted | Reused from memory | Fall-backs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---:|---:|---:|---:|
| r1 | tune: rejected | tune: rejected | tune: rejected | tune: accepted | keep | FALL BACK, tune: rejected | reuse | FALL BACK, tune: rejected | tune: rejected | tune: rejected | tune: rejected | keep | keep | keep | keep | keep | keep | tune: rejected | 10 | 1 | 1 | 2 |
| r2 | tune: rejected | tune: accepted | keep | keep | keep | keep | keep | FALL BACK, tune: rejected | tune: rejected | reuse | tune: rejected | FALL BACK | keep | keep | keep | keep | keep | tune: rejected | 6 | 1 | 1 | 2 |
| r3 | tune: accepted | FALL BACK, tune: accepted | keep | keep | keep | keep | keep | FALL BACK, tune: rejected | reuse | keep | keep | keep | keep | keep | keep | keep | keep | tune: rejected | 4 | 2 | 1 | 2 |

## Every decision

| Repeat | Week | Default goodput on the slice | Deployed policy's lead | Decision | Gate part: default | Gate part: current | Gate part: candidate | Serves the next week |
|---|---:|---:|---:|---|---|---|---|---|
| r1 | 0 | 1.4% | +0.0 pp | re-tune, rejected | 2.0%, 1305.0 s, p99 2163.7 s | 2.0%, 1305.0 s, p99 2163.7 s | 7.5%, 901.3 s, p99 2879.8 s | default |
| r1 | 1 | 36.2% | +0.0 pp | re-tune, rejected | 42.6%, 87.5 s, p99 267.6 s | 42.6%, 87.5 s, p99 267.6 s | 56.6%, 60.6 s, p99 307.7 s | default |
| r1 | 2 | 2.7% | +0.0 pp | re-tune, rejected | 3.8%, 220.0 s, p99 375.4 s | 3.8%, 220.0 s, p99 375.4 s | 56.6%, 85.6 s, p99 610.1 s | default |
| r1 | 3 | 61.8% | +0.0 pp | re-tune, accepted | 44.6%, 3.7 s, p99 4.1 s | 44.6%, 3.7 s, p99 4.1 s | 52.7%, 3.5 s, p99 4.1 s | chw-drift-w3-r1 |
| r1 | 4 | 82.6% | +1.1 pp | keep |  |  |  | chw-drift-w3-r1 |
| r1 | 5 | 72.9% | +0.4 pp | fall back, re-tune, rejected (tail) | 85.1%, 11.1 s, p99 8.0 s | 85.1%, 11.1 s, p99 8.0 s | 85.2%, 11.0 s, p99 6.8 s | default |
| r1 | 6 | 75.3% | +0.0 pp | reuse | 73.6%, 12.7 s, p99 14.9 s | 73.6%, 12.7 s, p99 14.9 s | 74.7%, 12.8 s, p99 14.6 s | chw-drift-w3-r1 |
| r1 | 7 | 58.4% | +5.7 pp | fall back, re-tune, rejected (tail) | 90.0%, 9.6 s, p99 3.8 s | 90.0%, 9.6 s, p99 3.8 s | 90.2%, 9.5 s, p99 3.2 s | default |
| r1 | 8 | 83.7% | +0.0 pp | re-tune, rejected | 74.4%, 13.8 s, p99 27.9 s | 74.4%, 13.8 s, p99 27.9 s | 74.3%, 13.6 s, p99 27.3 s | default |
| r1 | 9 | 88.3% | +0.0 pp | re-tune, rejected | 86.6%, 9.5 s, p99 3.8 s | 86.6%, 9.5 s, p99 3.8 s | 86.9%, 9.5 s, p99 3.7 s | default |
| r1 | 10 | 77.8% | +0.0 pp | re-tune, rejected | 91.7%, 9.0 s, p99 2.7 s | 91.7%, 9.0 s, p99 2.7 s | 92.1%, 8.9 s, p99 2.7 s | default |
| r1 | 11 | 95.1% | +0.0 pp | keep |  |  |  | default |
| r1 | 12 | 94.1% | +0.0 pp | keep |  |  |  | default |
| r1 | 13 | 90.2% | +0.0 pp | keep |  |  |  | default |
| r1 | 14 | 91.5% | +0.0 pp | keep |  |  |  | default |
| r1 | 15 | 90.7% | +0.0 pp | keep |  |  |  | default |
| r1 | 16 | 94.7% | +0.0 pp | keep |  |  |  | default |
| r1 | 17 | 89.7% | +0.0 pp | re-tune, rejected | 95.6%, 9.6 s, p99 3.0 s | 95.6%, 9.6 s, p99 3.0 s | 95.8%, 9.6 s, p99 2.9 s | default |
| r2 | 0 | 1.4% | +0.0 pp | re-tune, rejected | 2.0%, 1305.0 s, p99 2163.7 s | 2.0%, 1305.0 s, p99 2163.7 s | 4.0%, 952.4 s, p99 3018.7 s | default |
| r2 | 1 | 36.2% | +0.0 pp | re-tune, accepted | 42.6%, 87.5 s, p99 267.6 s | 42.6%, 87.5 s, p99 267.6 s | 56.7%, 61.5 s, p99 271.9 s | chw-drift-w1-r2 |
| r2 | 2 | 2.7% | +8.8 pp | keep |  |  |  | chw-drift-w1-r2 |
| r2 | 3 | 61.8% | +8.2 pp | keep |  |  |  | chw-drift-w1-r2 |
| r2 | 4 | 82.6% | +2.7 pp | keep |  |  |  | chw-drift-w1-r2 |
| r2 | 5 | 72.9% | +4.9 pp | keep |  |  |  | chw-drift-w1-r2 |
| r2 | 6 | 75.3% | +2.6 pp | keep |  |  |  | chw-drift-w1-r2 |
| r2 | 7 | 58.4% | +6.2 pp | fall back, re-tune, rejected (tail) | 90.0%, 9.6 s, p99 3.8 s | 90.0%, 9.6 s, p99 3.8 s | 89.6%, 9.6 s, p99 3.5 s | default |
| r2 | 8 | 83.7% | +0.0 pp | re-tune, rejected | 74.4%, 13.8 s, p99 27.9 s | 74.4%, 13.8 s, p99 27.9 s | 74.5%, 13.7 s, p99 28.1 s | default |
| r2 | 9 | 88.3% | +0.0 pp | reuse | 86.6%, 9.5 s, p99 3.8 s | 86.6%, 9.5 s, p99 3.8 s | 87.1%, 9.5 s, p99 3.7 s | chw-drift-w1-r2 |
| r2 | 10 | 77.8% | +0.4 pp | re-tune, rejected | 91.7%, 9.0 s, p99 2.7 s | 92.5%, 8.9 s, p99 2.6 s | 92.1%, 8.9 s, p99 2.7 s | chw-drift-w1-r2 |
| r2 | 11 | 95.1% | -1.2 pp | fall back (goodput) |  |  |  | default |
| r2 | 12 | 94.1% | +0.0 pp | keep |  |  |  | default |
| r2 | 13 | 90.2% | +0.0 pp | keep |  |  |  | default |
| r2 | 14 | 91.5% | +0.0 pp | keep |  |  |  | default |
| r2 | 15 | 90.7% | +0.0 pp | keep |  |  |  | default |
| r2 | 16 | 94.7% | +0.0 pp | keep |  |  |  | default |
| r2 | 17 | 89.7% | +0.0 pp | re-tune, rejected | 95.6%, 9.6 s, p99 3.0 s | 95.6%, 9.6 s, p99 3.0 s | 95.6%, 9.6 s, p99 3.0 s | default |
| r3 | 0 | 1.4% | +0.0 pp | re-tune, accepted | 2.0%, 1305.0 s, p99 2163.7 s | 2.0%, 1305.0 s, p99 2163.7 s | 6.5%, 1041.9 s, p99 2342.9 s | chw-drift-w0-r3 |
| r3 | 1 | 36.2% | +21.9 pp | fall back, re-tune, accepted (tail) | 42.6%, 87.5 s, p99 267.6 s | 42.6%, 87.5 s, p99 267.6 s | 57.9%, 61.6 s, p99 289.4 s | chw-drift-w1-r3 |
| r3 | 2 | 2.7% | +2.7 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 3 | 61.8% | +2.6 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 4 | 82.6% | +1.6 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 5 | 72.9% | +2.9 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 6 | 75.3% | +1.7 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 7 | 58.4% | +1.5 pp | fall back, re-tune, rejected (tail) | 90.0%, 9.6 s, p99 3.8 s | 90.0%, 9.6 s, p99 3.8 s | 89.3%, 9.6 s, p99 3.5 s | default |
| r3 | 8 | 83.7% | +0.0 pp | reuse | 74.4%, 13.8 s, p99 27.9 s | 74.4%, 13.8 s, p99 27.9 s | 77.0%, 12.6 s, p99 30.6 s | chw-drift-w1-r3 |
| r3 | 9 | 88.3% | +1.8 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 10 | 77.8% | +1.8 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 11 | 95.1% | +0.0 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 12 | 94.1% | +0.2 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 13 | 90.2% | +0.0 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 14 | 91.5% | +0.4 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 15 | 90.7% | +0.3 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 16 | 94.7% | +0.1 pp | keep |  |  |  | chw-drift-w1-r3 |
| r3 | 17 | 89.7% | +0.1 pp | re-tune, rejected | 95.6%, 9.6 s, p99 3.0 s | 95.8%, 9.6 s, p99 2.9 s | 95.6%, 9.6 s, p99 3.0 s | chw-drift-w1-r3 |
