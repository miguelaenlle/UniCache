# Online serving with an hourly drift check: which settings, and does a one-hour team re-tune help? (simulator)

**Short answers (simulator, Chutes trace at 8.0x, best of the settings tried).**

1. *Check frequency and persistence:* check every server-hour on the last hour and confirm after three degraded checks
   in a row. One degraded check wastes two of three re-tunes on spikes that are already over; a check every four hours
   comes too late for almost everything. The p99 clause had to be dropped from the check (it fires exactly where the
   tuned policy is 25 to 52 pp ahead), and a floor on goodput (80%) added, to see the one long collapse (table A).
2. *Lookback:* 6 hours was the only lookback that produced a useful policy at the drift point tested (+13.3 ± 13.0 pp
   over the default on the following six hours, against +0.4 ± 0.4 pp for 1 hour and +1.4 ± 1.4 pp for 3 hours; n = 3).
3. *Does a one-hour team re-tune beat what was deployed, and a library switch?* Not at the overload drift point of
   table B: none of 12 team policies beat the deployed policy (56.1% goodput; the best team policy 52.2%), all 12 fail
   the gate, and the library switch was worse still (27.4%). In the closed loop on a different month (table C) the
   re-tuned policies passed the gate in 3 of 3 repeats and served, but the loop ended level with the library switch
   in goodput (82.1 ± 0.0% against 82.0 ± 0.1%; tuned once 81.1 ± 1.8%; default 80.0%) and gave up most of the
   tuned-once policy's mean-latency gain (2% below the default instead of 40%).
4. *Experience:* no measured effect at a first re-tune (+1.4 ± 1.4 pp with the pack, +1.9 ± 0.6 pp without, n = 3).

The hourly loop works mechanically (confirmation in three hours, an accepted policy one hour later, a gate that
would have rejected every table B candidate). It has not yet shown a gain over the simpler arms. The measurements
point at two causes: the re-tune optimises mean latency under a p99 limit while the check watches goodput, and the gate
looks at one hour.

## Setup

- **Trace and load:** the whole Chutes chat trace (131 days) at one arrival-rate multiplier, 8.0x, 13,000 KV blocks,
  timing model fitted to the GH200 (`models/gh200-qwen3-32b-fp8-v4.json`). One server-hour is 3,600 s of server time,
  which is eight trace-hours. Simulator only; no GPU run.
- **Periods:** D = trace weeks 1 to 4 (84 server-hours, 161,694 served requests): every setting below was chosen here.
  E = trace weeks 5 to 8 (84 server-hours, 96,941 served requests): table C is reported here. Week 0 is where the
  starting policies were tuned.
- **Default:** LRU eviction, first come first served. **Goodput:** share of requests with first token within 2 s and
  mean gap between tokens within 50 ms. Gains are percentage points (pp) over the default on the same hours.
- **Starting (tuned-once) policies:** w0-r1, w0-r2, w0-r3: three repeats of one agent tuning on the busiest 3,000
  requests of trace week 0 (`runs/online-agents/chw-retune-w0-r*`). n = 3 below means these three starting policies.
- **Library:** the default, the starting policy, a policy tuned on a 6-minute window of the same service (ch-r1), and
  the weekly single-agent policies w1-r1 to w4-r1, each from the hour it exists.
- **Hourly scores:** each policy is replayed continuously over the whole period on its own and scored per
  server-hour by request arrival (`scripts/online2/hourly.py`). The drift check reads these; they stand in for a
  shadow replay of the last hour of the log.
- **Drift check:** at the end of every I-th hour, on the last W hours: lead = deployed - default goodput; regret =
  best allowed library policy - deployed. Degraded if lead < 1 pp while the default is under 90%, or regret >= 1 pp,
  or (rule "floor") the deployed policy's goodput is under 80%. Drift is confirmed after K degraded checks in a row.
- **Team re-tune:** researcher, supervisor, ablator (`agent/run_glia.sh`), eviction and scheduling, mean latency with
  the p99 limit (p99 first-token time at most 1.10x the default's on the tuning traffic), 30 submissions and a hard
  60-minute cap stated in the task text. Hours after the drift point never enter a run folder.

## Table A. Drift check: how often, how many degraded checks, which window (period D, replays only)

**What the traffic looks like at 8.0x.** The default serves 88% or more of requests within the latency targets in most
hours. Overload comes in bursts: in 18 of the 84 hours of period D the default is under 80%, mostly one or two hours at
a time, plus one long collapse at hours 24 to 30 (default 9.8, 14.2, 40.8, 2.9, 0.0, 0.0, 0.0%; tuned-once w0-r2 48.5,
66.2, 74.2, 52.9, 36.8, 24.8, 35.1%). An hourly check therefore has to tell a one-hour spike, which is over before any
re-tune could serve, from a stretch that lasts.

**The rule.** Three rules were compared at one setting (A1). The hand-off's rule also called a policy degraded when its
p99 first-token time is over 1.10x the default's. On this trace that clause fires for w0-r2 in 14 of the 18 overload
hours of period D, exactly where the policy is 25 to 52 pp ahead of the default (it serves short requests first, so the
longest wait 1.2 to 3.6 times longer while the default serves 0 to 14% of requests). It was dropped from the drift
check; the tail limit stays where it constrains a choice: in the tuning objective, in which library policies may be
switched to, and in the gate. Lead and regret alone do not see the long collapse for a policy that still leads the
default by 30 pp, so a floor was added: deployed goodput under 80%. The floor was tried at 70, 80 and 90%; 80% is used.

**The grid (A2).** A team re-tune costs one hour, so a confirmation is useful only if the degraded stretch is still
going an hour later. Reading the rows:

- *One degraded check is not enough.* At an hourly check with K = 1 there are 10.7 confirmations per 84 hours and 7.3
  of them are too late: about two of every three team hours would be spent on a stretch that is already over.
- *Three in a row removes the spikes and keeps the long stretches.* Hourly check, K = 3, one-hour window: 3.3
  confirmations, 1.3 too late, none on a one- or two-hour spike, and 21.3 degraded hours still ahead (34% of all degraded
  hours, against 45% for K = 1). The confirmation comes three hours into a stretch, the new policy four hours in.
- *A check every two hours with K = 2* is close (1.7 confirmations, none too late, 19.0 hours ahead) at half the
  checks, one hour later. *A check every four hours* misses nearly everything (0 to 2.3 degraded hours ahead).
- *A two-hour window* averages the first bad hour with the good hour before it; it leaves 3 to 8 degraded hours ahead
  at a one- or two-hour check interval, a quarter of what the one-hour window leaves.
- The spread over the three starting policies is large because they differ: w0-r2 and w0-r3 are flagged in 26 to 27
  of 84 hours (mostly the floor), w0-r1 in 77 (in 64 of them some library policy is at least 1 pp better).

**Chosen before period E was opened:** rule "no lead, regret, or goodput under 80%", check every hour, three degraded
checks in a row, one-hour window. "Best" here means best of the 18 settings and three rules tried.

**Switching to a library policy alone does not pay on period D.** The last columns estimate a loop that only switches
to the best allowed library policy at each confirmation. At the chosen setting it ends at 77.0 ± 1.2%, 3.2 pp below
simply keeping the starting policy (2.3 pp below without the tail condition on switch targets); the best setting in the
grid is +0.2 pp. The target is picked on the last hour, and the regimes (calm hours: the default and mild policies are
best; overload: shortest-first policies are best) alternate faster than three hours. On period E the same estimate is
+0.8 pp at the chosen setting (A3), because there a later weekly policy (w4-r1) is better than the starting policy in
most hours. Table C replays this loop for real.

### A1. The three rules at an hourly check, three degraded checks, one-hour window

| Rule | Check every | Degraded checks to confirm | Window | Confirmed drifts | With no better library policy (a re-tune is the only move) | Hours from the start of the degraded stretch to confirmation | Confirmed too late (stretch over before a new policy could serve) | Of those, on a 1 to 2 hour load spike | Degraded hours still ahead when a new policy is ready | Share of all degraded hours | Library-switch loop: goodput | Its lead over the starting policy kept | The same loop without the tail condition on the switch | Checks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| design: no lead, regret or tail | 1 h | 3 | 1 h | 3.7 ± 1.2 | 1.0 ± 0.0 | 3 | 2.0 ± 0.0 | 0.0 ± 0.0 | 23.3 ± 32.6 | 37 ± 35% | 77.3 ± 0.7% | -2.9 pp | 78.0 ± 0.5% (-2.3 pp) | 84 |
| no lead or regret | 1 h | 3 | 1 h | 1.7 ± 2.9 | 0.0 ± 0.0 | 3 | 0.7 ± 1.2 | 0.0 ± 0.0 | 12.7 ± 21.9 | 19 ± 34% | 79.2 ± 2.6% | -1.1 pp | 79.7 ± 1.8% (-0.6 pp) | 84 |
| no lead, regret, or goodput under 70% | 1 h | 3 | 1 h | 3.0 ± 3.5 | 0.7 ± 0.6 | 3 | 1.0 ± 1.7 | 0.0 ± 0.0 | 17.7 ± 26.3 | 29 ± 31% | 78.0 ± 2.4% | -2.2 pp | 79.0 ± 1.3% (-1.3 pp) | 84 |
| no lead, regret, or goodput under 80% | 1 h | 3 | 1 h | 3.3 ± 2.3 | 0.7 ± 1.2 | 3 | 1.3 ± 0.6 | 0.0 ± 0.0 | 21.3 ± 30.0 | 34 ± 33% | 77.0 ± 1.2% | -3.2 pp | 78.0 ± 0.5% (-2.3 pp) | 84 |
| no lead, regret, or goodput under 90% | 1 h | 3 | 1 h | 3.3 ± 2.3 | 1.3 ± 0.6 | 3 | 1.3 ± 0.6 | 0.0 ± 0.0 | 22.0 ± 29.4 | 35 ± 32% | 79.1 ± 2.9% | -1.2 pp | 80.0 ± 1.3% (-0.3 pp) | 84 |

### A2. Grid for the rule "no lead, regret, or goodput under 80%"

Default over the period: 71.8%. Starting policies kept for the whole period: w0-r1 79.4%, w0-r2 80.5%, w0-r3 80.9%. Degraded stretches of the starting policy (hour by hour): w0-r1: 6 stretches, 78 hours, 6 of 3 hours or more; w0-r2: 13 stretches, 27 hours, 2 of 3 hours or more; w0-r3: 13 stretches, 27 hours, 2 of 3 hours or more.

| Check every | Degraded checks to confirm | Window | Confirmed drifts | With no better library policy (a re-tune is the only move) | Hours from the start of the degraded stretch to confirmation | Confirmed too late (stretch over before a new policy could serve) | Of those, on a 1 to 2 hour load spike | Degraded hours still ahead when a new policy is ready | Share of all degraded hours | Library-switch loop: goodput | Its lead over the starting policy kept | The same loop without the tail condition on the switch | Checks |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 h | 1 | 1 h | 10.7 ± 4.0 | 7.0 ± 5.2 | 1 | 7.3 ± 6.4 | 2.7 ± 2.3 | 26.7 ± 34.1 | 45 ± 34% | 79.3 ± 1.0% | -1.0 pp | 79.5 ± 0.6% (-0.8 pp) | 84 |
| 1 h | 1 | 2 h | 9.3 ± 2.9 | 6.0 ± 3.5 | 1 | 7.0 ± 5.2 | 1.3 ± 1.2 | 8.3 ± 4.0 | 20 ± 3% | 80.1 ± 0.9% | -0.2 pp | 80.3 ± 0.5% (+0.1 pp) | 84 |
| 1 h | 2 | 1 h | 6.7 ± 0.6 | 4.7 ± 2.3 | 2 | 4.7 ± 2.3 | 1.3 ± 1.2 | 23.3 ± 31.8 | 38 ± 34% | 79.3 ± 2.5% | -0.9 pp | 79.3 ± 2.5% (-0.9 pp) | 84 |
| 1 h | 2 | 2 h | 5.7 ± 0.6 | 4.3 ± 1.2 | 2 | 4.3 ± 1.2 | 0.0 ± 0.0 | 5.3 ± 0.6 | 15 ± 6% | 79.3 ± 2.3% | -0.9 pp | 80.4 ± 0.5% (+0.1 pp) | 84 |
| 1 h | 3 | 1 h | 3.3 ± 2.3 | 0.7 ± 1.2 | 3 | 1.3 ± 0.6 | 0.0 ± 0.0 | 21.3 ± 30.0 | 34 ± 33% | 77.0 ± 1.2% | -3.2 pp | 78.0 ± 0.5% (-2.3 pp) | 84 |
| 1 h | 3 | 2 h | 2.7 ± 1.2 | 1.7 ± 0.6 | 3 | 1.3 ± 0.6 | 0.0 ± 0.0 | 4.0 ± 0.0 | 12 ± 6% | 79.5 ± 2.3% | -0.8 pp | 80.3 ± 1.0% (+0.0 pp) | 84 |
| 2 h | 1 | 1 h | 8.3 ± 2.9 | 5.3 ± 2.9 | 2 | 6.7 ± 4.0 | 2.0 ± 1.7 | 22.3 ± 30.0 | 37 ± 31% | 80.0 ± 1.4% | -0.2 pp | 80.5 ± 0.6% (+0.2 pp) | 42 |
| 2 h | 1 | 2 h | 6.7 ± 2.3 | 4.7 ± 2.3 | 2 | 5.3 ± 2.9 | 0.7 ± 0.6 | 5.3 ± 0.6 | 15 ± 6% | 79.9 ± 1.3% | -0.3 pp | 80.3 ± 0.5% (+0.1 pp) | 42 |
| 2 h | 2 | 1 h | 1.7 ± 1.2 | 1.0 ± 0.0 | 4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 19.0 ± 27.7 | 29 ± 31% | 79.3 ± 2.4% | -0.9 pp | 79.9 ± 1.4% (-0.3 pp) | 42 |
| 2 h | 2 | 2 h | 3.3 ± 0.6 | 1.3 ± 1.2 | 2 | 2.0 ± 0.0 | 0.0 ± 0.0 | 2.7 ± 0.6 | 8 ± 5% | 79.3 ± 2.4% | -1.0 pp | 80.1 ± 1.0% (-0.2 pp) | 42 |
| 2 h | 3 | 1 h | 1.7 ± 1.2 | 1.3 ± 0.6 | 6 | 0.7 ± 1.2 | 0.0 ± 0.0 | 16.3 ± 26.6 | 23 ± 33% | 79.5 ± 2.1% | -0.8 pp | 79.6 ± 1.9% (-0.7 pp) | 42 |
| 2 h | 3 | 2 h | 2.0 ± 1.7 | 1.3 ± 0.6 | 6 | 1.0 ± 1.7 | 0.0 ± 0.0 | 17.7 ± 28.9 | 24 ± 36% | 79.3 ± 2.4% | -1.0 pp | 79.3 ± 2.4% (-1.0 pp) | 42 |
| 4 h | 1 | 1 h | 3.7 ± 2.3 | 2.7 ± 2.3 | 1 | 2.7 ± 2.3 | 1.3 ± 1.2 | 2.3 ± 1.2 | 8 ± 6% | 80.0 ± 1.3% | -0.2 pp | 80.0 ± 1.3% (-0.2 pp) | 21 |
| 4 h | 1 | 2 h | 4.0 ± 1.7 | 2.3 ± 1.2 | 2 | 3.0 ± 1.7 | 0.0 ± 0.0 | 2.3 ± 1.2 | 8 ± 6% | 79.9 ± 1.2% | -0.4 pp | 80.0 ± 1.1% (-0.3 pp) | 21 |
| 4 h | 2 | 1 h | 1.0 ± 0.0 | 0.0 ± 0.0 | 8 | 0.7 ± 0.6 | 0.0 ± 0.0 | 1.3 ± 2.3 | 2 ± 3% | 78.6 ± 3.6% | -1.6 pp | 78.8 ± 3.4% (-1.5 pp) | 21 |
| 4 h | 2 | 2 h | 1.7 ± 0.6 | 1.7 ± 0.6 | 2 | 1.7 ± 0.6 | 0.7 ± 0.6 | 0.0 ± 0.0 | 0 ± 0% | 79.1 ± 2.8% | -1.2 pp | 79.3 ± 2.4% (-1.0 pp) | 21 |
| 4 h | 3 | 1 h | 0.3 ± 0.6 | 0.0 ± 0.0 | 5 | 0.3 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0 ± 0% | 79.3 ± 2.5% | -1.0 pp | 79.3 ± 2.5% (-1.0 pp) | 21 |
| 4 h | 3 | 2 h | 0.3 ± 0.6 | 0.0 ± 0.0 | 2 | 0.3 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0 ± 0% | 78.3 ± 4.2% | -2.0 pp | 78.5 ± 3.8% (-1.8 pp) | 21 |

Columns: a confirmation is "too late" when the degraded stretch it belongs to is over before a re-tuned policy could
serve (the team needs the hour after the confirmation). "Degraded hours still ahead": hours of that stretch left from
then on, summed over confirmations; the share is of all degraded hours of the starting policy. Counts are with the
starting policy kept (the detector re-arms at the first check that is not degraded). The library-switch loop deploys
the best allowed library policy at each confirmation, estimated from the hourly scores. Mean ± sample SD over the
three starting policies.

### A3. The same grid on period E (not used to choose anything)

Default over the period: 80.0%. Starting policies kept for the whole period: w0-r1 79.1%, w0-r2 82.1%, w0-r3 82.2%. Degraded stretches of the starting policy (hour by hour): w0-r1: 2 stretches, 83 hours, 2 of 3 hours or more; w0-r2: 20 stretches, 46 hours, 6 of 3 hours or more; w0-r3: 20 stretches, 46 hours, 6 of 3 hours or more.

| Check every | Degraded checks to confirm | Window | Confirmed drifts | With no better library policy (a re-tune is the only move) | Hours from the start of the degraded stretch to confirmation | Confirmed too late (stretch over before a new policy could serve) | Of those, on a 1 to 2 hour load spike | Degraded hours still ahead when a new policy is ready | Share of all degraded hours | Library-switch loop: goodput | Its lead over the starting policy kept | The same loop without the tail condition on the switch | Checks |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 h | 1 | 1 h | 14.0 ± 10.4 | 2.0 ± 1.7 | 1 | 9.3 ± 8.1 | 1.3 ± 1.2 | 33.7 ± 39.3 | 48 ± 41% | 82.0 ± 0.0% | +0.9 pp | 82.0 ± 0.1% (+0.9 pp) | 84 |
| 1 h | 1 | 2 h | 10.7 ± 7.5 | 2.0 ± 1.7 | 1 | 6.7 ± 5.8 | 1.3 ± 1.2 | 30.0 ± 41.6 | 40 ± 47% | 82.3 ± 0.0% | +1.1 pp | 82.2 ± 0.1% (+1.1 pp) | 84 |
| 1 h | 2 | 1 h | 10.7 ± 7.5 | 2.0 ± 1.7 | 2 | 7.3 ± 6.4 | 0.7 ± 0.6 | 29.0 ± 41.6 | 38 ± 47% | 82.1 ± 0.0% | +0.9 pp | 82.0 ± 0.0% (+0.9 pp) | 84 |
| 1 h | 2 | 2 h | 9.3 ± 6.4 | 2.3 ± 2.1 | 2 | 8.0 ± 6.9 | 0.0 ± 0.0 | 26.0 ± 43.3 | 32 ± 52% | 82.2 ± 0.1% | +1.1 pp | 82.2 ± 0.1% (+1.1 pp) | 84 |
| 1 h | 3 | 1 h | 4.7 ± 2.3 | 1.3 ± 1.2 | 3 | 3.3 ± 2.9 | 0.0 ± 0.0 | 25.7 ± 42.7 | 32 ± 51% | 82.0 ± 0.1% | +0.8 pp | 81.9 ± 0.1% (+0.8 pp) | 84 |
| 1 h | 3 | 2 h | 6.7 ± 4.0 | 0.7 ± 0.6 | 3 | 5.3 ± 4.6 | 0.0 ± 0.0 | 26.7 ± 41.0 | 34 ± 48% | 81.9 ± 0.0% | +0.7 pp | 81.8 ± 0.0% (+0.7 pp) | 84 |
| 2 h | 1 | 1 h | 8.0 ± 5.2 | 0.0 ± 0.0 | 2 | 4.0 ± 3.5 | 0.0 ± 0.0 | 30.3 ± 40.4 | 41 ± 45% | 82.0 ± 0.0% | +0.8 pp | 82.0 ± 0.1% (+0.8 pp) | 42 |
| 2 h | 1 | 2 h | 6.3 ± 4.6 | 1.7 ± 1.5 | 2 | 4.0 ± 3.5 | 0.0 ± 0.0 | 12.7 ± 16.7 | 17 ± 18% | 81.9 ± 0.0% | +0.8 pp | 81.9 ± 0.1% (+0.8 pp) | 42 |
| 2 h | 2 | 1 h | 5.3 ± 2.9 | 1.3 ± 1.2 | 3 | 3.3 ± 2.9 | 0.0 ± 0.0 | 26.3 ± 40.4 | 34 ± 47% | 82.1 ± 0.1% | +1.0 pp | 82.0 ± 0.1% (+0.9 pp) | 42 |
| 2 h | 2 | 2 h | 4.3 ± 2.9 | 0.0 ± 0.0 | 4 | 4.0 ± 3.5 | 0.0 ± 0.0 | 10.0 ± 17.3 | 12 ± 21% | 82.0 ± 0.1% | +0.9 pp | 82.0 ± 0.1% (+0.8 pp) | 42 |
| 2 h | 3 | 1 h | 3.3 ± 1.2 | 0.7 ± 0.6 | 3 | 2.7 ± 2.3 | 0.0 ± 0.0 | 23.0 ± 39.8 | 28 ± 48% | 81.9 ± 0.1% | +0.8 pp | 81.9 ± 0.1% (+0.8 pp) | 42 |
| 2 h | 3 | 2 h | 3.0 ± 1.7 | 0.0 ± 0.0 | 1 | 2.0 ± 1.7 | 0.0 ± 0.0 | 11.3 ± 14.4 | 16 ± 16% | 81.7 ± 0.1% | +0.6 pp | 81.7 ± 0.1% (+0.6 pp) | 42 |
| 4 h | 1 | 1 h | 5.3 ± 2.9 | 0.7 ± 0.6 | 2 | 2.7 ± 2.3 | 0.0 ± 0.0 | 28.3 ± 38.7 | 38 ± 43% | 81.8 ± 0.1% | +0.6 pp | 81.8 ± 0.1% (+0.6 pp) | 21 |
| 4 h | 1 | 2 h | 3.0 ± 1.7 | 0.7 ± 0.6 | 2 | 2.7 ± 2.3 | 0.0 ± 0.0 | 10.0 ± 17.3 | 12 ± 21% | 81.9 ± 0.1% | +0.7 pp | 81.8 ± 0.2% (+0.7 pp) | 21 |
| 4 h | 2 | 1 h | 2.7 ± 0.6 | 0.0 ± 0.0 | 4 | 1.3 ± 1.2 | 0.0 ± 0.0 | 22.3 ± 37.0 | 28 ± 44% | 81.7 ± 0.4% | +0.6 pp | 81.7 ± 0.4% (+0.6 pp) | 21 |
| 4 h | 2 | 2 h | 1.7 ± 0.6 | 0.0 ± 0.0 | 2 | 0.7 ± 0.6 | 0.0 ± 0.0 | 9.3 ± 14.4 | 12 ± 17% | 81.7 ± 0.2% | +0.5 pp | 81.7 ± 0.2% (+0.5 pp) | 21 |
| 4 h | 3 | 1 h | 1.3 ± 0.6 | 0.0 ± 0.0 | 6 | 0.7 ± 0.6 | 0.0 ± 0.0 | 19.0 ± 32.9 | 23 ± 40% | 81.9 ± 0.7% | +0.7 pp | 81.9 ± 0.7% (+0.7 pp) | 21 |
| 4 h | 3 | 2 h | 1.7 ± 0.6 | 0.7 ± 0.6 | 1 | 1.3 ± 1.2 | 0.0 ± 0.0 | 7.3 ± 12.7 | 9 ± 15% | 81.8 ± 0.7% | +0.7 pp | 81.8 ± 0.7% (+0.7 pp) | 21 |

## Table B. Team re-tune at a confirmed drift point: lookback and experience (period D, hour 27)

**The drift point.** Period D, hour 27: the tuned-once policy w0-r2 was under 80% goodput in hours 24, 25 and 26
(48.5, 66.2, 74.2%; the default 9.8, 14.2, 40.8%), so the chosen rule confirms drift at the end of hour 26. Each team
starts from w0-r2 and tunes on the last 1, 3 or 6 hours. With the experience pack it also gets: why it was called (an
hour-by-hour table of traffic and goodput for the last 12 hours), the score of every library policy on its tuning
traffic, the library policies' code, and the notes of the runs that wrote them. The control gets none of that and
starts from the default. n = 3 identical repeats per row, 12 team runs, each with 30 submissions and a 60-minute cap
(they took 21 to 47 minutes). "Library switch" is w1-r1, the policy the frozen rule would deploy at hour 27 (it was
0.6 pp ahead of w0-r2 on hour 26). On its tuning traffic w0-r2 breaks the p99 limit (1,026 s against a limit of
372 s on the 3-hour window), so every team had to bring the tail inside the limit first.

**Result: no team run beat the policy that was already deployed, and none would pass the gate.** On the six hours
after the team's hour the deployed policy serves 56.1% within the targets. The twelve team policies serve 24.5 to
52.2%; the best one (6-hour lookback, repeat 1) is 3.9 pp behind. On the gate hour the best candidate is 52.4% against
53.6%, with mean latency 6% lower; that is outside the gate's 0.5 pp goodput allowance, so the loop would keep the
deployed policy in all twelve cases. The gate is what protects the server here.

**Why.** Every team reached its objective on its own window: mean latency 32 to 44% below the default's with the p99
inside the limit. The hours that followed were much heavier (default 24.7% goodput on hours 28 to 33, against 23 to
47% on the tuning windows, with three hours at 0.0%). Six of the twelve policies behave like the default there
(goodput 25.3 to 26.9%, mean latency 846 to 895 s against 876 s, p99 within 3% of the default's): the waiting-time
deadlines that kept the tail inside the limit on the tuning window make every request overdue under the heavier load,
and an all-overdue queue is first come first served. This reading comes from the scores and from the first run's
ledger (it replaced the starting policy's deadline with a 200 s age limit to meet the p99 limit); the other ledgers
were not read. The deployed policy keeps its lead only by breaking the p99 limit (p99 1.98x the default's).

**Lookback (question 2).** Longer is better at this point, and only the longest produced anything useful: 1 hour
+0.4 ± 0.4 pp over the default, 3 hours +1.4 ± 1.4 pp, 6 hours +13.3 ± 13.0 pp (+27.5, +10.6, +1.9). The 6-hour window
is the only one that contains traffic from before the collapse as well as the collapse. Its spread over identical
repeats is as large as its gain, so with n = 3 this is a direction, not a measured difference.

**Experience (question 4).** No measurable effect at this drift point: 3-hour lookback with the pack +1.4 ± 1.4 pp
over the default, without it +1.9 ± 0.6 pp; same tuning result (-44% mean latency on the window), same wall time.
The pack had nothing to offer that the traffic contradicted: its best-scoring library policy was the one already
deployed, and there were no earlier re-tunes on this server, so its "ideas already refuted" section was empty.

**Team re-tune against a library switch (question 3).** The library switch itself was the wrong move here: w1-r1
serves 27.4% on the held-out hours, 28.7 pp below the policy it would replace. The 6-hour team is +10.6 ± 13.0 pp
above that switch; the 1-hour and 3-hour teams are 0.8 to 2.3 pp below it. Neither a switch nor a re-tune beat
keeping the deployed policy.

**Guards.** No run read a file outside its workspace. Five runs have flagged reads: four are mistyped paths one
folder above the workspace that do not exist (`<run>/reports/NNN.json`, `<run>/NOTES.md`), one is the CLI's own
tool-output spill file.

**Scored on hours 28 to 33 (after the team's hour; never in a run folder)**: 14,983 requests. Default (LRU, first come first served): 24.7%, 876.3 s, p99 2172.7 s. Old deployed policy (w0-r2): 56.1%, 395.2 s, p99 4304.9 s. Library switch (w1-r1): 27.4%, 502.7 s, p99 4669.3 s.

| Lookback | Experience pack | n | Tuning requests | Tune: mean latency against default | Goodput gain over default | Over the old deployed policy | Over the library switch | Mean latency against default | Against the library switch | p99 first-token time against default's | Runs inside the p99 limit | Kept the default or failed the check | Team wall time, min |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 h | yes | 3 | 3,233 | -32 ± 2% | +0.4 ± 0.4 pp | -31.1 ± 0.4 pp | -2.3 ± 0.4 pp | -16 ± 32% | +46 ± 55% | 1.43 ± 0.70x | 2 of 3 | 0 | 24 ± 3 |
| 3 h | yes | 3 | 9,960 | -44 ± 1% | +1.4 ± 1.4 pp | -30.1 ± 1.4 pp | -1.4 ± 1.4 pp | -17 ± 24% | +45 ± 41% | 1.37 ± 0.68x | 2 of 3 | 0 | 34 ± 1 |
| 6 h | yes | 3 | 14,089 | -44 ± 1% | +13.3 ± 13.0 pp | -18.1 ± 13.0 pp | +10.6 ± 13.0 pp | -40 ± 21% | +4 ± 36% | 1.83 ± 0.77x | 1 of 3 | 0 | 40 ± 7 |
| 3 h | no (control) | 3 | 9,960 | -44 ± 3% | +1.9 ± 0.6 pp | -29.6 ± 0.6 pp | -0.8 ± 0.6 pp | -18 ± 25% | +44 ± 43% | 1.48 ± 0.88x | 2 of 3 | 0 | 34 ± 5 |

**Scored on hour 27 (the hour that passes while the team works)**: 5,259 requests. Default (LRU, first come first served): 9.9%, 536.9 s, p99 1151.2 s. Old deployed policy (w0-r2): 53.6%, 312.0 s, p99 3448.3 s. Library switch (w1-r1): 29.2%, 375.9 s, p99 2430.9 s.

| Lookback | Experience pack | n | Tuning requests | Tune: mean latency against default | Goodput gain over default | Over the old deployed policy | Over the library switch | Mean latency against default | Against the library switch | p99 first-token time against default's | Runs inside the p99 limit | Kept the default or failed the check | Team wall time, min |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 h | yes | 3 | 3,233 | -32 ± 2% | +4.4 ± 1.0 pp | -39.3 ± 1.0 pp | -14.8 ± 1.0 pp | -15 ± 21% | +22 ± 30% | 1.45 ± 0.78x | 2 of 3 | 0 | 24 ± 3 |
| 3 h | yes | 3 | 9,960 | -44 ± 1% | +10.3 ± 4.5 pp | -33.5 ± 4.5 pp | -9.0 ± 4.5 pp | -16 ± 14% | +21 ± 20% | 1.40 ± 0.74x | 2 of 3 | 0 | 34 ± 1 |
| 6 h | yes | 3 | 14,089 | -44 ± 1% | +27.2 ± 15.6 pp | -16.5 ± 15.6 pp | +7.9 ± 15.6 pp | -32 ± 12% | -3 ± 17% | 1.93 ± 0.89x | 1 of 3 | 0 | 40 ± 7 |
| 3 h | no (control) | 3 | 9,960 | -44 ± 3% | +11.2 ± 2.4 pp | -32.6 ± 2.4 pp | -8.1 ± 2.4 pp | -15 ± 14% | +22 ± 20% | 1.44 ± 0.80x | 2 of 3 | 0 | 34 ± 5 |

Per run (held-out goodput gain over default, pp; submissions used; selected submission; policy lines):

- lookback 1 h, with experience: r1 +0.6 (30 submissions, selected 30, 92 lines); r2 -0.1 (30 submissions, selected 30, 80 lines); r3 +0.6 (30 submissions, selected 30, 109 lines)
- lookback 3 h, with experience: r1 +2.0 (28 submissions, selected 28, 88 lines); r2 +2.2 (29 submissions, selected 29, 80 lines); r3 -0.2 (30 submissions, selected 30, 140 lines)
- lookback 6 h, with experience: r1 +27.5 (30 submissions, selected 30, 78 lines); r2 +10.6 (29 submissions, selected 30, 84 lines); r3 +1.9 (29 submissions, selected 29, 91 lines)
- lookback 3 h, without experience: r1 +1.2 (28 submissions, selected 29, 79 lines); r2 +2.2 (29 submissions, selected 29, 46 lines); r3 +2.2 (24 submissions, selected 16, 71 lines)

## Table C. Closed loop on period E

Period E was not used to choose anything. Settings from period D: hourly check, three degraded checks, one-hour
window, rule with the 80% floor, lookback 6 hours (or all hours so far, if fewer), experience pack on, gate on the hour
that passes while the team works. Every arm is one continuous replay of the 84 hours; n = 3 is the three starting
policies. Team runs: one per repeat (27, 32 and 41 minutes of the 60-minute cap).

**What happened.** In each repeat the check confirmed drift within the first six hours (r1 at hour 3, r2 and r3 at
hour 6), the team produced a policy inside the hour, and all three passed the gate (r1: 87.5% on the gate hour against
85.3% for the current policy and 86.0% for the default; r2 and r3: 90.2 and 90.3% against 89.7% and 89.5%). They
served from the next hour. So the loop does what was asked for: a sustained degradation is confirmed in three hours and
an accepted policy is serving one hour later.

**What it bought.** In goodput, nothing beyond the library switch: full loop 82.1 ± 0.0%, library switch only
82.0 ± 0.1%, tuned once 81.1 ± 1.8%, default 80.0%. Both loops remove the weak starting policy's deficit (w0-r1 79.1%
becomes 81.9% and 82.0%) and leave the two good ones where they were (82.1 and 82.2%). In mean latency the full loop is
worse: the tuned-once policies are 40% below the default (13.3 to 13.8 s against 22.5 s), the full loop is 2% below
(21.9 to 22.1 s). The re-tuned policies were tuned and gated on calm hours (default 86 to 90% goodput), where every
policy has nearly the same latency, and they replaced a policy whose latency gain comes from the overloaded hours.
A gate on one hour cannot see that. Kept alone for the whole period, the three re-tuned policies serve 82.7, 82.3 and
82.3% with the default's mean latency.

**Not run.** The second re-tune of each repeat did not start: the loop passed the name of the newly accepted policy
to the setup script, which did not know it (a bug in `scripts/online2/loop.py` and `lib.py`, not fixed; r1 and r2 each
reached a second confirmation, at hours 38 and 61, and fell back to the library switch there). The loop without the
experience pack was not run, to stay inside the usage budget.

| Arm | n | Goodput over the period | Lead over default | Lead over tuned once | Mean latency against default | Hours at least 1 pp below default | Hours with p99 first-token time over 1.10x default's | Policy swaps | Team re-tunes | Accepted by the gate | Team hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default throughout (LRU, first come first served) | 1 | 80.0% | | | | | | 0 | 0 | | 0 |
| Tuned once (the week-0 policy, kept) | 3 | 81.1 ± 1.8% | +1.2 ± 1.8 pp |  | -40 ± 1% | 22.3 ± 38.7 | 14.3 ± 17.9 | 0.0 ± 0.0 | 0.0 ± 0.0 |  | 0 |
| Library switch only (hourly check, best library policy, no agent) | 3 | 82.0 ± 0.1% | +2.0 ± 0.1 pp | +0.9 ± 1.6 pp | -28 ± 22% | 2.3 ± 1.5 | 4.3 ± 1.5 | 5.0 ± 1.0 | 0.0 ± 0.0 |  | 0 |
| Full loop (hourly check, switch, team re-tune with experience, gate) | 3 | 82.1 ± 0.0% | +2.1 ± 0.0 pp | +1.0 ± 1.7 pp | -2 ± 0% | 1.0 ± 1.0 | 3.0 ± 1.0 | 3.0 ± 2.6 | 1.0 ± 0.0 | 1.0 ± 0.0 | 0.6 ± 0.1 |

## Recommended settings, and what this does not cover

**Recommended settings (best of the grid tried, chosen on period D).**

| Setting | Value | Evidence |
|---|---|---|
| Drift-check interval | every server-hour | A2: a 4-hour check leaves 0 to 2 degraded hours to act on; a 2-hour check with two degraded checks is nearly as good at half the cost |
| Degraded checks to confirm | 3 in a row | A2: with 1, two of three confirmations are too late for a one-hour re-tune; with 3, none is on a one- or two-hour spike |
| Window per check | the last hour | A2: a 2-hour window leaves a quarter of the degraded hours ahead |
| Rule | lead under 1 pp (default under 90%), or a library policy 1 pp better, or goodput under 80%; no p99 clause | A1 |
| Lookback for the re-tune | 6 hours | B: +13.3 ± 13.0 pp over the default against +0.4 and +1.4 pp for 1 and 3 hours; n = 3, large spread |
| Experience pack | no measured effect (keep it: it costs no submissions) | B: +1.4 ± 1.4 pp with, +1.9 ± 0.6 pp without |
| Team re-tune against a library switch | neither beat keeping the deployed policy at the drift point tested; the gate rejected all 12 team policies | B |

**What this means for the design.** The check that worked for finding sustained trouble (goodput under a floor for
three hours) finds overload, and overload is not the same as a policy that can be improved: at the one drift point
tested the deployed policy was already the best available (28.7 pp above the library switch, 3.9 pp above the best team policy). Two changes follow from the measurements; neither was
tried here. First, re-tune toward the metric the check uses: the teams optimised mean latency under a p99 limit set
against the default, and under overload that limit pulls a policy back to first come first served, which is what
lost the goodput. A re-tune started by a goodput floor should optimise goodput, with the tail limit set against the
deployed policy. Second, switch to a library policy only when it is at least 1 pp better (the frozen rule switched
on any lead, and at hour 27 that meant a 0.6 pp lead on one hour and a 28.7 pp loss on the next six).

**What this does not cover.**

- One trace (Chutes) at one arrival-rate multiplier (8.0x), in the simulator only. FreeInference has 8 hours on disk,
  too short for an hourly loop; no other trace was downloaded and nothing was synthesised.
- Table B is one drift point (period D, hour 27, a collapse that got worse after the confirmation). A drift point
  where traffic stays as it was during the lookback could give the opposite answer on questions 2 to 4.
- n = 3 per row. In table A, n is three starting policies that differ (one is weak), so the spread is large.
- Hourly scores come from replaying each policy continuously over the whole period on its own, not from a shadow
  replay of the last hour from the live cache state. The loop's reported result is a true continuous replay with swaps.
- The 60-minute cap is wall-clock on a shared laptop with four team runs at once; every run finished its 30
  submissions in 21 to 47 minutes, so the cap did not bind.
- Table C has one team re-tune per repeat; the second did not start (a bug in the loop script, see table C), and the
  loop without the experience pack was not run. The gate scores one hour; a gate over the last day, including its worst
  hours, was not tried.
- The experience pack was tested once, at a first re-tune with no earlier re-tunes to learn from.
- Settings were chosen on period D and the loop reported on period E, but both are the same service a month apart.

## Files

- Scripts: `scripts/online2/` (`hourly.py`, `detect.py`, `tune_setup.py`, `score_tune.py`, `loop.py`, `table_b.py`, `table_c.py`, `report.py`).
- Hourly scores: `runs/online2/cont/<period>/<policy>/hours.json`. Team runs: `runs/online2/agents/`. Loop logs: `runs/online2/loop/`.
- Rebuild this file: `cd scripts/online2 && ../../aisim/python/aisim/.venv/bin/python report.py`.
