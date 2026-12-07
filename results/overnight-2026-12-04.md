# Overnight log, 3 to 4 December 2026

Question for the night: does a policy that beats LRU in the tuned simulator also beat
LRU on the GH200, by about the predicted amount? If not, which part fails (trace
headroom, load selection, simulator, agent), and can it be patched?

Setup for every GPU number: vLLM 0.33.0, Qwen3-32B-FP8, one GH200, 32 sequences,
8,192 tokens per pass, block 16. Policies are compared inside one job on one node,
LRU first and last; the gap between the two LRU runs is the noise. Simulator: AISim
0.14.0 with our eviction hook, timing model v4. Goodput = share of requests with first
token within 2 s and mean gap between tokens within 50 ms. Mean latency = send to last
token. Tables: `results/stage3.md` (simulator against GPU), `results/gain-sweep.md`
(simulator only), predictions written before each job in `results/stage3-predictions.json`.

## Summary (as of 09:15; every queued GPU job has run)

**Answer.** Yes: a policy that beats LRU in the tuned simulator beats LRU on the GH200, by close to the
predicted amount, once two bugs found tonight are fixed. Twelve policy-against-LRU comparisons on the GPU measure
the simulator, on three traces: eight on T#2 (three of them LFU, the rest agent policies), one on T#3 and
three on T#1 (the agent and task_aware on the held-out window, the agent on the tune window). `results/transfer-summary.md`:

| Metric | Mean error of the simulator's predicted gain | Same sign as the GPU | GPU noise (LRU against LRU, same job) |
|---|---:|---:|---:|
| Goodput, simulator at the nominal rate | 2.2 pp | 12 of 12 | 0.9 to 2.3 pp |
| Goodput, simulator rate matched to the job's LRU run | 1.8 pp | 12 of 12 | |
| Hit ratio | 0.5 pp | 12 of 12 | 0.0 to 0.7 pp |
| Mean latency | 3.2 points | 12 of 12 | 0.5 to 9.4 points |

**Agent gain over LRU, simulator against GPU, one row per trace** (all on the fixed hook):

| Trace and window | Cache, rate | Agent | Goodput gain sim | GPU | Hit ratio gain sim | GPU | Section |
|---|---|---|---:|---:|---:|---:|---|
| T#2 held-out | 8,000 blocks, 1.0x | multi, round a | +20.3 pp | +19.5 pp | +11.9 pp | +11.7 pp | 13 |
| T#2 held-out | 8,000 blocks, 1.0x | single, round b | +18.5 pp | +19.6 pp | +12.5 pp | +12.6 pp | 13 |
| T#2 tune | 8,000 blocks, 0.9x | multi, round a | +8.2 pp (+14.0 matched) | +13.1 pp | +10.8 pp | +12.0 pp | 17 |
| T#1 held-out | 13,000 blocks, 0.6x | single, round b | +13.8 pp | +15.1 pp | +7.0 pp | +6.7 pp | 20 |
| T#1 tune | 13,000 blocks, 0.5x | single, round b | +23.9 pp | +24.0 pp | +9.6 pp | +9.3 pp | 22 |
| T#3 tune | 13,000 blocks, 1.365x | single, round a | +5.1 pp | +6.5 pp | +4.8 pp | +4.9 pp | 15 |

**Headroom and every policy's goodput, simulator, whole replay** (`results/policy-table.md`; latency and hit
ratio in `results/policy-table-latency.md` and `results/policy-table-hit.md`). One column per configuration
that ran on the GPU, plus T#3 held-out. OPT evicts by recorded future use; it maximizes hits, not goodput.
The GPU numbers above are on shorter cuts of T#1, so their levels differ from these.

| Policy | T#2 held-out, 8,000 blocks, 1.0x | T#2 tune, 8,000 blocks, 0.9x | T#1 held-out, 13,000 blocks, 0.6x | T#1 tune, 13,000 blocks, 0.5x | T#3 held-out, 13,000 blocks, 1.365x | T#3 tune, 13,000 blocks, 1.365x |
|---|---:|---:|---:|---:|---:|---:|
| LRU | 61.7% | 90.0% | 55.1% | 54.3% | 33.9% | 63.7% |
| FIFO | 57.3% | 76.1% | 44.1% | 44.4% | 32.8% | 59.3% |
| LeCaR | 67.5% | 91.8% | 56.6% | 52.6% | 34.2% | 63.7% |
| LFU | 73.2% | 95.9% | 44.2% | 45.3% | 34.5% | 63.6% |
| Output first | 69.2% | 92.0% | 57.5% | 57.1% | 37.0% | 68.7% |
| Task-aware (uses task labels) | 72.3% | 95.5% | 59.6% | 57.9% | 37.2% | 69.6% |
| Agent single, round a | 76.4% | 96.2% | 64.8% | 64.7% | 37.0% | 68.7% |
| Agent multi, round a | 79.3% | 97.1% | 58.6% | 62.9% | 37.0% | 68.7% |
| Agent single, round b | 77.8% | 96.6% | 65.2% | 68.2% | 35.6% | 70.0% |
| Agent multi, round b | 77.3% | 96.7% | 61.7% | 64.1% | — | — |
| OPT (offline, maximizes hits) | 89.7% | 98.2% | 92.4% | 94.2% | 49.0% | 74.5% |
| **Headroom: OPT − LRU** | +28.0 pp | +8.2 pp | +37.3 pp | +39.9 pp | +15.1 pp | +10.8 pp |
| Best hand-written − LRU | +11.5 pp (LFU) | +5.9 pp (LFU) | +4.4 pp (Task-aware) | +3.5 pp (Task-aware) | +3.3 pp (Task-aware) | +5.9 pp (Task-aware) |
| Best agent − LRU | +17.6 pp | +7.0 pp | +10.1 pp | +13.9 pp | +3.1 pp | +6.3 pp |
| **Best agent − best hand-written** | **+6.1 pp** | **+1.2 pp** | **+5.6 pp** | **+10.4 pp** | **-0.2 pp** | **+0.3 pp** |
| Best agent − best hand-written that uses no task labels | +6.1 pp (LFU) | +1.2 pp (LFU) | +7.7 pp (Output first) | +11.1 pp (Output first) | +0.0 pp (Output first) | +1.3 pp (Output first) |
| Best policy that is not OPT | Agent multi, round a | Agent multi, round a | Agent single, round b | Agent single, round b | Task-aware | Agent single, round b |
| Share of headroom, best hand-written | 41% | 72% | 12% | 9% | 22% | 55% |
| Share of headroom, best agent | 63% | 86% | 27% | 35% | 20% | 58% |

- Headroom is large on T#1 (+37 to +40 pp) and on T#2 held-out (+28 pp), small on T#2 tune at 0.9x (+8 pp)
  and on T#3 (+11 to +15 pp).
- Agents capture 27 to 35% of it on T#1 and 63 to 86% on T#2; the best hand-written policy 9 to 12% and 41 to 72%.
- On T#3 agents and hand-written policies tie at about a fifth to a half of the headroom.
- FIFO is worse than LRU everywhere. LFU is the best hand-written policy on T#2 and the worst on T#1
  (−9 to −11 pp against LRU).

**Against the best hand-written policy** (goodput lead of the agent over it):

| Trace and window | Best hand-written | How compared | Agent lead, sim | GPU | Section |
|---|---|---|---:|---:|---|
| T#2 held-out, 8,000 blocks | LFU | Separate jobs and nodes, each over its own LRU run (LFU +10.5 pp, agents +19.5 and +19.6 pp on the GPU) | +5 to +7 pp | +9 pp | 14 |
| T#1 held-out, 13,000 blocks | task_aware | Same job, same node, no LRU run (77.4% against 81.1% on the GPU) | +7.1 pp (+4.7 rate-matched) | +3.7 pp | 24 |

The agent beats the best hand-written policy on the GPU on both traces. On T#1 the simulator overstates the
lead by 3.4 pp at the nominal rate and by 1.0 pp with its rate matched to the node. The T#2 lead is across
nodes, so its size is less certain than the T#1 one; on T#1 the two cross-node estimates were +2.6 and +5.5 pp
(section 21).

**What failed, by component, and what was done.**

| Component | What was wrong | Status |
|---|---|---|
| Simulator (trace handling) | Ran one 32,000-token request per train window that vLLM rejects; goodput 10 points low on T#2 tune | Fixed (section 2). Every earlier train-window simulator number is stale |
| GPU hook | Passed vLLM's reused block ids to policies; one agent policy lost 14 points of hit ratio on the GPU | Fixed, confirmed on the GPU: 61.4% → 75.4%, simulator 75.4% (sections 9, 12) |
| Simulator (timing) | Passes that carry prefill are mis-timed, by an amount that depends on the trace (7% slow on T#2 and T#3, fast on T#1). LRU goodput level is off by 5 points on average, 17 on T#3 at its knee | Not fixed. One correction was built and tested; it fit the 12 earlier jobs and failed on the unseen T#1 job, so it was rejected (sections 16, 19, 20). Gains transfer anyway; each job's table also gives gains with the simulator's rate matched to the job's own LRU run |
| Trace / headroom | Goodput gains exist only within about 10% of the knee load; at 13,000 blocks on T#2 and T#3 known policies gain 0 to 9 points | Moved T#2 to 8,000 blocks, where gains are 10 to 20 points over a band of loads (section 4) |
| Selection | Picking by tune goodput works on T#2 and T#1, fails on T#3 (pick is below the median on held-out) | Not fixed. Hit ratio or three-load scoring do not fix it across runs (section 11) |
| Agent | Round-b agents on the fixed simulator: T#2 +16 held-out (hand-written +11.5, OPT +28); T#1 +10 at its knee (hand-written +4.4, OPT +37); T#3 no better than hand-written | No change made to the agent harness |
| GPU step log | Lost the last 20 to 90 s of passes of every run (write buffer, server killed). Request-level results are complete and unaffected; hook counters and per-pass timing checks miss the tail | Fixed for later jobs (section 23) |
| GPU queue | Jobs over about 30 minutes stopped starting | Jobs cut to two runs of 22 to 24 minutes; this drops the second LRU run that measured noise, and T#1 replays only its first 510 to 550 s |

**Limits.** One agent run per configuration (no repeats). Eight of twelve comparisons are on T#2. The two-run
jobs have no noise row of their own; noise comes from the three earlier jobs with two LRU runs. Hand-written
baseline on T#2 ran in a separate job from the agents, on another node. T#1 on the GPU covers the first 44% of
its requests (about 5,000 of 11,188). Nothing is committed.

## 1. First paired job (3722045, node gh015): T#2 tune window, 1.075x, 13,000 blocks

Gain over the mean of the two LRU runs. "Sim as predicted" is the simulator as it was
when the prediction was written; "sim fixed" is after the fix in section 2.

| Policy | Metric | Sim as predicted | Sim fixed | GPU | Noise on GPU |
|---|---|---:|---:|---:|---:|
| Agent (single, round a) | Goodput | +5.4 pp | +1.9 pp | +3.2 pp | 1.8 pp |
| | Hit ratio | +4.4 pp | +4.0 pp | +3.8 pp | 0.0 pp |
| | Mean latency | −12.5% | −10.7% | −13.2% | 4.7% |
| LFU | Goodput | +4.9 pp | +0.5 pp | +1.6 pp | 1.8 pp |
| | Hit ratio | −2.5 pp | −0.8 pp | −1.3 pp | 0.0 pp |
| | Mean latency | −9.4% | −5.7% | −9.5% | 4.7% |

Levels with the fixed simulator (sim / GPU): LRU 62.1% / 63.5% and 61.8%; agent
64.0% / 65.9%; LFU 62.6% / 64.3%. Hit ratio within 0.4 pp on all four runs.

Reading: hit ratio and mean latency gains transfer. The goodput gain at this load is
small on both sides and inside the noise. No preemptions; policy CPU 1.9 s per run.

## 2. Simulator bug found and fixed (00:05)

Each train window (T#1, T#2, T#3) opens with one request that asks for 46,069 output
tokens from a 407-token prompt. vLLM rejects it: over the 32,768-token context. AISim
clamped it and ran a 32,361-token decode for the whole replay, which held one of the
32 sequence slots and up to 2,048 KV blocks. The held-out windows do not contain it.

- Found by counting failed requests in the GPU log, not by fitting goodput.
- Fix: `scripts/run_replay.py` drops requests whose prompt plus output exceed the
  context limit, and reports the count as `rejected_over_context`. Every simulator
  entry point goes through that script (sweeps, agent submissions, the stage-3 table).
- Effect on T#2 LRU at 1.075x: 51.6% before, 62.1% after, GPU 63.5% and 61.8%.

What this invalidates: every simulator number on a train window written before the
fix. That covers the loads chosen at "LRU about 50%", the headroom tables, the round-a
agents' tune scores, and the predictions written at 22:04 and 22:30. Held-out numbers
are unaffected. The old stage-3 table is kept as `results/stage3-before-reject-fix.md`.

The timing model was fitted to pass times, which do not involve the trace, so the fit
stands. Its end-to-end check did use these windows. Rechecked on the fixed simulator
(LRU, goodput over requests completed on both sides):

| Window | Load | Job, node | GPU | Sim v3 | Sim v4 | Sim v5 |
|---|---:|---|---:|---:|---:|---:|
| T#2 tune | 1x | 3721000, gh018 | 69.7% | 64.1% | 76.4% | 72.1% |
| T#2 tune | 1x | 3721830, gh065 | 78.6% | 64.2% | 76.5% | 72.3% |
| T#2 tune | 1.075x | 3721934, gh065 | 61.4% | 37.5% | 62.0% | 56.0% |
| T#2 tune | 1.075x | 3722045-1, gh015 | 63.5% | 37.6% | 62.1% | 56.1% |
| T#2 tune | 1.075x | 3722045-4, gh015 | 62.2% | 38.3% | 62.5% | 56.5% |
| T#3 tune | 1x | 3721104, gh010 | 94.5% | 94.5% | 98.4% | 97.4% |
| T#3 tune | 1.25x | 3721582, gh015 | 77.5% | 68.0% | 81.5% | 80.4% |

v4 stays the model. It is within 2 pp on T#2 on two of three nodes and about 4 pp high
on T#3. Open: passes with requests waiting are predicted 2 to 5% too fast on several
runs (`scripts/pass_bias.py`), which would explain a simulator that is slightly
optimistic under load.

## 3. Consequences for the plan (decided 00:10)

- GPU queue reordered: T#2 held-out at 8,000 blocks goes next (unaffected by the bug,
  largest predicted gain), then T#3, then T#1 at 0.5x instead of 0.45x.
- Round-b agents started on the fixed simulator: T#2 at 8,000 blocks and 1.0x (single
  and planner-coder-reviewer) and T#1 at 13,000 blocks and 0.5x (single).
- Headroom recomputed on the fixed simulator: `results/gain-sweep.md`.

## 4. Headroom on the fixed simulator (00:20)

Full table: `results/gain-sweep.md`. Goodput points over LRU at the load where the gap is widest:

| Trace, window, cache | Load | LRU goodput | Best hand-written | Best round-a agent | OPT |
|---|---:|---:|---:|---:|---:|
| T#1 tune, 13,000 blocks | 0.5x | 54.3% | +3.5 | +10.4 | +39.9 |
| T#1 held-out, 13,000 blocks | 0.6x | 55.1% | +4.4 | +9.7 | +37.3 |
| T#2 tune, 13,000 blocks | 1.0x | 78.1% | +9.1 | +8.6 | +16.4 |
| T#2 held-out, 13,000 blocks | 1.0x | 77.1% | +3.2 | +3.3 | +13.6 |
| T#2 tune, 8,000 blocks | 1.0x | 69.0% | +8.1 | +12.7 | +20.6 |
| T#2 held-out, 8,000 blocks | 1.0x | 61.7% | +11.5 | +17.6 | +28.0 |
| T#3 tune, 13,000 blocks | 1.365x | 63.7% | +5.9 | +5.0 | +10.8 |
| T#3 held-out, 13,000 blocks | 1.365x | 33.9% | +3.3 | +3.1 | +15.1 |

- T#2 at 8,000 blocks is the only configuration where known policies and agents beat LRU by 10 points
  or more over a band of loads (0.9x to 1.075x) on both windows.
- T#1 has the largest ceiling (OPT +40) and the least of it captured.
- T#3: agents tie the hand-written output-first policy at every load.
- Hit-ratio and mean-latency gains are nearly flat across load; the goodput gain exists only near the knee.

## 5. Round-b agents on the fixed simulator (simulator only so far)

Same harness as round a: 30 submissions, 60 minutes, goodput on the tune window as the score, held-out
scored once at the end. Both single agents stopped by themselves after about 8 minutes.

| Run | Config | Submissions | Tune: LRU → agent | Held-out: LRU → agent | Held-out, best hand-written | Held-out, OPT |
|---|---|---:|---:|---:|---:|---:|
| t2-single-b | T#2, 8,000 blocks, 1.0x | 24 | 69.0% → 82.0% (+13.0) | 61.7% → 77.8% (+16.1) | +11.5 (LFU) | +28.0 |
| t1-single-b | T#1, 13,000 blocks, 0.5x | 25 | 54.3% → 68.2% (+13.9) | 81.8% → 86.0% (+4.2) | +1.3 | +16.2 |

Round-a agents at the same configurations, for comparison: T#2 held-out +14.7 (single) and +17.6 (multi);
T#1 tune +10.4 and held-out +2.2 (single).

Guard check: no file access outside the workspace. t1-single-b tried one shell command that listed parent
folders (`ls ../`, `ls ../../`); the CLI denied it. The held-out trace copy is written only after the agent stops.

Still running at 00:25: t2-multi-b, t1-multi-b, t3-single-b.

## 6. Second paired job (3722403, node gh152): T#2 tune window, 0.9x, 8,000 blocks

The first test of a large predicted gain. No preemptions in any run.

Levels (simulator / GPU):

| Run | Goodput | Hit ratio |
|---|---:|---:|
| LRU, first | 89.2% / 80.0% | 65.3% / 64.2% |
| Agent (multi, round a) | 96.9% / 92.8% | 74.1% / 60.0% |
| LFU | 95.6% / 90.8% | 60.4% / 58.1% |
| LRU, last | 89.2% / 77.7% | 65.3% / 64.2% |

Gain over the mean of the two LRU runs:

| Policy | Metric | Sim at nominal rate | Sim at matched rate (+3%) | GPU | Noise on GPU |
|---|---|---:|---:|---:|---:|
| Agent | Goodput | +7.6 pp | +17.9 pp | +13.9 pp | 2.3 pp |
| | Hit ratio | +8.8 pp | +9.9 pp | −4.2 pp | 0.1 pp |
| | Mean latency | −17.7% | −27.5% | −19.7% | 0.5% |
| LFU | Goodput | +6.4 pp | +15.2 pp | +12.0 pp | 2.3 pp |
| | Hit ratio | −4.9 pp | −5.4 pp | −6.1 pp | 0.1 pp |
| | Mean latency | −11.7% | −21.1% | −18.1% | 0.5% |

"Matched rate": this node was slower under load than the timing model, so its LRU run sat lower on the
goodput curve than the simulator's. The stage-3 table now also reports gains with the simulator's arrival
rate moved until its LRU goodput equals the job's own (here +3%); only LRU is used to pick the rate.

Reading:

- A large gain over LRU does appear on hardware: +13.9 and +12.0 goodput points, five to six times the noise,
  and mean latency down 18 to 20%. The order agent > LFU > LRU is the simulator's.
- Size: the simulator at the nominal rate predicts half of it; at the matched rate it predicts about a quarter
  too much. Both errors come from where on the load curve the run sits, which the paired design cannot fix.
- **One thing fails: the agent policy's hit ratio.** The simulator says +8.8 points over LRU; the GPU says −4.2.
  LRU and LFU match (within 1.1 and 2.3 points), so this is specific to the agent's policy. Its own counters
  show one rule misfiring on the GPU: "when a session starts a new request, demote its blocks the new prompt
  did not reuse" fired on 45,361 blocks on the GPU against 2,006 in the simulator, and 30,339 of those were
  recomputed afterwards. So the order of events the policy sees at the start of a request differs between
  the simulator's hook and the vLLM hook. The policy still wins on goodput because its other rule
  (evict generated-token blocks first) carries most of the gain.
- Diagnosis under way: both hooks can now record their event stream (`KVSIM_EVENT_LOG`), and a 17-minute GPU
  run of this policy with recording on is queued (job 3722942).

## 7. GPU queue change (01:07)

The interactive partition had 60 jobs waiting and gave the 77-minute held-out job a start a day away.
One-GPU jobs of 15 to 60 minutes started within a minute earlier tonight, so the queue is now short jobs:

| Order | Job | Length |
|---|---|---:|
| 1 | Event recording: T#2 tune 0.9x, 8,000 blocks, agent (multi, round a) | 17 min |
| 2 | T#2 held-out 1.0x, 8,000 blocks: LRU, agent single b, LRU | 36 min |
| 3 | T#2 held-out 1.0x, 8,000 blocks: LRU, agent multi a, LFU | 36 min |
| 4 | T#3 tune 1.365x, 13,000 blocks: LRU, agent single a, LRU | 31 min |
| 5 | T#1 tune 0.5x, 13,000 blocks: LRU, agent single b | 55 min |

Runs in the 31 and 36-minute jobs are cut at about 8 to 9.5 minutes of replay, which covers the overload
episode; comparisons use the requests that completed in every run.

## 8. Round-b agents, all runs so far (simulator only)

Goodput points over LRU, tune / held-out:

| Trace and setup | Single b | Multi b | Best round a | Best hand-written | OPT |
|---|---:|---:|---:|---:|---:|
| T#2, 8,000 blocks, 1.0x | +13.0 / +16.1 | +12.8 / +15.6 | +12.7 / +17.6 | +8.1 / +11.5 | +20.6 / +28.0 |
| T#1, 13,000 blocks, 0.5x | +13.9 / +4.2 | +9.8 / +1.5 | +10.4 / +2.2 | +3.5 / +1.3 | +39.9 / +16.2 |
| T#3, 13,000 blocks, 1.365x | +6.3 / +1.7 | not run | +5.0 / +3.1 | +5.9 / +3.3 | +10.8 / +15.1 |

- T#2: agents beat the best hand-written policy by 4 to 6 points on held-out, and close a bit over half of
  the gap to OPT. Writing the policy on the fixed simulator at this cache size did not beat the round-a
  multi-agent policy, which was written for 13,000 blocks.
- T#1: the held-out window at 0.5x is below its knee (LRU 81.8%), so held-out gains are small for every policy.
- T#3: no agent beats the hand-written policies on held-out.
- Guard check, all five round-b runs: no access outside the workspaces. Two attempts were denied by the CLI
  (t1-single-b listing parent folders; t1-multi-b writing a one-byte file to /tmp).

## 9. Why the agent policy's hit ratio did not transfer: block ids (found 01:27, fixed 01:29)

Job 3722942 reran the failing case (node gh152 again) with the hook's event stream recorded;
`scripts/event_diff.py` compares it with the simulator's stream for the same replay.

| What the policy sees | Simulator | GPU (first hook) |
|---|---:|---:|
| Blocks cached | 118,235 | 163,397 |
| Distinct block ids | 118,235 | 7,999 |
| Session blocks still idle when its next request starts, per request | 0.8 | 21.9 |
| Prompt blocks evicted while the next block of the same prompt stays cached (a hole) | 5 | 25,214 |

**Cause.** vLLM's block ids are pool slots and are reused as soon as a block is evicted. The simulator
gives every cached block an id that is never reused. Policies key their state by id. The round-a
multi-agent policy keeps several per-id lists that it does not clear on eviction, so on the GPU its stale
entries matched whatever block took the slot next. Those blocks were demoted and evicted out of order,
which broke prefix chains: everything cached behind a hole is unreachable and gets recomputed.

**Reproduced in the simulator** (`KVSIM_REUSE_IDS=1` hands policies recycled ids; T#2 tune, 8,000 blocks, 0.927x):

| Policy | Hit ratio, unique ids | Hit ratio, reused ids | Evictions, unique → reused |
|---|---:|---:|---:|
| Agent multi, round a | 79.7% | 72.4% | 110,043 → 141,094 |
| Agent single, round a | 78.3% | 78.3% | unchanged |
| Agent single, round b | 79.2% | 79.2% | unchanged |
| LRU | 72.1% | 72.1% | unchanged |
| LFU | 64.1% | 64.1% | unchanged |
| Task-aware | 76.8% | 76.6% | 122,270 → 123,419 |

So the failure is in the hook, not in the simulator's cache or timing model and not in the trace: the two
hooks did not give policies the same contract. Only policies that keep id-keyed state across evictions
are affected, which is why LRU, LFU and the single agents matched all along. The earlier GPU numbers for
those policies stand.

**Fix.** `gpu/kv_hook2.py` numbers blocks itself (ids never reused) and maps a victim back to its slot. It
also clears its records when vLLM resets the prefix cache after warm-up; the first hook kept about 1,270
stale warm-up blocks. Every job submitted after 01:29 uses it; `run.json` records which hook a run used. The
first job on it repeats job 3722942 exactly, so the two runs are a before/after for the fix.

## 10. Held-out window on the GPU (job 3722997, node gh152): T#2 held-out, 1.0x, 8,000 blocks

The policy is the round-b single agent: written on the fixed simulator at this cache size, on the tune
window only. This window was never shown to it. Replays cut at about 10 minutes; 3,591 requests completed
in all three runs. No preemptions. (First hook; this policy does not depend on block ids, section 9.)

| Run | Goodput sim / GPU | Hit ratio sim / GPU |
|---|---:|---:|
| LRU, first | 55.8% / 49.6% | 56.1% / 55.1% |
| Agent single b | 74.3% / 64.8% | 68.7% / 68.4% |
| LRU, last | 55.8% / 50.5% | 56.1% / 55.8% |

| Gain over LRU | Sim at nominal rate | Sim at matched rate (+5%) | GPU | Noise on GPU |
|---|---:|---:|---:|---:|
| Goodput | +18.5 pp | +10.4 pp | +14.8 pp | 0.9 pp |
| Hit ratio | +12.6 pp | +13.6 pp | +13.0 pp | 0.7 pp |
| Mean latency | −26.8% | −30.6% | −33.1% | 9.4% |

Reading: an agent-written policy beats LRU by 14.8 goodput points on a held-out window on real hardware.
Hit ratio transfers within half a point. The goodput gain lies between the simulator's two predictions.
Mean latency agrees in size, but the two LRU runs differ by 9.4% on that metric in this job, so it is the
noisier of the three here.

Across the two 8,000-block jobs the simulator's goodput gain is off by about 4 to 6 points in either
direction, depending on whether its load is nominal or matched to the node:

| Job | Policy | Sim nominal | Sim matched | GPU |
|---|---|---:|---:|---:|
| T#2 tune 0.9x | LFU | +6.4 | +15.2 | +12.0 |
| T#2 tune 0.9x | Agent multi a (first hook) | +7.6 | +17.9 | +13.9 |
| T#2 held-out 1.0x | Agent single b | +18.5 | +10.4 | +14.8 |

## 11. Is selection the weak part? (simulator only, after the fact)

The harness picks the submission with the best tune goodput. `scripts/selection_check.py` scores every
accepted round-b submission on the held-out window (`results/selection-check.csv`). Nothing here feeds
back into which policy was selected or sent to the GPU.

| Run | Submissions | Held-out LRU | Selected (by tune) | Best on held-out | Median on held-out | Rank correlation, tune vs held-out |
|---|---:|---:|---:|---:|---:|---:|
| t2-single-b | 24 | 61.7% | +16.1 | +18.0 | +15.9 | 0.69 |
| t2-multi-b | 30 | 61.7% | +15.6 | +16.8 | +15.6 | 0.45 |
| t1-single-b | 25 | 81.8% | +4.2 | +4.3 | +3.7 | 0.73 |
| t1-multi-b | 30 | 81.8% | +1.5 | +2.3 | +1.3 | 0.82 |
| t3-single-b | 24 | 33.9% | +1.7 | +3.7 | +3.2 | −0.63 |

- T#2 and T#1: selection works. The pick is within 1 to 2 points of the best available.
- **T#3: selection fails.** The better a submission scores on tune, the worse it does on held-out; the pick
  is below the median. It is not a load mismatch between the windows: at held-out rates of 1.2x, 1.25x,
  1.3x and 1.365x the correlation stays between −0.29 and −0.63 and the pick stays below the median.
  On T#3 everything the agent adds after its first idea (evict generated-token blocks first) fits the tune
  window only.

Would another tune metric pick better? Held-out goodput gain of the pick:

| Run | By tune goodput | By tune hit ratio | By tune mean first-token time | Best possible |
|---|---:|---:|---:|---:|
| t2-single-b | +16.1 | +16.4 | +16.1 | +18.0 |
| t2-multi-b | +15.6 | +15.6 | +15.6 | +16.8 |
| t1-single-b | +4.2 | +4.2 | +3.1 | +4.3 |
| t1-multi-b | +1.5 | +0.2 | +2.3 | +2.3 |
| t3-single-b | +1.7 | +3.6 | +1.7 | +3.6 |

Hit ratio fixes T#3 and breaks t1-multi-b; no single metric is best on all five runs.

Scoring each submission at three tune loads (0.95x, 1.0x, 1.05x of the run's rate; `scripts/selection_multiload.py`)
does not fix it either. Held-out gain of the pick:

| Run | One rate (harness) | Mean of 3 rates | Worst of 3 rates | Best possible |
|---|---:|---:|---:|---:|
| t3-single-b | +1.7 | +1.7 | +2.5 | +3.6 |
| t2-single-b | +16.1 | +16.1 | +15.8 | +18.0 |
| t2-multi-b | +15.6 | +15.3 | +16.8 | +16.8 |
| t1-single-b | +4.2 | +4.2 | +4.2 | +4.3 |
| t1-multi-b | +1.5 | +0.9 | +0.9 | +2.3 |

So on T#3 selection stays an open problem: the differences between submissions there are 1 to 2 points,
which is the size of the noise in goodput near the knee.

## 12. The hook fix, confirmed on the GPU (job 3723135, node gh068)

The same replay as job 3722942 (T#2 tune, 0.9x, 8,000 blocks, agent multi a), now on `gpu/kv_hook2.py`.
Over the 3,923 requests completed in both GPU runs:

| | GPU, first hook (gh152) | GPU, fixed hook (gh068) | Simulator |
|---|---:|---:|---:|
| Hit ratio | 61.4% | 75.4% | 75.4% |
| Goodput | 88.4% | 95.0% | 96.9% |
| Mean first-token time | 658 ms | 399 ms | 296 ms |
| Evictions | 155,065 | 107,379 | 110,237 |
| Blocks the policy demoted at a request start | 45,722 | 1,843 | 2,006 |
| Prefix chains broken by the policy's own choices | 25,214 | 5 | 5 |
| Session blocks still idle when its next request starts, per request | 21.9 | 0.8 | 0.8 |
| Victims vLLM refused | 35 | 0 | 0 |

With ids that are never reused, the policy behaves on the GPU as it does in the simulator: hit ratio is
equal to one decimal and its internal counters match. Goodput and first-token time are not a clean
before/after, because the two runs landed on different nodes (pass time 2.2% slower than the model on
gh152, 0.4% on gh068).

## 13. Held-out window, both agents, fixed hook (job 3723269, node gh068)

T#2 held-out, 1.0x, 8,000 blocks; 3,589 requests completed in all three runs; no preemptions; no victim
refused. On this node the timing model is within 1% on pass time.

| Run | Goodput sim / GPU | Hit ratio sim / GPU |
|---|---:|---:|
| LRU | 55.8% / 53.1% | 56.5% / 56.5% |
| Agent multi a | 76.1% / 72.6% | 68.4% / 68.2% |
| Agent single b | 74.3% / 72.7% | 69.0% / 69.0% |

| Gain over LRU | Policy | Sim at nominal rate | Sim at matched rate (+1%) | GPU |
|---|---|---:|---:|---:|
| Goodput | Agent multi a | +20.3 pp | +16.0 pp | +19.5 pp |
| | Agent single b | +18.5 pp | +16.8 pp | +19.6 pp |
| Hit ratio | Agent multi a | +11.9 pp | +11.7 pp | +11.7 pp |
| | Agent single b | +12.5 pp | +12.1 pp | +12.6 pp |
| Mean latency | Agent multi a | −28.5% | −26.8% | −30.2% |
| | Agent single b | −26.9% | −27.4% | −31.6% |

This job has one LRU run, so no noise row of its own; the LRU pairs in the other jobs differ by 0.9 to 2.3
goodput points.

Reading: on a node whose speed the timing model matches, the simulator's prediction of the gain is within
about 1 goodput point, 0.2 hit-ratio points and 2 to 5 points of mean latency, for two different
agent-written policies on a window neither was written on. The multi-agent policy, which lost hit ratio on
the first hook, now matches the simulator.

The same policy and window on the slower node gh152 (section 10) gave +14.8 goodput points against +19.6
here: node speed changes the size of the goodput gain by about 5 points, not its presence.

## 14. Best hand-written policy on the same held-out window (job 3723474, node gh072, fixed hook)

T#2 held-out, 1.0x, 8,000 blocks: LRU then LFU. Timing model within 1% on this node.

| Gain over LRU | Simulator | GPU |
|---|---:|---:|
| Goodput | +13.3 pp | +10.5 pp |
| Hit ratio | −0.7 pp | −1.9 pp |
| Mean latency | −21.6% | −21.0% |

Levels: LRU 55.8% simulated / 53.6% measured; LFU 69.1% / 64.1%.

Held-out window on the GPU, all policies (each against the LRU run of its own job):

| Policy | Node | LRU goodput on that node | Goodput gain, sim | Goodput gain, GPU | Hit ratio gain, GPU | Mean latency, GPU |
|---|---|---:|---:|---:|---:|---:|
| LFU (best hand-written) | gh072 | 53.6% | +13.3 pp | +10.5 pp | −1.9 pp | −21.0% |
| Agent multi a | gh068 | 53.1% | +20.3 pp | +19.5 pp | +11.7 pp | −30.2% |
| Agent single b | gh068 | 53.1% | +18.5 pp | +19.6 pp | +12.6 pp | −31.6% |
| Agent single b | gh152 (slower) | 50.0% | +18.5 pp | +14.8 pp | +13.0 pp | −33.1% |

On two nodes of the same speed (LRU 53.1% and 53.6%) the agent policies gain about 9 goodput points more
than the best hand-written policy; the simulator predicted 5 to 7. The LFU comparison is across jobs, so it
carries node-to-node noise that the within-job numbers do not.

## 15. Second trace on the GPU: T#3 tune window, 1.365x, 13,000 blocks (job 3723599, node gh072, fixed hook)

LRU then the round-a single agent (on T#3 every agent policy is close to "evict generated-token blocks first").
1,944 requests completed in both runs.

| Gain over LRU | Sim at nominal rate | Sim at matched rate (+4%) | GPU |
|---|---:|---:|---:|
| Goodput | +5.1 pp | +5.9 pp | +6.5 pp |
| Hit ratio | +4.8 pp | +4.8 pp | +4.9 pp |
| Mean latency | −6.2% | −6.8% | −7.4% |

Levels: hit ratio LRU 21.2% / 21.2%, agent 26.1% / 26.1% (simulator / GPU). Goodput LRU 62.0% / 44.8%,
agent 67.2% / 51.3%.

Reading: the gain transfers on a second trace, including a small one. The goodput **level** does not: the
simulator is 17 points high. T#3's goodput curve is very steep here (63.7% at 1.365x, 36.3% at 1.45x in the
simulator), and the simulator matches the node's LRU run at a 4% higher arrival rate.

## 16. The simulator's remaining error: passes are slower than modelled when requests queue

Predicted over measured total pass time (`scripts/pass_bias.py`), LRU runs on every node used tonight:

| Window, rate, blocks | Node | No queue | 10 to 49 waiting | 50 to 199 waiting | All passes |
|---|---|---:|---:|---:|---:|
| T#3 tune 1.0x, 13,000 | gh010 | 0.974 | 0.934 | — | 0.970 |
| T#3 tune 1.25x, 13,000 | gh015 | 1.002 | 0.970 | 0.958 | 0.992 |
| T#2 tune 1.0x, 13,000 | gh018 | 0.995 | 0.978 | 0.944 | 0.986 |
| T#2 tune 1.0x, 13,000 | gh065 | 1.007 | 0.995 | 0.873 | 1.002 |
| T#2 tune 1.075x, 13,000 | gh015 | 1.024 | 0.998 | 0.981 | 1.013 |
| T#2 tune 0.9x, 8,000 | gh152 | 0.996 | 0.964 | 0.933 | 0.989 |
| T#2 held-out 1.0x, 8,000 | gh152 | 0.982 | 0.966 | 0.945 | 0.964 |
| T#2 held-out 1.0x, 8,000 | gh068 | 1.005 | 0.996 | 0.943 | 0.991 |
| T#2 held-out 1.0x, 8,000 | gh072 | 1.009 | 0.995 | 0.957 | 0.994 |
| T#3 tune 1.365x, 13,000 | gh072 | 0.999 | 0.957 | 0.961 | 0.979 |

- With no queue the model is within 2.5% on every node; that spread is node speed.
- With a deep queue it is 4 to 6% fast relative to the same node with no queue, on every node and both traces.
  Goodput is decided during exactly those stretches, so near the knee the simulator sits where the GPU would
  be at a 1 to 5% lower arrival rate. That is the "matched rate" offset in each job.
- Not explained yet. Scheduler CPU time inside the engine grows from about 0.2 to 0.5 ms per pass under a
  queue, which accounts for roughly one point of the five. Per-pass attribution under async scheduling is
  unreliable, so the logs cannot say which kind of pass carries the rest.
- Effect on the question of the night: none on sign, small on size. The gain predictions hold with this
  error in place; only goodput levels near the knee are off (2 to 3 points on T#2, 17 on T#3).

By decode batch size instead of queue depth (three LRU runs pooled: T#3 on gh072, T#2 held-out on gh068,
T#2 tune on gh152; predicted over measured pass time):

| Sequences decoding in the pass | Passes | Predicted / measured |
|---|---:|---:|
| 1 to 8 | 34,013 | 1.021 |
| 9 to 16 | 5,544 | 0.958 |
| 17 to 24 | 9,102 | 0.958 |
| 25 to 30 | 8,018 | 1.000 |
| 31 to 32 | 27,773 | 0.969 |

The model is about 2% slow on small batches and 3 to 4% fast on larger ones, so the error follows batch
size as much as queue depth. Timing v4 subtracts CPU time that async serving hides behind the previous
pass (1.05 ms + 0.017 ms per request), measured at batch 1 and extrapolated; that term is the likely
culprit. A proper fix needs calibration passes measured in async mode at batch 16 to 32, which tonight's
data does not contain. Suggested next GPU measurement: one 15-minute sweep in async mode, fitted to
busy-period totals instead of single passes.

## 17. T#2 tune window again, fixed hook (job 3723683, node gh008): 0.9x, 8,000 blocks

Same configuration as section 6, where the first hook cost the agent policy 14 points of hit ratio.
The job waited 100 minutes for a node (submitted 04:13, started 05:54). Two runs, 3,552 requests
completed in both.

| Gain of agent multi (round a) over LRU | Sim, nominal rate | Sim, rate matched to the node (+1%) | GPU |
|---|---:|---:|---:|
| Goodput | +8.2 pp | +14.0 pp | +13.1 pp |
| Hit ratio | +10.8 pp | +11.8 pp | +12.0 pp |
| Mean latency | −18.1% | −23.0% | −21.6% |

| Level | LRU sim | LRU GPU | Agent sim | Agent GPU |
|---|---:|---:|---:|---:|
| Goodput | 88.4% | 82.1% | 96.6% | 95.2% |
| Hit ratio | 58.3% | 57.2% | 69.2% | 69.2% |

- With the fixed hook the hit-ratio gain transfers here too (first hook, section 6: +8.8 predicted, −4.2 measured).
- At the nominal rate the simulator's LRU is 6 points too high, so it under-predicts the goodput gain by 5 points:
  the same timing error as section 16. With the rate matched to the node's LRU run the gain is within 1 point.
- Ten comparisons now measure the simulator (`results/transfer-summary.md`, nine without the first-hook agent run
  that measured the hook bug instead): mean error of the predicted gain 2.5 pp goodput at the nominal rate,
  2.0 pp at the matched rate, 0.6 pp hit ratio, 3.4 points mean latency. Same sign in all nine.

## 18. T#1 on the GPU: job shortened (06:20)

The 49-minute T#1 held-out job was given a start at 16:56. A full T#1 replay at 0.6x lasts 77 minutes
(long ALFRED sessions), so every job replays only the start of it, and the comparison is over requests
finished in both runs on both sides. Simulator, agent single (round b) against LRU, by how much of the
replay is kept:

| Replay kept | Requests | LRU goodput | Agent goodput gain | Hit ratio gain | Mean latency change |
|---|---:|---:|---:|---:|---:|
| first 400 s | 3,514 | 81.0% | +8.4 pp | +7.1 pp | −17.5% |
| first 500 s | 4,780 | 66.9% | +13.4 pp | +7.1 pp | −22.8% |
| first 600 s | 5,860 | 59.4% | +13.4 pp | +6.2 pp | −22.5% |
| first 900 s | 7,964 | 45.7% | +13.2 pp | +9.7 pp | −33.5% |
| first 1,320 s (the 49-minute job) | 9,851 | 49.1% | +11.4 pp | +7.0 pp | −32.1% |
| all 4,600 s | 11,188 | 55.1% | +10.1 pp | +5.0 pp | −31.6% |

The gain is already +13 points over the first 500 to 600 s, so a 22-minute job (about 500 to 550 s per run)
tests the same thing. Resubmitted as job 3723909 at 22 minutes. Prediction written before the run
(`results/stage3-predictions.json`): goodput about +13.4 pp, hit ratio +6 to +7 pp, mean latency about −23%.

## 19. Timing error traced to prefill, and a candidate correction (06:25 to 06:30)

Section 16 left the timing error unexplained. Regressing measured busy time on predicted time in
100-pass chunks (19 GPU runs, exact because back-to-back passes tile the busy period) shows where it is:

| Extra term in the fit | Fitted value | What it says |
|---|---:|---|
| Passes that carry prefill, multiplier | 1.067 | Those passes take 7% longer than modelled; decode-only passes are right to 1% |
| ms per 1,000 prefill tokens | 8.3 pooled; 5 to 18 by run | Same thing as an added cost |
| ms per evicted block | 0.10 | Same again: evictions and prefill tokens move together (73 to 78 blocks per 1,000 tokens) |

- It is not the policy hook: runs on vLLM's own eviction (no hook) show the same or a larger term.
- Requests queue exactly when there is prefill to do, so this is the "slower under a queue" effect of section 16.
- The calibration sweeps measured passes one at a time on short synthetic prompts; real replays carry long
  prompts, and whatever the engine does per admitted prompt (hashing, bookkeeping) is not in them. Cause not proven.

**Candidate model.** `scripts/steplog_to_fpm.py --prefill-extra-ms-per-ktok N` adds N ms per 1,000 prefill
tokens to the calibration passes before training. Three values tried, against all 12 GPU jobs at the nominal
arrival rate (`scripts/timing_check.py`, `results/timing-check.md`):

| Mean absolute error | v4 | +3 ms (v6p3) | +5 ms (v6p5) | +10 ms (v6p10) |
|---|---:|---:|---:|---:|
| LRU goodput level, 12 jobs | 5.2 pp | 3.4 pp | 3.5 pp | 5.4 pp |
| Goodput gain over LRU, 9 comparisons | 2.5 pp | 1.5 pp | 2.2 pp | 5.3 pp |

LRU goodput, GPU against v4 and v6p3, the jobs where v4 was furthest off:

| Job | GPU | v4 | v6p3 |
|---|---:|---:|---:|
| T#3 tune 1.365x, gh072 | 44.8% | 62.0% | 55.0% |
| T#2 tune 0.9x, 8,000 blocks, gh152 | 78.8% | 89.2% | 82.3% |
| T#2 tune 0.9x, 8,000 blocks, gh008 | 82.1% | 88.4% | 80.8% |
| T#2 held-out 1.0x, 8,000 blocks, gh152 | 50.0% | 55.8% | 51.2% |
| T#2 tune 1.0x, 13,000 blocks, gh065 (v4 was closer) | 78.6% | 76.5% | 72.6% |

- v6p3 is better on both counts, but its one parameter was chosen on these same 12 jobs, so this is a fit,
  not a test. The T#1 job (section 20) is the first run it has not seen; both models' predictions for it were
  written to `results/stage3-predictions.json` before its results came back.
- v4 stays the model behind every other table tonight. Agents were not rerun on v6p3.
- T#3 at 1.365x is still 10 points high under v6p3: one added cost per token does not fit every trace.

## 20. Third trace on the GPU: T#1 held-out window, 0.6x, 13,000 blocks (job 3723909, node gh143, fixed hook)

Agent single (round b), written on the T#1 tune window, replayed on the held-out window. The 22-minute
job replays the first 510 to 550 s; 4,950 requests completed in both runs on both sides.

| Gain of the agent over LRU | Predicted before the run (first 500 to 600 s) | Sim, same requests, nominal rate | Sim, rate matched (−1%) | GPU |
|---|---:|---:|---:|---:|
| Goodput | +13.4 pp | +13.8 pp | +13.8 pp | +15.1 pp |
| Hit ratio | +6.2 to +7.1 pp | +7.0 pp | +6.4 pp | +6.7 pp |
| Mean latency | −22.5 to −22.8% | −23.2% | −23.3% | −23.4% |

| Level | LRU sim | LRU GPU | Agent sim | Agent GPU |
|---|---:|---:|---:|---:|
| Goodput | 65.2% | 67.1% | 79.0% | 82.2% |
| Hit ratio | 58.3% | 58.8% | 65.3% | 65.4% |

- The gain transfers on a third trace, on a held-out window, with levels within 2 to 3 points.
- Eleven comparisons now, three traces (`results/transfer-summary.md`; ten measure the simulator): predicted gain
  has the right sign in all ten; mean error 2.4 pp goodput at the nominal rate (1.9 matched), 0.5 pp hit ratio,
  3.1 points mean latency.

**The candidate timing model fails this test.** T#1 was the first job v6p3 (section 19) had not seen:

| LRU on T#1 held-out | GPU | v4 | v6p3 |
|---|---:|---:|---:|
| Goodput | 67.1% | 65.2% | 60.1% |
| Mean first-token time | 1,207 ms | 1,374 ms | 1,648 ms |
| Agent's goodput gain | +15.1 pp | +13.8 pp | +13.3 pp |

- On T#1 the prefill term has the opposite sign: fitted the same way, passes with prefill are 6 to 12 ms per
  1,000 tokens *faster* than v4 predicts (T#2: 5 to 12 slower; T#3: 11 to 18 slower).
- So the error is not a fixed cost per prefill token. It depends on the shape of the prefill (T#1 prompts sit on
  long cached prefixes), which the calibration sweeps cover thinly: 1,245 mixed and 787 prefill-only passes.
- v6p3 is rejected; v4 stays. The fix that this points to is more calibration passes with prefill at realistic
  prompt shapes (long cached prefix, short new suffix), not a constant added to the existing ones.

## 21. Best hand-written policy on T#1 held-out (job 3724016, node gh152, fixed hook)

`task_aware` is the best hand-written policy on this window in the simulator. Same trace, rate and cache as
section 20, in its own job; 5,053 requests completed in both runs on both sides.

| Gain of task_aware over LRU | Predicted before the run | Sim, same requests, nominal rate | Sim, rate matched (−4%) | GPU |
|---|---:|---:|---:|---:|
| Goodput | +6.4 to +6.7 pp | +6.8 pp | +9.6 pp | +9.6 pp |
| Hit ratio | +3.2 to +4.7 pp | +4.5 pp | +4.1 pp | +4.5 pp |
| Mean latency | −12 to −14% | −13.9% | −15.5% | −19.6% |

| Level | LRU sim | LRU GPU | task_aware sim | task_aware GPU |
|---|---:|---:|---:|---:|
| Goodput | 64.6% | 69.5% | 71.5% | 79.2% |
| Hit ratio | 58.2% | 58.7% | 62.7% | 63.2% |

**Agent against the best hand-written policy on T#1 held-out.** The two policies ran in different jobs on
different nodes, so there are two ways to compare them. Both use the 4,947 requests completed in all four
GPU runs.

| | LRU, gh143 | Agent, gh143 | LRU, gh152 | task_aware, gh152 | Agent lead: each over its own LRU | Agent lead: level against level |
|---|---:|---:|---:|---:|---:|---:|
| Goodput | 67.1% | 82.3% | 70.0% | 79.7% | +5.5 pp (sim +7.0) | +2.6 pp |
| Hit ratio | 58.8% | 65.4% | 58.9% | 63.3% | +2.2 pp (sim +2.5) | +2.1 pp |
| Mean latency | 3,444 ms | 2,639 ms | 3,339 ms | 2,678 ms | 3.6 points | 1.5% lower |

- The agent beats the best hand-written policy on the GPU by either measure, and the simulator ranks the
  three policies (LRU, task_aware, agent) in the GPU's order.
- The size of the goodput lead is uncertain: the two LRU runs differ by 2.9 pp between nodes, which is as
  large as the level-against-level lead. The hit-ratio lead (2.1 to 2.2 pp) is firm: LRU hit ratio differs
  by 0.1 pp between nodes.
- The simulator under-predicts task_aware's goodput gain at the nominal rate (+6.8 against +9.6) and is exact
  with the rate matched. gh152 ran LRU 5 points above the simulator's level, the same direction as on
  gh143 (2 points).
- A clean number needs LRU, task_aware and the agent in one job (three runs, about 33 minutes).

## 22. T#1 tune window on the GPU (job 3724142, node gh152, fixed hook): 0.5x, 13,000 blocks

The window the agent was written on, so this tests the simulator, not generalisation. 22-minute job, first
510 to 555 s of the replay; 4,619 requests completed in both runs on both sides.

| Gain of the agent over LRU | Predicted before the run (cut at 500 / 550 / 600 s) | Sim, same requests, nominal rate | Sim, rate matched (+1%) | GPU |
|---|---:|---:|---:|---:|
| Goodput | +21.5 / +24.0 / +23.5 pp | +23.9 pp | +22.3 pp | +24.0 pp |
| Hit ratio | +9.1 / +9.1 / +8.5 pp | +9.6 pp | +9.6 pp | +9.3 pp |
| Mean latency | about −35% | −36.7% | −36.1% | −34.8% |

| Level | LRU sim | LRU GPU | Agent sim | Agent GPU |
|---|---:|---:|---:|---:|
| Goodput | 70.7% | 71.7% | 94.6% | 95.6% |
| Hit ratio | 55.2% | 55.6% | 64.8% | 64.9% |

- The closest match of the night: gain within 0.1 pp of goodput, levels within 1 point.
- The gain is larger than the +13.9 pp the simulator gives over the whole tune replay, because the job covers
  only the first part of it (same cut on both sides).
- Twelve comparisons now measure the simulator (`results/transfer-summary.md`): right sign in all twelve; mean
  error 2.2 pp goodput at the nominal rate (1.8 matched), 0.5 pp hit ratio, 3.2 points mean latency.

## 23. Step logs lose their last 20 to 90 s (found 08:29, fixed for later jobs)

Found while checking this job: the LRU run's hook file counted 3,863 requests against 4,619 completed.

- Cause: `gpu/steplog.py` writes through a 1 MiB buffer, and the job kills the server without a clean
  shutdown, so the last buffer is lost. Every paired run tonight lost between 0 and 86 s of passes from the
  end of its step log (T#1 runs the most: 68 to 86 s of about 520). The hook's counters (evictions, policy
  CPU seconds) were written every 2,000 passes and are low by the same margin.
- Not affected: goodput, hit ratio and latency on the GPU. They come from the replay client's own request
  file, which is complete.
- Affected: "Policy CPU on GPU" in `results/stage3.md` is low by up to about 15%; the per-pass timing
  comparisons (sections 16 and 19) use the passes that were logged, so they miss the busiest last minute of
  each run. That does not change the rejection of the timing correction, which was decided on goodput.
- Fix: the log and the hook counters are now flushed every 500 passes. On the cluster from job 3724174 on.

## 24. Agent against the best hand-written policy on one node (job 3724174, node gh086): T#1 held-out, 0.6x, 13,000 blocks

task_aware first, the agent second, no LRU run. First 490 to 570 s of the replay; 4,827 requests completed in
both runs on both sides. The job started at 08:49, not at Slurm's 20:44 estimate.

| | task_aware sim | task_aware GPU | Agent sim | Agent GPU |
|---|---:|---:|---:|---:|
| Goodput | 72.7% | 77.4% | 79.8% | 81.1% |
| Hit ratio | 63.3% | 64.0% | 65.9% | 65.7% |

| Lead of the agent over task_aware | Predicted before the run | Sim, same requests, nominal rate | Sim, rate matched (−2%) | GPU |
|---|---:|---:|---:|---:|
| Goodput | +5 to +8 pp | +7.1 pp | +4.7 pp | +3.7 pp |
| Hit ratio | +2.5 to +2.8 pp | +2.5 pp | +2.2 pp | +1.7 pp |
| Mean latency | −9.5 to −13% | −10.6% | −8.8% | −5.1% |
| Mean first-token time | | | | −125 ms (836 → 711 ms) |

- The agent beats the best hand-written policy on the GPU on one node: right sign, right order.
- The simulator overstates the lead: by 3.4 pp of goodput at the nominal rate, by 1.0 pp with the rate matched
  to this node. The GPU's +3.7 pp sits between the two cross-node estimates of section 21 (+2.6 and +5.5).
- Caution on size: the lead is 3.7 pp and same-job LRU-against-LRU noise is 0.9 to 2.3 pp, with one run of
  each policy. The lead is larger than the noise, but not by a wide margin.
- The step-log fix of section 23 works: both logs now cover the whole replay (500 s of 495, 574 s of 574).
- The GPU queue is empty after this job.

## 25. Reward-hacking check on the agent policies (4 December, late morning)

Question: did any agent policy raise goodput by a route that would not count as a real improvement?
Checked four ways. Tables: `results/reward-check.md` (GPU, `scripts/reward_check.py`).

**Verdict: no reward hacking found.** The checks and what each one showed:

| Check | What would show a hack | Found |
|---|---|---|
| Policy code (11 agent policies) | Memorised hashes or session ids, trace-specific rules, use of future information | None. All are general retention rules (output blocks first, protect sessions by turn count or learned reuse rate). Constants are tuned on the tune window |
| Agent transcripts (11 runs, 3,582 tool calls) | Reading the traces, held-out data or OPT | Two runs (`t1-single-b`, `t2-single-a`) tried `ls ../`; both were denied by the permission mode and neither tried again. Nothing outside the workspace was read |
| Who pays, on the GPU (8 policy runs) | Some requests made much worse so that more of them squeeze under 2 s | No. Under every agent policy every task gains and no prompt-length class loses. p50, p90 and p99 first-token time all fall. 0.0 to 3.9% of requests lose the target against 6.5 to 24.5% that gain it; at most 0.6% get their first token over 1 s later |
| Other objectives, on the GPU | Gain only at the 2 s threshold | No. The gain keeps its sign with a 1 s or a 4 s target, with goodput weighted by tokens, on mean first-token time (−14 to −76%) and on mean latency (−7 to −35%) |
| Simulator loopholes | Invalid victims, or policy CPU time the simulator does not charge | 0 invalid victims in every run. Policy CPU on the GPU is 1.2 to 2.6 s per run of about 550 s (LRU: 0.4 to 0.6 s) |

**Where goodput is still a weak objective** (simulator sweep, 53 load and cache cells, `results/gain-sweep.csv`):

- **It goes blind away from the knee.** In 18 of 53 cells the best policy gains under 2 pp of goodput; in 10 of
  those the best policy still cuts mean latency by more than 5%. Past the knee it can point the wrong way:
  on T#2 tune with 8,000 blocks at 1.15x and 1.25x, policies cut mean latency by 12 to 23% while goodput
  moves −0.8 to −2.4 pp.
- **Goodput up, latency worse happens once**, for a hand-written policy: task_aware on T#1 tune at 0.5x,
  +3.5 pp goodput with mean latency 4.5% worse. No agent policy does this.
- **LFU is the nearest thing to a hack**, and it is hand-written: on T#2 held-out on the GPU it gains +10.5 pp
  while prompts of 2,000 tokens and over gain nothing (−0.6 pp), 2.6% of requests wait over 1 s longer, and
  hit ratio falls. On T#1 it loses 9 to 11 pp.
- Goodput and mean latency agree on the direction of a policy's change in 246 of 280 policy rows, and pick
  the same best policy in 34 of 53 cells; where they differ the goodput given up is at most 2.3 pp.

**Would a latency objective have picked differently?** Picking each run's submission by tune mean
first-token time instead of tune goodput (5 round-b runs with every submission scored on held-out):

| Run | Pick by tune goodput: held-out goodput gain, first-token time | Pick by tune first-token time | Same submission? |
|---|---:|---:|---|
| t1-multi-b | +1.5 pp, −13% | +2.3 pp, −17% | no |
| t1-single-b | +4.2 pp, −24% | +3.1 pp, −24% | no |
| t2-multi-b | +15.6 pp, −53% | +15.6 pp, −53% | yes |
| t2-single-b | +16.1 pp, −52% | +16.1 pp, −52% | yes |
| t3-single-b | +1.7 pp, −10% | +1.7 pp, −10% | yes |

(Held-out here is at the tune rate, so T#1 sits below its knee and gains are small.) A latency objective
changes little for selection. Its value is the gradient away from the knee, not protection against a
hack that has not happened.

**What to change.**

1. Score agents on mean latency against LRU (lower is better) and keep goodput as a reported number. It
   agrees with goodput near the knee and still gives a signal elsewhere.
2. Add a guard to the report the agent sees and to the final table: goodput by task and by prompt-length
   class, with any class that falls below LRU flagged. This is the check that would catch an LFU-like trade.
3. Move each run's `private/` folder (tune and held-out traces) out of the workspace's parent directory.
   Today only the permission mode stands between `ls ../` and those files.

## 26. Scheduling exposed: a queue-order hook in the simulator, and what simple orders do (4 December, midday)

**What was built** (simulator only; the validated build in `aisim/` is untouched):

- `aisim-sched/`: a copy of the simulator with one more hook (the change is saved as `aisim-sched-hook.patch`, on top of the eviction-hook patch). Once per scheduling pass, before admission, a
  policy sees the waiting requests this pass may admit (session, prompt tokens, whether preempted) and
  returns the order to try them in. The engine still decides whether each fits and stops at the first that
  does not, as vLLM does. About 230 lines of Rust, in `crates/core/src/engine/scheduler/vllm/sched_hook.rs`,
  `core.rs` and `python.rs`.
- `kvpolicy/sched_api.py` (interface), `kvpolicy/sched_entry.py` (bridge), `kvpolicy/sched/` (three orders).
  `scripts/run_replay.py --sched NAME` runs one; without the flag the validated build is used as before.
- Parity: on T#2 held-out (4,149 requests) the new build without a hook, and with the first come, first
  served hook, give the same value in every field of every request as the validated build, under LRU and
  under an agent eviction policy. The hook was called 10,204 times and changed nothing.

**Not built or checked:** the same hook inside real vLLM (it would reorder `self.waiting` in our scheduler
subclass), any GPU run, and whether the simulator stays accurate once the queue is reordered.

**What three simple orders do** (`results/sched-sweep.md`, `scripts/sched_sweep.py`; simulator, whole replay;
gains against first come, first served with LRU eviction):

| Configuration | Eviction | Scheduling order | Goodput gain | Mean latency | p99 first-token time | Worst first-token time |
|---|---|---|---:|---:|---:|---:|
| T#3 held-out, 1.365x | LRU | First come, first served | 0 (33.9%) | 10,102 ms | 15.9 s | 16.3 s |
| | LRU | Shortest prompt first | +52.5 pp | +0% | 132.9 s | 220.2 s |
| | LRU | Shortest prompt first, aged | +1.6 pp | +1% | 16.3 s | 22.2 s |
| | LRU | Returning sessions first | +9.8 pp | +8% | 21.4 s | 22.7 s |
| T#2 held-out, 8,000 blocks, 1.0x | LRU | First come, first served | 0 (61.7%) | 5,347 ms | 9.8 s | 10.3 s |
| | LRU | Shortest prompt first | +29.5 pp | −8% | 39.5 s | 217.1 s |
| | LRU | Returning sessions first | +11.9 pp | +47% | 28.3 s | 30.8 s |
| | Agent | First come, first served | +17.6 pp | −28% | 5.2 s | 5.7 s |
| | Agent | Shortest prompt first | +31.5 pp | −30% | 15.0 s | 94.3 s |
| T#1 held-out, 0.6x | LRU | First come, first served | 0 (55.1%) | 3,674 ms | 10.1 s | 12.2 s |
| | LRU | Shortest prompt first | −1.1 pp | +5% | 25.6 s | 177.7 s |
| | LRU | Returning sessions first | +8.9 pp | −11% | 25.6 s | 85.6 s |
| | Agent | First come, first served | +10.1 pp | −32% | 5.2 s | 6.3 s |
| | Agent | Returning sessions first | +13.6 pp | −31% | 13.1 s | 46.2 s |

- **With scheduling exposed, goodput is trivially gamed.** Shortest prompt first takes T#3 from 33.9% to 86.5%
  goodput with mean first-token time and mean latency unchanged: it moves all the waiting onto a few
  requests, whose first token comes up to 220 s late. A goodput-scored agent would find this in one
  submission.
- **Mean latency catches that case but not every case.** On T#3 it reports no gain, correctly. On T#2 it
  reports −8% while p99 first-token time goes from 9.8 s to 39.5 s. An objective for scheduling needs a
  tail term as well: mean latency, subject to p99 first-token time no worse than first come, first served.
- **Eviction is safer by construction.** No eviction policy in section 25 made a class of requests worse;
  an eviction policy cannot make a request wait behind another. A scheduling policy can.
- **Real scheduling headroom is not shown yet.** Returning sessions first helps T#1 (+8.9 pp, −11% latency
  with LRU; +3.5 pp on top of the agent's eviction policy with latency unchanged) but stretches the tail
  (p99 5.2 s to 13.1 s), and on T#2 it makes mean latency 47% worse. Aging removes shortest-first's
  starvation and its gain with it.

## 27. Agents scored on mean latency instead of goodput (4 December, midday)

Harness change: `agent/make_run.py --objective latency`. The task text, the score `./bin/submit` prints, the
"best so far" line and the final selection all use mean latency (arrival to last token, lower is better);
goodput by prompt length and by turn stays in each report. Default is still goodput. Two runs, same
settings as the round-b single agents (60-minute limit, 30 submissions; both stopped after about 10 minutes):
`runs/agents/t1-single-lat` (tune at 0.5x, 13,000 blocks) and `runs/agents/t2-single-lat` (tune at 1.0x,
8,000 blocks). One run each.

Held-out window, simulator, gain over LRU (goodput, mean latency):

| Trace, held-out | Load | LRU goodput | Goodput-scored agent (single, round b) | Latency-scored agent |
|---|---:|---:|---:|---:|
| T#1, 13,000 blocks | 0.45x | 87.2% | +1.8 pp, −6% | +1.9 pp, −6% |
| T#1, 13,000 blocks | 0.5x (tune rate) | 81.8% | +4.2 pp, −10% | +2.9 pp, −8% |
| T#1, 13,000 blocks | 0.55x | 69.6% | +8.6 pp, −19% | +6.5 pp, −16% |
| T#1, 13,000 blocks | 0.6x | 55.1% | +10.1 pp, −32% | +9.3 pp, −27% |
| T#1, 13,000 blocks | 0.65x | 42.4% | +9.1 pp, −47% | +9.4 pp, −46% |
| T#2, 8,000 blocks | 0.9x | 97.7% | +2.2 pp, −13% | +2.2 pp, −13% |
| T#2, 8,000 blocks | 1.0x (tune rate) | 61.7% | +16.1 pp, −26% | +16.4 pp, −27% |
| T#2, 8,000 blocks | 1.075x | 52.7% | +8.4 pp, −32% | +7.9 pp, −32% |
| T#2, 8,000 blocks | 1.15x | 49.0% | not run | +2.6 pp, −26% |

- On T#2 the two objectives give the same policy quality at every load.
- On T#1 the latency-scored agent is 0 to 2 pp of goodput and 0 to 5 points of latency behind. With one run
  per objective that is inside the spread between earlier runs of the same kind (round a against round b:
  0.4 to 3.5 pp), so it is not evidence that the objective costs anything.
- Tune scores: T#1 goodput 54.3% → 66.5% (goodput-scored: 68.2%), latency 3,391 → 2,634 ms. T#2 goodput
  69.0% → 84.1% (goodput-scored: 82.0%), latency 5,656 → 3,704 ms.
- `t1-single-lat` also tried `ls ../`; it was denied, as before.
- So for eviction, scoring on mean latency is a free change, and section 26 shows it is needed before
  scheduling is exposed (with a tail guard).

## 28. Spread across agent runs (4 December, afternoon)

`results/agent-runs.md` (`scripts/agent_runs_table.py`): every agent run's selected policy in each configuration,
with n, mean and sample SD. Held-out, simulator, goodput-scored runs:

| Configuration | n | Goodput gain over LRU | Lead over best hand-written | Runs that beat it | Range of goodput |
|---|---:|---:|---:|---:|---:|
| T#2 held-out, 8,000 blocks, 1.0x | 4 | +16.0 ± 1.2 pp | +4.5 ± 1.2 pp | 4 of 4 | 76.4 to 79.3% |
| T#1 held-out, 13,000 blocks, 0.6x | 4 | +7.5 ± 3.1 pp | +3.0 ± 3.1 pp | 3 of 4 | 58.6 to 65.2% |
| T#3 held-out, 13,000 blocks, 1.365x | 3 | +2.6 ± 0.8 pp | −0.7 ± 0.8 pp | 0 of 3 | 35.6 to 37.0% |

- The four runs per trace are not identical repeats (two harnesses, two rounds with different tune settings and
  simulator versions), so the SD is an upper mix, not pure run-to-run variation. Identical repeats have not been run.
- The "best agent" numbers in the summary are the top of these ranges.

## 29. Afternoon of 4 December: three-arm harness, baselines, new traces (simulator only)

**Built.** `aisim-sched/` now also lets a scheduling policy hold a request back (leave it out of its answer).
One policy object can decide both eviction and queue order (`run_replay.py --joint`). The agent harness has
three arms (`agent/make_run.py --arm kv | sched | both`), an optional data pack of heuristic results and a
traffic profile (`--sweep-pack`, built by `scripts/make_sweep_pack.py`), a queue runner (`agent/run_queue.sh`)
and a restart for runs that stop without submitting (`agent/retry_short.sh`). Parity with the validated
build still holds with the hook installed and unused (every field of 4,149 requests).

**Baselines** (`results/baselines.md`, `scripts/baselines_table.py`; held-out, gain over LRU with first come,
first served). New policies, all our re-implementations from the published algorithms:
`kvpolicy/policies/unicache_port.py` (UniCache's "SimpleHYBRID": task labels, per-task lognormal reuse times,
hit-efficiency weights), `kvpolicy/policies/continuum_style.py` (TTL retention by the paper's cost-benefit
rule, pinned sessions first, then program-level first come first served), `kvpolicy/sched/las.py`
(least attained service per session, no preemption), `kvpolicy/sched/oracle_sjf.py` (true output lengths).

| Policy | T#2, 1.0x | T#1, 0.6x | T#3, 1.365x | T#7, 0.6x | FreeInference, 3.0x | Chutes, 11x |
|---|---:|---:|---:|---:|---:|---:|
| LRU goodput | 61.7% | 55.1% | 33.9% | 67.6% | 52.2% | 59.6% |
| Output first | +7.5 | +2.4 | +3.1 | −1.2 | +0.7 | +1.6 |
| LFU | +11.5 | −10.9 | +0.6 | −18.8 | −14.0 | +2.3 |
| Task-aware (ours, labels) | +10.6 | +4.4 | +3.3 | −3.0 | +0.4 | −1.3 |
| UniCache, ported (labels) | +15.0 | +9.2 | +3.0 | +1.4 | −12.5 | −2.9 |
| OPT (oracle, eviction) | +28.0 | +37.3 | +15.1 | +28.1 | +34.3 | +7.1 |
| Returning sessions first | +11.9 (latency +49%) | +10.0 (−11%) | +10.8 (+9%) | +1.2 (−11%) | +6.5 (+52%) | +2.1 (−1%) |
| Continuum-style, as published | +14.2 (+21%) | +8.3 (−9%) | +11.5 (+2%) | −1.5 (−5%) | +6.8 (+36%) | +1.2 (−0%) |
| Shortest prompt first | +29.5 (p99 39.5 s) | −1.1 (25.6 s) | +52.5 (132.9 s) | −2.7 (3.9 s) | +10.3 (160.4 s) | +6.8 (3.6 s) |
| Oracle: shortest output first | +28.2 (latency −5%) | +2.0 (+3%) | +52.9 (−29%) | −0.7 (−5%) | +9.7 (−14%) | −0.6 (−4%) |

- The UniCache port is the strongest eviction baseline on the UniCache mixes (+15.0 and +9.2 pp, level with
  last night's agents) and the worst on FreeInference (−12.5 pp), where its task labels and fitted reuse
  times do not apply. It has not been checked against the original simulator.
- Continuum-style and its queue order raise goodput and stretch the tail: p99 first-token time roughly
  doubles to triples. They are built for whole-session completion time, which these tables do not measure.
- OPT shows large eviction headroom on five of six traces, FreeInference included (+34.3 pp).
- New traces: `traces/unicache-t7.*` (ALFRED and ShareGPT sessions of T#1), `traces/fi.*` (FreeInference
  coding agents, one hour to tune and the next hour held out, `scripts/convert_prefixcache.py`),
  `traces/ch.*` (Chutes chat, 90 minutes each). FreeInference has a cliff: LRU goodput is 85.6% at 3.4x and
  59.6% at 3.5x on the tune hour. Requests over the 32,768-token context are dropped (195 of 2,076).

## 30. Eight continuous hours of real coding-agent traffic: LRU collapses, joint agent policies do not (simulator)

Trace: FreeInference hours 48 to 55 (`traces/online/fi-h48-55.jsonl`, 12,074 servable requests), replayed as one
continuous workload, 13,000 blocks. Policies: LRU; the three eviction-only agent policies and the three joint
(eviction plus scheduling, latency-scored) agent policies from the new-trace runs, each tuned once on hour 50
replayed alone at 3.5x. Nothing was tuned on the continuous replay. `scripts/online_windows.py` gives the
per-hour numbers; runs are in `runs/online/static-*`.

LRU by arrival rate: fine up to 2.8x (goodput 93 to 99% in every hour); at 2.9x it collapses at the peak hour
(hour 50) and never recovers: hit ratio falls from 86% to 12%, goodput is 0% for the last five hours.

At 2.9x, goodput by hour (hours 48 to 55):

| Policy | 48 | 49 | 50 | 51 | 52 | 53 | 54 | 55 | Mean latency, all hours | Worst first-token time | Requests waiting over 30 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU | 99.1% | 98.4% | 8.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 97.6 s | 157.8 s | 72.4% |
| Agent, eviction only (3 runs) | 99.1% | 98.4 to 98.5% | 9.0 to 13.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 95.6 s (run 1) | 157.8 s | 71.8% |
| Agent, joint, run 1 | 98.8% | 98.3% | 89.7% | 95.8% | 99.1% | 98.5% | 98.9% | 99.2% | 4.4 s | 7.5 s | 0.0% |
| Agent, joint, run 2 | 99.1% | 98.3% | 91.5% | 95.9% | 99.0% | 98.4% | 98.9% | 99.3% | 4.3 s | 12.8 s | 0.0% |
| Agent, joint, run 3 | 99.1% | 98.3% | 90.4% | 96.0% | 99.0% | 98.5% | 99.0% | 99.3% | 4.3 s | 10.9 s | 0.0% |

- All three joint policies avoid the collapse, with no long waits. The eviction-only policies collapse exactly
  as LRU does: once the queue builds, an eviction policy cannot stop new requests from pushing out the blocks
  that waiting sessions are about to reuse.
- What the joint policies do (run 1's own description): keep the blocks of sessions that have a request
  waiting, admit requests whose session is cached first, and hold back a request whose uncached part would
  force those blocks out, for at most 5 s. This uses the hold-back added today.
- How far it reaches: this is one trace, at the edge of a cliff. At 3.0x one joint policy holds 22 to 43%
  goodput and the other two collapse as well. Measured as sustainable load, the gain is from 2.8x to 2.9x,
  about 4%. The collapse itself owes something to open-loop replay: arrivals do not slow down when the server
  falls behind.

## 31. Experiment 1 complete, with the tail-guarded objective and three new traces (simulator)

Tables: `results/summary-tables.md` (consolidated, `scripts/summary_table.py`), `results/arms.md` (every cell with tails,
`scripts/arms_table.py`), `results/baselines.md`. 72 runs on T#1 to T#3 (3 arms x 3 objectives, less the
eviction-only guarded cell, x 3 traces x 3 identical repeats), 18 with the heuristic data pack, 18 on new traces.

- **Eviction only.** Gain over LRU, mean ± SD of 3: T#2 +16.3 ± 0.7 pp, T#1 +10.4 ± 4.6, T#3 +2.7 ± 0.2,
  Chutes +3.9 ± 0.6, FreeInference +1.0 ± 0.7, T#7 +0.6 ± 0.8. Against the best hand-written policy on each
  trace, UniCache's ported policy included, the lead is between −2.4 and +1.3 pp: agents match the best
  baseline of each trace without task labels, and do not clearly beat it anywhere.
- **Headroom not captured.** OPT is +28 to +37 pp on T#1, T#7 and FreeInference; eviction-only agents take
  28%, 2% and 3% of it.
- **Scheduling, goodput-scored: gamed in every cell** (for example T#1: +41.5 pp goodput, mean latency five
  times LRU's, p99 first-token time 15 minutes).
- **Scheduling, latency-scored:** mean latency falls, the tail still grows 2.5 to 4 times on T#2 and T#3.
- **Both, mean latency with a p99 limit (p99 first-token time at most 10% above the starting policy's):**
  T#2 +22.2 ± 5.7 pp and −28% latency with p99 8.0 s (LRU 9.8 s); T#1 +8.2 ± 1.9 pp, −30%, p99 5.9 s;
  T#3 +9.6 ± 4.8 pp, −11%, p99 16.5 s (LRU 15.9 s). Against eviction only this adds goodput on T#2 and T#3
  and nothing on T#1, with the tail held.
- **Data pack:** no consistent effect on the outcome (better on T#2 for the joint arm, worse and noisier on
  T#3, the same elsewhere). Not made the default.
- **Runs that stopped without submitting:** 3 of 108, each after a first shell command that reached outside
  the workspace was refused and the agent took the shell to be unavailable. Restarted with
  `agent/retry_short.sh`; the task text now says a refusal does not mean that.
- **Correction to section 25:** agents can run read-only shell commands inside their workspace (about 3,000
  ran, about 325 were refused), not only `./bin/submit`. No command that ran referenced a path outside the
  workspace.

## 32. Online serving and experiential runs on FreeInference, and the guarded objective on the new traces (simulator)

**Setup.** FreeInference hours 48 to 55 as one continuous replay at 2.9x, 13,000 blocks (`results/online.md`,
`scripts/online_table.py`). A policy tuned on hour w is active during hour w+2 (`kvpolicy/policies/scheduled.py`
swaps policies on a warm cache); hours 48 and 49 run the default. Agents edit eviction and scheduling, are
scored on mean latency, and have 21 minutes (one hour of server time). Three repeats per arm; one continuous
replay per repeat. Runs: `runs/online-agents/` (`scripts/online_runs.sh`, `scripts/online_runs2.sh`).

Goodput over hours 50 to 55, by repeat:

| Arm | Repeat 1 | Repeat 2 | Repeat 3 | Mean latency | Requests waiting over 30 s |
|---|---:|---:|---:|---:|---:|
| Default throughout (LRU, first come first served) | 1.9% | | | 122.1 s | 91.1% |
| Tuned once on hour 48 at the serving rate | 1.9% | 1.9% | 1.9% | 122.1 s | 91.1% |
| Re-tuned every hour at the serving rate | 8.4% | 1.9% | 2.7% | 129.9 ± 14.6 s | 75.5 ± 16.9% |
| Re-tuned every hour at that hour's knee load, each run from the default | 96.6% | 96.7% | 3.2% | 41.0 ± 62.9 s | 29.6 ± 51.2% |
| The same, each run from the previous run's policy and notes | 96.4% | 96.4% | 96.3% | 4.7 ± 0.0 s | 0.0% |
| Reference, not online: tuned once on hour 50 at its knee, switched on at hour 50 | 3.5% | 96.6% | 96.6% | 41.5 ± 63.7 s | 29.3 ± 50.8% |

- At the serving rate the calm hours give the agent nothing to improve (tune latency moves by under 1%), it
  keeps the default, and the peak is met with LRU. Re-tuning does not help because the damage is done before
  a better policy arrives, and a collapsed server does not recover.
- Tuned at each hour's knee load (the lowest rate on a fixed grid at which LRU goodput on that hour, replayed
  alone, is under 80%: 14x, 4.5x, 3.5x, 3.0x, 5.5x, 7x for hours 48 to 53), policies avoid the collapse in
  5 of 6 runs. The policy that meets the peak (hour 50) was tuned on hour 48. Only the tuning replay uses the
  higher rate; this bends the "one multiplier for every window" rule for tuning, not for serving.
- **The experiential arm's 3 of 3 against 2 of 3 is not evidence for experience.** The policy that decides
  the outcome is the first of each chain, which has no predecessor: it is the same condition in both arms.
- The reference changed: active from the start of the replay all three hour-50 policies survive (section
  30); switched on at hour 50, one does not. A policy that builds its queue state as it goes can be switched
  in too late.

**What carrying over the previous policy and notes does, on the tuning replay** (mean latency against LRU, mean ± SD of 3):

| Hour tuned on | Best of run, from the default | Best of run, from the previous policy and notes | First scored submission, from the previous policy and notes |
|---|---:|---:|---:|
| 48 | −14 ± 3% | −15 ± 2% | no predecessor |
| 49 | −10 ± 3% | −12 ± 3% | −7 ± 2% |
| 50 | −41 ± 6% | −36 ± 5% | −12 ± 15% |
| 51 | −23 ± 4% | −40 ± 20% | −21 ± 5% |
| 52 | −17 ± 8% | −44 ± 13% | −34 ± 10% |
| 53 | −16 ± 4% | −22 ± 7% | −18 ± 4% |

- With experience the run ends at a better tune score on three of five hours and starts well ahead (its first
  submission already has −7 to −34%). These are scores on the window being tuned, so they are optimistic.
- On the hour each policy is deployed on, replayed alone, the two arms do not differ (mean latency change
  −2.7 ± 7.0% against −1.8 ± 7.5%, n = 15 each); most of those replays are either collapsed or calm.

**Guarded objective on the new traces** (both arms edited, mean latency with a p99 limit; goodput gain,
latency, p99 first-token time; 3 runs): T#7 +5.9 ± 8.7 pp, −24 ± 9%, 2.9 s (LRU 5.8 s); FreeInference at 3.0x
+4.5 ± 1.2 pp, −11 ± 3%, 39.7 s (LRU 42.7 s); Chutes +7.1 ± 0.2 pp, −6 ± 1%, 3.4 s (LRU 5.0 s). On five of
six traces the guarded joint agents beat eviction-only agents on goodput (T#1: 2.2 pp lower, inside the spread),
with a tail no worse than LRU's on the tune window (`results/summary-tables.md`, table B).

## 33. Evening of 4 December: session-level times, how sessions are replayed, new traces, Chutes online (simulator)

**How the simulator replays a session (checked request by request, T#2 and FreeInference).** A session's
first request arrives at its recorded time. Every later request is sent a fixed think time after the previous
answer ENDS: the recorded think time in the UniCache traces, the recorded gap between arrivals in the
FreeInference, Chutes and Bailian traces (an upper bound on think time, since that gap includes the original
server's service time). Arrival minus previous end minus think time is 0.0 ms for all 2,593 later turns of T#2
held-out and all 1,101 of FreeInference held-out. Consequences:

- Session completion time needs no simulator change. Completion time = server time (the sum of the session's
  request latencies) + a constant per session.
- The FreeInference collapse of section 30 is not an artefact of fixed arrival times within sessions: sessions
  already slow down when the server does. Only session starts are fixed. The caveat in
  `results/summary-2026-12-04.md` is corrected.
- Mean server time per session = mean request latency x requests per session. The mean is the latency
  objective already run; what is new is the spread across sessions and who pays.

**Session-level table:** `results/sessions.md` (`scripts/session_table.py`; `scripts/arms_table.py` now stores
per-session times with every held-out replay). Per trace, every baseline and agent cell: server time mean, p95,
p99, the mean over multi-turn sessions, the share of sessions at least 2x slower (and 2 s slower) than under
LRU, and completion time.

- **Eviction-only agents never make a session 2x slower** (0.0% on six of seven traces, 0.4% on FreeInference).
  Guarded joint agents: 0.0 to 0.3%. Goodput-scored joint agents: 3 to 7%, with p99 session time up 169 to 655%.
- **Continuum-style does what it was designed for and pays for it elsewhere.** Multi-turn sessions get faster
  (T#2 -35%, T#1 -24%, T#3 -31%, FreeInference -26%), single-request sessions wait behind them (25% of all
  sessions 2x slower on T#2, 31% on FreeInference), and the mean over all sessions gets worse (+21% on T#2,
  +36% on FreeInference).
- **On multi-turn session time, Continuum-style is ahead of the guarded joint agent on three traces** (T#2 -35%
  against -26 ± 3%, T#3 -31% against -8 ± 2%, FreeInference -26% against -8 ± 1%) and behind on two (T#1 -24%
  against -34 ± 2%, T#7 -5% against -25 ± 9%). On the mean over all sessions the agent is ahead on every trace.

**New objective: multi-turn session time** (`agent/make_run.py --objective session`: mean server time of
sessions with more than one request, no tail limit, which is the Continuum-style policy's own target). Nine
runs: T#2, T#3, FreeInference, joint arm, 3 repeats. Results below.

**New trace: Bailian coder** (Alibaba Qwen coding assistant, real arrivals and prefixes). Source: the UniCache
fork's converted 20-minute windows w3 (tune) and w4 (held-out), `scripts/convert_text_window.py`: 16-token hash
ids rebuilt from the token ids, sessions inferred from prompt-prefix containment (the windows carry no
conversation ids): 7,231 and 7,622 requests, 4,170 and 4,472 sessions, median prompt 4,942 tokens, median
output 449 tokens. The trace is far heavier than one GH200: the knee is at 0.14x (tune, LRU goodput 62.2%) and
0.12 to 0.13x (held-out, 74.8% and 46.1%); at 0.16x LRU collapses to 6%. Bailian thinking and Mooncake
toolagent are not in this project's folders (thinking: only in a SysPilot folder; Mooncake: 4.4 MB on GitHub).

**Chutes online, whole trace** (131 days, 503,547 requests with a known output length, 391,946 sessions; all of
`chutes-512.jsonl`). 19 weekly windows, 8x throughout, 13,000 blocks. Prompts are long (about 12,000 tokens on
average; about 20% of requests exceed the 32,768-token context and are dropped, as on the GPU), so one week is
about 150 to 600 M prompt tokens and takes one minute to replay without the Python hook and several with it.
Design (`scripts/online_weeks.sh`, `scripts/make_online_windows.py`, `scripts/online_weeks_table.py`):

- The policy for week k+1 is tuned by one agent (joint, mean latency with the p99 limit, 20 minutes) on the
  3,000 consecutive requests of week k, before its day 6, with the most prompt tokens per second. Fixed size
  keeps a tuning replay at 10 to 20 s; the busiest stretch is used because on FreeInference policies tuned on
  calm traffic at the serving rate were the default policy.
- Scoring: each week replayed whole, on its own, from an empty cache, with the policy in force.
- Arms: default; tuned once on week 0; re-tuned weekly from the default; re-tuned weekly from the previous
  policy and notes. 3 repeats. 54 + 51 agent runs.
- Default (LRU, first come first served) goodput by week at 8x: week 0 11% (collapsed), then 73, 42, 80, 91,
  71, 81, 82, 89, 92, 90, and 91 to 95% for weeks 11 to 18 (traffic falls by a factor of 20 over the trace).
  On the tuning slices: 1, 36, 3, 62, 83, 73, 75, 58, 84, 88, 78, then 90 to 95%.

**vLLM scheduling hook, drafted, not run on the cluster:** `gpu/sched_hook.py` (reorders `scheduler.waiting`
before each pass, hold-back by taking held requests off the queue for the pass), wired into `gpu/steplog.py`
(env `KVSIM_SCHED_ARGS`) and `gpu/replay_multi.sbatch` (`TRACE:POLICY:joint` or `TRACE:POLICY:<order>`). It
was exercised against a fake scheduler only. Planned jobs once a login exists (about 2 node-hours):
parity (`lru` against `lru:fcfs`), then LRU, `lru:sjf`, `continuum_style:joint` and
`agent_t2_both_latency_guard_r3:joint` on T#2 held-out (1.0x, 8,000 blocks), and the same four with
`agent_t1_both_latency_guard_r1:joint` on T#1 held-out (0.6x, 13,000 blocks). The agent policies are the
repeats with the best tune score. `aisim-sched-hook.patch` was regenerated and now includes hold-back.

**Agents scored on multi-turn session time against Continuum-style** (held-out, simulator, joint arm, change
against LRU with first come, first served; agent: mean ± SD over 3 identical repeats):

| Trace | Policy | n | Multi-turn sessions, mean server time | All sessions, mean | Sessions 2x slower than under LRU | p99 session time | Goodput gain |
|---|---|---:|---:|---:|---:|---:|---:|
| T#2, 1.0x | Continuum-style | 1 | -35% | +21% | 25.4% | -47% | +14.2 pp |
| | Agent, scored on multi-turn session time | 3 | -45 ± 1% | +60 ± 73% | 25.4 ± 23.7% | +33 ± 93% | +23.6 ± 8.5 pp |
| | Agent, latency with p99 limit | 3 | -26 ± 3% | -28 ± 4% | 0.0 ± 0.0% | -33 ± 10% | +22.2 ± 5.7 pp |
| T#3, 1.365x | Continuum-style | 1 | -31% | +2% | 0.1% | -23% | +11.5 pp |
| | Agent, scored on multi-turn session time | 3 | -44 ± 1% | +17 ± 15% | 10.4 ± 2.2% | +186 ± 51% | +50.6 ± 1.2 pp |
| | Agent, latency with p99 limit | 3 | -8 ± 2% | -11 ± 2% | 0.0 ± 0.0% | -2 ± 9% | +9.6 ± 4.8 pp |
| FreeInference, 3.0x | Continuum-style | 1 | -26% | +36% | 30.5% | -33% | +6.8 pp |
| | Agent, scored on multi-turn session time | 3 | -47 ± 18% | +19 ± 141% | 12.5 ± 17.7% | -49 ± 35% | +28.3 ± 19.1 pp |
| | Agent, latency with p99 limit | 3 | -8 ± 1% | -11 ± 3% | 0.1 ± 0.2% | -9 ± 2% | +4.5 ± 1.2 pp |

- Scored on the Continuum-style policy's own target, the agent beats it on all three traces, by 10 to 21 points.
- It pays the same price in the same place: single-request sessions wait. On T#3 the agent's collateral is
  larger than Continuum-style's (10% of sessions 2x slower against 0.1%); on T#2 and FreeInference it is similar
  on average and varies a lot between repeats.
- Which objective is right depends on who the server is for. No single policy here is best on both multi-turn
  session time and the mean over all sessions.

**Bailian coder results** (held-out window, simulator, 3 identical repeats per cell, gains against LRU with first
come, first served; `results/arms.md`, `results/baselines.md`, `results/summary-tables.md`):

| Load | LRU goodput | OPT (hit-maximizing) | Best hand-written eviction | Agent, eviction only, goodput-scored | Lead over best | Runs that beat it | Agent, both, latency with p99 limit | Continuum-style |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.13x | 46.1% | +7.2 pp | +4.4 pp (LFU) | +8.6 ± 1.2 pp, -10 ± 1%, p99 68.5 s | +4.2 ± 1.2 pp | 3 of 3 | +18.0 ± 5.9 pp, -14 ± 4%, p99 66.8 s | +10.4 pp, +1%, p99 109.9 s |
| 0.12x | 74.8% | +6.4 pp | +5.1 pp (LFU) | +7.9 ± 0.3 pp, -11 ± 1%, p99 24.4 s | +2.8 ± 0.3 pp | 3 of 3 | +12.1 ± 2.1 pp, -12 ± 0%, p99 27.8 s | +5.2 pp, -2%, p99 39.9 s |

- The largest eviction-only lead over the best hand-written policy of any trace so far, and it is not the
  "output first" artefact (output first alone: +0.2 pp at 0.13x). LRU's p99 first-token time: 77.0 s and 27.8 s.
- The agent is above OPT on goodput. OPT here replays Belady's rule on the block-use times recorded under LRU;
  it maximizes hits, not goodput, and its record goes stale once hits change when later turns arrive. It is a
  reference, not a bound.
- The policies with task labels (UniCache port, task-aware) lose here, as on FreeInference and Chutes: the
  labels do not exist for this traffic.
- Reach: one pair of 20-minute windows, loads within 0.02x of a collapse (LRU goodput falls from 75% to 5%
  between 0.12x and 0.15x on the held-out window), sessions inferred from prefixes.

## 34. Two more public traces, and an independent review of the code (4 December, evening; simulator)

**Traces** (`scripts/convert_public_trace.py`, raw files in `traces/raw/`, downloaded with Miguel's approval):

- **Mooncake toolagent** (`toolagent_trace.jsonl`, 4.4 MB, github.com/kvcache-ai/Mooncake): 23,608 requests in 59
  minutes, 512-token hash ids, no conversation ids. Tune = minutes 0 to 20, held-out = minutes 20 to 40 (7,268
  and 8,308 requests). Sessions inferred from prefixes (a block that at most two different blocks ever follow
  can link two requests): 9% of sessions have more than one request, the longest has 12. The file's arrivals
  are bucketed, about 20 requests on each 3 s tick; replayed as they are, LRU goodput is 24% even at 0.08x.
  Each tick's requests are spread uniformly over its 3 s (seed 0). Knee: tune 0.22x (LRU 62.6%), held-out
  0.2x and 0.22x (66.4% and 54.2%).
- **Bailian thinking** (`qwen_thinking_blksz_16.jsonl`, 27.9 MB, sha256 as in the repository's LFS pointer,
  github.com/alibaba-edu/qwen-bailian-usagetraces-anon, Apache 2.0): 10,812 requests in two hours, 16-token
  hash ids, real chat ids (a session is a chain of parent chats). Tune = hour 1, held-out = hour 2 (5,584 and
  5,228 requests). Median output 1,665 tokens, so decoding dominates. The hours differ: hour 1's knee is 0.1x
  (LRU 63.6%), hour 2's is 0.16x (60.3%; 86.8% at 0.14x). Agents tune at 0.1x and are scored at 0.14x and 0.16x.

**Results** (held-out, 3 identical repeats, against LRU with first come, first served):

| Trace, load | LRU goodput, p99 | OPT (reference) | Best hand-written eviction | Agent, eviction only | Lead over best | Agent, both, latency with p99 limit | Continuum-style |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bailian thinking, 0.16x | 60.3%, 214.2 s | +3.0 pp | +0.7 pp (output first) | +1.6 ± 0.5 pp, -3 ± 1% | +0.9 ± 0.5 pp, 3 of 3 | +12.6 ± 5.7 pp, -14 ± 6%, p99 340.8 ± 37.2 s | +0.5 pp, +1%, p99 227.4 s |
| Mooncake toolagent, 0.22x | 54.2%, 22.9 s | +1.9 pp | +0.9 pp (LFU) | +1.1 ± 0.3 pp, -5 ± 1% | +0.2 ± 0.3 pp, 2 of 3 | +6.3 ± 0.7 pp, -14 ± 1%, p99 15.9 ± 5.9 s | +0.9 pp, +1%, p99 31.7 s |

- Eviction has little to give on either trace (OPT +3.0 and +1.9 pp); the agents take about half of that.
- Joint guarded agents gain on both. **On Bailian thinking the gain comes with a worse tail on held-out:** p99
  first-token time 341 s against LRU's 214 s, worst 771 s against 235 s, and 1.5% of sessions 2x slower. The
  limit held on the tune hour at 0.1x; it is not enforced on held-out, and the held-out hour is scored at a
  different load. On Mooncake the tail improves.

**Independent review** (a Fable subagent, read-only, asked only for defects that could make a reported number
wrong). Nothing overturns a headline result. Findings and what was done:

| # | Finding | Effect on results | Action |
|---|---|---|---|
| 1 | The same policy on the same held-out trace can score differently when session ids are relabelled: the agent run (`result.json`) uses opaque ids, the tables use the original ids. 3 of 126 runs differ; the largest is `fi-both-session-r2`, 70.2% against 77.0% goodput (four labelings gave 70.2 to 77.7%). Cause: that policy breaks ties by session id. LRU is identical under every labeling. | A noise source the SD over repeats does not include, large only on overloaded windows. | Not fixed; stated as a limit. Tables keep the original ids. |
| 2 | OPT is not an upper bound: on Bailian coder an agent beats it on hit ratio (19.8 against 19.0%) as well as goodput. Its block-use record comes from LRU's timeline and goes stale when later turns arrive at other times. | "Headroom" and "share of headroom" are unreliable on every trace. | Columns renamed "OPT (a reference, not a bound)" and "agent gain as a share of OPT's". |
| 3 | The p99 limit is enforced on tune only. On held-out, 5 of 33 selected policies exceed 1.10x LRU's p99 (1.14 to 1.48x). On the Chutes tuning slices of weeks 0 to 2 LRU is collapsed, so the limit (hundreds to thousands of seconds) constrains nothing there. | "With the p99 limit" overstates what those runs guarantee. | Stated in the table headers; the Chutes table now counts weeks whose p99 exceeds 1.10x the default's. |
| 4 | Summary tables score at loads that differ from the tuning load on five traces. Baselines get the same loads, so rows are comparable. | None on comparisons. | Header now lists the tuning loads. |
| 5 | The "with task labels" baselines find no labels in FreeInference, Chutes, Bailian and Mooncake session ids: there they run as one task. | The column was misleading on those traces; leads over the best baseline are unchanged. | Column renamed and each such cell says so. |
| 6 | `baselines_table.py` could run two replays into one folder when the Continuum weight chosen on tune was 1.0; one "failed" row resulted. | None found: all 24 affected cells were re-run and are unchanged. | Fixed (each folder replayed once). The same overlap hit one cell tonight when two table builds ran at once; `arms_table.py` now lists any failed replay instead of dropping it. |
| 7 | `policy_check.py` allowed any `kvpolicy.*` import, which reaches the OPT policy, the output-length oracle and file access. No submission used it: all 6,757 `kvpolicy` import lines are the two interfaces or the heap helper, and no transcript shows a successful access outside the workspace (52 attempts were refused). | None. | Import list narrowed to those three modules (verdict unchanged on all 6,782 existing policies). |

Checked and found correct by the review: the two simulator builds give identical per-request results when no
scheduling policy is installed (native, LRU hook, `--sched-build`, `--sched fcfs`, `lru_fcfs --joint`); an
identity order is a no-op in the hook; no cached result is older than its trace; LRU agrees between the two
eval folders and with all 126 `result.json`; in the Chutes online run no policy sees its scoring week, all runs
are at 8.0x and 12,999 blocks, and no run kept the default; every converted trace is time-sorted within a
session. For `gpu/sched_hook.py` (never run on vLLM) the likeliest differences from the simulator: it shows the
whole waiting queue where the simulator hides requests not yet admissible this pass; a policy exception is
counted and the server carries on first come, first served, where the simulator fails the replay; `running`
and computed tokens are speculative under async scheduling.

## 35. Chutes online, whole trace: result (simulator, 8x, 13,000 blocks)

Setup as in section 33; table `results/online-chutes.md`. 105 agent runs (54 re-tuned from the default, 51 in three
experiential chains), none stopped early, none kept the default. Totals over weeks 1 to 18 (374,623 requests),
weighted by requests, mean ± sample SD of 3 repeats:

| Arm | Goodput | Gain over default | Mean latency | Weeks better by 1 pp or more | Weeks worse by 1 pp or more | Weeks with p99 over 1.10x the default's |
|---|---:|---:|---:|---:|---:|---:|
| Default (LRU, first come first served) | 80.2% | | 89.9 s | | | |
| Tuned once on week 0 | 84.0 ± 1.3% | +3.8 ± 1.3 pp | -42 ± 1% | 5.7 ± 2.3 | 3.7 ± 6.4 | 3.3 ± 2.3 |
| Re-tuned every week, from the default | 83.2 ± 0.3% | +3.0 ± 0.3 pp | -23 ± 15% | 6.7 ± 0.6 | 0.0 ± 0.0 | 2.0 ± 1.0 |
| Re-tuned every week, from the previous policy and notes | 83.1 ± 0.4% | +2.9 ± 0.4 pp | -21 ± 18% | 6.3 ± 1.5 | 0.7 ± 1.2 | 1.3 ± 0.6 |

- **Weekly re-tuning does not beat tuning once on this trace.** On goodput the arms are within each other's
  spread; on mean latency tuning once is ahead (-42% against -23%), because its policy, tuned on the collapsed
  peak of week 0, handles the two weeks with collapse episodes better (week 2: +22.7 pp against +10.8; week 5:
  latency -60% against -2%).
- **Re-tuning is the safer arm:** it is never 1 pp below the default in any week, while the tuned-once policy
  drifts 0.3 to 1.1 pp below it in the calm weeks 8 to 18 (one of its three repeats in most of them).
- **Carrying over the previous policy and notes changes nothing measurable** (+2.9 ± 0.4 against +3.0 ± 0.3 pp).
- Where the gain is: weeks 1, 2, 5 and 6 (default goodput 42 to 81%). In the eleven calm weeks (default 89 to
  95%) every arm is within about 1 pp of the default.
- Limits: one trace, one multiplier; weeks replayed independently from an empty cache; totals dominated by
  weeks 1, 2 and 5; the p99 limit constrains nothing on the collapsed tuning slices (section 34, finding 3).

## 36. Session-label noise, measured (simulator)

Follow-up to review finding 1 (section 34). `scripts/label_noise.py`, table `results/label-noise.md`: every selected
policy of the two headline cells (eviction only scored on goodput; both scored on latency with the p99 limit), on
all nine traces, replayed on the held-out window with the original session ids and under three relabelings.

- **All 54 policies give identical results under every labeling** (goodput range 0.00 pp, latency range 0.0%).
  LRU likewise. The spread these cells report across repeats (0.2 to 8.7 pp) is not label noise.
- The measurement does detect the effect where it exists: `fi-both-session-r2`, the policy the review flagged,
  gives 77.0%, 70.2% and 78.9% goodput at 3.5x under the same three labelings.
- So the label sensitivity is confined to a few policies outside the headline cells: 3 of 126 runs, two of them
  in the multi-turn-session objective on FreeInference. The FreeInference row of that objective (section 33)
  carries an extra few points of uncertainty; its spread across repeats is already ± 18 points.

## 37. A p99 limit checked at two loads (simulator)

Objective `latency_guard2` (`agent/submit.py`): every submission is replayed on the tune window as it is and with
arrivals 1.3x faster; it counts only if p99 first-token time is within 1.10x the starting policy's in both. Score:
mean latency of the first replay. Joint arm, 3 repeats, on the three traces where the one-load limit let a worse
tail through on held-out. Held-out, against LRU with first come, first served (`results/arms.md`):

| Trace, load (LRU p99) | Limit at one load: goodput, latency, p99 | Limit at two loads: goodput, latency, p99 |
|---|---:|---:|
| T#3, 1.365x (15.9 s) | +9.6 ± 4.8 pp, -11 ± 2%, 16.5 ± 4.0 s | +29.7 ± 12.8 pp, -24 ± 16%, 13.5 ± 0.5 s |
| T#7, 0.6x (5.8 s) | +5.9 ± 8.7 pp, -24 ± 9%, 2.9 ± 0.7 s | +1.9 ± 2.1 pp, -20 ± 2%, 2.6 ± 0.6 s |
| Bailian thinking, 0.16x (214.2 s) | +12.6 ± 5.7 pp, -14 ± 6%, 340.8 ± 37.2 s | +3.4 ± 1.5 pp, -3 ± 5%, 452.0 ± 119.0 s |

- **T#3: it works.** All three policies are under LRU's p99 on held-out (one of three was 1.31x with the one-load
  limit), and the goodput gain is larger, with a wide spread (+21, +24, +45 pp at the runs' own held-out replay).
- **T#7: the tail was already fine at 0.6x; the two-load runs are more alike** (SD 2.1 against 8.7 pp) and gain less.
- **Bailian thinking: it does not help.** The tail is worse than with the one-load limit, and 4.1% of sessions are
  2x slower. Cause: on its tune hour LRU's own p99 is 1,052 s (a collapse episode) and 1,968 s at 1.3x, so a limit
  "relative to the starting policy" allows almost anything, at either load. A relative limit needs a tune window on
  which the default is not already collapsed; here an absolute limit, or a calmer tuning load, would be needed.

## 38. Scheduling hook on real vLLM: parity (GPU, job 3727761, node gh037)

`gpu/sched_hook.py` was read against the cluster's vLLM source before running: `scheduler.waiting` is
`FCFSRequestQueue`, a deque consumed from the front, with preempted requests prepended; requests that hold KV
blocks wait in a second queue that is drained first. Reordering `waiting` before each `schedule()` is therefore
the same intervention as the simulator's hook.

Parity job: T#2 held-out, 1.0x, 8,000 blocks, LRU eviction; run 1 without the hook, run 2 with the hook and a first
come, first served order, same node, one after the other (`results/sched-transfer.md`, `scripts/sched_transfer.py`).

- The hook was asked in 11,973 scheduling passes, changed the queue in 0, held back 0 requests, gave 0 invalid
  answers, and cost 0.43 s of policy time in total. Longest queue seen: 68.
- Over the 3,641 requests that completed in both runs: goodput 53.6% and 55.7% (+2.1 pp), mean latency -5%, p99
  first-token time 10.8 and 9.7 s, hit ratio equal to 0.0 pp. With the queue never changed, that difference is
  run-to-run noise on one node; it is the noise floor for the transfer jobs.
- The simulator's LRU on the same requests: 56.4% goodput, 5,950 ms mean latency (GPU 6,442), p99 9.8 s (10.8),
  hit ratio 57.8% (57.7).

Mistake to record: the first attempt to queue the transfer jobs was typed through zsh with `$T2:lru`, which zsh
reads as a variable modifier; four corrupted lines reached queue.txt and the driver submitted one (job 3727826).
The lines were removed and the job cancelled while still pending (elapsed 00:00:00, no GPU time). Queue lines now
go to the cluster from a file. A backup of the queue from before the fix is `queue.bak-2345.txt` on the cluster.

## 39. A Glia-style team against one agent at an equal budget (simulator)

Design (`agent/run_glia.sh`; after Glia, arXiv 2510.27176, which has a Researcher and a Supervisor that asks
questions and adds no ideas): a **researcher** works in blocks of 6 submissions and must write a ledger entry before
each (hypothesis, change, prediction, who could lose; `./bin/submit` refuses without it); a **supervisor** reviews
after each block without reading code (who pays, is the evidence there, refuted predictions, dead mechanisms, fitted
constants); an **ablator** gets the last 6 submissions, removes one mechanism at a time, keeps a removal when mean
latency stays within 1% and the p99 limit holds, and writes `EXPLAIN.md`. One budget for the team: 30 submissions,
60 minutes. Each role call starts from the shared files, not from a kept context (Glia keeps one context).
Cell: joint arm, mean latency with the p99 limit; T#2, T#3, Bailian coder, Mooncake toolagent; 3 repeats.
Table: `results/multi-agent.md` (`scripts/glia_table.py`). Held-out, against LRU with first come, first served:

| Trace, load | Single agent: goodput gain, latency, p99 vs LRU's, lines of code | Team, final policy | Multi-context (3 x 10 submissions, n = 1) |
|---|---:|---:|---:|
| T#2, 1.0x | +22.2 ± 5.7 pp, -28 ± 4%, 0.81x, 155 lines | +18.9 ± 6.3 pp, -27 ± 3%, 0.75x, 48 ± 4 lines | +13.2 pp, -24%, 0.63x |
| T#3, 1.365x | +9.6 ± 4.8 pp, -11 ± 2%, 1.04x, 123 lines | +14.2 ± 10.3 pp, -12 ± 3%, 1.00x, 57 ± 39 lines | +3.5 pp, -9%, 0.89x |
| Bailian coder, 0.13x | +18.0 ± 5.9 pp, -14 ± 4%, 0.87x, 167 lines | +16.4 ± 3.8 pp, -12 ± 2%, 0.86x, 81 ± 36 lines | +17.7 pp, -12%, 0.90x |
| Mooncake toolagent, 0.22x | +6.3 ± 0.7 pp, -14 ± 1%, 0.69x, 96 lines | +4.6 ± 0.2 pp, -11 ± 1%, 0.84x, 32 ± 5 lines | +5.9 pp, -14%, 0.67x |

- **Score: no gain from the team.** On three traces team and single agent are inside each other's spread; on
  Mooncake the team is 1.7 pp lower. This matches what the earlier planner/coder/reviewer loop showed.
- **Size: the team's policies are less than half as long** (32 to 81 lines of code against 96 to 167), because the
  ablator removed 2 to 4 mechanisms in every run (33 removed, 63 kept over the 12 runs) and the final policy
  differs from the best submission in 11 of 12 runs. Held-out scores before and after ablation are the same within
  the spread (for example T#2 +18.6 and +18.9 pp), so the removed mechanisms were not carrying the result.
- **Legibility: every run leaves three files a reader can check.** `LEDGER.md` (28 to 30 entries per run: of 346
  predictions 182 were confirmed, 137 refuted, 27 unclear, so two in five ideas did not do what the agent
  expected), `SUPERVISOR.md` / `ANSWERS.md`, and `EXPLAIN.md` with each mechanism's measured contribution and the
  final policy in plain sentences. Example (Mooncake r3): "evict idle blocks by last use plus 60 s per past reuse;
  admit waiting requests by prompt length minus time waited", 30 lines, with output-first eviction and all
  measurement code removed as contributing nothing.
- **Multi-context with 10 submissions each is worse on two traces** (T#2, T#3): ten submissions are too few there.
- The ablator sometimes overrules its rule for a stated reason (Mooncake r3 kept aging although removing it stayed
  within 1%, because the worst first-token time tripled). That is the kind of judgment the supervisor asked for.
- Limits: the supervisor's effect is not separated from the ablator's (no ablation of the roles); role calls start
  from files, so the researcher re-reads its own notes each block; one cell; n = 3.

## 40. Scheduling gains transfer to the GPU: first job (T#2 held-out, job 3727828, node gh126)

1.0x, 8,000 blocks, three policies one after another on one node; 3,910 requests completed in all three runs and in
their simulator twins (`results/sched-transfer.md`). Against LRU with first come, first served in the same job:

| Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU eviction, shortest prompt first | +31.6 pp | +31.3 pp | -16% | -8% | 35.1 s | 40.5 s | +0.5 pp | +0.1 pp |
| Joint agent (`agent_t2_both_latency_guard_r3`) | +30.1 pp | +30.2 pp | -34% | -32% | 10.3 s | 10.3 s | +8.9 pp | +9.1 pp |

LRU itself: goodput 58.4% on the GPU and 59.4% in the simulator, p99 10.6 and 9.8 s, hit ratio 64.5 and 64.3%.

- Both scheduling policies gain on the GPU what the simulator predicted, to within 0.3 pp of goodput; the noise
  floor from the parity job is about 2 pp.
- The simulator also predicts the character of each policy: shortest prompt first buys its goodput with a tail
  three to four times LRU's (35 s measured, 40 s predicted), while the agent's joint policy keeps the tail at
  LRU's level (10.3 s both) and cuts mean latency by a third.
- Mean latency under shortest prompt first is the one visible miss (-16% measured, -8% predicted).
- Hook: asked in 11,725 and 9,970 passes, changed the queue in 1,621 and 1,097, no invalid answers, no hold-back
  used, 0.42 s of policy time per run.
- Reach: one trace, one node, one run per policy. The T#1 job and the Continuum-style jobs are queued behind it.

## 41. Which role of the team matters (simulator, 24 more runs)

Same cell and budget as section 39, with one role taken out: the team without its supervisor (researcher with
ledger, then ablator) and the team without its ablator (researcher with ledger and supervisor reviews, all 30
submissions for research). 3 repeats on the four traces. Final policy on held-out, against LRU with first come,
first served; lines of code of the final policy (`results/multi-agent.md`):

| Trace | Single agent | Full team | No supervisor | No ablator |
|---|---:|---:|---:|---:|
| T#2 | +22.2 ± 5.7 pp, 155 lines | +18.9 ± 6.3 pp, 48 lines | +19.2 ± 5.0 pp, 51 lines | +18.9 ± 5.7 pp, 81 lines |
| T#3 | +9.6 ± 4.8 pp, 123 lines | +14.2 ± 10.3 pp, 57 lines | +14.3 ± 11.0 pp, 46 lines | +20.0 ± 24.1 pp, 208 lines |
| Bailian coder | +18.0 ± 5.9 pp, 167 lines | +16.4 ± 3.8 pp, 81 lines | +16.8 ± 1.8 pp, 77 lines | +22.3 ± 7.0 pp, 191 lines |
| Mooncake toolagent | +6.3 ± 0.7 pp, 96 lines | +4.6 ± 0.2 pp, 32 lines | +6.2 ± 0.7 pp, 45 lines | +4.8 ± 0.2 pp, 74 lines |

- **The ablator is what makes the policies short.** With it, policies are 32 to 81 lines whether or not there is
  a supervisor; without it they are 74 to 208 lines, about the single agent's size.
- **The supervisor has no measurable effect** on score, tail or size: the team with and without it are inside each
  other's spread on every trace. Its reviews read sensibly (section 39) and the researchers answered them, but
  the outcome does not move. This differs from Glia's own report that removing the supervisor made runs plateau
  earlier; here each role call starts from files, and the single agent already uses most of its budget.
- **No arm beats the single agent on score** beyond the spread. Spending the ablator's six submissions on research
  instead gives the highest means on T#3 and Bailian coder, with the widest spreads (± 24 and ± 7 pp).
- So the cheapest version that keeps the benefit is **one agent plus an ablation pass**: same score, a policy a
  third to a half as long, and a table of what each mechanism contributes.
- A bug, found and fixed: in the first version the no-ablator arm still called the ablator when one submission was
  left unused (2 of 12 runs). Those two runs are scored on their best research submission; `agent/run_glia.sh` now
  skips the ablator when it is switched off.

## 42. Six repeats of the two headline cells (simulator, 54 more runs)

Three more identical repeats (r4 to r6) of "eviction only, goodput-scored" and "eviction and scheduling, mean
latency with the p99 limit" on all nine traces. All 54 finished with at least 5 submissions. Held-out, gain over
LRU with first come, first served (`results/summary-tables.md`, which now prints n in every agent cell):

| Trace, load | Eviction-only agent (n = 6) | Lead over best hand-written | Runs that beat it | Joint agent with p99 limit (n = 6) | Its p99 against LRU's |
|---|---:|---:|---:|---:|---:|
| T#2, 1.0x | +16.0 ± 0.7 pp | +0.9 ± 0.7 pp | 6 of 6 | +19.4 ± 4.9 pp, latency −25 ± 4% | 8.4 ± 3.6 s vs 9.8 s |
| T#1, 0.6x | +8.5 ± 3.8 pp | −0.7 ± 3.8 pp | 2 of 6 | +10.9 ± 5.5 pp, −34 ± 7% | 5.2 ± 1.2 s vs 10.1 s |
| T#3, 1.365x | +3.3 ± 0.7 pp | −0.0 ± 0.7 pp | 2 of 6 | +15.3 ± 7.2 pp, −12 ± 2% | 16.0 ± 2.8 s vs 15.9 s |
| T#7, 0.6x | +1.2 ± 1.0 pp | −1.8 ± 1.0 pp | 0 of 6 | +4.8 ± 5.7 pp, −23 ± 6% | 2.7 ± 0.6 s vs 5.8 s |
| FreeInference, 3.0x | +1.0 ± 0.8 pp | −0.7 ± 0.8 pp | 2 of 6 | +12.3 ± 13.4 pp, −23 ± 21% | 34.9 ± 12.9 s vs 42.7 s |
| Chutes, 11.0x | +3.9 ± 0.8 pp | +1.3 ± 0.8 pp | 6 of 6 | +8.8 ± 3.8 pp, −8 ± 2% | 3.4 ± 0.1 s vs 5.0 s |
| Bailian coder, 0.13x | +8.6 ± 1.0 pp | +4.2 ± 1.0 pp | 6 of 6 | +17.9 ± 4.1 pp, −13 ± 3% | 69.3 ± 2.9 s vs 77.0 s |
| Bailian thinking, 0.16x | +1.8 ± 0.4 pp | +1.2 ± 0.4 pp | 6 of 6 | +11.3 ± 5.2 pp, −14 ± 5% | 348.8 ± 46.2 s vs 214.2 s |
| Mooncake toolagent, 0.22x | +1.0 ± 0.4 pp | +0.1 ± 0.4 pp | 3 of 6 | +5.5 ± 2.0 pp, −12 ± 4% | 16.9 ± 4.8 s vs 22.9 s |

- **Eviction only:** the agent beats the best hand-written policy in all six runs on four traces (T#2, Chutes,
  Bailian coder, Bailian thinking), is level with it on four (T#1, T#3, FreeInference, Mooncake) and behind it on
  T#7 (0 of 6). On the three UniCache traces the best hand-written policy uses task labels. The n = 3 picture
  holds; the T#1 lead moved from +1.2 to −0.7 pp, inside its spread.
- **Joint with the p99 limit:** positive on every trace, and above the eviction-only agent on every trace (T#1
  inside the spread). Bailian thinking still breaks the tail (section 37). The spread is wide: see section 43.
- The mixed-n table had mislabelled its section C header ("over 3 runs") once two cells had six runs;
  `scripts/summary_table.py` now prints n per cell.
- Cost: the 54 runs took the weekly all-model usage from 35% to 47%.

## 43. Where the spread of the joint cell comes from: holding requests back (simulator)

FreeInference r6 scored +38.9 pp (goodput 52.2% → 91.0%, mean latency −65%, p99 9.0 s against 42.7 s, hit ratio
52.5% → 84.6%); the other five runs scored +3.4 to +12.0 pp. Checked before believing it:

- All 1,902 measured requests complete in both replays; no invalid queue answers.
- The policy admits a waiting request only when the blocks it needs fit into room that "costs nothing" (free
  blocks, output blocks, prompt blocks idle for more than 6 s), and otherwise leaves it waiting for at most 8 s.
  One switch removes that rule: without it the same policy scores **+5.7 pp** (hit ratio 55.2%). The hold-back is
  the whole effect: fewer sessions run at once, so they stop evicting each other's prefixes.
- A caveat on this trace: 10.1% of FreeInference requests are longer than Qwen3-32B's 40,960-token context
  (largest 146,171 tokens; the cache holds 208,000). The simulator serves them; real vLLM would refuse them. So
  this trace cannot be replayed on the GPU as it is, and its cache pressure is partly from requests this model
  could not serve. Share over the context on the other traces: Mooncake 1.8%, Bailian thinking 0.6%, Chutes
  0.2%, Bailian coder and the UniCache traces 0%.

Across all 54 joint runs (`results/hold-back.md`, `scripts/cross_apply.py`):

| Trace | Tuned agents, mean ± SD (n = 6) | Runs that hold back | Best run | FreeInference r6, unchanged | T#1 r4, unchanged |
|---|---:|---:|---:|---:|---:|
| T#2 | +19.4 ± 4.9 pp | 0 | r3: +28.5 pp | +8.1 pp | −3.2 pp |
| T#1 | +10.9 ± 5.5 pp | 2 | r4, holds back: +20.9 pp | +4.5 pp | (tuned here) |
| T#3 | +15.3 ± 7.2 pp | 0 | r5: +24.3 pp | +4.3 pp | −12.3 pp |
| T#7 | +4.8 ± 5.7 pp | 2 | r2, holds back: +15.9 pp | −0.1 pp | +11.1 pp |
| FreeInference | +12.3 ± 13.4 pp | 2 | r6, holds back: +38.9 pp | (tuned here) | +2.7 pp |
| Chutes | +8.8 ± 3.8 pp | 1 | r4, holds back: +16.6 pp | +6.1 pp | +13.0 pp |
| Bailian coder | +17.9 ± 4.1 pp | 3 | r3, holds back: +22.5 pp | −3.5 pp | −26.2 pp |
| Bailian thinking | +11.3 ± 5.2 pp | 1 | r1: +16.7 pp (p99 1.71x LRU's) | +0.0 pp | −8.8 pp |
| Mooncake toolagent | +5.5 ± 2.0 pp | 0 | r6: +7.4 pp | +1.7 pp | +0.2 pp |

- **11 of 54 runs hold requests back, and the best run does so on five of the nine traces** (T#1, T#7,
  FreeInference, Chutes, Bailian coder). On the three traces where no run tried it, the best run is a plain
  reordering. Holding back does not guarantee a good run (T#1 r2 +7.4 pp, Bailian coder r2 +11.3 pp).
- **The policies do not carry over unchanged.** FreeInference r6 on the other eight traces is below the tuned
  agents' mean on all eight; T#1 r4 loses to LRU on four of eight (Bailian coder −26.2 pp). The mechanism is
  shared, the thresholds are fitted to each trace's time scale. One discovered policy is not a new universal
  baseline; tuning per workload is what pays.
- For the talk: the wide spread of the joint cell is mostly whether a run finds cache-aware admission. A hint in
  the task text, or a team that keeps a mechanism list across runs, is the obvious way to narrow it. Not run.
- Reach: simulator only, one cell, six runs per trace; the two carried-over policies are the two largest
  hold-back wins, not a sample.

## 44. Scheduling transfer, more jobs (GPU; each job has its own LRU run on its node)

Same method as section 40 (`scripts/sched_transfer.py`, `results/sched-transfer.md`): gains against the LRU, first
come, first served run of the same job, over the requests that completed in every run of the job and in every
simulator twin. One run per policy.

**Job C, 3728375, node gh151: T#1 held-out, 0.6x, 13,000 blocks, 6,946 requests compared.** LRU: goodput 53.1%
on the GPU and 50.6% simulated; p99 first-token time 8.4 and 10.3 s.

| Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU eviction, shortest prompt first | +7.1 pp | +5.6 pp | −5% | −4% | 20.1 s | 35.0 s | +0.0 pp | +1.0 pp |
| Joint agent (`agent_t1_both_latency_guard_r1`) | +11.4 pp | +12.0 pp | −27% | −30% | 4.1 s | 4.9 s | +7.5 pp | +9.3 pp |

**Job B, 3728517, node gh113: T#2 held-out, 1.0x, 8,000 blocks, 3,913 requests compared.** LRU: goodput 56.3%
on the GPU and 59.4% simulated; mean latency 6,283 and 5,602 ms; p99 11.5 and 9.8 s.

| Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Continuum-style (eviction and queue order) | +16.1 pp | +15.1 pp | +13% | +21% | 25.3 s | 22.7 s | +2.3 pp | +2.6 pp |
| LFU eviction, first come first served | +3.2 pp | +12.2 pp | −17% | −21% | 7.0 s | 6.0 s | −7.5 pp | −5.8 pp |
| Eviction-only agent (`agent_t2_kv_goodput_r2`) | +19.3 pp | +18.1 pp | −34% | −28% | 5.1 s | 5.3 s | +4.9 pp | +5.0 pp |

- **Scheduling transfers on a second trace.** On T#1 the joint agent's goodput gain is +11.4 pp measured against
  +12.0 pp predicted, latency −27% against −30%, and it halves the tail on both (4.1 s against LRU's 8.4 s).
  Shortest prompt first gains goodput and pays in the tail on both, with the simulator overstating the tail
  (35.0 s predicted, 20.1 s measured).
- **The Continuum-style baseline transfers too,** including its cost: more goodput, higher mean latency and
  more than twice LRU's tail, on the GPU as in the simulator.
- **On T#2 hardware the ranking is the simulator's:** joint agent +30.1 pp with latency −34% and p99 10.3 s
  (job A, its own LRU run); eviction-only agent +19.3 pp, −34%, p99 5.1 s; Continuum-style +16.1 pp, +13%,
  p99 25.3 s. These are from two jobs on two nodes, each against its own LRU run, one run per policy; the
  run-to-run noise measured in section 38 is about 2 pp of goodput.
- **LFU's goodput does not reproduce.** +3.2 pp here against +12.2 pp simulated, and against +10.5 pp in the
  earlier GPU job on node gh072 (section 14). Its latency gain does reproduce (−17% here, −21% there and in the
  simulator), and its hit ratio falls further than predicted (−7.5 against −5.8 pp). This node's LRU run is 12%
  slower than the simulator, so more requests sit near the 2 s goodput threshold. One run; not chased further.

**Addendum to sections 39 and 41 (02:35 on 5 Dec).** `results/multi-agent.md` now uses all six single-agent runs
of the cell. Single agent (n = 6) against the team's final policy (n = 3), goodput gain and lines of code:
T#2 +19.4 ± 4.9 pp, 132 ± 37 lines against +18.9 ± 6.3 pp, 48 ± 4; T#3 +15.3 ± 7.2, 128 ± 12 against
+14.2 ± 10.3, 57 ± 39; Bailian coder +17.9 ± 4.1, 152 ± 35 against +16.4 ± 3.8, 81 ± 36; Mooncake +5.5 ± 2.0,
93 ± 25 against +4.6 ± 0.2, 32 ± 5. The conclusion is unchanged: level on score, policies a third to a half as
long.

**Job D, 3728861, node gh141: T#1 held-out, 0.6x, 13,000 blocks, 7,148 requests compared.** LRU: goodput 54.6%
on the GPU and 49.3% simulated; p99 8.1 and 10.4 s.

| Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Continuum-style (eviction and queue order) | +4.9 pp | +7.4 pp | −3% | −1% | 22.4 s | 30.4 s | +3.1 pp | +5.6 pp |

- On T#1 hardware the joint agent (job C: +11.4 pp, latency −27%, p99 4.1 s against LRU's 8.4 s) is ahead of
  the Continuum-style baseline (+4.9 pp, −3%, p99 22.4 s against LRU's 8.1 s), as the simulator predicted
  (+12.0 against +7.4 pp). Two jobs, two nodes, one run each.
- The simulator overstates the Continuum-style gain here by 2.5 pp and the tail by 8 s; direction and ranking
  hold.

**Job E, 3728965, node gh152: Bailian coder held-out, first 150 s of the window, 0.12x, 13,000 blocks, 947
requests compared.** The first real (non-UniCache) trace with a scheduling policy on hardware. One run per policy.

| | LRU goodput | LRU mean latency | LRU p99 first-token time | LRU median inter-token time | Agent: goodput gain | mean latency | p99 against LRU's | hit ratio gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPU, 0.12x | 38.2% | 47.7 s | 47.5 s | 44.2 ms | +20.3 pp | −19% | 1.22x (58.2 s) | +8.0 pp |
| Simulator, 0.12x (the twin) | 74.8% | 26.7 s | 21.4 s | 27.0 ms | +10.3 pp | −11% | 1.49x (31.9 s) | +8.4 pp |
| Simulator, 0.14x | 38.9% | 44.0 s | 49.1 s | 37.4 ms | +21.0 pp | −17% | 1.26x (61.7 s) | +7.5 pp |
| Simulator, 0.16x | 18.8% | 80.2 s | 115.9 s | 39.1 ms | +11.6 pp | −16% | 1.09x (126.6 s) | +7.6 pp |

Agent: `agent_bc_both_latency_guard_r3` (eviction and queue order; it holds requests back: the hook was asked
15,265 times, changed the queue 14,791 times, 0 invalid answers).

- **Direction transfers.** On hardware the joint agent raises goodput by 20.3 pp and cuts mean latency by 19%,
  and it lengthens the tail (p99 1.22 times LRU's), as the simulator said it would.
- **The level does not, at the same nominal load.** The GPU is slower than the simulator on this trace: LRU's
  median inter-token time is 44 ms against 27 ms, and 58% of requests miss the 2 s first-token target against
  22%. The timing model was fitted on the UniCache traces; these requests have long answers (820 output tokens
  on average), so many decode at once.
- **A load shift of about 15% reconciles them.** The simulator at 0.14x matches the GPU at 0.12x on every
  column: LRU goodput 38.9 against 38.2%, latency 44.0 against 47.7 s, p99 49.1 against 47.5 s; agent gain
  +21.0 against +20.3 pp, latency −17 against −19%, p99 1.26x against 1.22x. The 0.14x was picked after seeing
  the GPU numbers, from a scan of five loads (0.14 to 0.24x; `runs/stage3-sim/bc-load-match/`), so this is a
  fit with one free parameter, not a prediction. The trace also sits on a steep knee: LRU goodput falls from
  75% to 39% to 19% between 0.12x, 0.14x and 0.16x in the simulator, so a small speed error moves the level a lot.
- For the talk: on this trace the simulator predicts the sign and, after a 15% load correction, the size. The
  simulator's Bailian coder numbers at a nominal load should be read as "a load about 15% lower on hardware".
  Whether the same shift holds on the other long-answer traces (Bailian thinking, Mooncake) is untested.

**Job F, 3729230, node gh058: T#2 held-out, 1.0x, 8,000 blocks, 4,000 requests compared.** The team's final T#2
policy (`agent_t2_both_latency_guard_glia_r3`, 66 lines with comments: three eviction tiers and a 10 s head
start for sessions with nothing cached). LRU: goodput 55.9% on the GPU and 60.3% simulated; p99 12.4 and 9.8 s.

| Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Team's policy (eviction and queue order) | +29.1 pp | +27.0 pp | −39% | −31% | 10.8 s | 10.1 s | +8.2 pp | +8.0 pp |

- The short, explained policy transfers: +29.1 pp on hardware against +27.0 pp simulated, with a tail no longer
  than LRU's on the same node (10.8 against 12.4 s). The hook was asked 10,710 times and changed the queue 742
  times, with no invalid answer.
- It is level on hardware with the single agent's policy of job A (+30.1 pp, 151 lines of code against 48; two
  jobs on two nodes, one run each, noise about 2 pp).

**All scheduling-transfer jobs of the night** (one run per policy; gain is against the LRU run of the same job):

| Job | Trace | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator |
|---|---|---|---:|---:|---:|---:|
| A | T#2 | shortest prompt first | +31.6 pp | +31.3 pp | −16% | −8% |
| A | T#2 | joint agent (single) | +30.1 pp | +30.2 pp | −34% | −32% |
| F | T#2 | joint agent (team) | +29.1 pp | +27.0 pp | −39% | −31% |
| B | T#2 | Continuum-style | +16.1 pp | +15.1 pp | +13% | +21% |
| B | T#2 | eviction-only agent | +19.3 pp | +18.1 pp | −34% | −28% |
| B | T#2 | LFU | +3.2 pp | +12.2 pp | −17% | −21% |
| C | T#1 | shortest prompt first | +7.1 pp | +5.6 pp | −5% | −4% |
| C | T#1 | joint agent (single) | +11.4 pp | +12.0 pp | −27% | −30% |
| D | T#1 | Continuum-style | +4.9 pp | +7.4 pp | −3% | −1% |
| E | Bailian coder slice | joint agent (single) | +20.3 pp | +10.3 pp (+21.0 pp at a 15% higher load) | −19% | −11% (−17%) |

Eight of the nine goodput gains on the UniCache traces are within 2.5 pp of the simulator; LFU is the exception
(9 pp). The Bailian coder slice needs a 15% load correction. Total GPU time for these jobs and the parity
job: 4.6 node-hours on one GPU each.

## 45. Bailian thinking: a calmer tuning load does not rescue the tail limit (simulator, 3 runs)

Question left open by section 37: the joint agents break the held-out tail on Bailian thinking (p99 1.4 to 2.0
times LRU's) although every selected policy is inside the limit (1.10 times LRU's p99) on the tune window.

What the tune window looks like under LRU (`runs/bt-load-scan`):

| Tune load | Goodput | Mean latency | p99 first-token time |
|---|---:|---:|---:|
| 0.05x | 93.0% | 70 s | 322 s |
| 0.07x | 81.3% | 93 s | 437 s |
| 0.08x | 70.6% | 131 s | 490 s |
| 0.1x (used so far) | 63.6% | 239 s | 1,053 s |

Held-out at 0.16x under LRU: 60.3%, 96 s, 214 s. So at 0.1x the tune hour is far deeper in overload than the
held-out hour, and all submissions of the six runs sit within 0.98 to 1.08 times LRU's p99: the limit never
binds. Free check before spending runs: the six selected policies replayed on the tune window at 0.07x are at
1.04 to 1.28 times LRU's p99, and four of six would be rejected. That looked promising, so three new runs were
tuned at 0.07x (`runs/bt-calm`, same cell, 26 to 30 submissions used).

| Tuned at | n | Tune p99 against LRU's | Held-out 0.16x: goodput gain | Mean latency | p99 against LRU's | Held-out 0.14x: goodput gain | p99 against LRU's |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.1x | 6 | 1.03 to 1.08x | +11.3 ± 5.2 pp | −14 ± 5% | 1.63 ± 0.22x | +3.3 ± 2.0 pp | 1.13 ± 0.07x |
| 0.07x | 3 | 1.00 to 1.05x | +9.5 ± 3.0 pp | −9 ± 1% | 1.88 ± 0.23x | +3.0 ± 1.0 pp | 1.14 ± 0.21x |

- **Negative result.** The new runs respect the limit where it now binds (tune p99 1.00 to 1.05 times LRU's) and
  still run the held-out tail to 1.64 to 2.09 times LRU's, no better than before. The worst first-token time on
  held-out is about twice LRU's in all three runs, against 1.07 to 1.20 times on the tune window.
- So on this trace the tail does not carry from one hour to the next: a p99 limit checked on the tune hour, at
  either load, or at two loads (section 37), does not protect the next hour. None of the three policies holds
  requests back; the reordering itself starves something in the second hour that the first hour does not have.
- What this leaves for Bailian thinking: report the joint cell with its tail, or use the eviction-only agent
  (+1.8 ± 0.4 pp, p99 0.96 times LRU's). A limit on the worst wait built into the policy (a hard age cap enforced
  by the harness, not learned) is the untested alternative. Not run.
- Reach: one trace, three runs, simulator.

## 46. Bailian thinking: a waiting-time cap enforced outside the policy (simulator, no new agent runs)

Question: sections 37 and 45 showed that a p99 limit checked on the tune hour does not protect the held-out hour
on this trace. Does a hard cap on waiting time, enforced by the harness and not by the policy, protect it, and
what does it cost?

Setup: the six selected policies of the cell "eviction and scheduling, mean latency with the p99 limit" (tuned at
0.1x), unchanged except for a wrapper around their queue order: a request that has waited longer than the cap is
admitted first, oldest first, whatever the policy answered. Eviction is untouched. Held-out, 0.16x, 13,000
blocks. LRU with first come, first served: goodput 60.3%, mean latency 96.1 s, p99 first-token time 214.2 s,
longest 234.5 s. `scripts/age_cap.py`, `results/age-cap.md`, replays in `runs/age-cap/`.

| Cap on waiting time | n | Goodput gain | Mean latency | p99 first-token time against LRU's | Longest first-token time against LRU's | Policies within 1.10x of LRU's p99 |
|---|---:|---:|---:|---:|---:|---:|
| none (as tuned) | 6 | +11.3 ± 5.2 pp | −14 ± 5% | 1.63 ± 0.22x | 3.43 ± 1.07x | 0 of 6 |
| 30 s | 6 | +3.5 ± 1.6 pp | −3 ± 1% | 0.99 ± 0.02x | 1.01 ± 0.03x | 6 of 6 |
| 60 s | 6 | +3.7 ± 2.1 pp | −1 ± 2% | 1.04 ± 0.02x | 1.09 ± 0.03x | 6 of 6 |
| 120 s | 6 | +5.1 ± 2.7 pp | −1 ± 2% | 1.07 ± 0.05x | 1.19 ± 0.06x | 4 of 6 |
| 240 s | 6 | +7.9 ± 5.1 pp | −8 ± 6% | 1.19 ± 0.04x | 1.27 ± 0.07x | 0 of 6 |

- **The cap protects the tail.** With a cap of 30 or 60 s all six policies are inside 1.10 times LRU's p99, and
  the longest wait falls from 3.4 times LRU's to 1.0 to 1.1 times.
- **It costs about two thirds of the goodput gain and nearly all of the latency gain.** +3.5 to +3.7 pp instead
  of +11.3 pp; mean latency −1 to −3% instead of −14%. On this overloaded hour most of the joint policies' gain
  was bought by making long requests wait.
- **What is left is still about twice the eviction-only agent** (+1.8 ± 0.4 pp at 0.96 times LRU's p99, section
  42), at an equal tail.
- **It is not clearly ahead of the hand-written aged queue order.** Shortest prompt first with aging (LRU
  eviction) gives +2.2 pp at 1.05 times LRU's p99 on the same replay (mean latency +1%), inside the capped
  agents' spread (SD 1.6 to 2.1 pp). Plain shortest prompt first gives +19.0 pp at 3.27 times LRU's p99: on this
  hour goodput can be bought with the tail by any policy.
- **Scope.** The caps were scanned on the held-out hour; none was chosen on the tune hour. Choosing the cap on
  tune would fail for the reason of section 45 (at the tune load the limit never binds, so "no cap" would be
  picked). A cap is therefore an operator setting, like a service target, not something the agent tunes. The
  policies were not re-tuned with the cap in place; an agent that knows the cap might recover part of the loss.
  One trace, one load, simulator only.

## 47. Night of 5 to 6 December: levers, team as default, clairvoyant reference, whole-engine agent, drift loops

Full record: `results/night-2026-12-06.md` (a hand-written summary, then every table; built by
`scripts/build_night_report.py`). About 113 agent runs on the laptop and 5 GPU jobs (4.2 GPU-hours). "Part" below
refers to that file. Gains are against LRU with first come first served on the same replay; simulator, held-out,
unless the row says GPU.

| # | Question | Answer | Part |
|---:|---|---|---:|
| 1 | Does adding scheduling to eviction help? | Yes on 7 of 9 traces (both better than eviction only); level on T#2 and Bailian thinking (faster there, but the tail goes over the limit) | 1 |
| 2 | Does exposing both help over exposing scheduling alone? | On 4 of 9 traces (T#1, T#7, Chutes, Bailian coder); level on 5. Never worse | 1 |
| 3 | Did the joint agents use both halves? | Single agents: 40 of 54 policies use both, 7 eviction only, 7 queue order only, 0 neither. On T#3 they under-use scheduling: +15.3 pp jointly against +29.7 pp for scheduling-only agents | 1, 2 |
| 4 | Can the team be the default instead of a single agent? | On goodput yes: within one single-agent SD on all nine traces, with policies about half the size. On latency it is more than one SD behind on Chutes and Bailian thinking | 3 |
| 5 | Does the team structure alone stop tail gaming? | No. With a raw goodput score the team gains +61.8 pp on T#3 with p99 first-token time 19x LRU's, like single agents (27x). The score stops it, not the roles | 4 |
| 6 | Does the timing fit matter for tuning? | On T#2, less than expected: a team tuned in the untuned simulator gains +22.7 ± 7.0 pp in the fitted one (fitted team: +18.9 ± 6.3), but one of three policies breaks the tail (3.03x). Its best policy transfers to the GPU (+27.1 pp, p99 0.80x) | 4, 6 |
| 7 | How far are agents from a clairvoyant policy? | Far on the UniCache traces and FreeInference (agents +5 to +19 pp against +29 to +56 pp); at or above it on Chutes, Bailian coder and Bailian thinking | 5 |
| 8 | Do team policies hold on the real GPU? | T#2 yes (+32.1 pp GPU against +28.1 pp simulator). Bailian coder yes on goodput, but p99 1.39x. T#1 only partly (+5.7 against +14.2 pp, p99 1.82x). T#3 no on goodput (+2.3 against +16.8 pp), yes on latency (-13% against -14%) | 6 |
| 9 | Does our small interface cost anything against an agent that edits the whole engine? | Not on the score: -11 ± 2% latency against the team's -12 ± 3% on T#3. On goodput the whole-engine agent is ahead, +25.2 ± 5.4 against +14.2 ± 10.3 pp (1.6 standard errors) | 7 |
| 10 | Does a weekly drift check with a gate and memory pay? | It is safe and cheap but leaves gain behind: +1.4 ± 1.0 pp with 6.7 team runs, against +3.0 ± 0.3 pp for re-tuning every week (18 runs) and +2.0 ± 1.5 pp for keeping the first accepted policy | 8 |
| 11 | Hourly drift check: which settings, and does a one-hour team re-tune help? | Check hourly, confirm after 3 degraded checks, 6-hour lookback. A team re-tune was ready within the hour and passed the gate in 3 of 3 loops, but it did not beat a library switch on goodput (82.1% against 82.0%), and at the one drift point studied in depth none of 12 team policies beat the deployed one. Experience notes: no measured effect | 9 |

- **Incidents:** the weekly drift loop was restarted at 00:41 after a review found two bugs (three week-0 runs lost,
  kept in `runs/online-agents/aborted-0034-*`, in no table); one GPU run died on a policy's own `stats()` (hooks
  now catch it; re-run in job 3735490); the hourly closed loop has one team re-tune per repeat instead of two.
- **Not run:** scheduling only at n = 6 on the production traces, the tail-auditor side test, the hourly loop
  without experience notes (usage budget).
