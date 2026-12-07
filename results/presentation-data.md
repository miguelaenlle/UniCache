# Presentation data: every current result in one file

Built 2026-12-06 05:17 by `scripts/build_presentation_data.py` from the files named in each part. Do not edit by hand; edit
the source file or its script and rebuild. Project: coding agents that write prefix-cache (KV cache) eviction and
request-scheduling policies for an LLM server (CS 498). All paths are relative to `kv-sim2real/`.

## 0. Read this first

### Setup

- **Simulator:** AISim v0.14.0 with our eviction hook and a queue-order hook. Its timing model was fitted to one
  GH200 (`models/gh200-qwen3-32b-fp8-v4.json`, Part 13).
- **Real system ("GPU"):** vLLM 0.33.0, Qwen3-32B-FP8, one NVIDIA GH200 on DeltaAI, 32 running sequences, 8,192
  tokens per pass, 16-token KV blocks. The same policy file runs in both through a hook.
- **Reference point:** LRU eviction with first come, first served admission (vLLM's default). Every gain in this
  file is against it on the same replay; on the GPU, against the LRU run of the same job on the same node.
- **Goodput:** share of requests with first token within 2 s and mean gap between tokens within 50 ms.
  **Mean latency:** arrival to last token. **p99 first-token time:** the tail. **Hit ratio:** share of prompt
  tokens served from the cache. Gains are in percentage points (pp); latency changes in percent.
- **Load "Nx":** multiplier on the trace's arrival rate. Each trace is scored near its knee, the load where LRU
  starts to miss the targets (table below). Later turns of a session are sent after the previous answer ends.
- **Agent:** one Claude (Opus) command-line agent edits `policy.py`, submits it to the simulator on a tune
  window, reads a report, and repeats: 30 submissions and 60 minutes. Its best tune submission is scored once on
  a held-out window it never saw. Arms: it may edit eviction only, scheduling (queue order) only, or both.
  Scores: goodput; mean latency; mean latency with a p99 limit (p99 first-token time at most 1.10 times LRU's
  on the tune window).
- **n and SD:** n identical repeats of an agent run; sample SD over them. A hand-written policy has one value.
- **OPT:** Belady's rule on block-use times recorded under LRU. It maximizes hits; it is a reference, not an
  upper bound on goodput, and agents can exceed it.

### Traces, held-out windows and the load each is scored at (LRU from the cached simulator replay)

| Trace | Held-out window | Cache, blocks | Load | Requests | LRU goodput | LRU mean latency | LRU p99 first-token time |
|---|---|---:|---:|---:|---:|---:|---:|
| T#2 | T#2 held-out | 8,000 | 1.0x | 4,149 | 61.7% | 5.3 s | 9.8 s |
| T#1 | T#1 held-out | 13,000 | 0.6x | 11,188 | 55.1% | 3.7 s | 10.1 s |
| T#3 | T#3 held-out | 13,000 | 1.365x | 2,052 | 33.9% | 10.1 s | 15.9 s |
| T#7 (multi-turn only) | T#7 held-out (ALFRED and ShareGPT only) | 13,000 | 0.6x | 10,463 | 67.6% | 2.3 s | 5.8 s |
| FreeInference (coding agents) | FreeInference held-out (coding agents, next hour) | 13,000 | 3.0x | 1,902 | 52.2% | 19.8 s | 42.7 s |
| Chutes (chat) | Chutes held-out (chat, next 90 minutes) | 13,000 | 11.0x | 2,331 | 59.6% | 4.4 s | 5.0 s |
| Bailian coder | Bailian coder held-out (coding assistant, next 20 minutes) | 13,000 | 0.13x | 7,620 | 46.1% | 41.3 s | 77.0 s |
| Bailian thinking | Bailian thinking held-out (reasoning chat, second hour) | 13,000 | 0.16x | 5,161 | 60.3% | 96.1 s | 214.2 s |
| Mooncake toolagent | Mooncake toolagent held-out (tool agents, next 20 minutes) | 13,000 | 0.22x | 8,082 | 54.2% | 10.3 s | 22.9 s |

T#1, T#2, T#3: the UniCache trace mixes. T#7: the ALFRED and ShareGPT sessions of T#1. The other
five are public production traces (provenance in Part 14, log sections 29, 33 and 34).

### Which numbers are current

- Part 15 is the night of 5 to 6 December; its first block is a hand-written summary of that night's answers.
- Part 1 (`results/summary-tables.md`) is the headline simulator table, with n = 6 for the two main cells. Where
  a log section before section 42 (Part 14) gives a different value for the same cell, it was computed from the
  first three runs: use Part 1.
- GPU results are in Part 5 (eviction policies, night of 3 to 4 December) and Part 6 (scheduling and joint
  policies, nights of 4 to 6 December). Rows marked "first hook" in Part 5 used a hook with a bug in block ids and
  are excluded from its error summary.
- Not included because superseded: `results/summary-2026-12-04.md`, `results/agent-runs.md`,
  `results/stage1.md`, `results/stage3-before-reject-fix.md`, `results/policy-table*.md`, log sections 1 to 24
  (the chronological record of the first GPU night; its summary is the first block of Part 14).
- Earlier project results (hit ratio only, Llama-3.2-1B, A100) are in `../docs/mid-semester-report.txt`.

### Claims and where their data is

| Claim | Part |
|---|---|
| Agents against hand-written eviction policies, nine traces | 1 (section A), 3 |
| Exposing scheduling to the agent helps; the tail needs a limit | 1 (section B), 2 |
| Where the joint cell's spread comes from: holding requests back | 4, 14 (section 43) |
| Simulator gains transfer to the GPU | 5, 6, 14 (sections 40 and 44) |
| A team of agents: same score, shorter and explained policies | 7, 8, 14 (sections 39 and 41) |
| Online serving: tuned once goes stale, re-tuning does not | 9 |
| Online serving with a drift check, a deploy gate and memory (weekly and hourly) | 15 |
| Which lever matters (eviction, scheduling, both) and what joint agents used | 15 |
| A clairvoyant joint reference; an agent that edits the whole engine | 15 |
| Who pays for the gain; session-level times | 10, 11 |
| Negative results: Bailian thinking's tail | 12, 14 (sections 37, 45, 46) |
| How the simulator was fitted and how far off it is | 13 |

### Weak spots (say them on the slide or leave the claim out)

- GPU evidence covers three UniCache mixes (T#1, T#2, T#3) and one 150 s slice of one production trace
  (Bailian coder). On T#3 the goodput gain does not transfer (+2 to +5 pp on the GPU against +16 to +19 pp
  simulated; latency does). One run per policy per job; two identical runs on one node differ by about 2 pp of goodput.
- On the Bailian coder slice the simulator is about 15% too fast: the GPU at 0.12x matches the simulator at
  0.14x. That load was fitted after seeing the GPU numbers. LFU's goodput gain did not reproduce in one GPU job
  (+3.2 pp against +12.2 pp simulated; an earlier job on another node gave +10.5 pp).
- The joint cell (both, mean latency with the p99 limit) has a large spread on some traces (SD up to 13.4 pp on
  FreeInference). The p99 limit is enforced on the tune window only; on Bailian thinking it does not hold on
  held-out (p99 1.63 times LRU's).
- Eviction-only agents are ahead of the best hand-written policy on four of nine traces, level on four, behind
  on one. "Best hand-written" is picked on the held-out window, which favours the baseline.
- Online serving, session times, the whole-engine agent and all nine-trace tables are simulator only. Of the
  team's policies, five ran on the GPU, one or two runs each (Part 6).
- The team comparison has n = 3 team runs per trace on all nine traces. The team's mean goodput gain is below
  the single agent's on all nine, inside one single-agent SD each time (Part 7, Part 15).

### Parts

| Part | Content | Source |
|---:|---|---|
| 1 | Headline simulator tables: agents against baselines, what the agent may edit, heuristic data | `results/summary-tables.md` |
| 2 | Every agent cell in full (arm x score), per trace | `results/arms.md` |
| 3 | Hand-written baselines on the agent's interface, per trace | `results/baselines.md` |
| 4 | Policies that hold requests back, and whether they carry over between traces | `results/hold-back.md` |
| 5 | GPU against simulator: eviction policies (3 to 4 December) | `results/transfer-summary.md` |
| 6 | GPU against simulator: scheduling and joint policies (4 to 6 December) | `results/sched-transfer.md` |
| 7 | Single agent against a Glia-style team; role ablation | `results/multi-agent.md` |
| 8 | The team's final T#2 policy and its own explanation (ran on the GPU: +29.1 pp) | policy file and `EXPLAIN.md` of run `t2-both-latency_guard-glia-r3` |
| 9 | Online serving | `results/online-chutes.md`, `results/online.md` |
| 10 | Who pays for the gain on the GPU (by prompt length and turn) | `results/reward-check.md` |
| 11 | Session-level times | `results/sessions.md` |
| 12 | Checks and negative results: waiting-time cap, session-label noise, simple queue orders, gain by load and cache size | `results/age-cap.md`, `results/label-noise.md`, `results/sched-sweep.md`, `results/gain-sweep.md` |
| 13 | Simulator fidelity: timing fit and predicted against measured levels | `results/stage2.md`, `results/tuning-progression.md`, `results/timing-check.md`, `results/stage3.md` |
| 14 | Log: summary of the first GPU night, then sections 25 to 47 verbatim (interpretation, provenance, caveats) | `results/overnight-2026-12-04.md` |
| 15 | Night of 5 to 6 December: summary, then which lever matters, knock-outs, two checks on the team, a clairvoyant reference, the whole-engine agent, and the weekly and hourly drift loops | `results/night-2026-12-06.head.md`, `results/levers.md`, `results/knockout.md`, `results/team-variants.md`, `results/joint-oracle.md`, `results/whole-engine.md`, `results/online-drift.md`, `results/online-hourly.md` |


---

## Part 1. Headline simulator tables: agents against baselines, what the agent may edit, heuristic data

Source: `results/summary-tables.md`

### Summary tables (simulator, held-out windows)

Built from the cached replays behind `results/arms.md` and `results/baselines.md`. Agents: identical repeats of one
single-agent run per cell, policy selected by its own tune score. SD is the sample SD over runs.

Loads: every row of a trace is scored at the load shown. Agents and the Continuum cost weight were tuned on the
tune window at a load that differs on some traces: T#1 tuned at 0.5x; T#7 (multi-turn only) tuned at 0.5x; FreeInference (coding agents) tuned at 3.5x; Bailian coder tuned at 0.14x; Bailian thinking tuned at 0.1x.
OPT replays Belady's rule on block-use times recorded under LRU; later turns arrive when earlier answers end,
so that record goes stale and agents can exceed it. The p99 limit of the guarded objective is enforced on the
tune window only.

#### A. Eviction only: agents against every baseline (held-out, simulator, goodput gain over LRU in pp)

| Trace, load | LRU goodput | OPT (hit-maximizing; a reference, not a bound) | Output first | Best hand-written, no labels | Best of the policies written for task labels | Agent, eviction only (mean ± SD, n) | Agent gain as a share of OPT's | Agent lead over best hand-written | Runs that beat it |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T#2, 1.0x | 61.7% | +28.0 | +7.5 | +11.5 (LFU) | +15.0 (UniCache port) | +16.0 ± 0.7 pp (6) | 57 ± 2% | +0.9 ± 0.7 pp | 6 of 6 |
| T#1, 0.6x | 55.1% | +37.3 | +2.4 | +2.4 (output first) | +9.2 (UniCache port) | +8.5 ± 3.8 pp (6) | 23 ± 10% | -0.7 ± 3.8 pp | 2 of 6 |
| T#3, 1.365x | 33.9% | +15.1 | +3.1 | +3.1 (output first) | +3.3 (task-aware) | +3.3 ± 0.7 pp (6) | 22 ± 5% | -0.0 ± 0.7 pp | 2 of 6 |
| T#7 (multi-turn only), 0.6x | 67.6% | +28.1 | -1.2 | -1.2 (output first) | +3.0 (UniCache port + output first) | +1.2 ± 1.0 pp (6) | 4 ± 4% | -1.8 ± 1.0 pp | 0 of 6 |
| FreeInference (coding agents), 3.0x | 52.2% | +34.3 | +0.7 | +1.7 (LeCaR) | +0.4 (task-aware; this trace has no task labels, so it runs with one task) | +1.0 ± 0.8 pp (6) | 3 ± 2% | -0.7 ± 0.8 pp | 2 of 6 |
| Chutes (chat), 11.0x | 59.6% | +7.1 | +1.6 | +2.7 (LeCaR) | -1.3 (task-aware; this trace has no task labels, so it runs with one task) | +3.9 ± 0.8 pp (6) | 56 ± 11% | +1.3 ± 0.8 pp | 6 of 6 |
| Bailian coder, 0.13x | 46.1% | +7.2 | +0.2 | +4.4 (LFU) | -2.3 (UniCache port + output first; this trace has no task labels, so it runs with one task) | +8.6 ± 1.0 pp (6) | 119 ± 14% | +4.2 ± 1.0 pp | 6 of 6 |
| Bailian thinking, 0.16x | 60.3% | +3.0 | +0.7 | +0.7 (output first) | +0.4 (UniCache port + output first; this trace has no task labels, so it runs with one task) | +1.8 ± 0.4 pp (6) | 61 ± 13% | +1.2 ± 0.4 pp | 6 of 6 |
| Mooncake toolagent, 0.22x | 54.2% | +1.9 | -0.3 | +0.9 (LFU) | -0.0 (task-aware; this trace has no task labels, so it runs with one task) | +1.0 ± 0.4 pp (6) | 52 ± 20% | +0.1 ± 0.4 pp | 3 of 6 |

#### B. Does exposing scheduling help? Agents by what they edit and how they are scored (held-out, simulator)

Each cell: goodput gain over LRU with first come first served, mean latency change, p99 first-token time, and the number of agent runs n. LRU's p99 is in the second column.

| Trace, load | LRU p99 | Eviction only, goodput-scored | Scheduling only, goodput-scored | Both, goodput-scored | Both, latency-scored | Scheduling only, latency with p99 limit | Both, latency with p99 limit | Continuum-style baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T#2, 1.0x | 9.8 s | +16.0 ± 0.7 pp, -26 ± 1%, p99 5.6 ± 0.2 s (n = 6) | +36.3 ± 0.6 pp, -2 ± 15%, p99 95.9 ± 108.7 s (n = 3) | +36.7 ± 0.4 pp, +11 ± 37%, p99 176.1 ± 109.5 s (n = 3) | +29.7 ± 3.9 pp, -22 ± 3%, p99 24.0 ± 8.5 s (n = 3) | +18.3 ± 3.9 pp, -9 ± 11%, p99 12.0 ± 2.5 s (n = 3) | +19.4 ± 4.9 pp, -25 ± 4%, p99 8.4 ± 3.6 s (n = 6) | +14.2 pp, +21%, p99 22.7 s |
| T#1, 0.6x | 10.1 s | +8.5 ± 3.8 pp, -28 ± 7%, p99 5.6 ± 0.9 s (n = 6) | +41.5 ± 1.1 pp, +521 ± 548%, p99 924.5 ± 545.4 s (n = 3) | +34.3 ± 6.5 pp, +122 ± 262%, p99 302.2 ± 471.6 s (n = 3) | +8.7 ± 1.4 pp, -32 ± 2%, p99 6.5 ± 1.8 s (n = 3) | +1.3 ± 0.7 pp, -16 ± 9%, p99 8.5 ± 0.4 s (n = 3) | +10.9 ± 5.5 pp, -34 ± 7%, p99 5.2 ± 1.2 s (n = 6) | +8.3 pp, -9%, p99 27.6 s |
| T#3, 1.365x | 15.9 s | +3.3 ± 0.7 pp, -9 ± 1%, p99 14.3 ± 0.2 s (n = 6) | +61.9 ± 0.2 pp, +59 ± 81%, p99 342.9 ± 264.5 s (n = 3) | +62.1 ± 1.0 pp, +69 ± 72%, p99 431.3 ± 243.1 s (n = 3) | +47.5 ± 5.3 pp, -24 ± 1%, p99 64.4 ± 7.3 s (n = 3) | +30.9 ± 1.4 pp, -18 ± 16%, p99 13.2 ± 4.0 s (n = 3) | +15.3 ± 7.2 pp, -12 ± 2%, p99 16.0 ± 2.8 s (n = 6) | +11.5 pp, +2%, p99 20.7 s |
| T#7 (multi-turn only), 0.6x | 5.8 s | +1.2 ± 1.0 pp, -9 ± 3%, p99 4.0 ± 0.8 s (n = 6) | — | — | +7.4 ± 10.2 pp, -21 ± 11%, p99 3.2 ± 0.6 s (n = 3) | — | +4.8 ± 5.7 pp, -23 ± 6%, p99 2.7 ± 0.6 s (n = 6) | -1.5 pp, -5%, p99 6.3 s |
| FreeInference (coding agents), 3.0x | 42.7 s | +1.0 ± 0.8 pp, -2 ± 1%, p99 41.0 ± 0.8 s (n = 6) | — | — | +9.4 ± 4.4 pp, -19 ± 6%, p99 50.7 ± 13.3 s (n = 3) | — | +12.3 ± 13.4 pp, -23 ± 21%, p99 34.9 ± 12.9 s (n = 6) | +6.8 pp, +36%, p99 172.2 s |
| Chutes (chat), 11.0x | 5.0 s | +3.9 ± 0.8 pp, -5 ± 1%, p99 4.6 ± 0.6 s (n = 6) | — | — | +9.7 ± 4.6 pp, -8 ± 2%, p99 3.3 ± 0.1 s (n = 3) | — | +8.8 ± 3.8 pp, -8 ± 2%, p99 3.4 ± 0.1 s (n = 6) | +1.2 pp, -0%, p99 4.5 s |
| Bailian coder, 0.13x | 77.0 s | +8.6 ± 1.0 pp, -10 ± 1%, p99 67.4 ± 2.2 s (n = 6) | — | — | — | — | +17.9 ± 4.1 pp, -13 ± 3%, p99 69.3 ± 2.9 s (n = 6) | +10.4 pp, +1%, p99 109.9 s |
| Bailian thinking, 0.16x | 214.2 s | +1.8 ± 0.4 pp, -3 ± 1%, p99 205.7 ± 1.6 s (n = 6) | — | — | — | — | +11.3 ± 5.2 pp, -14 ± 5%, p99 348.8 ± 46.2 s (n = 6) | +0.5 pp, +1%, p99 227.4 s |
| Mooncake toolagent, 0.22x | 22.9 s | +1.0 ± 0.4 pp, -5 ± 1%, p99 20.8 ± 0.6 s (n = 6) | — | — | — | — | +5.5 ± 2.0 pp, -12 ± 4%, p99 16.9 ± 4.8 s (n = 6) | +0.9 pp, +1%, p99 31.7 s |

#### C. Does handing the agent heuristic sweep data help? (held-out, simulator, mean ± SD over the n runs shown)

| Trace, load | Cell | Without the data: goodput gain, latency, submissions | With the data |
|---|---|---:|---:|
| T#2, 1.0x | Eviction only, goodput-scored | +16.0 ± 0.7 pp, -26 ± 1%, 24 ± 2 submissions (n = 6) | +16.2 ± 0.6 pp, -26 ± 0%, 19 ± 5 submissions (n = 3) |
| T#2, 1.0x | Both, latency-scored | +29.7 ± 3.9 pp, -22 ± 3%, 27 ± 2 submissions (n = 3) | +32.9 ± 4.3 pp, -36 ± 13%, 27 ± 2 submissions (n = 3) |
| T#1, 0.6x | Eviction only, goodput-scored | +8.5 ± 3.8 pp, -28 ± 7%, 26 ± 2 submissions (n = 6) | +9.8 ± 0.7 pp, -26 ± 2%, 25 ± 2 submissions (n = 3) |
| T#1, 0.6x | Both, latency-scored | +8.7 ± 1.4 pp, -32 ± 2%, 25 ± 1 submissions (n = 3) | +11.3 ± 6.5 pp, -33 ± 6%, 26 ± 3 submissions (n = 3) |
| T#3, 1.365x | Eviction only, goodput-scored | +3.3 ± 0.7 pp, -9 ± 1%, 23 ± 3 submissions (n = 6) | +3.0 ± 1.0 pp, -8 ± 2%, 20 ± 3 submissions (n = 3) |
| T#3, 1.365x | Both, latency-scored | +47.5 ± 5.3 pp, -24 ± 1%, 27 ± 2 submissions (n = 3) | +33.7 ± 27.0 pp, -19 ± 9%, 23 ± 5 submissions (n = 3) |


---

## Part 2. Every agent cell in full (arm x score), per trace

Source: `results/arms.md`

### Experiment 1: what the agent may edit, and which score it optimises

Simulator, held-out window, whole replay. Each cell: identical repeats of one single-agent run (30 submissions,
60 minutes), policy selected by its own tune score. Gains are against LRU eviction with first come, first served
admission; mean ± sample SD over runs. Worst class: the largest goodput loss in any prompt-length or turn class.

#### T#1 held-out, 13,000 blocks, 0.5x

LRU with first come, first served: goodput 81.8%, mean latency 1,729 ms, p99 first-token time 2.1 s, worst 2.8 s. Output first: +1.2 pp goodput, -3% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +2.8 ± 1.9 pp | -8.5 ± 3.4% | 1.3 ± 0.2 s | 2.0 ± 0.4 s | +0.3 ± 1.1 pp | +1.1 ± 1.0 pp | 26.3 ± 1.9 |
| Eviction only | goodput | yes | 3 | +3.4 ± 0.3 pp | -9.1 ± 1.5% | 1.2 ± 0.1 s | 1.8 ± 0.2 s | +1.6 ± 0.0 pp | +1.9 ± 0.3 pp | 24.7 ± 1.5 |
| Eviction only | latency | no | 3 | +1.5 ± 0.8 pp | -5.4 ± 1.5% | 1.3 ± 0.1 s | 2.1 ± 0.3 s | -0.3 ± 0.5 pp | -0.1 ± 1.5 pp | 23.3 ± 1.5 |
| Eviction only | latency_guard | no | 3 | +2.5 ± 0.4 pp | -7.6 ± 1.4% | 1.3 ± 0.2 s | 2.0 ± 0.2 s | +0.7 ± 0.6 pp | +1.7 ± 0.5 pp | 25.0 ± 3.0 |
| Scheduling only | goodput | no | 3 | +15.1 ± 1.1 pp | +726.1 ± 640.4% | 420.4 ± 603.3 s | 1072.7 ± 337.1 s | -4.5 ± 6.4 pp | +9.2 ± 4.3 pp | 23.3 ± 4.0 |
| Scheduling only | latency | no | 3 | -0.3 ± 0.2 pp | -1.1 ± 1.8% | 1.6 ± 0.3 s | 14.6 ± 5.2 s | -1.6 ± 0.9 pp | +0.1 ± 0.1 pp | 25.7 ± 3.2 |
| Scheduling only | latency_guard | no | 6 | -0.4 ± 0.6 pp | -0.8 ± 1.2% | 1.8 ± 0.3 s | 6.3 ± 1.3 s | -2.0 ± 1.1 pp | +0.1 ± 0.1 pp | 22.2 ± 2.9 |
| Both | goodput | no | 3 | +13.6 ± 1.2 pp | +171.4 ± 306.4% | 195.6 ± 334.9 s | 340.9 ± 558.9 s | +0.7 ± 2.5 pp | +4.5 ± 4.8 pp | 28.0 ± 2.6 |
| Both | latency | no | 3 | +2.6 ± 0.7 pp | -8.8 ± 2.1% | 1.2 ± 0.2 s | 5.8 ± 1.9 s | +0.5 ± 0.9 pp | +1.7 ± 0.2 pp | 25.3 ± 1.2 |
| Both | latency | yes | 3 | +3.3 ± 1.4 pp | -8.5 ± 1.5% | 1.6 ± 0.5 s | 7.0 ± 2.4 s | +0.3 ± 0.7 pp | +1.9 ± 0.3 pp | 25.7 ± 2.5 |
| Both | latency_guard | no | 6 | +2.6 ± 1.3 pp | -8.0 ± 3.1% | 1.4 ± 0.2 s | 4.0 ± 1.8 s | +0.2 ± 1.0 pp | +1.4 ± 0.7 pp | 24.7 ± 2.2 |

#### T#1 held-out, 13,000 blocks, 0.6x

LRU with first come, first served: goodput 55.1%, mean latency 3,674 ms, p99 first-token time 10.1 s, worst 12.2 s. Output first: +2.4 pp goodput, -5% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +8.5 ± 3.8 pp | -28.0 ± 6.5% | 5.6 ± 0.9 s | 6.8 ± 1.8 s | +1.3 ± 1.1 pp | +3.9 ± 0.7 pp | 26.3 ± 1.9 |
| Eviction only | goodput | yes | 3 | +9.8 ± 0.7 pp | -26.5 ± 1.8% | 6.3 ± 1.1 s | 8.3 ± 1.7 s | +2.2 ± 0.6 pp | +4.4 ± 0.5 pp | 24.7 ± 1.5 |
| Eviction only | latency | no | 3 | +6.6 ± 1.6 pp | -21.6 ± 7.7% | 7.0 ± 2.3 s | 8.4 ± 2.4 s | +1.2 ± 0.8 pp | +2.6 ± 0.7 pp | 23.3 ± 1.5 |
| Eviction only | latency_guard | no | 3 | +8.6 ± 0.4 pp | -25.8 ± 3.3% | 5.7 ± 0.9 s | 7.9 ± 2.3 s | +1.5 ± 0.4 pp | +4.2 ± 0.2 pp | 25.0 ± 3.0 |
| Scheduling only | goodput | no | 3 | +41.5 ± 1.1 pp | +521.1 ± 547.8% | 924.5 ± 545.4 s | 1208.7 ± 530.3 s | +5.5 ± 8.9 pp | +17.9 ± 5.2 pp | 23.3 ± 4.0 |
| Scheduling only | latency | no | 3 | +9.4 ± 4.4 pp | -23.0 ± 4.2% | 16.9 ± 5.2 s | 41.7 ± 20.1 s | +0.2 ± 2.2 pp | +4.1 ± 0.8 pp | 25.7 ± 3.2 |
| Scheduling only | latency_guard | no | 6 | +2.3 ± 1.2 pp | -18.2 ± 6.5% | 8.9 ± 0.7 s | 13.0 ± 4.2 s | -3.1 ± 2.0 pp | +3.1 ± 1.1 pp | 22.2 ± 2.9 |
| Both | goodput | no | 3 | +34.3 ± 6.5 pp | +121.9 ± 262.4% | 302.2 ± 471.6 s | 454.5 ± 654.9 s | +7.1 ± 2.3 pp | +10.0 ± 9.4 pp | 28.0 ± 2.6 |
| Both | latency | no | 3 | +8.7 ± 1.4 pp | -32.0 ± 2.0% | 6.5 ± 1.8 s | 12.7 ± 5.9 s | +1.7 ± 1.3 pp | +5.1 ± 0.1 pp | 25.3 ± 1.2 |
| Both | latency | yes | 3 | +11.3 ± 6.5 pp | -33.3 ± 6.1% | 6.7 ± 1.3 s | 10.7 ± 4.6 s | +1.4 ± 1.2 pp | +5.6 ± 1.1 pp | 25.7 ± 2.5 |
| Both | latency_guard | no | 6 | +10.9 ± 5.5 pp | -34.0 ± 7.3% | 5.2 ± 1.2 s | 6.6 ± 2.0 s | +1.4 ± 1.0 pp | +5.1 ± 0.6 pp | 24.7 ± 2.2 |

#### T#2 held-out, 8,000 blocks, 1.0x

LRU with first come, first served: goodput 61.7%, mean latency 5,347 ms, p99 first-token time 9.8 s, worst 10.3 s. Output first: +7.5 pp goodput, -14% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +16.0 ± 0.7 pp | -26.1 ± 0.8% | 5.6 ± 0.2 s | 6.1 ± 0.2 s | +0.7 ± 0.1 pp | +5.6 ± 3.1 pp | 23.7 ± 1.5 |
| Eviction only | goodput | yes | 3 | +16.2 ± 0.6 pp | -26.5 ± 0.4% | 5.5 ± 0.1 s | 6.0 ± 0.2 s | +0.9 ± 0.2 pp | +7.5 ± 0.4 pp | 18.7 ± 5.0 |
| Eviction only | latency | no | 3 | +16.1 ± 0.7 pp | -26.5 ± 0.6% | 5.5 ± 0.0 s | 6.0 ± 0.1 s | +0.7 ± 0.2 pp | +7.4 ± 0.4 pp | 26.3 ± 2.1 |
| Eviction only | latency_guard | no | 3 | +15.5 ± 0.9 pp | -25.8 ± 0.8% | 5.5 ± 0.1 s | 6.1 ± 0.2 s | +0.6 ± 0.2 pp | +6.5 ± 1.1 pp | 23.0 ± 1.7 |
| Scheduling only | goodput | no | 3 | +36.3 ± 0.6 pp | -1.9 ± 14.8% | 95.9 ± 108.7 s | 250.9 ± 58.9 s | +1.0 ± 0.2 pp | +3.6 ± 1.9 pp | 17.3 ± 4.0 |
| Scheduling only | latency | no | 3 | +30.6 ± 1.9 pp | -11.6 ± 3.9% | 48.1 ± 18.9 s | 170.9 ± 21.3 s | +0.9 ± 0.2 pp | +1.5 ± 1.5 pp | 22.7 ± 4.0 |
| Scheduling only | latency_guard | no | 6 | +18.6 ± 9.8 pp | -11.7 ± 16.3% | 11.2 ± 4.2 s | 12.2 ± 3.4 s | -1.0 ± 3.1 pp | +0.9 ± 0.5 pp | 25.3 ± 2.4 |
| Both | goodput | no | 3 | +36.7 ± 0.4 pp | +11.0 ± 36.5% | 176.1 ± 109.5 s | 315.6 ± 284.9 s | +0.5 ± 0.3 pp | +7.2 ± 0.2 pp | 23.3 ± 4.5 |
| Both | latency | no | 3 | +29.7 ± 3.9 pp | -22.4 ± 2.5% | 24.0 ± 8.5 s | 132.6 ± 80.2 s | +0.8 ± 0.0 pp | +6.3 ± 1.7 pp | 27.3 ± 2.1 |
| Both | latency | yes | 3 | +32.9 ± 4.3 pp | -36.3 ± 13.0% | 12.1 ± 9.3 s | 38.3 ± 43.0 s | +0.6 ± 0.3 pp | +3.5 ± 7.0 pp | 27.0 ± 2.0 |
| Both | latency_guard | no | 6 | +19.4 ± 4.9 pp | -25.5 ± 4.3% | 8.4 ± 3.6 s | 15.1 ± 17.1 s | +0.8 ± 0.3 pp | +6.6 ± 2.1 pp | 26.8 ± 1.2 |
| Both | session | no | 3 | +23.6 ± 8.5 pp | +60.3 ± 72.9% | 106.8 ± 85.0 s | 226.7 ± 75.8 s | -4.9 ± 9.8 pp | +7.2 ± 0.6 pp | 24.3 ± 1.5 |

#### T#3 held-out, 13,000 blocks, 1.365x

LRU with first come, first served: goodput 33.9%, mean latency 10,102 ms, p99 first-token time 15.9 s, worst 16.3 s. Output first: +3.1 pp goodput, -8% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +3.3 ± 0.7 pp | -8.9 ± 0.9% | 14.3 ± 0.2 s | 15.2 ± 0.2 s | +0.0 ± 0.0 pp | +6.1 ± 0.6 pp | 23.0 ± 3.0 |
| Eviction only | goodput | yes | 3 | +3.0 ± 1.0 pp | -7.9 ± 1.6% | 14.5 ± 0.3 s | 15.5 ± 0.3 s | +0.0 ± 0.0 pp | +5.2 ± 2.0 pp | 20.3 ± 3.1 |
| Eviction only | latency | no | 3 | +3.2 ± 0.3 pp | -8.4 ± 0.2% | 14.4 ± 0.1 s | 15.3 ± 0.2 s | +0.0 ± 0.0 pp | +6.1 ± 1.0 pp | 22.7 ± 1.5 |
| Eviction only | latency_guard | no | 3 | +2.8 ± 0.9 pp | -7.9 ± 1.5% | 14.5 ± 0.3 s | 15.4 ± 0.4 s | +0.0 ± 0.0 pp | +4.9 ± 1.7 pp | 24.7 ± 3.2 |
| Scheduling only | goodput | no | 3 | +61.9 ± 0.2 pp | +58.7 ± 81.4% | 342.9 ± 264.5 s | 437.5 ± 319.8 s | +3.8 ± 0.0 pp | +1.4 ± 0.4 pp | 22.0 ± 2.6 |
| Scheduling only | latency | no | 3 | +45.8 ± 11.7 pp | -25.0 ± 8.9% | 57.1 ± 44.0 s | 94.1 ± 74.3 s | +2.2 ± 1.5 pp | +0.6 ± 1.0 pp | 23.0 ± 3.6 |
| Scheduling only | latency_guard | no | 6 | +29.7 ± 2.0 pp | -13.1 ± 11.5% | 13.9 ± 2.7 s | 14.8 ± 1.9 s | +2.2 ± 0.8 pp | +0.3 ± 0.3 pp | 22.8 ± 3.5 |
| Both | goodput | no | 3 | +62.1 ± 1.0 pp | +69.4 ± 71.9% | 431.3 ± 243.1 s | 555.5 ± 302.7 s | +3.8 ± 0.0 pp | +5.3 ± 0.7 pp | 20.0 ± 3.0 |
| Both | latency | no | 3 | +47.5 ± 5.3 pp | -23.8 ± 1.2% | 64.4 ± 7.3 s | 98.8 ± 65.8 s | +2.5 ± 0.5 pp | +6.9 ± 0.7 pp | 26.7 ± 1.5 |
| Both | latency | yes | 3 | +33.7 ± 27.0 pp | -18.7 ± 9.1% | 51.6 ± 32.4 s | 118.2 ± 89.2 s | +1.6 ± 2.0 pp | +7.5 ± 0.8 pp | 23.0 ± 5.0 |
| Both | latency_guard | no | 6 | +15.3 ± 7.2 pp | -11.6 ± 1.9% | 16.0 ± 2.8 s | 19.5 ± 8.7 s | +1.0 ± 0.6 pp | +6.0 ± 0.9 pp | 24.5 ± 2.9 |
| Both | latency_guard2 | no | 3 | +29.7 ± 12.8 pp | -24.0 ± 15.5% | 13.5 ± 0.5 s | 18.8 ± 8.1 s | +1.6 ± 0.5 pp | +6.6 ± 0.9 pp | 25.7 ± 3.5 |
| Both | session | no | 3 | +50.6 ± 1.2 pp | +16.6 ± 15.3% | 163.0 ± 31.8 s | 225.1 ± 13.9 s | +3.8 ± 0.0 pp | +8.6 ± 0.4 pp | 21.7 ± 1.2 |

#### T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks, 0.5x

LRU with first come, first served: goodput 82.1%, mean latency 1,324 ms, p99 first-token time 1.2 s, worst 2.2 s. Output first: +0.7 pp goodput, -1% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +1.7 ± 0.9 pp | -3.3 ± 2.5% | 1.2 ± 0.1 s | 2.1 ± 0.4 s | -0.2 ± 0.6 pp | +0.8 ± 0.7 pp | 24.5 ± 1.5 |
| Eviction only | latency_guard | no | 3 | +1.8 ± 0.8 pp | -2.3 ± 1.5% | 1.3 ± 0.1 s | 2.1 ± 0.3 s | -0.5 ± 1.0 pp | +1.1 ± 0.6 pp | 25.7 ± 1.5 |
| Scheduling only | latency_guard | no | 3 | +0.6 ± 0.7 pp | -0.7 ± 1.5% | 1.3 ± 0.1 s | 3.0 ± 1.1 s | -1.1 ± 0.6 pp | -0.1 ± 0.0 pp | 22.7 ± 4.7 |
| Both | latency | no | 3 | +3.0 ± 5.2 pp | -4.0 ± 6.6% | 1.3 ± 0.3 s | 4.5 ± 2.4 s | -1.0 ± 2.3 pp | +0.3 ± 1.2 pp | 26.7 ± 1.2 |
| Both | latency_guard | no | 6 | +2.2 ± 2.6 pp | -4.6 ± 3.5% | 1.2 ± 0.3 s | 3.0 ± 0.7 s | -0.3 ± 0.8 pp | +0.9 ± 0.6 pp | 25.0 ± 3.1 |
| Both | latency_guard2 | no | 3 | +1.6 ± 1.4 pp | -4.2 ± 1.7% | 1.0 ± 0.1 s | 3.7 ± 1.2 s | -0.0 ± 0.6 pp | +0.9 ± 0.3 pp | 24.7 ± 2.3 |

#### T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks, 0.6x

LRU with first come, first served: goodput 67.6%, mean latency 2,252 ms, p99 first-token time 5.8 s, worst 6.9 s. Output first: -1.2 pp goodput, +1% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +1.2 ± 1.0 pp | -8.9 ± 3.2% | 4.0 ± 0.8 s | 5.0 ± 0.7 s | -0.5 ± 0.3 pp | +1.0 ± 0.7 pp | 24.5 ± 1.5 |
| Eviction only | latency_guard | no | 3 | +1.9 ± 1.9 pp | -10.1 ± 3.3% | 4.1 ± 0.5 s | 5.6 ± 0.8 s | -0.8 ± 1.2 pp | +1.7 ± 0.5 pp | 25.7 ± 1.5 |
| Scheduling only | latency_guard | no | 3 | +1.3 ± 4.0 pp | -6.4 ± 10.0% | 5.2 ± 0.2 s | 6.7 ± 0.2 s | -1.3 ± 1.0 pp | +0.3 ± 0.5 pp | 22.7 ± 4.7 |
| Both | latency | no | 3 | +7.4 ± 10.2 pp | -21.1 ± 11.4% | 3.2 ± 0.6 s | 14.3 ± 13.0 s | -0.9 ± 0.7 pp | +2.2 ± 1.4 pp | 26.7 ± 1.2 |
| Both | latency_guard | no | 6 | +4.8 ± 5.7 pp | -22.7 ± 6.1% | 2.7 ± 0.6 s | 5.9 ± 2.8 s | -0.6 ± 1.0 pp | +2.7 ± 0.8 pp | 25.0 ± 3.1 |
| Both | latency_guard2 | no | 3 | +1.9 ± 2.1 pp | -19.6 ± 2.4% | 2.6 ± 0.6 s | 9.8 ± 6.5 s | -0.4 ± 0.2 pp | +2.3 ± 0.4 pp | 24.7 ± 2.3 |

#### FreeInference held-out (coding agents, next hour), 13,000 blocks, 3.0x

LRU with first come, first served: goodput 52.2%, mean latency 19,800 ms, p99 first-token time 42.7 s, worst 49.8 s. Output first: +0.7 pp goodput, -2% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +1.0 ± 0.8 pp | -2.2 ± 1.3% | 41.0 ± 0.8 s | 44.5 ± 1.5 s | -1.5 ± 1.5 pp | +0.9 ± 0.5 pp | 25.0 ± 1.8 |
| Eviction only | latency_guard | no | 3 | +0.9 ± 0.4 pp | -2.8 ± 1.4% | 41.0 ± 0.2 s | 44.4 ± 1.3 s | -1.1 ± 1.2 pp | +1.3 ± 0.4 pp | 26.3 ± 2.5 |
| Scheduling only | latency_guard | no | 3 | +5.5 ± 2.6 pp | -12.9 ± 10.1% | 35.2 ± 9.8 s | 38.5 ± 10.4 s | -1.4 ± 2.1 pp | +5.5 ± 4.4 pp | 24.0 ± 4.4 |
| Both | latency | no | 3 | +9.4 ± 4.4 pp | -18.9 ± 5.6% | 50.7 ± 13.3 s | 79.6 ± 37.3 s | -2.3 ± 4.3 pp | +4.3 ± 1.3 pp | 26.7 ± 0.6 |
| Both | latency_guard | no | 6 | +12.3 ± 13.4 pp | -23.0 ± 21.0% | 34.9 ± 12.9 s | 38.4 ± 13.6 s | +0.1 ± 9.7 pp | +7.7 ± 12.0 pp | 26.2 ± 1.9 |
| Both | session | no | 3 | +28.3 ± 19.1 pp | +19.2 ± 140.9% | 190.5 ± 288.7 s | 314.9 ± 263.8 s | +8.0 ± 17.7 pp | +24.1 ± 12.9 pp | 27.7 ± 0.6 |

#### FreeInference held-out (coding agents, next hour), 13,000 blocks, 3.5x

LRU with first come, first served: goodput 30.0%, mean latency 38,343 ms, p99 first-token time 77.8 s, worst 82.1 s. Output first: -0.3 pp goodput, +0% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +0.2 ± 0.1 pp | -0.3 ± 0.2% | 76.0 ± 2.2 s | 78.9 ± 2.5 s | -0.5 ± 0.6 pp | +0.2 ± 0.2 pp | 25.0 ± 1.8 |
| Eviction only | latency_guard | no | 3 | +0.0 ± 0.4 pp | -0.4 ± 0.4% | 76.2 ± 2.7 s | 78.5 ± 3.1 s | -0.7 ± 0.4 pp | +0.2 ± 0.2 pp | 26.3 ± 2.5 |
| Scheduling only | latency_guard | no | 3 | +4.1 ± 1.1 pp | -7.6 ± 5.1% | 69.7 ± 0.3 s | 72.3 ± 0.3 s | -1.7 ± 0.0 pp | +3.8 ± 3.2 pp | 24.0 ± 4.4 |
| Both | latency | no | 3 | +10.7 ± 8.4 pp | -15.5 ± 11.0% | 92.0 ± 19.1 s | 130.0 ± 66.0 s | -5.5 ± 5.1 pp | +4.9 ± 3.6 pp | 26.7 ± 0.6 |
| Both | latency_guard | no | 6 | +8.0 ± 5.5 pp | -10.4 ± 7.4% | 74.2 ± 2.7 s | 78.5 ± 3.4 s | -1.2 ± 3.5 pp | +3.4 ± 3.0 pp | 26.2 ± 1.9 |
| Both | session | no | 3 | +38.1 ± 23.7 pp | +49.4 ± 192.1% | 417.8 ± 359.6 s | 591.1 ± 333.2 s | +9.4 ± 8.2 pp | +35.9 ± 16.1 pp | 27.7 ± 0.6 |

#### Chutes held-out (chat, next 90 minutes), 13,000 blocks, 11.0x

LRU with first come, first served: goodput 59.6%, mean latency 4,430 ms, p99 first-token time 5.0 s, worst 5.8 s. Output first: +1.6 pp goodput, -1% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +3.9 ± 0.8 pp | -5.1 ± 1.1% | 4.6 ± 0.6 s | 5.4 ± 0.6 s | +2.7 ± 0.4 pp | +3.3 ± 0.4 pp | 19.8 ± 3.7 |
| Eviction only | latency_guard | no | 3 | +2.5 ± 1.0 pp | -3.1 ± 2.2% | 4.8 ± 0.7 s | 5.7 ± 0.5 s | +1.3 ± 1.6 pp | +2.5 ± 1.4 pp | 22.3 ± 0.6 |
| Scheduling only | latency_guard | no | 3 | +10.1 ± 1.1 pp | -4.7 ± 1.2% | 3.4 ± 0.2 s | 8.4 ± 0.5 s | -7.4 ± 3.2 pp | -0.1 ± 0.1 pp | 17.3 ± 5.8 |
| Both | latency | no | 3 | +9.7 ± 4.6 pp | -7.6 ± 2.0% | 3.3 ± 0.1 s | 7.8 ± 0.6 s | -1.7 ± 1.6 pp | +3.2 ± 0.8 pp | 26.7 ± 3.2 |
| Both | latency_guard | no | 6 | +8.8 ± 3.8 pp | -7.5 ± 1.7% | 3.4 ± 0.1 s | 8.1 ± 0.5 s | -6.4 ± 6.4 pp | +3.0 ± 0.7 pp | 23.8 ± 2.8 |

#### Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks, 0.12x

LRU with first come, first served: goodput 74.8%, mean latency 28,039 ms, p99 first-token time 27.8 s, worst 47.5 s. Output first: +2.0 pp goodput, -2% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +7.7 ± 0.5 pp | -10.1 ± 0.8% | 24.9 ± 1.1 s | 44.8 ± 2.0 s | +6.0 ± 0.4 pp | +8.4 ± 0.9 pp | 26.2 ± 1.2 |
| Eviction only | latency_guard | no | 3 | +7.6 ± 0.4 pp | -9.8 ± 0.2% | 24.0 ± 1.3 s | 44.4 ± 1.6 s | +5.9 ± 0.4 pp | +8.2 ± 0.1 pp | 25.7 ± 2.1 |
| Scheduling only | latency_guard | no | 3 | +8.4 ± 1.3 pp | -3.0 ± 1.1% | 30.2 ± 1.7 s | 56.2 ± 3.5 s | +3.4 ± 1.8 pp | +0.2 ± 0.1 pp | 24.0 ± 1.7 |
| Both | latency_guard | no | 6 | +12.4 ± 1.6 pp | -11.2 ± 1.4% | 28.6 ± 3.2 s | 57.1 ± 11.1 s | +10.1 ± 1.6 pp | +8.2 ± 1.4 pp | 27.2 ± 0.8 |

#### Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks, 0.13x

LRU with first come, first served: goodput 46.1%, mean latency 41,329 ms, p99 first-token time 77.0 s, worst 90.5 s. Output first: +0.2 pp goodput, +0% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +8.6 ± 1.0 pp | -9.9 ± 0.9% | 67.4 ± 2.2 s | 81.9 ± 2.3 s | +7.0 ± 0.8 pp | +6.0 ± 0.7 pp | 26.2 ± 1.2 |
| Eviction only | latency_guard | no | 3 | +8.3 ± 0.5 pp | -9.3 ± 0.5% | 68.8 ± 2.0 s | 80.5 ± 1.4 s | +6.6 ± 0.2 pp | +5.7 ± 0.1 pp | 25.7 ± 2.1 |
| Scheduling only | latency_guard | no | 3 | +12.3 ± 3.0 pp | -5.6 ± 2.3% | 74.5 ± 1.1 s | 102.4 ± 12.0 s | +3.8 ± 3.3 pp | +0.2 ± 0.3 pp | 24.0 ± 1.7 |
| Both | latency_guard | no | 6 | +17.9 ± 4.1 pp | -12.8 ± 3.2% | 69.3 ± 2.9 s | 94.6 ± 15.2 s | +11.2 ± 2.2 pp | +5.7 ± 1.7 pp | 27.2 ± 0.8 |

#### Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks, 0.14x

LRU with first come, first served: goodput 86.8%, mean latency 63,125 ms, p99 first-token time 96.8 s, worst 132.4 s. Output first: +0.2 pp goodput, -0% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +0.2 ± 0.1 pp | -0.6 ± 0.1% | 95.0 ± 0.3 s | 130.9 ± 0.8 s | -0.2 ± 0.0 pp | +3.8 ± 0.7 pp | 17.5 ± 2.8 |
| Eviction only | latency_guard | no | 3 | +0.1 ± 0.0 pp | -0.3 ± 0.1% | 96.8 ± 0.3 s | 131.2 ± 1.8 s | -0.3 ± 0.1 pp | +2.5 ± 0.3 pp | 22.3 ± 2.1 |
| Scheduling only | latency_guard | no | 3 | +1.5 ± 1.5 pp | -0.9 ± 1.4% | 110.9 ± 19.9 s | 303.6 ± 59.3 s | +0.3 ± 0.6 pp | +0.1 ± 0.2 pp | 24.7 ± 3.8 |
| Both | latency_guard | no | 6 | +3.3 ± 2.0 pp | -3.1 ± 0.8% | 108.9 ± 7.0 s | 319.2 ± 46.6 s | +0.9 ± 1.1 pp | +3.7 ± 0.9 pp | 26.7 ± 2.7 |
| Both | latency_guard2 | no | 3 | +1.0 ± 1.4 pp | -1.3 ± 0.5% | 120.1 ± 10.4 s | 344.5 ± 13.5 s | -0.5 ± 1.5 pp | +2.5 ± 0.3 pp | 25.0 ± 3.0 |

#### Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks, 0.16x

LRU with first come, first served: goodput 60.3%, mean latency 96,083 ms, p99 first-token time 214.2 s, worst 234.5 s. Output first: +0.7 pp goodput, -2% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +1.8 ± 0.4 pp | -3.0 ± 0.6% | 205.7 ± 1.6 s | 225.2 ± 2.6 s | +1.3 ± 0.7 pp | +3.4 ± 0.5 pp | 17.5 ± 2.8 |
| Eviction only | latency_guard | no | 3 | +0.9 ± 0.2 pp | -1.9 ± 0.3% | 209.0 ± 2.7 s | 231.4 ± 3.5 s | +0.0 ± 0.0 pp | +2.2 ± 0.2 pp | 22.3 ± 2.1 |
| Scheduling only | latency_guard | no | 3 | +1.5 ± 4.6 pp | +3.7 ± 7.1% | 320.0 ± 45.0 s | 589.3 ± 218.4 s | -2.6 ± 1.3 pp | +0.1 ± 0.2 pp | 24.7 ± 3.8 |
| Both | latency_guard | no | 6 | +11.3 ± 5.2 pp | -14.3 ± 4.6% | 348.8 ± 46.2 s | 803.8 ± 250.2 s | +3.0 ± 3.5 pp | +3.5 ± 0.8 pp | 26.7 ± 2.7 |
| Both | latency_guard2 | no | 3 | +3.4 ± 1.5 pp | -3.4 ± 4.6% | 452.0 ± 119.0 s | 710.1 ± 252.3 s | -2.4 ± 3.8 pp | +2.7 ± 0.5 pp | 25.0 ± 3.0 |

#### Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks, 0.2x

LRU with first come, first served: goodput 66.4%, mean latency 7,827 ms, p99 first-token time 14.6 s, worst 21.4 s. Output first: -0.1 pp goodput, +0% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +0.8 ± 0.3 pp | -2.9 ± 0.6% | 15.1 ± 0.6 s | 20.9 ± 0.6 s | -2.2 ± 2.8 pp | +1.0 ± 0.2 pp | 24.7 ± 4.5 |
| Eviction only | latency_guard | no | 3 | +0.9 ± 0.1 pp | -3.1 ± 0.6% | 14.8 ± 0.2 s | 20.7 ± 0.6 s | -0.4 ± 1.1 pp | +1.0 ± 0.2 pp | 22.3 ± 3.2 |
| Scheduling only | latency_guard | no | 3 | +3.5 ± 3.7 pp | -5.9 ± 3.2% | 9.7 ± 6.5 s | 54.8 ± 30.0 s | +1.9 ± 4.2 pp | +0.5 ± 0.6 pp | 16.7 ± 9.9 |
| Both | latency_guard | no | 6 | +3.3 ± 0.9 pp | -6.1 ± 1.5% | 7.7 ± 3.1 s | 36.2 ± 13.1 s | +0.8 ± 1.7 pp | +0.8 ± 0.2 pp | 22.0 ± 3.8 |

#### Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks, 0.22x

LRU with first come, first served: goodput 54.2%, mean latency 10,250 ms, p99 first-token time 22.9 s, worst 28.2 s. Output first: -0.3 pp goodput, -1% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +1.0 ± 0.4 pp | -5.0 ± 0.7% | 20.8 ± 0.6 s | 28.6 ± 2.0 s | -5.4 ± 2.0 pp | +1.1 ± 0.2 pp | 24.7 ± 4.5 |
| Eviction only | latency_guard | no | 3 | +1.2 ± 0.2 pp | -5.0 ± 0.8% | 20.7 ± 0.2 s | 28.1 ± 2.5 s | -5.9 ± 2.5 pp | +1.1 ± 0.2 pp | 22.3 ± 3.2 |
| Scheduling only | latency_guard | no | 3 | +6.1 ± 4.5 pp | -11.1 ± 1.1% | 16.0 ± 7.4 s | 73.7 ± 38.4 s | -4.8 ± 4.3 pp | +0.5 ± 0.9 pp | 16.7 ± 9.9 |
| Both | latency_guard | no | 6 | +5.5 ± 2.0 pp | -12.2 ± 4.0% | 16.9 ± 4.8 s | 45.9 ± 22.5 s | -3.2 ± 4.1 pp | +1.0 ± 0.2 pp | 22.0 ± 3.8 |


---

## Part 3. Hand-written baselines on the agent's interface, per trace

Source: `results/baselines.md`

### Experiment 3: hand-written baselines on the agent's interface

Simulator, held-out window, whole replay. Gains are against LRU eviction with first come, first served admission.
Worst class: the largest goodput loss in any prompt-length or turn class. The UniCache and Continuum rows are our
re-implementations from the published algorithms, not the authors' code.

#### T#1 held-out, 13,000 blocks, 0.5x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 81.8% | +0.0 pp | 1,729 ms (+0%) | 2.1 s | 2.8 s | +0.0 pp | 71.6% |
| FIFO | 69.7% | -12.2 pp | 2,247 ms (+30%) | 3.8 s | 4.7 s | -15.7 pp | 62.6% |
| LFU | 60.1% | -21.8 pp | 3,227 ms (+87%) | 3.7 s | 5.0 s | -39.7 pp | 41.2% |
| LeCaR | 81.6% | -0.3 pp | 1,682 ms (-3%) | 2.2 s | 2.6 s | -0.9 pp | 72.2% |
| Output first | 83.0% | +1.2 pp | 1,679 ms (-3%) | 1.8 s | 3.0 s | -0.7 pp | 72.5% |
| Task-aware (ours, uses task labels) | 83.2% | +1.3 pp | 1,653 ms (-4%) | 1.5 s | 2.0 s | +0.0 pp | 72.4% |
| UniCache, ported (uses task labels) | 85.0% | +3.1 pp | 1,586 ms (-8%) | 1.3 s | 1.9 s | -0.1 pp | 73.8% |
| UniCache, ported, plus output first | 85.2% | +3.4 pp | 1,580 ms (-9%) | 1.4 s | 2.3 s | +0.9 pp | 74.0% |
| OPT (offline oracle, maximizes cache hits) | 98.1% | +16.2 pp | 1,163 ms (-33%) | 0.5 s | 0.8 s | +2.1 pp | 87.4% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 79.7% | -2.1 pp | 1,785 ms (+3%) | 1.6 s | 24.7 s | -3.8 pp | 71.2% |
| Shortest prompt first, aged 500 tokens/s | 80.7% | -1.1 pp | 1,750 ms (+1%) | 2.8 s | 7.3 s | -2.4 pp | 71.5% |
| Returning sessions first | 81.3% | -0.6 pp | 1,716 ms (-1%) | 1.6 s | 8.5 s | -3.2 pp | 71.6% |
| Least attained service per session (Autellix-style, no preemption) | 80.4% | -1.5 pp | 1,743 ms (+1%) | 1.6 s | 27.8 s | -3.6 pp | 71.3% |
| Oracle: shortest output first (true output lengths) | 82.0% | +0.1 pp | 1,706 ms (-1%) | 1.4 s | 20.9 s | -1.3 pp | 71.7% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 82.8% | +1.0 pp | 1,659 ms (-4%) | 1.6 s | 5.6 s | -2.2 pp | 72.6% |
| Output first + oracle shortest output first | 82.7% | +0.9 pp | 1,657 ms (-4%) | 1.4 s | 18.8 s | -0.3 pp | 72.6% |
| Continuum-style, as published (cost weight 1) | 80.1% | -1.8 pp | 1,812 ms (+5%) | 2.7 s | 9.5 s | -4.4 pp | 70.4% |
| Continuum-style, cost weight chosen on the tune window (0.03) | 80.3% | -1.5 pp | 1,786 ms (+3%) | 2.3 s | 8.9 s | -4.3 pp | 70.7% |

#### T#1 held-out, 13,000 blocks, 0.6x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 55.1% | +0.0 pp | 3,674 ms (+0%) | 10.1 s | 12.2 s | +0.0 pp | 66.2% |
| FIFO | 44.1% | -11.0 pp | 4,975 ms (+35%) | 11.8 s | 13.3 s | -16.4 pp | 57.9% |
| LFU | 44.2% | -10.9 pp | 5,553 ms (+51%) | 8.8 s | 10.5 s | -21.7 pp | 40.6% |
| LeCaR | 56.6% | +1.5 pp | 3,428 ms (-7%) | 9.7 s | 11.2 s | -0.6 pp | 67.0% |
| Output first | 57.5% | +2.4 pp | 3,507 ms (-5%) | 10.2 s | 12.5 s | -0.3 pp | 67.1% |
| Task-aware (ours, uses task labels) | 59.6% | +4.4 pp | 3,086 ms (-16%) | 6.9 s | 9.3 s | +0.4 pp | 68.4% |
| UniCache, ported (uses task labels) | 64.4% | +9.2 pp | 2,896 ms (-21%) | 8.0 s | 9.9 s | +1.2 pp | 70.0% |
| UniCache, ported, plus output first | 64.0% | +8.8 pp | 2,908 ms (-21%) | 8.0 s | 10.4 s | +1.6 pp | 69.8% |
| OPT (offline oracle, maximizes cache hits) | 92.4% | +37.3 pp | 1,475 ms (-60%) | 2.9 s | 3.6 s | +9.9 pp | 85.5% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 54.0% | -1.1 pp | 3,863 ms (+5%) | 25.6 s | 177.7 s | -15.4 pp | 64.9% |
| Shortest prompt first, aged 500 tokens/s | 50.0% | -5.1 pp | 5,443 ms (+48%) | 14.2 s | 20.4 s | -12.5 pp | 58.3% |
| Returning sessions first | 65.2% | +10.0 pp | 3,273 ms (-11%) | 29.4 s | 116.0 s | -5.9 pp | 70.6% |
| Least attained service per session (Autellix-style, no preemption) | 56.3% | +1.1 pp | 3,759 ms (+2%) | 22.5 s | 245.3 s | -12.0 pp | 65.0% |
| Oracle: shortest output first (true output lengths) | 57.1% | +2.0 pp | 3,782 ms (+3%) | 27.8 s | 217.2 s | -3.0 pp | 67.7% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 65.6% | +10.4 pp | 3,083 ms (-16%) | 25.4 s | 108.3 s | -5.0 pp | 71.4% |
| Output first + oracle shortest output first | 57.6% | +2.5 pp | 3,745 ms (+2%) | 26.8 s | 217.8 s | -3.4 pp | 68.0% |
| Continuum-style, as published (cost weight 1) | 63.4% | +8.3 pp | 3,353 ms (-9%) | 27.6 s | 121.3 s | -5.3 pp | 70.1% |
| Continuum-style, cost weight chosen on the tune window (0.03) | 61.6% | +6.5 pp | 3,768 ms (+3%) | 28.1 s | 352.5 s | -5.2 pp | 69.6% |

#### T#2 held-out, 8,000 blocks, 1.0x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 61.7% | +0.0 pp | 5,347 ms (+0%) | 9.8 s | 10.3 s | +0.0 pp | 69.5% |
| FIFO | 57.3% | -4.4 pp | 6,016 ms (+13%) | 11.7 s | 12.3 s | -7.2 pp | 61.7% |
| LFU | 73.2% | +11.5 pp | 4,245 ms (-21%) | 5.9 s | 6.5 s | +0.0 pp | 61.8% |
| LeCaR | 67.5% | +5.8 pp | 4,647 ms (-13%) | 7.7 s | 8.0 s | +0.0 pp | 72.1% |
| Output first | 69.2% | +7.5 pp | 4,609 ms (-14%) | 8.0 s | 8.7 s | +0.5 pp | 72.7% |
| Task-aware (ours, uses task labels) | 72.3% | +10.6 pp | 4,253 ms (-20%) | 6.7 s | 7.1 s | +0.5 pp | 74.5% |
| UniCache, ported (uses task labels) | 76.7% | +15.0 pp | 3,996 ms (-25%) | 5.8 s | 6.4 s | +0.8 pp | 76.9% |
| UniCache, ported, plus output first | 75.8% | +14.1 pp | 4,033 ms (-25%) | 5.9 s | 6.6 s | +0.8 pp | 77.0% |
| OPT (offline oracle, maximizes cache hits) | 89.7% | +28.0 pp | 3,287 ms (-39%) | 3.0 s | 3.4 s | +1.1 pp | 82.0% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 91.2% | +29.5 pp | 4,909 ms (-8%) | 39.5 s | 217.1 s | +0.8 pp | 69.6% |
| Shortest prompt first, aged 500 tokens/s | 63.0% | +1.3 pp | 5,398 ms (+1%) | 11.1 s | 13.9 s | -3.0 pp | 69.3% |
| Returning sessions first | 73.6% | +11.9 pp | 7,984 ms (+49%) | 30.6 s | 34.0 s | -18.1 pp | 69.4% |
| Least attained service per session (Autellix-style, no preemption) | 90.6% | +28.9 pp | 4,405 ms (-18%) | 26.5 s | 183.9 s | +1.1 pp | 69.4% |
| Oracle: shortest output first (true output lengths) | 89.9% | +28.2 pp | 5,071 ms (-5%) | 29.9 s | 236.3 s | +1.1 pp | 69.5% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 74.8% | +13.1 pp | 6,880 ms (+29%) | 24.6 s | 27.1 s | -17.3 pp | 71.9% |
| Output first + oracle shortest output first | 92.1% | +30.4 pp | 4,444 ms (-17%) | 17.6 s | 219.5 s | +0.0 pp | 72.0% |
| Continuum-style, as published (cost weight 1) | 75.9% | +14.2 pp | 6,487 ms (+21%) | 22.7 s | 25.0 s | -14.7 pp | 71.7% |
| Continuum-style, cost weight chosen on the tune window (0.01) | 73.7% | +12.0 pp | 7,410 ms (+39%) | 28.7 s | 31.4 s | -18.2 pp | 70.3% |

#### T#3 held-out, 13,000 blocks, 1.365x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 33.9% | +0.0 pp | 10,102 ms (+0%) | 15.9 s | 16.3 s | +0.0 pp | 25.5% |
| FIFO | 32.7% | -1.2 pp | 10,389 ms (+3%) | 16.4 s | 16.8 s | -1.8 pp | 22.9% |
| LFU | 34.5% | +0.6 pp | 9,994 ms (-1%) | 15.9 s | 16.3 s | +0.0 pp | 26.5% |
| LeCaR | 34.2% | +0.2 pp | 10,075 ms (-0%) | 15.8 s | 16.3 s | +0.0 pp | 25.6% |
| Output first | 37.0% | +3.1 pp | 9,249 ms (-8%) | 14.3 s | 15.2 s | +0.0 pp | 30.4% |
| Task-aware (ours, uses task labels) | 37.2% | +3.3 pp | 9,242 ms (-9%) | 14.3 s | 15.2 s | +0.0 pp | 30.9% |
| UniCache, ported (uses task labels) | 36.9% | +3.0 pp | 9,255 ms (-8%) | 14.5 s | 15.5 s | +0.0 pp | 26.1% |
| UniCache, ported, plus output first | 37.2% | +3.3 pp | 9,201 ms (-9%) | 14.5 s | 15.5 s | +0.0 pp | 26.8% |
| OPT (offline oracle, maximizes cache hits) | 49.0% | +15.1 pp | 7,724 ms (-24%) | 11.8 s | 12.5 s | +1.9 pp | 43.5% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 86.5% | +52.5 pp | 10,139 ms (+0%) | 132.9 s | 220.2 s | +1.9 pp | 25.0% |
| Shortest prompt first, aged 500 tokens/s | 35.5% | +1.6 pp | 10,169 ms (+1%) | 16.3 s | 22.2 s | -2.6 pp | 25.4% |
| Returning sessions first | 44.7% | +10.8 pp | 11,014 ms (+9%) | 22.1 s | 23.5 s | -4.2 pp | 25.9% |
| Least attained service per session (Autellix-style, no preemption) | 87.2% | +53.3 pp | 8,332 ms (-18%) | 87.2 s | 198.3 s | +3.8 pp | 24.9% |
| Oracle: shortest output first (true output lengths) | 86.8% | +52.9 pp | 7,163 ms (-29%) | 63.0 s | 194.9 s | +2.9 pp | 25.6% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 47.0% | +13.1 pp | 10,079 ms (-0%) | 20.4 s | 21.9 s | -1.2 pp | 30.2% |
| Output first + oracle shortest output first | 87.6% | +53.7 pp | 6,877 ms (-32%) | 54.5 s | 132.6 s | +1.9 pp | 30.0% |
| Continuum-style, as published (cost weight 1) | 45.4% | +11.5 pp | 10,267 ms (+2%) | 20.7 s | 22.2 s | -3.3 pp | 30.0% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 45.4% | +11.5 pp | 10,267 ms (+2%) | 20.7 s | 22.2 s | -3.3 pp | 30.0% |

#### T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks, 0.5x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 82.1% | +0.0 pp | 1,324 ms (+0%) | 1.2 s | 2.2 s | +0.0 pp | 74.0% |
| FIFO | 72.4% | -9.6 pp | 1,694 ms (+28%) | 1.7 s | 2.7 s | -12.8 pp | 65.6% |
| LFU | 57.9% | -24.1 pp | 3,023 ms (+128%) | 3.8 s | 5.2 s | -40.2 pp | 40.7% |
| LeCaR | 82.5% | +0.5 pp | 1,329 ms (+0%) | 1.2 s | 2.4 s | -0.0 pp | 74.0% |
| Output first | 82.7% | +0.7 pp | 1,308 ms (-1%) | 1.3 s | 2.2 s | -0.6 pp | 74.3% |
| Task-aware (ours, uses task labels) | 81.7% | -0.4 pp | 1,348 ms (+2%) | 1.4 s | 2.6 s | -1.4 pp | 74.0% |
| UniCache, ported (uses task labels) | 84.5% | +2.5 pp | 1,263 ms (-5%) | 1.2 s | 2.1 s | -0.1 pp | 75.5% |
| UniCache, ported, plus output first | 84.0% | +1.9 pp | 1,266 ms (-4%) | 1.1 s | 2.0 s | +0.1 pp | 75.6% |
| OPT (offline oracle, maximizes cache hits) | 98.8% | +16.7 pp | 867 ms (-34%) | 0.4 s | 0.9 s | +0.8 pp | 88.8% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 80.9% | -1.1 pp | 1,337 ms (+1%) | 1.1 s | 7.7 s | -1.8 pp | 73.7% |
| Shortest prompt first, aged 500 tokens/s | 81.2% | -0.8 pp | 1,347 ms (+2%) | 1.2 s | 3.9 s | -1.5 pp | 73.9% |
| Returning sessions first | 81.9% | -0.2 pp | 1,366 ms (+3%) | 1.2 s | 5.8 s | -1.3 pp | 73.8% |
| Least attained service per session (Autellix-style, no preemption) | 81.3% | -0.7 pp | 1,369 ms (+3%) | 1.3 s | 3.6 s | -1.3 pp | 73.5% |
| Oracle: shortest output first (true output lengths) | 81.2% | -0.8 pp | 1,338 ms (+1%) | 1.3 s | 4.2 s | -2.2 pp | 73.7% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 82.8% | +0.8 pp | 1,305 ms (-1%) | 1.3 s | 6.6 s | -0.7 pp | 74.5% |
| Output first + oracle shortest output first | 83.0% | +0.9 pp | 1,314 ms (-1%) | 1.3 s | 6.8 s | -1.0 pp | 74.6% |
| Continuum-style, as published (cost weight 1) | 82.0% | -0.1 pp | 1,355 ms (+2%) | 1.3 s | 3.5 s | -1.7 pp | 73.0% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 82.0% | -0.1 pp | 1,355 ms (+2%) | 1.3 s | 3.5 s | -1.7 pp | 73.0% |

#### T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks, 0.6x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 67.6% | +0.0 pp | 2,252 ms (+0%) | 5.8 s | 6.9 s | +0.0 pp | 70.8% |
| FIFO | 51.3% | -16.2 pp | 3,920 ms (+74%) | 9.7 s | 11.1 s | -20.3 pp | 59.6% |
| LFU | 48.7% | -18.8 pp | 4,613 ms (+105%) | 7.8 s | 9.0 s | -27.0 pp | 41.3% |
| LeCaR | 64.3% | -3.2 pp | 2,448 ms (+9%) | 6.4 s | 8.3 s | -4.6 pp | 70.0% |
| Output first | 66.4% | -1.2 pp | 2,266 ms (+1%) | 5.6 s | 7.1 s | -1.6 pp | 71.1% |
| Task-aware (ours, uses task labels) | 64.6% | -3.0 pp | 2,625 ms (+17%) | 7.0 s | 8.7 s | -5.4 pp | 68.9% |
| UniCache, ported (uses task labels) | 69.0% | +1.4 pp | 2,071 ms (-8%) | 4.5 s | 5.4 s | +0.0 pp | 72.4% |
| UniCache, ported, plus output first | 70.6% | +3.0 pp | 1,934 ms (-14%) | 4.1 s | 5.2 s | -0.4 pp | 73.0% |
| OPT (offline oracle, maximizes cache hits) | 95.6% | +28.1 pp | 980 ms (-56%) | 0.6 s | 1.1 s | +0.0 pp | 87.7% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 64.9% | -2.7 pp | 2,149 ms (-5%) | 3.9 s | 49.7 s | -4.4 pp | 70.8% |
| Shortest prompt first, aged 500 tokens/s | 60.1% | -7.4 pp | 3,610 ms (+60%) | 10.8 s | 15.8 s | -14.3 pp | 64.4% |
| Returning sessions first | 68.8% | +1.2 pp | 1,995 ms (-11%) | 5.2 s | 56.8 s | -0.3 pp | 72.4% |
| Least attained service per session (Autellix-style, no preemption) | 64.6% | -3.0 pp | 2,187 ms (-3%) | 4.0 s | 69.9 s | -4.3 pp | 70.6% |
| Oracle: shortest output first (true output lengths) | 66.8% | -0.7 pp | 2,133 ms (-5%) | 5.8 s | 52.4 s | -1.9 pp | 71.3% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 69.4% | +1.8 pp | 2,028 ms (-10%) | 5.1 s | 55.0 s | -0.4 pp | 72.5% |
| Output first + oracle shortest output first | 67.2% | -0.4 pp | 2,065 ms (-8%) | 4.7 s | 65.6 s | -1.0 pp | 72.0% |
| Continuum-style, as published (cost weight 1) | 66.1% | -1.5 pp | 2,143 ms (-5%) | 6.3 s | 83.0 s | -4.0 pp | 71.5% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 66.1% | -1.5 pp | 2,143 ms (-5%) | 6.3 s | 83.0 s | -4.0 pp | 71.5% |

#### FreeInference held-out (coding agents, next hour), 13,000 blocks, 3.0x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 52.2% | +0.0 pp | 19,800 ms (+0%) | 42.7 s | 49.8 s | +0.0 pp | 52.5% |
| FIFO | 28.0% | -24.2 pp | 37,256 ms (+88%) | 71.9 s | 76.8 s | -28.0 pp | 29.2% |
| LFU | 38.2% | -14.0 pp | 28,930 ms (+46%) | 65.8 s | 69.5 s | -16.5 pp | 39.3% |
| LeCaR | 53.8% | +1.7 pp | 19,100 ms (-4%) | 39.9 s | 43.2 s | +0.8 pp | 53.7% |
| Output first | 52.8% | +0.7 pp | 19,413 ms (-2%) | 42.1 s | 44.5 s | -0.8 pp | 53.4% |
| Task-aware (ours, uses task labels) | 52.6% | +0.4 pp | 20,130 ms (+2%) | 41.5 s | 44.5 s | -0.8 pp | 52.0% |
| UniCache, ported (uses task labels) | 39.6% | -12.5 pp | 28,237 ms (+43%) | 62.5 s | 67.6 s | -14.9 pp | 40.8% |
| UniCache, ported, plus output first | 39.6% | -12.5 pp | 28,237 ms (+43%) | 62.5 s | 67.6 s | -14.9 pp | 40.8% |
| OPT (offline oracle, maximizes cache hits) | 86.4% | +34.3 pp | 8,009 ms (-60%) | 11.1 s | 16.1 s | +16.9 pp | 79.9% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 62.5% | +10.3 pp | 18,106 ms (-9%) | 160.4 s | 620.8 s | -15.3 pp | 53.0% |
| Shortest prompt first, aged 500 tokens/s | 58.1% | +6.0 pp | 16,804 ms (-15%) | 45.7 s | 68.7 s | -5.1 pp | 51.8% |
| Returning sessions first | 58.7% | +6.5 pp | 30,170 ms (+52%) | 202.9 s | 229.0 s | -3.4 pp | 62.4% |
| Least attained service per session (Autellix-style, no preemption) | 62.3% | +10.1 pp | 17,212 ms (-13%) | 107.0 s | 695.9 s | -3.3 pp | 54.6% |
| Oracle: shortest output first (true output lengths) | 61.8% | +9.7 pp | 16,969 ms (-14%) | 66.9 s | 647.1 s | -30.5 pp | 53.0% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 58.6% | +6.4 pp | 26,912 ms (+36%) | 187.2 s | 201.7 s | -5.1 pp | 61.6% |
| Output first + oracle shortest output first | 61.6% | +9.4 pp | 17,212 ms (-13%) | 106.2 s | 633.0 s | -28.8 pp | 53.1% |
| Continuum-style, as published (cost weight 1) | 59.0% | +6.8 pp | 26,918 ms (+36%) | 172.2 s | 182.9 s | -8.5 pp | 62.1% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 59.0% | +6.8 pp | 26,918 ms (+36%) | 172.2 s | 182.9 s | -8.5 pp | 62.1% |

#### FreeInference held-out (coding agents, next hour), 13,000 blocks, 3.5x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 30.0% | +0.0 pp | 38,343 ms (+0%) | 77.8 s | 82.1 s | +0.0 pp | 34.0% |
| FIFO | 25.3% | -4.6 pp | 44,083 ms (+15%) | 84.9 s | 86.6 s | -20.3 pp | 25.9% |
| LFU | 29.0% | -1.0 pp | 40,056 ms (+4%) | 77.3 s | 80.0 s | -6.8 pp | 31.6% |
| LeCaR | 29.9% | -0.1 pp | 37,957 ms (-1%) | 74.3 s | 78.7 s | -2.4 pp | 34.2% |
| Output first | 29.7% | -0.3 pp | 38,408 ms (+0%) | 74.8 s | 77.9 s | -0.6 pp | 33.8% |
| Task-aware (ours, uses task labels) | 29.8% | -0.2 pp | 40,238 ms (+5%) | 79.6 s | 83.4 s | -0.3 pp | 33.9% |
| UniCache, ported (uses task labels) | 28.8% | -1.2 pp | 39,972 ms (+4%) | 77.0 s | 79.6 s | -8.5 pp | 31.9% |
| UniCache, ported, plus output first | 28.8% | -1.2 pp | 39,972 ms (+4%) | 77.0 s | 79.6 s | -8.5 pp | 31.9% |
| OPT (offline oracle, maximizes cache hits) | 30.9% | +0.9 pp | 37,083 ms (-3%) | 75.2 s | 79.4 s | +0.0 pp | 35.5% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 50.0% | +20.0 pp | 34,020 ms (-11%) | 634.5 s | 1270.0 s | -22.0 pp | 38.2% |
| Shortest prompt first, aged 500 tokens/s | 36.6% | +6.6 pp | 33,931 ms (-12%) | 81.2 s | 97.7 s | -3.4 pp | 35.2% |
| Returning sessions first | 37.7% | +7.8 pp | 86,336 ms (+125%) | 468.5 s | 488.4 s | -11.9 pp | 46.4% |
| Least attained service per session (Autellix-style, no preemption) | 48.1% | +18.1 pp | 30,980 ms (-19%) | 346.1 s | 966.0 s | -0.3 pp | 37.7% |
| Oracle: shortest output first (true output lengths) | 46.5% | +16.5 pp | 29,929 ms (-22%) | 717.0 s | 1105.9 s | -44.1 pp | 39.4% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 36.9% | +6.9 pp | 82,722 ms (+116%) | 441.6 s | 457.2 s | -10.2 pp | 46.2% |
| Output first + oracle shortest output first | 46.9% | +16.9 pp | 29,604 ms (-23%) | 708.0 s | 1069.8 s | -39.0 pp | 39.6% |
| Continuum-style, as published (cost weight 1) | 38.6% | +8.7 pp | 78,071 ms (+104%) | 433.8 s | 453.9 s | -3.4 pp | 48.1% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 38.6% | +8.7 pp | 78,071 ms (+104%) | 433.8 s | 453.9 s | -3.4 pp | 48.1% |

#### Chutes held-out (chat, next 90 minutes), 13,000 blocks, 11.0x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 59.6% | +0.0 pp | 4,430 ms (+0%) | 5.0 s | 5.8 s | +0.0 pp | 51.8% |
| FIFO | 59.2% | -0.4 pp | 4,657 ms (+5%) | 5.9 s | 6.9 s | -3.0 pp | 48.1% |
| LFU | 61.9% | +2.3 pp | 4,425 ms (-0%) | 4.4 s | 5.0 s | +2.1 pp | 52.3% |
| LeCaR | 62.3% | +2.7 pp | 4,328 ms (-2%) | 4.6 s | 5.4 s | +1.0 pp | 52.5% |
| Output first | 61.3% | +1.6 pp | 4,399 ms (-1%) | 4.5 s | 5.3 s | +0.0 pp | 52.2% |
| Task-aware (ours, uses task labels) | 58.3% | -1.3 pp | 4,452 ms (+0%) | 3.8 s | 5.5 s | -1.4 pp | 50.7% |
| UniCache, ported (uses task labels) | 56.7% | -2.9 pp | 4,818 ms (+9%) | 6.1 s | 6.8 s | -6.4 pp | 48.1% |
| UniCache, ported, plus output first | 56.7% | -2.9 pp | 4,818 ms (+9%) | 6.1 s | 6.8 s | -6.4 pp | 48.1% |
| OPT (offline oracle, maximizes cache hits) | 66.7% | +7.1 pp | 4,004 ms (-10%) | 3.4 s | 4.7 s | +5.5 pp | 58.3% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 66.5% | +6.8 pp | 4,257 ms (-4%) | 3.6 s | 8.1 s | -11.7 pp | 51.7% |
| Shortest prompt first, aged 500 tokens/s | 69.0% | +9.4 pp | 4,267 ms (-4%) | 3.3 s | 8.1 s | -10.6 pp | 51.6% |
| Returning sessions first | 61.7% | +2.1 pp | 4,381 ms (-1%) | 4.6 s | 5.4 s | +0.5 pp | 52.2% |
| Least attained service per session (Autellix-style, no preemption) | 62.5% | +2.8 pp | 4,409 ms (-0%) | 5.4 s | 6.2 s | +0.5 pp | 51.7% |
| Oracle: shortest output first (true output lengths) | 59.0% | -0.6 pp | 4,268 ms (-4%) | 3.5 s | 7.5 s | -1.0 pp | 51.7% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 63.2% | +3.6 pp | 4,364 ms (-1%) | 4.6 s | 5.4 s | +0.5 pp | 52.6% |
| Output first + oracle shortest output first | 58.9% | -0.8 pp | 4,265 ms (-4%) | 3.5 s | 7.6 s | -1.0 pp | 51.9% |
| Continuum-style, as published (cost weight 1) | 60.9% | +1.2 pp | 4,415 ms (-0%) | 4.5 s | 5.3 s | +0.5 pp | 52.3% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 60.9% | +1.2 pp | 4,415 ms (-0%) | 4.5 s | 5.3 s | +0.5 pp | 52.3% |

#### Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks, 0.12x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 74.8% | +0.0 pp | 28,039 ms (+0%) | 27.8 s | 47.5 s | +0.0 pp | 16.8% |
| FIFO | 71.8% | -3.0 pp | 29,223 ms (+4%) | 37.3 s | 48.6 s | -4.1 pp | 16.0% |
| LFU | 79.8% | +5.1 pp | 26,206 ms (-7%) | 22.1 s | 41.1 s | +3.4 pp | 21.7% |
| LeCaR | 75.5% | +0.7 pp | 27,721 ms (-1%) | 25.4 s | 44.8 s | +0.2 pp | 17.2% |
| Output first | 76.7% | +2.0 pp | 27,431 ms (-2%) | 24.6 s | 43.8 s | +0.9 pp | 18.3% |
| Task-aware (ours, uses task labels) | 71.4% | -3.4 pp | 29,401 ms (+5%) | 40.0 s | 52.2 s | -4.8 pp | 18.1% |
| UniCache, ported (uses task labels) | 72.6% | -2.2 pp | 29,026 ms (+4%) | 28.2 s | 44.2 s | -2.9 pp | 12.6% |
| UniCache, ported, plus output first | 72.6% | -2.2 pp | 29,026 ms (+4%) | 28.2 s | 44.2 s | -2.9 pp | 12.6% |
| OPT (offline oracle, maximizes cache hits) | 81.2% | +6.4 pp | 25,355 ms (-10%) | 23.6 s | 41.1 s | +4.8 pp | 26.2% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 85.0% | +10.2 pp | 27,354 ms (-2%) | 37.1 s | 207.6 s | +5.8 pp | 17.2% |
| Shortest prompt first, aged 500 tokens/s | 81.9% | +7.1 pp | 27,401 ms (-2%) | 29.2 s | 55.9 s | +2.9 pp | 17.1% |
| Returning sessions first | 78.9% | +4.1 pp | 28,041 ms (+0%) | 37.8 s | 69.5 s | -0.3 pp | 16.8% |
| Least attained service per session (Autellix-style, no preemption) | 81.3% | +6.5 pp | 28,486 ms (+2%) | 47.0 s | 475.1 s | +2.5 pp | 17.1% |
| Oracle: shortest output first (true output lengths) | 81.0% | +6.2 pp | 27,490 ms (-2%) | 23.5 s | 203.8 s | +4.0 pp | 16.5% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 80.0% | +5.2 pp | 27,549 ms (-2%) | 39.3 s | 73.0 s | +0.9 pp | 18.2% |
| Output first + oracle shortest output first | 80.8% | +6.0 pp | 27,119 ms (-3%) | 25.5 s | 171.7 s | +4.3 pp | 18.1% |
| Continuum-style, as published (cost weight 1) | 80.0% | +5.2 pp | 27,502 ms (-2%) | 39.9 s | 70.9 s | +1.0 pp | 18.5% |
| Continuum-style, cost weight chosen on the tune window (0.1) | 80.1% | +5.3 pp | 27,416 ms (-2%) | 38.5 s | 71.0 s | +1.2 pp | 18.9% |

#### Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks, 0.13x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 46.1% | +0.0 pp | 41,329 ms (+0%) | 77.0 s | 90.5 s | +0.0 pp | 13.0% |
| FIFO | 37.1% | -9.0 pp | 47,270 ms (+14%) | 92.5 s | 106.4 s | -10.6 pp | 11.8% |
| LFU | 50.5% | +4.4 pp | 39,165 ms (-5%) | 72.5 s | 82.7 s | +3.4 pp | 15.9% |
| LeCaR | 45.4% | -0.7 pp | 41,703 ms (+1%) | 80.1 s | 93.8 s | -2.0 pp | 12.8% |
| Output first | 46.2% | +0.2 pp | 41,505 ms (+0%) | 79.0 s | 94.8 s | -0.7 pp | 13.5% |
| Task-aware (ours, uses task labels) | 33.3% | -12.8 pp | 58,640 ms (+42%) | 118.6 s | 131.8 s | -14.9 pp | 13.0% |
| UniCache, ported (uses task labels) | 43.8% | -2.3 pp | 42,059 ms (+2%) | 76.1 s | 89.4 s | -2.6 pp | 11.3% |
| UniCache, ported, plus output first | 43.8% | -2.3 pp | 42,059 ms (+2%) | 76.1 s | 89.4 s | -2.6 pp | 11.3% |
| OPT (offline oracle, maximizes cache hits) | 53.3% | +7.2 pp | 38,419 ms (-7%) | 71.1 s | 85.2 s | +6.0 pp | 19.0% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 69.1% | +23.0 pp | 37,897 ms (-8%) | 202.4 s | 640.2 s | +9.7 pp | 14.0% |
| Shortest prompt first, aged 500 tokens/s | 52.3% | +6.2 pp | 40,991 ms (-1%) | 74.8 s | 98.7 s | +0.2 pp | 12.9% |
| Returning sessions first | 54.7% | +8.7 pp | 41,856 ms (+1%) | 109.3 s | 137.7 s | -1.0 pp | 13.3% |
| Least attained service per session (Autellix-style, no preemption) | 59.8% | +13.8 pp | 47,716 ms (+15%) | 332.8 s | 3097.3 s | +4.9 pp | 14.2% |
| Oracle: shortest output first (true output lengths) | 57.8% | +11.8 pp | 36,899 ms (-11%) | 119.4 s | 568.1 s | +7.1 pp | 12.6% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 55.9% | +9.9 pp | 42,130 ms (+2%) | 118.1 s | 149.0 s | +0.3 pp | 13.9% |
| Output first + oracle shortest output first | 58.5% | +12.4 pp | 36,108 ms (-13%) | 102.3 s | 792.3 s | +7.9 pp | 13.1% |
| Continuum-style, as published (cost weight 1) | 56.4% | +10.4 pp | 41,571 ms (+1%) | 109.9 s | 137.5 s | +0.8 pp | 14.2% |
| Continuum-style, cost weight chosen on the tune window (0.1) | 56.5% | +10.4 pp | 41,354 ms (+0%) | 110.8 s | 139.7 s | +0.3 pp | 14.4% |

#### Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks, 0.14x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 86.8% | +0.0 pp | 63,125 ms (+0%) | 96.8 s | 132.4 s | +0.0 pp | 22.7% |
| FIFO | 86.4% | -0.4 pp | 63,796 ms (+1%) | 99.8 s | 136.1 s | -0.5 pp | 20.7% |
| LFU | 86.8% | +0.0 pp | 62,907 ms (-0%) | 97.0 s | 131.0 s | -0.4 pp | 25.1% |
| LeCaR | 86.8% | +0.0 pp | 63,125 ms (+0%) | 96.8 s | 132.4 s | +0.0 pp | 22.7% |
| Output first | 86.9% | +0.2 pp | 62,978 ms (-0%) | 97.4 s | 133.3 s | -0.1 pp | 24.8% |
| Task-aware (ours, uses task labels) | 85.8% | -0.9 pp | 64,263 ms (+2%) | 103.1 s | 143.8 s | -1.4 pp | 24.9% |
| UniCache, ported (uses task labels) | 86.5% | -0.3 pp | 63,119 ms (-0%) | 96.2 s | 133.2 s | -0.6 pp | 20.9% |
| UniCache, ported, plus output first | 86.5% | -0.3 pp | 63,119 ms (-0%) | 96.2 s | 133.2 s | -0.6 pp | 20.9% |
| OPT (offline oracle, maximizes cache hits) | 87.4% | +0.6 pp | 62,503 ms (-1%) | 94.3 s | 128.8 s | +0.0 pp | 29.1% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 91.3% | +4.5 pp | 62,087 ms (-2%) | 104.6 s | 910.1 s | +0.5 pp | 23.1% |
| Shortest prompt first, aged 500 tokens/s | 87.5% | +0.7 pp | 63,431 ms (+0%) | 100.1 s | 194.9 s | -0.2 pp | 22.8% |
| Returning sessions first | 86.6% | -0.2 pp | 63,196 ms (+0%) | 99.4 s | 140.9 s | -0.4 pp | 22.8% |
| Least attained service per session (Autellix-style, no preemption) | 87.4% | +0.6 pp | 64,262 ms (+2%) | 37.7 s | 672.2 s | -0.9 pp | 22.5% |
| Oracle: shortest output first (true output lengths) | 89.4% | +2.7 pp | 61,037 ms (-3%) | 78.5 s | 185.1 s | +1.5 pp | 22.6% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 86.9% | +0.2 pp | 62,989 ms (-0%) | 100.5 s | 142.8 s | -0.1 pp | 24.8% |
| Output first + oracle shortest output first | 89.5% | +2.8 pp | 60,818 ms (-4%) | 73.9 s | 178.5 s | +1.3 pp | 24.6% |
| Continuum-style, as published (cost weight 1) | 87.0% | +0.2 pp | 63,024 ms (-0%) | 101.1 s | 142.3 s | -0.1 pp | 24.7% |
| Continuum-style, cost weight chosen on the tune window (0.3) | 87.0% | +0.2 pp | 63,024 ms (-0%) | 101.1 s | 142.3 s | -0.1 pp | 24.7% |

#### Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks, 0.16x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 60.3% | +0.0 pp | 96,083 ms (+0%) | 214.2 s | 234.5 s | +0.0 pp | 22.0% |
| FIFO | 55.2% | -5.1 pp | 113,373 ms (+18%) | 249.9 s | 345.9 s | -6.6 pp | 20.6% |
| LFU | 60.9% | +0.6 pp | 94,614 ms (-2%) | 205.3 s | 228.9 s | +0.0 pp | 23.5% |
| LeCaR | 59.9% | -0.4 pp | 96,450 ms (+0%) | 214.3 s | 234.8 s | -1.1 pp | 22.0% |
| Output first | 60.9% | +0.7 pp | 94,405 ms (-2%) | 210.3 s | 233.4 s | +0.0 pp | 23.7% |
| Task-aware (ours, uses task labels) | 54.4% | -5.9 pp | 122,539 ms (+28%) | 260.8 s | 311.0 s | -8.6 pp | 23.6% |
| UniCache, ported (uses task labels) | 60.7% | +0.4 pp | 95,071 ms (-1%) | 207.1 s | 227.2 s | -3.3 pp | 20.2% |
| UniCache, ported, plus output first | 60.7% | +0.4 pp | 95,071 ms (-1%) | 207.1 s | 227.2 s | -3.3 pp | 20.2% |
| OPT (offline oracle, maximizes cache hits) | 63.2% | +3.0 pp | 91,679 ms (-5%) | 200.6 s | 225.7 s | +2.2 pp | 26.8% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 79.2% | +19.0 pp | 91,309 ms (-5%) | 700.5 s | 2527.6 s | -6.7 pp | 22.4% |
| Shortest prompt first, aged 500 tokens/s | 62.5% | +2.2 pp | 96,935 ms (+1%) | 224.4 s | 291.4 s | -6.7 pp | 22.0% |
| Returning sessions first | 60.0% | -0.3 pp | 98,420 ms (+2%) | 229.0 s | 255.3 s | -1.2 pp | 21.8% |
| Least attained service per session (Autellix-style, no preemption) | 63.9% | +3.6 pp | 117,184 ms (+22%) | 47.9 s | 6664.3 s | -3.1 pp | 21.6% |
| Oracle: shortest output first (true output lengths) | 68.9% | +8.7 pp | 81,175 ms (-16%) | 308.1 s | 995.0 s | -3.3 pp | 21.8% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 60.9% | +0.7 pp | 96,850 ms (+1%) | 225.5 s | 252.1 s | +0.0 pp | 23.6% |
| Output first + oracle shortest output first | 67.9% | +7.6 pp | 82,111 ms (-15%) | 328.2 s | 998.5 s | +0.0 pp | 23.6% |
| Continuum-style, as published (cost weight 1) | 60.8% | +0.5 pp | 97,160 ms (+1%) | 227.4 s | 252.1 s | -0.0 pp | 23.5% |
| Continuum-style, cost weight chosen on the tune window (0.3) | 60.8% | +0.5 pp | 97,160 ms (+1%) | 227.4 s | 252.1 s | -0.0 pp | 23.5% |

#### Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks, 0.2x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 66.4% | +0.0 pp | 7,827 ms (+0%) | 14.6 s | 21.4 s | +0.0 pp | 42.1% |
| FIFO | 64.4% | -2.0 pp | 8,105 ms (+4%) | 17.0 s | 22.9 s | -6.5 pp | 40.6% |
| LFU | 67.1% | +0.7 pp | 7,595 ms (-3%) | 14.1 s | 19.8 s | -3.2 pp | 42.9% |
| LeCaR | 66.5% | +0.1 pp | 7,825 ms (-0%) | 14.8 s | 21.8 s | -3.2 pp | 42.1% |
| Output first | 66.2% | -0.1 pp | 7,835 ms (+0%) | 14.6 s | 21.5 s | -0.3 pp | 42.1% |
| Task-aware (ours, uses task labels) | 65.9% | -0.5 pp | 7,978 ms (+2%) | 15.9 s | 26.1 s | -0.7 pp | 42.1% |
| UniCache, ported (uses task labels) | 62.9% | -3.5 pp | 8,223 ms (+5%) | 16.6 s | 24.2 s | -4.8 pp | 40.4% |
| UniCache, ported, plus output first | 62.9% | -3.5 pp | 8,223 ms (+5%) | 16.6 s | 24.2 s | -4.8 pp | 40.4% |
| OPT (offline oracle, maximizes cache hits) | 68.9% | +2.5 pp | 7,393 ms (-6%) | 14.3 s | 24.7 s | +0.0 pp | 44.3% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 68.8% | +2.4 pp | 7,508 ms (-4%) | 5.6 s | 78.9 s | -1.6 pp | 42.0% |
| Shortest prompt first, aged 500 tokens/s | 68.6% | +2.2 pp | 7,533 ms (-4%) | 6.5 s | 44.8 s | +0.0 pp | 42.1% |
| Returning sessions first | 66.5% | +0.1 pp | 7,890 ms (+1%) | 18.1 s | 27.2 s | -0.3 pp | 42.2% |
| Least attained service per session (Autellix-style, no preemption) | 66.3% | -0.1 pp | 7,787 ms (-1%) | 9.8 s | 91.4 s | -9.7 pp | 42.1% |
| Oracle: shortest output first (true output lengths) | 68.5% | +2.2 pp | 7,647 ms (-2%) | 8.7 s | 83.6 s | +0.8 pp | 42.1% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 66.7% | +0.3 pp | 7,827 ms (+0%) | 16.0 s | 26.2 s | -0.1 pp | 42.4% |
| Output first + oracle shortest output first | 68.6% | +2.2 pp | 7,655 ms (-2%) | 8.9 s | 82.1 s | -3.2 pp | 42.2% |
| Continuum-style, as published (cost weight 1) | 66.5% | +0.1 pp | 7,870 ms (+1%) | 17.8 s | 27.5 s | -0.2 pp | 42.3% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 66.5% | +0.1 pp | 7,870 ms (+1%) | 17.8 s | 27.5 s | -0.2 pp | 42.3% |

#### Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks, 0.22x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 54.2% | +0.0 pp | 10,250 ms (+0%) | 22.9 s | 28.2 s | +0.0 pp | 41.1% |
| FIFO | 50.3% | -4.0 pp | 10,868 ms (+6%) | 22.5 s | 29.8 s | -6.5 pp | 39.4% |
| LFU | 55.2% | +0.9 pp | 9,883 ms (-4%) | 22.8 s | 27.5 s | -4.8 pp | 42.0% |
| LeCaR | 53.8% | -0.5 pp | 10,321 ms (+1%) | 22.5 s | 28.7 s | -9.7 pp | 41.0% |
| Output first | 53.9% | -0.3 pp | 10,188 ms (-1%) | 23.1 s | 29.3 s | -3.2 pp | 41.3% |
| Task-aware (ours, uses task labels) | 54.2% | -0.0 pp | 10,690 ms (+4%) | 26.2 s | 30.2 s | -9.7 pp | 41.1% |
| UniCache, ported (uses task labels) | 51.9% | -2.3 pp | 10,629 ms (+4%) | 24.1 s | 31.0 s | -3.3 pp | 39.9% |
| UniCache, ported, plus output first | 51.9% | -2.3 pp | 10,629 ms (+4%) | 24.1 s | 31.0 s | -3.3 pp | 39.9% |
| OPT (offline oracle, maximizes cache hits) | 56.1% | +1.9 pp | 9,588 ms (-6%) | 21.3 s | 30.5 s | -6.5 pp | 43.0% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 59.1% | +4.9 pp | 9,275 ms (-10%) | 13.2 s | 138.6 s | -8.1 pp | 40.9% |
| Shortest prompt first, aged 500 tokens/s | 59.1% | +4.9 pp | 9,260 ms (-10%) | 19.7 s | 55.3 s | -6.5 pp | 41.0% |
| Returning sessions first | 54.5% | +0.2 pp | 10,431 ms (+2%) | 31.0 s | 40.6 s | -8.1 pp | 41.3% |
| Least attained service per session (Autellix-style, no preemption) | 55.8% | +1.5 pp | 9,911 ms (-3%) | 16.7 s | 181.3 s | -3.2 pp | 40.7% |
| Oracle: shortest output first (true output lengths) | 60.3% | +6.1 pp | 9,291 ms (-9%) | 22.2 s | 155.8 s | -6.5 pp | 41.2% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 55.1% | +0.9 pp | 10,374 ms (+1%) | 31.7 s | 40.7 s | +0.0 pp | 41.4% |
| Output first + oracle shortest output first | 58.7% | +4.5 pp | 9,568 ms (-7%) | 25.7 s | 145.8 s | -3.2 pp | 40.8% |
| Continuum-style, as published (cost weight 1) | 55.1% | +0.9 pp | 10,373 ms (+1%) | 31.7 s | 40.7 s | +0.0 pp | 41.4% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 55.1% | +0.9 pp | 10,373 ms (+1%) | 31.7 s | 40.7 s | +0.0 pp | 41.4% |


---

## Part 4. Policies that hold requests back, and whether they carry over between traces

Source: `results/hold-back.md`

### Policies that hold requests back, and whether they carry over to other traces (simulator, held-out)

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


---

## Part 5. GPU against simulator: eviction policies (3 to 4 December)

Source: `results/transfer-summary.md`

### Do simulator-predicted gains over LRU show up on the GH200?

One row per policy and GPU job (policy and LRU on the same node, back to back). Gains are over LRU.
Simulator columns: at the nominal arrival rate, and (goodput only) with the rate matched to the job's own LRU run.

| Window | Rate | Node | Policy | Goodput: sim | sim matched | GPU | Hit ratio: sim | GPU | Mean latency: sim | GPU |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| t1.heldout | 0.6 | gh143 | agent_t1_single_b | +13.8 | +13.8 | +15.1 | +7.0 | +6.7 | -23.2% | -23.4% |
| t1.heldout | 0.6 | gh152 | task_aware | +6.8 | +9.6 | +9.6 | +4.5 | +4.5 | -13.9% | -19.6% |
| t1.train | 0.5 | gh152 | agent_t1_single_b | +23.9 | +22.3 | +24.0 | +9.6 | +9.3 | -36.7% | -34.8% |
| t2.heldout, 8,000 blocks | 1.0 | gh152 | agent_t2_single_b (first hook) | +18.5 | +10.4 | +14.8 | +12.6 | +13.0 | -26.8% | -33.1% |
| t2.heldout, 8,000 blocks | 1.0 | gh068 | agent_t2_multi_a | +20.3 | +16.0 | +19.5 | +11.9 | +11.7 | -28.5% | -30.2% |
| t2.heldout, 8,000 blocks | 1.0 | gh068 | agent_t2_single_b | +18.5 | +16.8 | +19.6 | +12.5 | +12.6 | -26.9% | -31.6% |
| t2.heldout, 8,000 blocks | 1.0 | gh072 | lfu | +13.3 | +10.1 | +10.5 | -0.7 | -1.9 | -21.6% | -21.0% |
| t2.train, 8,000 blocks | 0.9 | gh152 | agent_t2_multi_a (first hook) | +7.6 | +17.9 | +13.9 | +8.8 | -4.2 | -17.7% | -19.7% |
| t2.train, 8,000 blocks | 0.9 | gh152 | lfu (first hook) | +6.4 | +15.2 | +12.0 | -4.9 | -6.1 | -11.7% | -18.1% |
| t2.train, 8,000 blocks | 0.9 | gh008 | agent_t2_multi_a | +8.2 | +14.0 | +13.1 | +10.8 | +12.0 | -18.1% | -21.6% |
| t2.train | 1.075 | gh015 | agent_t2_single_a (first hook) | +1.9 | +1.9 | +3.2 | +4.0 | +3.8 | -10.7% | -13.2% |
| t2.train | 1.075 | gh015 | lfu (first hook) | +0.5 | +0.5 | +1.6 | -0.8 | -1.3 | -5.7% | -9.5% |
| t3.train | 1.365 | gh072 | agent_t3_single_a | +5.1 | +5.9 | +6.5 | +4.8 | +4.9 | -6.2% | -7.4% |

Over the 12 comparisons that measure the simulator (the first-hook run of agent_t2_multi_a is left out):

| Metric | Mean absolute error of the predicted gain | Same sign as the GPU | Noise on the GPU (LRU against LRU, same job) |
|---|---:|---:|---:|
| Goodput, sim at nominal rate | 2.2 pp | 12 of 12 | 0.9, 2.3, 1.8 pp |
| Goodput, sim at matched rate | 1.8 pp | 12 of 12 | |
| Hit ratio | 0.5 pp | 12 of 12 | 0.7, 0.1, 0.0 pp |
| Mean latency | 3.2 points | 12 of 12 | 9.4, 0.5, 4.7 points |


---

## Part 6. GPU against simulator: scheduling and joint policies (4 to 6 December)

Source: `results/sched-transfer.md`

### Scheduling on the GPU against the simulator (one GH200, Qwen3-32B-FP8, vLLM 0.33)

Each job ran its policies one after another on one node. Gains are against the first LRU, first come first
served run of the same job, over the requests that completed in every run of the job and in every simulator
twin. Simulator: same trace, policy and cache size, nominal load. Hook columns: how many scheduling passes
the queue-order policy was asked in, in how many it changed the queue, requests held back, invalid answers.

#### Job 3727761: unicache-t2.heldout.w420.jsonl, 1.0x, 8000 blocks, node gh037

3,641 requests compared. LRU with first come, first served: goodput 53.6% on the GPU and 56.4% in the simulator; mean latency 6,442 and 5,950 ms; p99 first-token time 10.8 and 9.8 s; hit ratio 57.7 and 57.8%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 10.8 s | 9.8 s | +0.0 pp | +0.0 pp | — |
| 2 | lru eviction, fcfs order (through the hook) | +2.1 pp | +0.0 pp | -5% | +0% | 9.7 s | 9.8 s | +0.0 pp | +0.0 pp | 11,973 / 0 / 0 / 0 |

#### Job 3727828: unicache-t2.heldout.w420.jsonl, 1.0x, 8000 blocks, node gh126

3,910 requests compared. LRU with first come, first served: goodput 58.4% on the GPU and 59.4% in the simulator; mean latency 5,910 and 5,609 ms; p99 first-token time 10.6 and 9.8 s; hit ratio 64.5 and 64.3%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 10.6 s | 9.8 s | +0.0 pp | +0.0 pp | — |
| 2 | lru eviction, sjf order (through the hook) | +31.6 pp | +31.3 pp | -16% | -8% | 35.1 s | 40.5 s | +0.5 pp | +0.1 pp | 11,725 / 1,621 / 0 / 0 |
| 3 | agent_t2_both_latency_guard_r3 (eviction and queue order) | +30.1 pp | +30.2 pp | -34% | -32% | 10.3 s | 10.3 s | +8.9 pp | +9.1 pp | 9,970 / 1,097 / 0 / 0 |

#### Job 3728375: unicache-t1.heldout.w240.jsonl, 0.6x, 13000 blocks, node gh151

6,946 requests compared. LRU with first come, first served: goodput 53.1% on the GPU and 50.6% in the simulator; mean latency 3,890 and 4,290 ms; p99 first-token time 8.4 and 10.3 s; hit ratio 51.6 and 49.8%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 8.4 s | 10.3 s | +0.0 pp | +0.0 pp | — |
| 2 | lru eviction, sjf order (through the hook) | +7.1 pp | +5.6 pp | -5% | -4% | 20.1 s | 35.0 s | +0.0 pp | +1.0 pp | 9,276 / 2,696 / 0 / 0 |
| 3 | agent_t1_both_latency_guard_r1 (eviction and queue order) | +11.4 pp | +12.0 pp | -27% | -30% | 4.1 s | 4.9 s | +7.5 pp | +9.3 pp | 8,755 / 1,288 / 0 / 0 |

#### Job 3728517: unicache-t2.heldout.w420.jsonl, 1.0x, 8000 blocks, node gh113

3,913 requests compared. LRU with first come, first served: goodput 56.3% on the GPU and 59.4% in the simulator; mean latency 6,283 and 5,602 ms; p99 first-token time 11.5 and 9.8 s; hit ratio 64.8 and 64.7%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 11.5 s | 9.8 s | +0.0 pp | +0.0 pp | — |
| 2 | continuum_style (eviction and queue order) | +16.1 pp | +15.1 pp | +13% | +21% | 25.3 s | 22.7 s | +2.3 pp | +2.6 pp | 12,943 / 1,321 / 0 / 0 |
| 3 | lfu eviction, first come first served (no hook) | +3.2 pp | +12.2 pp | -17% | -21% | 7.0 s | 6.0 s | -7.5 pp | -5.8 pp | — |
| 4 | agent_t2_kv_goodput_r2 eviction, first come first served (no hook) | +19.3 pp | +18.1 pp | -34% | -28% | 5.1 s | 5.3 s | +4.9 pp | +5.0 pp | — |

#### Job 3728861: unicache-t1.heldout.w240.jsonl, 0.6x, 13000 blocks, node gh141

7,148 requests compared. LRU with first come, first served: goodput 54.6% on the GPU and 49.3% in the simulator; mean latency 3,809 and 4,547 ms; p99 first-token time 8.1 and 10.4 s; hit ratio 51.9 and 48.3%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 8.1 s | 10.4 s | +0.0 pp | +0.0 pp | — |
| 2 | continuum_style (eviction and queue order) | +4.9 pp | +7.4 pp | -3% | -1% | 22.4 s | 30.4 s | +3.1 pp | +5.6 pp | 9,424 / 2,604 / 0 / 0 |

#### Job 3728965: bc.heldout.t150.jsonl, 0.12x, 13000 blocks, node gh152

947 requests compared. LRU with first come, first served: goodput 38.2% on the GPU and 74.8% in the simulator; mean latency 47,656 and 26,740 ms; p99 first-token time 47.5 and 21.4 s; hit ratio 24.3 and 19.0%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 47.5 s | 21.4 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_bc_both_latency_guard_r3 (eviction and queue order) | +20.3 pp | +10.3 pp | -19% | -11% | 58.2 s | 31.9 s | +8.0 pp | +8.4 pp | 15,265 / 14,791 / 128,634 / 0 |

#### Job 3729230: unicache-t2.heldout.w420.jsonl, 1.0x, 8000 blocks, node gh058

4,000 requests compared. LRU with first come, first served: goodput 55.9% on the GPU and 60.3% in the simulator; mean latency 6,640 and 5,496 ms; p99 first-token time 12.4 and 9.8 s; hit ratio 66.7 and 66.8%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 12.4 s | 9.8 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_t2_both_latency_guard_glia_r3 (eviction and queue order) | +29.1 pp | +27.0 pp | -39% | -31% | 10.8 s | 10.1 s | +8.2 pp | +8.0 pp | 10,710 / 742 / 0 / 0 |

#### Job 3734262: unicache-t3.heldout.w420.jsonl, 1.365x, 13000 blocks, node gh152

30 requests compared. LRU with first come, first served: goodput 100.0% on the GPU and 100.0% in the simulator; mean latency 3,132 and 3,008 ms; p99 first-token time 0.2 and 0.2 s; hit ratio 7.8 and 7.8%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 0.2 s | 0.2 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_t3_both_latency_guard_glia_r1 (eviction and queue order) | +0.0 pp | +0.0 pp | -1% | +0% | 0.3 s | 0.2 s | +0.0 pp | +0.0 pp | 12,949 / 1,420 / 0 / 0 |
| 3 | agent_t3_both_latency_guard_r6 (eviction and queue order) | -3.3 pp | +0.0 pp | -51% | +0% | 0.2 s | 0.2 s | -5.7 pp | +0.0 pp | — |

#### Job 3734420: bc.heldout.t150.jsonl, 0.12x, 13000 blocks, node gh017

946 requests compared. LRU with first come, first served: goodput 56.4% on the GPU and 74.6% in the simulator; mean latency 37,387 and 26,764 ms; p99 first-token time 32.5 and 21.4 s; hit ratio 29.2 and 19.1%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 32.5 s | 21.4 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_bc_both_latency_guard_glia_r2 (eviction and queue order) | +13.5 pp | +11.8 pp | -9% | -8% | 45.3 s | 33.5 s | +2.5 pp | +5.3 pp | 9,643 / 255 / 0 / 0 |
| 3 | agent_bc_both_latency_guard_r3 (eviction and queue order) | +15.5 pp | +10.6 pp | -13% | -11% | 48.2 s | 31.9 s | +6.0 pp | +8.4 pp | 11,041 / 10,216 / 63,443 / 0 |

#### Job 3735249: unicache-t1.heldout.w240.jsonl, 0.6x, 13000 blocks, node gh053

6,787 requests compared. LRU with first come, first served: goodput 57.0% on the GPU and 51.9% in the simulator; mean latency 3,463 and 3,959 ms; p99 first-token time 7.4 and 8.9 s; hit ratio 53.6 and 51.8%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 7.4 s | 8.9 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_t1_both_latency_guard_glia_r2 (eviction and queue order) | +5.7 pp | +14.2 pp | -10% | -23% | 13.5 s | 9.7 s | +3.2 pp | +8.8 pp | 8,716 / 2,480 / 0 / 0 |
| 3 | agent_t1_both_latency_guard_r1 (eviction and queue order) | +12.0 pp | +12.2 pp | -24% | -27% | 3.7 s | 4.9 s | +6.4 pp | +7.9 pp | 7,971 / 1,227 / 0 / 0 |

#### Job 3735490: unicache-t3.heldout.w420.jsonl, 1.365x, 13000 blocks, node gh019

1,987 requests compared. LRU with first come, first served: goodput 21.5% on the GPU and 31.8% in the simulator; mean latency 15,716 and 10,342 ms; p99 first-token time 23.0 and 15.9 s; hit ratio 21.8 and 21.8%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 23.0 s | 15.9 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_t3_both_latency_guard_r6 (eviction and queue order) | +2.6 pp | +18.8 pp | -5% | -12% | 22.5 s | 14.6 s | +7.2 pp | +6.8 pp | 13,151 / 2,754 / 0 / 0 |
| 3 | agent_t3_both_latency_guard_glia_r1 (eviction and queue order) | +2.3 pp | +16.8 pp | -13% | -14% | 25.7 s | 19.1 s | +5.2 pp | +5.0 pp | 13,162 / 1,483 / 0 / 0 |

#### Job 3735726: unicache-t2.heldout.w420.jsonl, 1.0x, 8000 blocks, node gh030

3,840 requests compared. LRU with first come, first served: goodput 54.6% on the GPU and 58.7% in the simulator; mean latency 6,971 and 5,689 ms; p99 first-token time 12.4 and 9.8 s; hit ratio 62.3 and 62.7%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 12.4 s | 9.8 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_t2_both_latency_guard_glia_untuned_r3 (eviction and queue order) | +27.1 pp | +20.3 pp | -39% | -20% | 9.9 s | 11.8 s | +10.6 pp | +10.0 pp | 11,014 / 4,864 / 0 / 0 |
| 3 | agent_t2_both_latency_guard_glia_r3 (eviction and queue order) | +32.1 pp | +28.1 pp | -43% | -31% | 10.1 s | 10.2 s | +9.4 pp | +9.1 pp | 10,255 / 686 / 0 / 0 |
| 4 | agent_t2_both_latency_guard_r3 (eviction and queue order) | +31.0 pp | +30.7 pp | -40% | -32% | 10.3 s | 10.3 s | +10.2 pp | +9.5 pp | 10,390 / 1,194 / 0 / 0 |


---

## Part 7. Single agent against a Glia-style team; role ablation

Source: `results/multi-agent.md`

### Single agent against a Glia-style team at an equal budget (simulator, held-out)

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

#### What the team's files show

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


---

## Part 8. The team's final T#2 policy and its own explanation (ran on the GPU: +29.1 pp)

Source: `kvpolicy/policies/agent_t2_both_latency_guard_glia_r3.py`

```python
"""Joint policy (submission 20 after ablation; see EXPLAIN.md).

Eviction: strict tiers, least recently used inside each tier:
  0 generated-token blocks (never reused),
  1 prompt blocks of a session seen with one request,
  2 prompt blocks of a session seen with >=2 requests.
Admission: a request of a session with nothing cached yet gets a NEW_MS head start over FCFS."""
import heapq

from kvpolicy.api import Policy as Base

NEW_MS = 10000.0  # head start of a new session's first request over FCFS


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}  # session -> set of request ids that cached prompt blocks (capped at 2)

    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        reqs = self.sess_reqs.get(s)
        if reqs is None:
            reqs = self.sess_reqs[s] = set()
        if not block.is_output and len(reqs) < 2:
            reqs.add(block.request)

    def tier(self, block):
        if block.is_output:
            return 0
        reqs = self.sess_reqs.get(block.session)
        return 2 if reqs is not None and len(reqs) > 1 else 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.tier(block), now, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def order(self, waiting, running, now):
        seen = self.sess_reqs
        keys = []
        for i, w in enumerate(waiting):
            new = w.session is None or w.session not in seen
            keys.append((w.first_seen - (NEW_MS if new else 0), i))
        keys.sort()
        return [i for _, i in keys]
```

Source: `runs/glia/t2-both-latency_guard-glia-r3/ws/EXPLAIN.md` (written by the team's ablator agent, not by us)

### EXPLAIN: ablation of submission 20 (3685 ms, goodput 88.37%)

Keep rule: a removal stays if mean latency <= 3722 ms (3685 + 1%) and TTFT p99 is within the limit (17033).
Noise floor of a decision-neutral perturbation is ~0.3% (ledger 7).

#### Mechanisms of submission 20 (line numbers in policy.py as of submission 20)

| # | Mechanism | What it does | Lines |
|---|-----------|--------------|-------|
| M1 | Output blocks first | Generated-token blocks (never reused) are tier 0, evicted before any prompt block | 80-81 |
| M2 | Session-count protection | Prompt blocks of a session that has cached blocks from >=2 requests are tier 2 (evicted last) | 56-62, 84-85 |
| M3 | Hit protection | Prompt blocks reused by any request (hits>0) are tier 2 | 82-83 |
| M4 | LRU inside a tier | Lazy heap keyed (tier, idle time); stale entries skipped by stamp | 87-90, 96-100, 108-116 |
| M5 | Turn-1 head start | Waiting request of a session never seen in the cache sorts as if it arrived NEW_MS = 10 s earlier | 17, 63-72, 119-131 |
| M6 | Measurement | Bookkeeping for stats(); no effect on decisions | 15, 20-25, 36-52, 73-77, 91-94, 101-106, 115, 120-121, 133-220 |

#### Ablation results (mean latency with / without; each removal tested alone)

| # | Mechanism | Verdict | With | Without | Submission | Note |
|---|-----------|---------|------|---------|------------|------|
| M2 | Session-count protection | kept | 3685 | 3768 (+2.3%) | 25 | Hit ratio 79.1 -> 70.1; this tier holds most of the reuse |
| M3 | Hit protection | **removed** | 3685 | 3705 (+0.5%) | 26 | Inside the 1% band; hit 79.08 -> 78.89 |
| M1 | Output blocks first | kept | 3705 | 3738 (+0.9% vs 26, +1.4% vs 20) | 27 | Outside the band |
| M5 | Turn-1 head start (10 s) | kept | 3705 | 3970 (+7.2%) | 28 | The largest single mechanism; also the source of the TTFT tail (p99 7.9 -> 12.2 s) |
| M4 | LRU inside a tier | kept, not ablated | - | - | - | It is the baseline order; the tiers are added on top of it |
| M6 | Measurement | **removed** | 3685 | (identical decisions) | 25, 29 | Removed along with M2 in 25; 29 (no stats) = 26 exactly |

Constants: NEW_MS = 10000 is already round. It was not re-tuned (ledger 18-20: 1 s 3830, 3 s 3804, 10 s 3685).
Final check: submission 29, the clean rewrite, gave 3705 ms, goodput 88.27%, hit 78.89%, TTFT p99 12178 (limit 17033), worst 15317,
identical to 26. It is the last submission, and one submission was left unused on purpose.
Cost of simplifying: +20 ms (+0.5%) against 20, inside the 1% budget. The p99 margin is 28%, against 30% for 20.

#### The final policy in plain words

1. Keep a list of the idle cached blocks. Evict them in three strict groups, oldest-idle first within each group.
2. First evict blocks that hold generated tokens, since no later prompt contains them.
3. Next evict prompt blocks of sessions that so far have cached prompt blocks from only one request.
4. Evict last the prompt blocks of sessions that have cached prompt blocks from two or more requests.
5. A session counts as "seen" once any of its blocks has been cached.
6. To order the waiting queue, sort by arrival time. A request whose session has not been seen (a new conversation, or no session) counts as if it arrived 10 seconds earlier.
7. Ties keep the server's queue order. Every waiting request is returned, so none is held back.
8. The policy keeps no other state and needs no statistics.


---

## Part 9. Online serving

Source: `results/online-chutes.md`

### Online serving on the whole Chutes trace (simulator), 8.0x, 13,000 blocks

131 days of real chat traffic in 19 weekly windows; one arrival-rate multiplier for every week, for tuning and for
serving. The policy for week k+1 is tuned by one agent (eviction and scheduling, mean latency with the p99
limit, 20 minutes) on the 3,000 consecutive requests of week k, before its day 6, with the most prompt tokens
per second. It is scored on all of week k+1, replayed on its own from an empty cache.
Totals are over the weeks every repeat of every arm covers, weighted by requests; mean ± sample SD over repeats.
The p99 limit applies on the tuning slice only, relative to the default there. On the slices of weeks 0, 1 and 2
the default is collapsed (p99 first-token time 5,693 s, 502 s and 1,273 s), so the limit constrains nothing for the
policies that serve weeks 1 to 3, the tuned-once policy included; the last column checks the tail on the weeks served.

Weeks in the totals: 1 to 18 (18 weeks, 374,623 requests).

| Arm | n | Goodput | Gain over default | Mean latency | Change | Weeks better than default by 1 pp or more | Weeks worse by 1 pp or more | Weeks with p99 first-token time over 1.10x the default's |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Default throughout (LRU, first come first served) | 1 | 80.2% | | 89.9 s | | | | |
| Tuned once on week 0, kept for weeks 1 to 18 | 3 | 84.0 ± 1.3% | +3.8 ± 1.3 pp | 52.3 ± 1.1 s | -42 ± 1% | 5.7 ± 2.3 | 3.7 ± 6.4 | 3.3 ± 2.3 |
| Re-tuned every week, from the default | 3 | 83.2 ± 0.3% | +3.0 ± 0.3 pp | 68.8 ± 13.8 s | -23 ± 15% | 6.7 ± 0.6 | 0.0 ± 0.0 | 2.0 ± 1.0 |
| Re-tuned every week, from the previous policy and notes | 3 | 83.1 ± 0.4% | +2.9 ± 0.4 pp | 70.7 ± 16.4 s | -21 ± 18% | 6.3 ± 1.5 | 0.7 ± 1.2 | 1.3 ± 0.6 |

#### By week: goodput gain over the default, pp (mean over repeats; default goodput and requests in the first rows)

| | W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | W9 | W10 | W11 | W12 | W13 | W14 | W15 | W16 | W17 | W18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Requests | 29,874 | 43,223 | 39,548 | 49,049 | 28,454 | 28,558 | 20,749 | 19,180 | 20,797 | 21,417 | 13,751 | 17,766 | 12,075 | 12,885 | 9,470 | 3,812 | 1,642 | 2,373 |
| Default goodput, % | 73.3 | 42.2 | 79.5 | 90.6 | 71.0 | 81.3 | 81.5 | 89.0 | 92.2 | 89.7 | 93.9 | 95.3 | 93.2 | 91.2 | 90.6 | 93.4 | 90.7 | 94.4 |
| Tuned once on week 0, kept for weeks 1 to 18 | +9.6 | +22.7 | +1.7 | +0.7 | +1.1 | +3.5 | +0.6 | -0.7 | -0.4 | +0.0 | -1.1 | -0.6 | -0.7 | -0.9 | -1.1 | -0.8 | -0.5 | -0.3 |
| Re-tuned every week, from the default | +9.6 | +10.8 | +2.0 | +1.0 | +1.7 | +3.6 | +1.7 | +0.5 | +0.6 | +0.5 | +0.1 | +0.3 | +0.3 | +0.5 | +0.6 | +0.4 | +0.3 | +0.1 |
| Re-tuned every week, from the previous policy and notes | +9.6 | +9.8 | +2.5 | +0.3 | +1.8 | +4.6 | +1.1 | -0.8 | +0.5 | +1.0 | +0.2 | +0.3 | +0.3 | +0.6 | +0.7 | +0.4 | +0.3 | +0.1 |

#### By week: mean latency change against the default, % (mean over repeats)

| | W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | W9 | W10 | W11 | W12 | W13 | W14 | W15 | W16 | W17 | W18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned once on week 0, kept for weeks 1 to 18 | -37 | -45 | -1 | -1 | -60 | -2 | -3 | +1 | +1 | +0 | +2 | +2 | +1 | +1 | +2 | +1 | +0 | +0 |
| Re-tuned every week, from the default | -37 | -25 | -2 | -1 | -2 | -3 | -4 | -1 | -1 | -1 | -0 | -0 | -0 | -1 | -0 | -0 | -0 | -0 |
| Re-tuned every week, from the previous policy and notes | -37 | -22 | -1 | -1 | -27 | -3 | -4 | +1 | -0 | -2 | -0 | -0 | -0 | -1 | -1 | -0 | -0 | -0 |

Source: `results/online.md`

### Online serving on eight continuous hours of FreeInference (simulator), 2.9x, 13,000 blocks

A policy tuned on hour w is active two hours later; hours 48 and 49 run the default in every arm. Agents edit
eviction and scheduling, are scored on mean latency, and have 21 minutes (one hour of server time). Serving rate
is the same in every hour. "Knee load": the lowest rate on a fixed grid at which LRU goodput on that hour, replayed
alone, is under 80% (hours 48 to 53: 14x, 4.5x, 3.5x, 3.0x, 5.5x, 7x); only the tuning replay uses it.
Cells: goodput in that hour, mean ± sample SD over repeats (one continuous replay per repeat).

| Arm | n | Hour 50 | Hour 51 | Hour 52 | Hour 53 | Hour 54 | Hour 55 | Goodput, hours 50 to 55 | Mean latency, hours 50 to 55 | Requests waiting over 30 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default throughout (LRU, first come first served) | 1 | 8.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.9% | 122.1 s | 91.1% |
| Tuned once on hour 48 at the serving rate, kept for hours 50 to 55 | 3 | 8.2 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 1.9 ± 0.0% | 122.1 ± 0.0 s | 91.1 ± 0.0% |
| Re-tuned every hour at the serving rate, from the default | 3 | 8.2 ± 0.0% | 0.0 ± 0.0% | 1.9 ± 2.8% | 0.0 ± 0.0% | 6.5 ± 11.2% | 6.8 ± 11.7% | 4.3 ± 3.5% | 129.9 ± 14.6 s | 75.5 ± 16.9% |
| Re-tuned every hour at that hour's knee load, from the default | 3 | 66.1 ± 42.4% | 63.5 ± 55.0% | 66.1 ± 57.2% | 65.7 ± 56.9% | 66.0 ± 57.1% | 66.2 ± 57.3% | 65.5 ± 53.9% | 41.0 ± 62.9 s | 29.6 ± 51.2% |
| Re-tuned every hour at that hour's knee load, from the previous policy and notes | 3 | 90.3 ± 0.4% | 94.8 ± 0.8% | 99.0 ± 0.1% | 98.5 ± 0.0% | 99.0 ± 0.0% | 99.3 ± 0.0% | 96.4 ± 0.1% | 4.7 ± 0.0 s | 0.0 ± 0.0% |
| Reference, not online: tuned once on hour 50 at its knee load, active from hour 50 | 3 | 66.6 ± 41.9% | 63.3 ± 54.8% | 66.0 ± 57.2% | 65.7 ± 56.9% | 66.0 ± 57.1% | 66.2 ± 57.3% | 65.5 ± 53.7% | 41.5 ± 63.7 s | 29.3 ± 50.8% |


---

## Part 10. Who pays for the gain on the GPU (by prompt length and turn)

Source: `results/reward-check.md`

### Who pays for the goodput gain? GPU runs, policy against the LRU run of the same job

Requests completed in every run of the job. Goodput = first token within 2 s and mean token gap within 50 ms.

#### Gain over LRU under different objectives

| Job and policy | Goodput (2 s) pp | Goodput with a 1 s target, pp | with a 4 s target, pp | Token-weighted goodput, pp | Mean first-token time | Mean latency |
|---|---:|---:|---:|---:|---:|---:|
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | +19.5 | +13.4 | +23.7 | +17.6 | -58% | -30% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | +19.6 | +14.2 | +25.9 | +17.6 | -60% | -32% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | +10.5 | +2.6 | +19.4 | +7.6 | -45% | -21% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | +13.1 | +18.0 | +7.9 | +13.0 | -63% | -22% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | +15.1 | +15.2 | +12.9 | +17.8 | -51% | -23% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | +9.6 | +13.0 | +8.6 | +10.9 | -44% | -20% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | +24.0 | +21.5 | +13.6 | +30.6 | -76% | -35% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | +6.5 | +6.8 | +4.6 | +5.7 | -14% | -7% |

#### First-token time distribution (LRU → policy, ms) and requests that change side

| Job and policy | p50 | p90 | p99 | p99 latency | Gained the target | Lost the target | First token over 1 s sooner | over 1 s later |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | 1,260 → 200 | 8,585 → 4,091 | 10,570 → 5,943 | 27,075 → 21,338 | 19.8% | 0.3% | 41.7% | 0.0% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | 1,260 → 189 | 8,585 → 3,807 | 10,570 → 5,611 | 27,075 → 20,759 | 19.9% | 0.3% | 42.2% | 0.0% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | 1,447 → 887 | 8,412 → 4,748 | 10,713 → 6,396 | 26,764 → 23,153 | 12.1% | 1.6% | 40.8% | 2.6% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | 158 → 137 | 3,056 → 1,190 | 8,411 → 4,142 | 21,974 → 19,208 | 13.4% | 0.3% | 21.4% | 0.1% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | 209 → 157 | 4,351 → 1,842 | 7,783 → 4,335 | 23,288 → 20,622 | 18.9% | 3.9% | 22.5% | 0.6% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | 194 → 155 | 3,948 → 2,015 | 7,270 → 4,663 | 23,381 → 20,788 | 14.0% | 4.4% | 19.5% | 0.6% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | 152 → 140 | 4,177 → 887 | 6,862 → 1,905 | 22,788 → 18,058 | 24.5% | 0.5% | 29.6% | 0.0% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | 2,402 → 1,894 | 14,670 → 13,505 | 18,330 → 16,954 | 29,656 → 28,003 | 6.5% | 0.0% | 29.3% | 0.0% |

#### By task

| Job and policy | Task | Requests | Goodput LRU → policy | Change, pp | Mean first-token time | Mean latency |
|---|---|---:|---:|---:|---:|---:|
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | AgentBank_alfred | 1,671 | 62.4% → 76.5% | +14.1 | -53% | -46% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | AgentBank_apps | 434 | 44.2% → 73.0% | +28.8 | -64% | -23% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | Codeparrot | 402 | 42.5% → 71.9% | +29.4 | -64% | -32% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | ShareGPT | 662 | 45.8% → 65.6% | +19.8 | -56% | -23% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | mashqa | 420 | 47.1% → 68.8% | +21.7 | -61% | -39% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | AgentBank_alfred | 1,671 | 62.4% → 76.5% | +14.1 | -55% | -47% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | AgentBank_apps | 434 | 44.2% → 73.7% | +29.5 | -65% | -24% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | Codeparrot | 402 | 42.5% → 71.1% | +28.6 | -66% | -34% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | ShareGPT | 662 | 45.8% → 66.2% | +20.4 | -58% | -24% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | mashqa | 420 | 47.1% → 68.3% | +21.2 | -62% | -41% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | AgentBank_alfred | 1,674 | 62.7% → 68.6% | +5.9 | -39% | -33% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | AgentBank_apps | 434 | 45.4% → 61.8% | +16.4 | -49% | -14% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | Codeparrot | 402 | 44.0% → 60.7% | +16.7 | -50% | -22% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | ShareGPT | 663 | 45.4% → 58.5% | +13.1 | -45% | -16% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | mashqa | 419 | 48.2% → 60.9% | +12.6 | -47% | -29% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | AgentBank_alfred | 1,655 | 85.4% → 96.2% | +10.8 | -59% | -41% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | AgentBank_apps | 421 | 76.7% → 95.2% | +18.5 | -68% | -16% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | Codeparrot | 402 | 80.3% → 93.8% | +13.4 | -66% | -21% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | ShareGPT | 632 | 79.0% → 93.7% | +14.7 | -65% | -17% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | mashqa | 442 | 81.0% → 95.0% | +14.0 | -64% | -28% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | AgentBank_alfred | 3,740 | 62.7% → 78.9% | +16.2 | -51% | -37% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | AgentBank_apps | 251 | 84.9% → 93.2% | +8.4 | -51% | -11% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | Codeparrot | 217 | 86.2% → 93.1% | +6.9 | -48% | -13% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | ShareGPT | 486 | 75.5% → 92.4% | +16.9 | -54% | -14% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | mashqa | 256 | 82.4% → 91.4% | +9.0 | -49% | -19% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | AgentBank_alfred | 3,837 | 65.7% → 75.6% | +9.8 | -44% | -31% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | AgentBank_apps | 251 | 86.1% → 91.2% | +5.2 | -46% | -10% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | Codeparrot | 217 | 87.1% → 91.2% | +4.1 | -44% | -12% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | ShareGPT | 492 | 74.4% → 89.4% | +15.0 | -48% | -11% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | mashqa | 256 | 86.3% → 91.4% | +5.1 | -42% | -16% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | AgentBank_alfred | 3,494 | 69.2% → 94.7% | +25.4 | -77% | -57% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | AgentBank_apps | 247 | 84.2% → 100.0% | +15.8 | -70% | -13% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | Codeparrot | 222 | 83.3% → 100.0% | +16.7 | -72% | -17% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | ShareGPT | 391 | 74.2% → 96.9% | +22.8 | -74% | -18% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | mashqa | 265 | 78.9% → 98.9% | +20.0 | -75% | -27% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | AgentBank_apps | 422 | 43.1% → 50.5% | +7.3 | -14% | -7% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | Codeparrot | 401 | 39.4% → 48.4% | +9.0 | -14% | -9% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | ShareGPT | 679 | 51.4% → 56.7% | +5.3 | -13% | -6% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | mashqa | 442 | 41.0% → 46.4% | +5.4 | -14% | -10% |

#### By prompt length (tokens)

| Job and policy | Prompt tokens | Requests | Goodput LRU → policy | Change, pp | Mean first-token time | Mean latency |
|---|---|---:|---:|---:|---:|---:|
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | under 500 | 1,195 | 55.9% → 74.6% | +18.7 | -58% | -25% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | 500 to 2,000 | 1,721 | 42.5% → 66.0% | +23.5 | -57% | -32% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | 2,000 to 8,000 | 673 | 75.2% → 86.0% | +10.8 | -60% | -48% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | under 500 | 1,195 | 55.9% → 75.3% | +19.4 | -60% | -27% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | 500 to 2,000 | 1,721 | 42.5% → 65.7% | +23.2 | -59% | -34% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | 2,000 to 8,000 | 673 | 75.2% → 85.9% | +10.7 | -61% | -49% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | under 500 | 1,195 | 56.5% → 67.9% | +11.4 | -47% | -18% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | 500 to 2,000 | 1,722 | 43.0% → 57.1% | +14.2 | -46% | -23% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | 2,000 to 8,000 | 675 | 75.9% → 75.3% | -0.6 | -31% | -21% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | under 500 | 1,133 | 82.5% → 95.6% | +13.1 | -64% | -18% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | 500 to 2,000 | 1,740 | 81.7% → 94.8% | +13.2 | -63% | -22% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | 2,000 to 8,000 | 678 | 82.7% → 95.7% | +13.0 | -63% | -43% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | 8,000 and over | 1 | 0.0% → 0.0% | +0.0 | -1% | -2% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | under 500 | 1,736 | 76.5% → 88.3% | +11.8 | -53% | -20% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | 500 to 2,000 | 2,816 | 65.0% → 80.9% | +16.0 | -50% | -25% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | 2,000 to 8,000 | 398 | 41.7% → 64.8% | +23.1 | -48% | -34% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | under 500 | 1,742 | 78.6% → 86.5% | +7.9 | -46% | -17% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | 500 to 2,000 | 2,879 | 67.8% → 77.8% | +10.1 | -44% | -21% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | 2,000 to 8,000 | 432 | 44.9% → 58.6% | +13.7 | -41% | -28% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | under 500 | 1,764 | 83.2% → 98.0% | +14.9 | -71% | -23% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | 500 to 2,000 | 2,571 | 67.2% → 94.7% | +27.5 | -77% | -40% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | 2,000 to 8,000 | 283 | 41.0% → 89.4% | +48.4 | -81% | -61% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | 8,000 and over | 1 | 0.0% → 0.0% | +0.0 | -1% | -4% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | under 500 | 914 | 43.4% → 51.3% | +7.9 | -13% | -7% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | 500 to 2,000 | 1,022 | 45.9% → 51.3% | +5.4 | -14% | -8% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | 2,000 to 8,000 | 8 | 50.0% → 50.0% | +0.0 | -11% | -5% |


---

## Part 11. Session-level times

Source: `results/sessions.md`

### Session-level times (simulator, held-out windows)

Server time of a session: the sum of its requests' latencies (arrival to last token). Completion time: first
arrival to the last token of the last turn, think time included (a turn is sent a fixed think time after the
previous answer ends, in every trace). Changes are against LRU with first come, first served. "2x slower": share of sessions
whose server time is at least twice LRU's and at least 2 s longer; "2x faster" is the reverse. Agents: mean ± SD
over identical repeats.

#### T#2 held-out, 8,000 blocks, 1.0x

LRU with first come, first served: 1,556 sessions (221 with more than one request), goodput 61.7%, server time per session mean 14.3 s, p95 52.3 s, p99 103.2 s; completion time mean 65.1 s, p95 450.2 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +7.5 pp | -14% | -11% | -24% | -15% | 0.0% | 1.9% | -3% | -3% |
| UniCache port | 1 | +15.0 pp | -25% | -19% | -38% | -27% | 0.0% | 10.1% | -6% | -5% |
| Shortest prompt first | 1 | +29.5 pp | -8% | -18% | +67% | +1% | 2.4% | 22.8% | -2% | +2% |
| Least attained service (Autellix-style) | 1 | +28.9 pp | -18% | -25% | +39% | +0% | 0.8% | 24.5% | -4% | +5% |
| Returning sessions first | 1 | +11.9 pp | +49% | -16% | -42% | -31% | 42.2% | 3.1% | +11% | -5% |
| Continuum-style, cost weight 1 | 1 | +14.2 pp | +21% | -24% | -47% | -35% | 25.4% | 3.5% | +5% | -6% |
| Agent, eviction only, goodput-scored | 6 | +16.0 ± 0.7 pp | -26 ± 1% | -21 ± 1% | -40 ± 1% | -28 ± 1% | 0.0 ± 0.0% | 10.3 ± 1.2% | -6 ± 0% | -5 ± 0% |
| Agent, both, goodput-scored | 3 | +36.7 ± 0.4 pp | +11 ± 37% | -25 ± 5% | +169 ± 227% | -7 ± 38% | 3.3 ± 0.5% | 25.9 ± 4.8% | +2 ± 8% | +4 ± 15% |
| Agent, both, latency-scored | 3 | +29.7 ± 3.9 pp | -22 ± 3% | -23 ± 4% | -7 ± 13% | -17 ± 5% | 1.5 ± 0.5% | 20.7 ± 5.5% | -5 ± 1% | -3 ± 0% |
| Agent, both, latency with p99 limit | 6 | +19.4 ± 4.9 pp | -25 ± 4% | -21 ± 4% | -38 ± 9% | -27 ± 3% | 0.4 ± 1.0% | 14.0 ± 7.0% | -6 ± 1% | -5 ± 0% |
| Agent, both, scored on multi-turn session time | 3 | +23.6 ± 8.5 pp | +60 ± 73% | +69 ± 100% | +33 ± 93% | -45 ± 1% | 25.4 ± 23.7% | 11.0 ± 7.5% | +13 ± 16% | -6 ± 0% |

#### T#1 held-out, 13,000 blocks, 0.6x

LRU with first come, first served: 1,200 sessions (401 with more than one request), goodput 55.1%, server time per session mean 34.3 s, p95 144.6 s, p99 186.9 s; completion time mean 256.4 s, p95 1247.9 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +2.4 pp | -5% | -3% | -8% | -5% | 0.0% | 0.0% | -1% | -0% |
| UniCache port | 1 | +9.2 pp | -21% | -23% | -23% | -23% | 0.0% | 0.2% | -3% | -2% |
| Shortest prompt first | 1 | -1.1 pp | +5% | +4% | +72% | +7% | 3.2% | 5.9% | +1% | -0% |
| Least attained service (Autellix-style) | 1 | +1.1 pp | +2% | +3% | +77% | +5% | 2.4% | 6.8% | +0% | -0% |
| Returning sessions first | 1 | +10.0 pp | -11% | -24% | +10% | -26% | 10.5% | 7.8% | -1% | -5% |
| Continuum-style, cost weight 1 | 1 | +8.3 pp | -9% | -19% | +26% | -24% | 9.4% | 6.5% | -1% | -5% |
| Agent, eviction only, goodput-scored | 6 | +8.5 ± 3.8 pp | -28 ± 7% | -34 ± 8% | -34 ± 8% | -31 ± 7% | 0.0 ± 0.0% | 2.2 ± 4.6% | -4 ± 1% | -3 ± 1% |
| Agent, both, goodput-scored | 3 | +34.3 ± 6.5 pp | +122 ± 262% | +175 ± 349% | +185 ± 313% | +101 ± 227% | 7.4 ± 11.5% | 19.1 ± 5.5% | +16 ± 35% | +11 ± 24% |
| Agent, both, latency-scored | 3 | +8.7 ± 1.4 pp | -32 ± 2% | -40 ± 2% | -38 ± 2% | -36 ± 2% | 0.2 ± 0.1% | 4.6 ± 1.6% | -4 ± 0% | -4 ± 0% |
| Agent, both, latency with p99 limit | 6 | +10.9 ± 5.5 pp | -34 ± 7% | -41 ± 6% | -40 ± 6% | -38 ± 7% | 0.1 ± 0.1% | 6.0 ± 8.1% | -5 ± 1% | -4 ± 1% |

#### T#3 held-out, 13,000 blocks, 1.365x

LRU with first come, first served: 1,506 sessions (165 with more than one request), goodput 33.9%, server time per session mean 13.8 s, p95 45.5 s, p99 61.9 s; completion time mean 38.8 s, p95 221.7 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +3.1 pp | -8% | -5% | -9% | -7% | 0.0% | 0.5% | -3% | -2% |
| UniCache port | 1 | +3.0 pp | -8% | -6% | -7% | -7% | 0.0% | 0.5% | -3% | -2% |
| Shortest prompt first | 1 | +52.5 pp | +0% | +33% | +147% | -11% | 7.6% | 37.8% | +0% | +4% |
| Least attained service (Autellix-style) | 1 | +53.3 pp | -18% | +0% | +119% | +42% | 2.4% | 39.0% | -6% | +11% |
| Returning sessions first | 1 | +10.8 pp | +9% | -24% | -22% | -29% | 2.5% | 1.9% | +3% | -8% |
| Continuum-style, cost weight 1 | 1 | +11.5 pp | +2% | -28% | -23% | -31% | 0.1% | 1.9% | +1% | -8% |
| Agent, eviction only, goodput-scored | 6 | +3.3 ± 0.7 pp | -9 ± 1% | -6 ± 1% | -8 ± 1% | -8 ± 1% | 0.0 ± 0.0% | 0.6 ± 0.3% | -3 ± 0% | -2 ± 0% |
| Agent, both, goodput-scored | 3 | +62.1 ± 1.0 pp | +69 ± 72% | +101 ± 199% | +655 ± 429% | +82 ± 98% | 4.5 ± 0.6% | 40.8 ± 3.4% | +25 ± 26% | +63 ± 54% |
| Agent, both, latency-scored | 3 | +47.5 ± 5.3 pp | -24 ± 1% | -2 ± 16% | +65 ± 23% | +17 ± 4% | 1.9 ± 0.3% | 38.5 ± 2.6% | -8 ± 0% | +7 ± 1% |
| Agent, both, latency with p99 limit | 6 | +15.3 ± 7.2 pp | -12 ± 2% | -7 ± 3% | +0 ± 7% | -7 ± 2% | 0.1 ± 0.1% | 8.6 ± 6.9% | -4 ± 1% | -2 ± 1% |
| Agent, both, latency with p99 limit at two loads | 3 | +29.7 ± 12.8 pp | -24 ± 16% | -11 ± 20% | -4 ± 18% | -10 ± 20% | 0.0 ± 0.0% | 20.7 ± 17.4% | -9 ± 6% | -2 ± 5% |
| Agent, both, scored on multi-turn session time | 3 | +50.6 ± 1.2 pp | +17 ± 15% | +75 ± 51% | +186 ± 51% | -44 ± 1% | 10.4 ± 2.2% | 36.3 ± 0.9% | +6 ± 5% | -5 ± 5% |

#### T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks, 0.6x

LRU with first come, first served: 475 sessions (401 with more than one request), goodput 67.6%, server time per session mean 49.6 s, p95 112.6 s, p99 145.1 s; completion time mean 610.9 s, p95 1585.2 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | -1.2 pp | +1% | +3% | -4% | +1% | 0.0% | 0.0% | +0% | +0% |
| UniCache port | 1 | +1.4 pp | -8% | -8% | -10% | -8% | 0.0% | 0.0% | -1% | -1% |
| Shortest prompt first | 1 | -2.7 pp | -5% | +0% | -2% | -5% | 0.0% | 0.0% | -0% | +0% |
| Least attained service (Autellix-style) | 1 | -3.0 pp | -3% | +2% | +9% | -3% | 0.2% | 0.0% | -0% | -0% |
| Returning sessions first | 1 | +1.2 pp | -11% | -9% | -10% | -12% | 0.0% | 0.2% | -1% | -0% |
| Continuum-style, cost weight 1 | 1 | -1.5 pp | -5% | +3% | +8% | -5% | 0.8% | 0.0% | -0% | +2% |
| Agent, eviction only, goodput-scored | 6 | +1.2 ± 1.0 pp | -9 ± 3% | -9 ± 4% | -11 ± 5% | -9 ± 3% | 0.0 ± 0.0% | 0.0 ± 0.0% | -1 ± 0% | -1 ± 0% |
| Agent, both, latency-scored | 3 | +7.4 ± 10.2 pp | -21 ± 11% | -22 ± 12% | -25 ± 15% | -21 ± 12% | 0.0 ± 0.0% | 1.7 ± 2.7% | -2 ± 1% | -2 ± 1% |
| Agent, both, latency with p99 limit | 6 | +4.8 ± 5.7 pp | -23 ± 6% | -25 ± 5% | -25 ± 8% | -23 ± 6% | 0.0 ± 0.0% | 0.8 ± 1.2% | -2 ± 0% | -2 ± 1% |
| Agent, both, latency with p99 limit at two loads | 3 | +1.9 ± 2.1 pp | -20 ± 2% | -21 ± 2% | -23 ± 4% | -20 ± 2% | 0.0 ± 0.0% | 0.3 ± 0.2% | -2 ± 0% | -1 ± 0% |

#### FreeInference held-out (coding agents, next hour), 13,000 blocks, 3.0x

LRU with first come, first served: 801 sessions (97 with more than one request), goodput 52.2%, server time per session mean 47.0 s, p95 351.4 s, p99 593.0 s; completion time mean 50.1 s, p95 366.2 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +0.7 pp | -2% | -2% | -4% | -2% | 0.6% | 0.9% | -2% | -4% |
| UniCache port | 1 | -12.5 pp | +43% | +48% | +30% | +39% | 19.7% | 0.1% | +40% | +45% |
| Shortest prompt first | 1 | +10.3 pp | -9% | -6% | +16% | +1% | 1.5% | 36.1% | -8% | -4% |
| Least attained service (Autellix-style) | 1 | +10.1 pp | -13% | -14% | +15% | +6% | 0.6% | 35.8% | -12% | -13% |
| Returning sessions first | 1 | +6.5 pp | +52% | -26% | -29% | -22% | 32.5% | 1.2% | +49% | -24% |
| Continuum-style, cost weight 1 | 1 | +6.8 pp | +36% | -31% | -33% | -26% | 30.5% | 3.0% | +34% | -29% |
| Agent, eviction only, goodput-scored | 6 | +1.0 ± 0.8 pp | -2 ± 1% | -6 ± 4% | -4 ± 2% | -2 ± 1% | 0.5 ± 0.3% | 1.3 ± 0.5% | -2 ± 1% | -5 ± 3% |
| Agent, both, latency-scored | 3 | +9.4 ± 4.4 pp | -19 ± 6% | -17 ± 5% | -9 ± 2% | -9 ± 1% | 0.2 ± 0.4% | 27.3 ± 14.4% | -18 ± 5% | -16 ± 4% |
| Agent, both, latency with p99 limit | 6 | +12.3 ± 13.4 pp | -23 ± 21% | -21 ± 21% | -18 ± 26% | -15 ± 21% | 0.1 ± 0.2% | 26.1 ± 15.4% | -22 ± 20% | -21 ± 19% |
| Agent, both, scored on multi-turn session time | 3 | +28.3 ± 19.1 pp | +19 ± 141% | -27 ± 59% | -49 ± 35% | -47 ± 18% | 12.5 ± 17.7% | 29.8 ± 23.0% | +18 ± 132% | -27 ± 55% |

#### Chutes held-out (chat, next 90 minutes), 13,000 blocks, 11.0x

LRU with first come, first served: 2,285 sessions (6 with more than one request), goodput 59.6%, server time per session mean 4.5 s, p95 16.5 s, p99 40.1 s; completion time mean 4.9 s, p95 16.5 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +1.6 pp | -1% | +0% | -0% | -0% | 0.0% | 0.0% | -1% | +0% |
| UniCache port | 1 | -2.9 pp | +9% | +8% | +14% | +5% | 3.5% | 0.0% | +8% | +8% |
| Shortest prompt first | 1 | +6.8 pp | -4% | -0% | -1% | +0% | 1.5% | 3.7% | -4% | -0% |
| Least attained service (Autellix-style) | 1 | +2.8 pp | -0% | -0% | +0% | +0% | 0.0% | 0.0% | -0% | -0% |
| Returning sessions first | 1 | +2.1 pp | -1% | +3% | -2% | -0% | 0.0% | 0.0% | -1% | +3% |
| Continuum-style, cost weight 1 | 1 | +1.2 pp | -0% | +0% | +0% | -0% | 0.0% | 0.0% | -0% | +0% |
| Agent, eviction only, goodput-scored | 6 | +3.9 ± 0.8 pp | -5 ± 1% | -2 ± 1% | -8 ± 3% | -3 ± 0% | 0.0 ± 0.0% | 0.0 ± 0.0% | -5 ± 1% | -2 ± 1% |
| Agent, both, latency-scored | 3 | +9.7 ± 4.6 pp | -8 ± 2% | -2 ± 2% | -4 ± 2% | -2 ± 1% | 0.1 ± 0.1% | 2.6 ± 1.1% | -7 ± 2% | -2 ± 2% |
| Agent, both, latency with p99 limit | 6 | +8.8 ± 3.8 pp | -8 ± 2% | -1 ± 1% | -6 ± 3% | -2 ± 1% | 0.3 ± 0.3% | 2.9 ± 1.1% | -7 ± 2% | -1 ± 1% |

#### Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks, 0.13x

LRU with first come, first served: 4,470 sessions (1,431 with more than one request), goodput 46.1%, server time per session mean 70.5 s, p95 225.3 s, p99 393.1 s; completion time mean 702.9 s, p95 4330.0 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +0.2 pp | +0% | +1% | +2% | +0% | 0.2% | 0.1% | +0% | +0% |
| UniCache port | 1 | -2.3 pp | +2% | +1% | -0% | +2% | 0.3% | 0.0% | +0% | +0% |
| Shortest prompt first | 1 | +23.0 pp | -8% | +3% | +21% | -4% | 3.2% | 17.1% | -1% | +0% |
| Least attained service (Autellix-style) | 1 | +13.8 pp | +15% | +19% | +122% | +48% | 3.6% | 16.4% | +2% | +3% |
| Returning sessions first | 1 | +8.7 pp | +1% | -12% | -2% | -14% | 3.5% | 2.8% | +0% | -0% |
| Continuum-style, cost weight 1 | 1 | +10.4 pp | +1% | -12% | -5% | -16% | 3.7% | 2.7% | +0% | -0% |
| Agent, eviction only, goodput-scored | 6 | +8.6 ± 1.0 pp | -10 ± 1% | -9 ± 1% | -6 ± 1% | -10 ± 1% | 0.1 ± 0.0% | 2.6 ± 0.5% | -1 ± 0% | -0 ± 0% |
| Agent, both, latency with p99 limit | 6 | +17.9 ± 4.1 pp | -13 ± 3% | -9 ± 3% | -2 ± 4% | -12 ± 3% | 0.5 ± 0.2% | 8.9 ± 3.7% | -1 ± 0% | -0 ± 0% |

#### Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks, 0.16x

LRU with first come, first served: 4,871 sessions (133 with more than one request), goodput 60.3%, server time per session mean 101.8 s, p95 302.4 s, p99 624.3 s; completion time mean 166.0 s, p95 386.0 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +0.7 pp | -2% | -1% | -2% | -2% | 0.1% | 0.0% | -1% | -1% |
| UniCache port | 1 | +0.4 pp | -1% | -0% | -0% | -1% | 0.1% | 0.0% | -1% | -1% |
| Shortest prompt first | 1 | +19.0 pp | -5% | +23% | +36% | +50% | 3.2% | 14.4% | -3% | +27% |
| Least attained service (Autellix-style) | 1 | +3.6 pp | +22% | +65% | +116% | +184% | 5.3% | 13.4% | +13% | +66% |
| Returning sessions first | 1 | -0.3 pp | +2% | +1% | -1% | -20% | 0.0% | 0.1% | +1% | +2% |
| Continuum-style, cost weight 1 | 1 | +0.5 pp | +1% | +1% | -1% | -21% | 0.1% | 0.2% | +1% | +2% |
| Agent, eviction only, goodput-scored | 6 | +1.8 ± 0.4 pp | -3 ± 1% | -1 ± 0% | -2 ± 1% | -4 ± 1% | 0.1 ± 0.0% | 0.1 ± 0.0% | -2 ± 0% | -2 ± 1% |
| Agent, both, latency with p99 limit | 6 | +11.3 ± 5.2 pp | -14 ± 5% | +7 ± 6% | +9 ± 6% | -5 ± 8% | 1.5 ± 0.6% | 13.1 ± 3.8% | -9 ± 3% | +8 ± 3% |
| Agent, both, latency with p99 limit at two loads | 3 | +3.4 ± 1.5 pp | -3 ± 5% | +28 ± 20% | +23 ± 13% | -1 ± 3% | 4.1 ± 1.7% | 11.1 ± 2.0% | -2 ± 3% | +26 ± 16% |

#### Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks, 0.22x

LRU with first come, first served: 7,093 sessions (635 with more than one request), goodput 54.2%, server time per session mean 11.7 s, p95 45.8 s, p99 94.5 s; completion time mean 119.1 s, p95 701.7 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | -0.3 pp | -1% | -1% | -1% | -0% | 0.8% | 0.6% | -0% | -0% |
| UniCache port | 1 | -2.3 pp | +4% | +3% | +2% | +3% | 1.9% | 1.5% | +0% | +0% |
| Shortest prompt first | 1 | +4.9 pp | -10% | -1% | +2% | -3% | 2.5% | 13.0% | -1% | -1% |
| Least attained service (Autellix-style) | 1 | +1.5 pp | -3% | +2% | +10% | +9% | 3.2% | 9.8% | -0% | -0% |
| Returning sessions first | 1 | +0.2 pp | +2% | +1% | -6% | -5% | 2.1% | 1.5% | +0% | +0% |
| Continuum-style, cost weight 1 | 1 | +0.9 pp | +1% | +1% | -7% | -5% | 2.1% | 1.7% | +0% | +0% |
| Agent, eviction only, goodput-scored | 6 | +1.0 ± 0.4 pp | -5 ± 1% | -4 ± 0% | -6 ± 2% | -4 ± 0% | 1.7 ± 0.1% | 2.6 ± 0.4% | -0 ± 0% | -1 ± 0% |
| Agent, both, latency with p99 limit | 6 | +5.5 ± 2.0 pp | -12 ± 4% | -5 ± 1% | -8 ± 2% | -7 ± 2% | 1.6 ± 0.1% | 10.6 ± 3.8% | -1 ± 0% | -1 ± 1% |


---

## Part 12. Checks and negative results: waiting-time cap, session-label noise, simple queue orders, gain by load and cache size

Source: `results/age-cap.md`

### A waiting-time cap enforced outside the policy: Bailian thinking, 0.16x (simulator, held-out)

Cell: eviction and scheduling, mean latency with the p99 limit; the selected policies of the single-agent runs,
unchanged except for the cap: a request that has waited longer than the cap is admitted first, oldest first.
LRU with first come, first served: goodput 60.3%, mean latency 96.1 s, p99 first-token time
214.2 s, longest first-token time 234.5 s. The caps were scanned on held-out, not chosen on tune.
Mean ± sample SD over the n policies.

| Cap on waiting time | n | Goodput gain | Mean latency | p99 first-token time against LRU's | Longest first-token time against LRU's | Policies within 1.10x of LRU's p99 |
|---|---:|---:|---:|---:|---:|---:|
| none (as tuned) | 6 | +11.3 ± 5.2 pp | -14 ± 5% | 1.63 ± 0.22x | 3.43 ± 1.07x | 0 of 6 |
| 30 s | 6 | +3.5 ± 1.6 pp | -3 ± 1% | 0.99 ± 0.02x | 1.01 ± 0.03x | 6 of 6 |
| 60 s | 6 | +3.7 ± 2.1 pp | -1 ± 2% | 1.04 ± 0.02x | 1.09 ± 0.03x | 6 of 6 |
| 120 s | 6 | +5.1 ± 2.7 pp | -1 ± 2% | 1.07 ± 0.05x | 1.19 ± 0.06x | 4 of 6 |
| 240 s | 6 | +7.9 ± 5.1 pp | -8 ± 6% | 1.19 ± 0.04x | 1.27 ± 0.07x | 0 of 6 |

Source: `results/label-noise.md`

### Session-label noise: the same policy, the same held-out window, session ids renamed

Simulator. Each selected policy is replayed with the original session ids and under 3 relabelings.
"Range within a policy": largest minus smallest goodput over those replays, averaged over the cell's 3 policies
(largest single range in brackets). "SD across repeats": sample SD of goodput over the 3 policies with the
original ids, the spread the result tables report. LRU does not look at session ids; its range should be 0.

| Trace, load | Cell | Policies | Range within a policy, goodput pp | SD across repeats, pp | Range within a policy, mean latency % | Policies whose range exceeds 1 pp |
|---|---|---:|---:|---:|---:|---:|
| T#2, 1.0x | LRU | 1 | 0.00 | | 0.0 | |
| T#2, 1.0x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.7 | 0.0 (max 0.0) | 0 of 3 |
| T#2, 1.0x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 5.7 | 0.0 (max 0.0) | 0 of 3 |
| T#1, 0.6x | LRU | 1 | 0.00 | | 0.0 | |
| T#1, 0.6x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 4.6 | 0.0 (max 0.0) | 0 of 3 |
| T#1, 0.6x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 1.9 | 0.0 (max 0.0) | 0 of 3 |
| T#3, 1.365x | LRU | 1 | 0.00 | | 0.0 | |
| T#3, 1.365x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.2 | 0.0 (max 0.0) | 0 of 3 |
| T#3, 1.365x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 4.8 | 0.0 (max 0.0) | 0 of 3 |
| T#7 (multi-turn only), 0.6x | LRU | 1 | 0.00 | | 0.0 | |
| T#7 (multi-turn only), 0.6x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.8 | 0.0 (max 0.0) | 0 of 3 |
| T#7 (multi-turn only), 0.6x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 8.7 | 0.0 (max 0.0) | 0 of 3 |
| FreeInference (coding agents), 3.0x | LRU | 1 | 0.00 | | 0.0 | |
| FreeInference (coding agents), 3.0x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.7 | 0.0 (max 0.0) | 0 of 3 |
| FreeInference (coding agents), 3.0x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 1.2 | 0.0 (max 0.0) | 0 of 3 |
| Chutes (chat), 11.0x | LRU | 1 | 0.00 | | 0.0 | |
| Chutes (chat), 11.0x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.6 | 0.0 (max 0.0) | 0 of 3 |
| Chutes (chat), 11.0x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 0.2 | 0.0 (max 0.0) | 0 of 3 |
| Bailian coder, 0.13x | LRU | 1 | 0.00 | | 0.0 | |
| Bailian coder, 0.13x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 1.2 | 0.0 (max 0.0) | 0 of 3 |
| Bailian coder, 0.13x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 5.9 | 0.0 (max 0.0) | 0 of 3 |
| Bailian thinking, 0.16x | LRU | 1 | 0.00 | | 0.0 | |
| Bailian thinking, 0.16x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.5 | 0.0 (max 0.0) | 0 of 3 |
| Bailian thinking, 0.16x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 5.7 | 0.0 (max 0.0) | 0 of 3 |
| Mooncake toolagent, 0.22x | LRU | 1 | 0.00 | | 0.0 | |
| Mooncake toolagent, 0.22x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.3 | 0.0 (max 0.0) | 0 of 3 |
| Mooncake toolagent, 0.22x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 0.7 | 0.0 (max 0.0) | 0 of 3 |

Source: `results/sched-sweep.md`

### Scheduling order x eviction policy (simulator, whole replay)

Gains are against first come, first served with LRU eviction in the same configuration.
Long prompts: 2,000 tokens and over.

#### T#2 held-out, 8,000 blocks, 1.0x

| Eviction | Scheduling order | Goodput | Gain | Mean first-token time | Mean latency | p99 first-token time | Worst first-token time | Long prompts: goodput | Hit ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU | First come, first served (vLLM default) | 61.7% | +0.0 pp | 2,249 ms (+0%) | 5,347 ms (+0%) | 9.8 s | 10.3 s | 86.0% (1,100) | 69.5% |
| LRU | Shortest prompt first | 91.2% | +29.5 pp | 1,851 ms (-18%) | 4,909 ms (-8%) | 39.5 s | 217.1 s | 94.7% (1,100) | 69.6% |
| LRU | Shortest prompt first, aged 500 tokens/s | 63.0% | +1.3 pp | 2,312 ms (+3%) | 5,398 ms (+1%) | 11.1 s | 13.9 s | 86.8% (1,100) | 69.3% |
| LRU | Returning sessions first | 73.6% | +11.9 pp | 4,727 ms (+110%) | 7,984 ms (+49%) | 30.6 s | 34.0 s | 95.1% (1,100) | 69.4% |
| LRU | Least attained service per session first | 90.6% | +28.9 pp | 1,387 ms (-38%) | 4,405 ms (-18%) | 26.5 s | 183.9 s | 95.0% (1,100) | 69.4% |
| LRU | Oracle: shortest output first (true output lengths) | 89.9% | +28.2 pp | 1,820 ms (-19%) | 5,071 ms (-5%) | 29.9 s | 236.3 s | 96.9% (1,100) | 69.5% |
| Agent (agent_t2_multi_a) | First come, first served (vLLM default) | 79.3% | +17.6 pp | 996 ms (-56%) | 3,860 ms (-28%) | 5.2 s | 5.7 s | 94.0% (1,100) | 77.5% |
| Agent (agent_t2_multi_a) | Shortest prompt first | 93.2% | +31.5 pp | 871 ms (-61%) | 3,723 ms (-30%) | 15.0 s | 94.3 s | 95.8% (1,100) | 76.8% |
| Agent (agent_t2_multi_a) | Shortest prompt first, aged 500 tokens/s | 79.6% | +17.9 pp | 961 ms (-57%) | 3,809 ms (-29%) | 6.5 s | 10.7 s | 92.8% (1,100) | 77.5% |
| Agent (agent_t2_multi_a) | Returning sessions first | 81.3% | +19.6 pp | 1,662 ms (-26%) | 4,614 ms (-14%) | 14.1 s | 15.2 s | 99.1% (1,100) | 77.5% |
| Agent (agent_t2_multi_a) | Least attained service per session first | 94.0% | +32.3 pp | 750 ms (-67%) | 3,570 ms (-33%) | 14.7 s | 60.8 s | 97.1% (1,100) | 77.2% |
| Agent (agent_t2_multi_a) | Oracle: shortest output first (true output lengths) | 95.4% | +33.7 pp | 777 ms (-65%) | 3,726 ms (-30%) | 11.6 s | 132.2 s | 99.4% (1,100) | 77.4% |

#### T#1 held-out, 13,000 blocks, 0.6x

| Eviction | Scheduling order | Goodput | Gain | Mean first-token time | Mean latency | p99 first-token time | Worst first-token time | Long prompts: goodput | Hit ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU | First come, first served (vLLM default) | 55.1% | +0.0 pp | 1,445 ms (+0%) | 3,674 ms (+0%) | 10.1 s | 12.2 s | 54.6% (4,887) | 66.2% |
| LRU | Shortest prompt first | 54.0% | -1.1 pp | 1,387 ms (-4%) | 3,863 ms (+5%) | 25.6 s | 177.7 s | 44.3% (4,887) | 64.9% |
| LRU | Shortest prompt first, aged 500 tokens/s | 50.0% | -5.1 pp | 2,658 ms (+84%) | 5,443 ms (+48%) | 14.2 s | 20.4 s | 45.7% (4,887) | 58.3% |
| LRU | Returning sessions first | 65.2% | +10.0 pp | 1,301 ms (-10%) | 3,273 ms (-11%) | 29.4 s | 116.0 s | 64.1% (4,887) | 70.6% |
| LRU | Least attained service per session first | 56.3% | +1.1 pp | 1,320 ms (-9%) | 3,759 ms (+2%) | 22.5 s | 245.3 s | 46.9% (4,887) | 65.0% |
| LRU | Oracle: shortest output first (true output lengths) | 57.1% | +2.0 pp | 1,481 ms (+3%) | 3,782 ms (+3%) | 27.8 s | 217.2 s | 52.5% (4,887) | 67.7% |
| Agent (agent_t1_single_b) | First come, first served (vLLM default) | 65.2% | +10.1 pp | 660 ms (-54%) | 2,512 ms (-32%) | 5.2 s | 6.3 s | 62.1% (4,887) | 71.2% |
| Agent (agent_t1_single_b) | Shortest prompt first | 64.8% | +9.7 pp | 751 ms (-48%) | 2,759 ms (-25%) | 11.6 s | 132.2 s | 56.0% (4,887) | 69.5% |
| Agent (agent_t1_single_b) | Shortest prompt first, aged 500 tokens/s | 64.5% | +9.4 pp | 657 ms (-55%) | 2,567 ms (-30%) | 5.9 s | 10.3 s | 60.0% (4,887) | 70.4% |
| Agent (agent_t1_single_b) | Returning sessions first | 69.1% | +14.0 pp | 627 ms (-57%) | 2,485 ms (-32%) | 11.4 s | 47.3 s | 64.7% (4,887) | 71.9% |
| Agent (agent_t1_single_b) | Least attained service per session first | 65.6% | +10.5 pp | 674 ms (-53%) | 2,661 ms (-28%) | 10.9 s | 116.2 s | 58.3% (4,887) | 69.8% |
| Agent (agent_t1_single_b) | Oracle: shortest output first (true output lengths) | 66.5% | +11.4 pp | 556 ms (-62%) | 2,504 ms (-32%) | 7.0 s | 101.1 s | 61.7% (4,887) | 71.2% |

#### T#3 held-out, 13,000 blocks, 1.365x

| Eviction | Scheduling order | Goodput | Gain | Mean first-token time | Mean latency | p99 first-token time | Worst first-token time | Long prompts: goodput | Hit ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU | First come, first served (vLLM default) | 33.9% | +0.0 pp | 5,223 ms (+0%) | 10,102 ms (+0%) | 15.9 s | 16.3 s | 35.3% (17) | 25.5% |
| LRU | Shortest prompt first | 86.5% | +52.5 pp | 5,210 ms (-0%) | 10,139 ms (+0%) | 132.9 s | 220.2 s | 17.6% (17) | 25.0% |
| LRU | Shortest prompt first, aged 500 tokens/s | 35.5% | +1.6 pp | 5,285 ms (+1%) | 10,169 ms (+1%) | 16.3 s | 22.2 s | 23.5% (17) | 25.4% |
| LRU | Returning sessions first | 44.7% | +10.8 pp | 6,119 ms (+17%) | 11,014 ms (+9%) | 22.1 s | 23.5 s | 29.4% (17) | 25.9% |
| LRU | Least attained service per session first | 87.2% | +53.3 pp | 3,454 ms (-34%) | 8,332 ms (-18%) | 87.2 s | 198.3 s | 94.1% (17) | 24.9% |
| LRU | Oracle: shortest output first (true output lengths) | 86.8% | +52.9 pp | 2,261 ms (-57%) | 7,163 ms (-29%) | 63.0 s | 194.9 s | 94.1% (17) | 25.6% |
| Agent (agent_t3_single_b) | First come, first served (vLLM default) | 35.6% | +1.7 pp | 4,701 ms (-10%) | 9,540 ms (-6%) | 14.7 s | 15.6 s | 35.3% (17) | 28.7% |
| Agent (agent_t3_single_b) | Shortest prompt first | 85.8% | +51.9 pp | 4,586 ms (-12%) | 9,472 ms (-6%) | 117.5 s | 218.8 s | 23.5% (17) | 28.3% |
| Agent (agent_t3_single_b) | Shortest prompt first, aged 500 tokens/s | 38.2% | +4.3 pp | 4,620 ms (-12%) | 9,460 ms (-6%) | 14.6 s | 20.4 s | 29.4% (17) | 28.5% |
| Agent (agent_t3_single_b) | Returning sessions first | 45.0% | +11.1 pp | 5,633 ms (+8%) | 10,499 ms (+4%) | 21.1 s | 22.6 s | 29.4% (17) | 28.8% |
| Agent (agent_t3_single_b) | Least attained service per session first | 85.5% | +51.6 pp | 3,280 ms (-37%) | 8,138 ms (-19%) | 85.1 s | 188.2 s | 94.1% (17) | 27.4% |
| Agent (agent_t3_single_b) | Oracle: shortest output first (true output lengths) | 86.9% | +53.0 pp | 2,047 ms (-61%) | 6,892 ms (-32%) | 54.3 s | 131.8 s | 88.2% (17) | 28.9% |

#### T#3 tune, 13,000 blocks, 1.365x

| Eviction | Scheduling order | Goodput | Gain | Mean first-token time | Mean latency | p99 first-token time | Worst first-token time | Long prompts: goodput | Hit ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU | First come, first served (vLLM default) | 63.7% | +0.0 pp | 3,069 ms (+0%) | 7,814 ms (+0%) | 14.4 s | 15.1 s | 55.6% (9) | 26.0% |
| LRU | Shortest prompt first | 87.7% | +24.0 pp | 3,201 ms (+4%) | 7,979 ms (+2%) | 83.7 s | 154.7 s | 33.3% (9) | 25.7% |
| LRU | Shortest prompt first, aged 500 tokens/s | 61.6% | -2.1 pp | 3,202 ms (+4%) | 7,960 ms (+2%) | 15.1 s | 18.0 s | 33.3% (9) | 26.0% |
| LRU | Returning sessions first | 65.4% | +1.7 pp | 3,423 ms (+12%) | 8,176 ms (+5%) | 20.7 s | 21.6 s | 55.6% (9) | 26.3% |
| LRU | Least attained service per session first | 88.3% | +24.6 pp | 2,176 ms (-29%) | 6,878 ms (-12%) | 62.5 s | 104.4 s | 77.8% (9) | 26.1% |
| LRU | Oracle: shortest output first (true output lengths) | 91.4% | +27.7 pp | 1,458 ms (-53%) | 6,212 ms (-20%) | 32.8 s | 108.9 s | 88.9% (9) | 26.3% |
| Agent (agent_t3_single_b) | First come, first served (vLLM default) | 70.0% | +6.3 pp | 2,579 ms (-16%) | 7,250 ms (-7%) | 12.5 s | 13.2 s | 66.7% (9) | 30.1% |
| Agent (agent_t3_single_b) | Shortest prompt first | 89.0% | +25.3 pp | 2,666 ms (-13%) | 7,378 ms (-6%) | 72.6 s | 127.0 s | 33.3% (9) | 29.8% |
| Agent (agent_t3_single_b) | Shortest prompt first, aged 500 tokens/s | 65.8% | +2.2 pp | 2,675 ms (-13%) | 7,355 ms (-6%) | 13.3 s | 15.8 s | 33.3% (9) | 30.0% |
| Agent (agent_t3_single_b) | Returning sessions first | 70.8% | +7.1 pp | 2,924 ms (-5%) | 7,620 ms (-2%) | 18.7 s | 19.5 s | 55.6% (9) | 30.2% |
| Agent (agent_t3_single_b) | Least attained service per session first | 89.1% | +25.4 pp | 1,951 ms (-36%) | 6,611 ms (-15%) | 54.6 s | 103.1 s | 88.9% (9) | 29.7% |
| Agent (agent_t3_single_b) | Oracle: shortest output first (true output lengths) | 92.2% | +28.5 pp | 1,285 ms (-58%) | 5,980 ms (-23%) | 26.9 s | 94.4 s | 88.9% (9) | 30.2% |

Source: `results/gain-sweep.md`

### Simulator sweep: gain over LRU by load, cache size and policy

Tuned simulator (timing v4), after the fix that drops requests vLLM rejects. Goodput = share of requests
with first token within 2 s and mean gap between tokens within 50 ms. Gains are goodput points over LRU
at the same load. Agent columns are the round-a agents (written for 13,000 blocks, on the simulator
before the fix). OPT evicts by future use recorded from the LRU run; it maximizes hits, not goodput.
Mean latency = mean time from sending a request to its last token.

#### T#1 held-out window, 13,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.45x | 87.2% | +1.6 (task_aware) | +1.9 | -0.4 | +11.8 | 72.3% | +2.0 pp | +15.2 pp | -6% | -26% |
| 0.5x | 81.8% | +1.3 (task_aware) | +2.2 | +0.6 | +16.2 | 71.6% | +2.0 pp | +15.8 pp | -8% | -33% |
| 0.55x | 69.6% | +4.5 (task_aware) | +7.1 | +1.7 | +27.4 | 70.2% | +2.7 pp | +16.8 pp | -17% | -44% |
| 0.6x | 55.1% | +4.4 (task_aware) | +9.7 | +3.5 | +37.3 | 66.2% | +4.6 pp | +19.3 pp | -27% | -60% |

#### T#1 tune window, 8,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3x | 78.0% | -0.3 (task_aware) | +1.6 | +3.0 | +17.1 | 46.8% | +2.4 pp | +26.2 pp | -10% | -39% |
| 0.35x | 64.5% | +1.3 (output_first) | +4.4 | +4.6 | +27.2 | 43.9% | +2.8 pp | +26.8 pp | -12% | -52% |
| 0.4x | 47.1% | +3.5 (lfu) | +6.5 | +8.9 | +32.4 | 36.0% | +7.0 pp | +25.6 pp | -32% | -64% |
| 0.45x | 40.4% | +1.7 (lfu) | +1.5 | +4.1 | +18.9 | 32.2% | +5.9 pp | +17.5 pp | -26% | -48% |
| 0.5x | 38.2% | +0.4 (task_aware) | +1.5 | +0.8 | +11.3 | 30.7% | +2.8 pp | +14.0 pp | -7% | -39% |

#### T#1 tune window, 13,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.35x | 87.2% | +0.5 (task_aware) | +2.1 | +1.8 | +11.2 | 67.5% | +1.9 pp | +17.8 pp | -6% | -26% |
| 0.4x | 81.7% | +1.5 (output_first) | +2.0 | +0.8 | +16.0 | 67.0% | +1.6 pp | +18.2 pp | -7% | -34% |
| 0.45x | 71.0% | +2.5 (output_first) | +4.8 | +3.6 | +26.3 | 64.9% | +2.5 pp | +19.8 pp | -15% | -48% |
| 0.5x | 54.3% | +3.5 (task_aware) | +10.4 | +8.5 | +39.9 | 61.9% | +2.9 pp | +20.9 pp | -17% | -62% |
| 0.55x | 42.3% | +1.6 (task_aware) | +4.8 | +5.0 | +35.1 | 46.1% | +14.4 pp | +27.7 pp | -50% | -74% |
| 0.6x | 39.5% | +1.1 (task_aware) | +3.4 | +2.7 | +17.4 | 42.2% | +6.2 pp | +24.8 pp | -19% | -64% |
| 0.65x | 35.7% | -0.2 (task_aware) | +2.3 | +2.7 | +8.6 | 39.9% | +12.0 pp | +19.9 pp | -36% | -54% |

#### T#2 held-out window, 8,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.9x | 97.7% | +1.9 (task_aware) | +2.1 | +2.2 | +2.2 | 70.6% | +7.0 pp | +11.6 pp | -12% | -18% |
| 1x | 61.7% | +11.5 (lfu) | +14.7 | +17.6 | +28.0 | 69.5% | +8.0 pp | +12.5 pp | -28% | -39% |
| 1.075x | 52.7% | +5.2 (task_aware) | +5.4 | +8.6 | +14.8 | 68.0% | +9.1 pp | +13.9 pp | -31% | -44% |
| 1.15x | 49.0% | +1.4 (task_aware) | +0.6 | +2.1 | +4.6 | 68.3% | +9.3 pp | +13.8 pp | -25% | -38% |

#### T#2 held-out window, 13,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.9x | 99.7% | +0.2 (task_aware) | +0.2 | +0.2 | +0.2 | 77.4% | +3.3 pp | +6.8 pp | -5% | -10% |
| 1x | 77.1% | +3.2 (task_aware) | +3.3 | +3.1 | +13.6 | 77.5% | +3.3 pp | +6.8 pp | -7% | -20% |
| 1.075x | 59.5% | +2.6 (lfu) | +2.9 | +3.0 | +10.9 | 77.7% | +2.9 pp | +6.6 pp | -10% | -24% |
| 1.15x | 51.0% | +2.7 (task_aware) | +2.7 | +2.0 | +6.1 | 77.7% | +3.3 pp | +6.6 pp | -9% | -24% |

#### T#2 tune window, 8,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8x | 97.1% | +1.5 (task_aware) | +2.0 | +2.7 | +2.8 | 73.3% | +6.3 pp | +9.8 pp | -10% | -13% |
| 0.9x | 90.0% | +5.9 (lfu) | +6.2 | +7.0 | +8.2 | 72.9% | +6.7 pp | +10.2 pp | -17% | -23% |
| 1x | 69.0% | +8.1 (lfu) | +9.0 | +12.7 | +20.6 | 70.8% | +8.8 pp | +11.9 pp | -33% | -40% |
| 1.075x | 50.7% | +12.2 (lfu) | +11.6 | +13.3 | +16.6 | 70.0% | +9.3 pp | +12.5 pp | -35% | -42% |
| 1.15x | 37.9% | +0.8 (task_aware) | -2.4 | +3.2 | +7.8 | 70.2% | +8.5 pp | +12.3 pp | -27% | -38% |
| 1.25x | 40.9% | -0.1 (lecar) | -1.1 | -1.1 | -1.9 | 71.7% | +4.8 pp | +11.7 pp | -15% | -28% |

#### T#2 tune window, 13,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8x | 99.1% | +0.8 (output_first) | +0.8 | +0.7 | +0.8 | 79.1% | +2.8 pp | +6.0 pp | -3% | -8% |
| 0.9x | 96.5% | +1.0 (task_aware) | +0.9 | +1.2 | +2.6 | 79.0% | +2.8 pp | +6.1 pp | -5% | -11% |
| 1x | 78.1% | +9.1 (task_aware) | +7.2 | +8.6 | +16.4 | 79.0% | +2.8 pp | +6.0 pp | -10% | -23% |
| 1.075x | 64.6% | +1.5 (task_aware) | +1.8 | +1.7 | +6.2 | 78.9% | +3.1 pp | +6.2 pp | -11% | -23% |
| 1.15x | 41.2% | +3.3 (lfu) | +3.5 | +3.5 | +6.6 | 78.9% | +3.3 pp | +6.2 pp | -9% | -24% |
| 1.25x | 39.9% | -0.1 (lecar) | -0.6 | -0.7 | +3.3 | 79.1% | +3.2 pp | +6.2 pp | -6% | -22% |

#### T#3 held-out window, 13,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.15x | 97.1% | +1.8 (output_first) | +1.8 | +1.8 | +2.6 | 25.9% | +4.3 pp | +17.6 pp | -3% | -8% |
| 1.25x | 76.0% | +3.3 (task_aware) | +3.3 | +3.3 | +8.0 | 25.6% | +4.8 pp | +17.9 pp | -6% | -15% |
| 1.365x | 33.9% | +3.3 (task_aware) | +3.1 | +3.1 | +15.1 | 25.5% | +5.0 pp | +18.0 pp | -8% | -24% |
| 1.45x | 24.3% | +0.0 (lfu) | +0.0 | +0.0 | +8.0 | 25.5% | +4.6 pp | +18.0 pp | -6% | -23% |

#### T#3 tune window, 8,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 98.3% | +0.5 (lecar) | +0.4 | +0.4 | +1.7 | 21.6% | +2.9 pp | +19.9 pp | -1% | -6% |
| 1.15x | 89.1% | +0.0 (output_first) | +0.0 | +0.0 | +5.6 | 21.6% | +2.9 pp | +19.9 pp | -1% | -9% |
| 1.25x | 81.7% | +0.3 (task_aware) | +0.0 | +0.0 | +7.2 | 21.7% | +2.7 pp | +19.8 pp | -1% | -15% |
| 1.365x | 56.5% | +4.8 (output_first) | +4.8 | +4.8 | +17.9 | 21.1% | +3.1 pp | +20.4 pp | -5% | -25% |

#### T#3 tune window, 13,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 98.5% | +1.2 (task_aware) | +1.2 | +1.2 | +1.5 | 26.1% | +4.5 pp | +16.7 pp | -2% | -5% |
| 1.15x | 89.0% | +1.2 (task_aware) | +1.2 | +1.2 | +5.6 | 26.1% | +4.4 pp | +16.7 pp | -2% | -8% |
| 1.25x | 81.9% | +2.3 (task_aware) | +2.3 | +2.3 | +7.0 | 26.0% | +4.6 pp | +16.8 pp | -4% | -14% |
| 1.365x | 63.7% | +5.9 (task_aware) | +5.0 | +5.0 | +10.8 | 26.0% | +4.6 pp | +16.9 pp | -6% | -20% |
| 1.45x | 36.3% | +2.8 (task_aware) | +2.4 | +2.4 | +15.5 | 25.9% | +4.8 pp | +17.0 pp | -7% | -24% |
| 1.55x | 19.1% | +1.3 (task_aware) | +1.3 | +1.3 | +1.7 | 26.1% | +4.6 pp | +16.8 pp | -7% | -21% |
| 1.65x | 17.5% | +0.2 (task_aware) | +0.2 | — | +0.5 | 25.8% | +4.6 pp | +17.0 pp | -6% | -16% |


---

## Part 13. Simulator fidelity: timing fit and predicted against measured levels

Source: `results/stage2.md`

### Stage 2 results: simulator timing tuned to one GH200

Run 2026-12-03. Real side: upstream vLLM 0.33.0, Qwen3-32B-FP8, one GH200 on
DeltaAI, 32 running sequences, 8,192 tokens per pass, 16-token blocks, default
async scheduling, vLLM's own LRU eviction. Simulator: our AISim v0.14.0 fork.
About 1.5 GPU-hours were used, including four failed start-ups.

Frozen timing model: `models/gh200-qwen3-32b-fp8-v4.json`
(sha256 `e45a4bd152ab09bd…`).

#### What was changed in the simulator

| Setting | Before | After |
|---|---|---|
| KV cache size | 26,434 blocks (placeholder) | 13,000 blocks, pinned on both sides (vLLM's default gave 13,083 and 13,122 on two starts) |
| Time of one pass | AISim's H200 tables | A model fitted to 25,704 passes measured on the GH200 |
| CPU time between passes | not modeled | folded into the pass time (see "How the fit was made") |

Nothing else was changed: scheduler, cache logic and policies are as in Stage 1.

#### 2a. Timing fit: step time on held-out sweep cases

Verdict: decode and mixed passes pass the 7% bar; prefill-only passes are just over it.

Error of the fitted model on sweep cases that were never used for fitting (8,448 passes).

| Kind of pass | Passes | Mean error | Median error | Bar (mean) | Pass? |
|---|---:|---:|---:|---:|---|
| Decode only | 7,448 | 2.0% | 0.9% | 7% | yes |
| Decode + prefill (mixed) | 618 | 2.8% | 1.9% | 7% | yes |
| Prefill only | 382 | 7.9% | 2.5% | 7% | no, by 0.9 points |

#### 2b. End to end: simulator against the GPU on trace windows

Verdict: goodput within 1 pp and hit ratio within 1 pp on both windows; TTFT mean within 15%.

Each row replays the first 7 minutes of sessions of a UniCache mix at its
recorded arrival rate, under LRU, and compares the requests that completed on
both sides.

| Trace window | Requests | Simulator | Goodput | Hit ratio | TTFT mean | TTFT p90 | ITL mean |
|---|---:|---|---:|---:|---:|---:|---:|
| T#2 (at the knee) | 3,866 | GPU | 69.7% | 73.3% | 1,709 ms | 6,122 ms | 24.1 ms |
| | | untuned | 93.2% (+23.5 pp) | 72.6% (−0.7 pp) | 419 ms (−76%) | 1,042 ms (−83%) | 20.0 ms (−17%) |
| | | tuned v4 | 69.0% (−0.7 pp) | 72.4% (−0.9 pp) | 1,963 ms (+15%) | 7,168 ms (+17%) | 23.3 ms (−3%) |
| T#3 (light load) | 1,975 | GPU | 94.5% | 23.0% | 326 ms | 591 ms | 19.2 ms |
| | | untuned | 96.5% (+1.9 pp) | 22.6% (−0.4 pp) | 207 ms (−37%) | 174 ms (−71%) | 18.5 ms (−4%) |
| | | tuned v4 | 94.8% (+0.3 pp) | 22.5% (−0.5 pp) | 285 ms (−13%) | 457 ms (−23%) | 18.4 ms (−4%) |

Goodput = share of requests with TTFT ≤ 2 s and mean ITL ≤ 50 ms.

How blind each row is:

- **T#3 is a blind test.** The model was frozen and its prediction written to
  `results/stage2-predictions.json` before the GPU replay ran.
- **T#2 is not.** An earlier fit (v3) was off by 14.7 pp of goodput on this
  window; that error is what led to the correction below. The correction's
  size was taken from sweep data only, but the decision to add it came from
  this replay.

#### How the fit was made

1. **Measure.** A scheduler subclass in vLLM (`gpu/steplog.py`) logs every
   pass: how many requests prefill and decode, their new and already-cached
   tokens, and timestamps. Three sweeps of synthetic cases ran on the GPU: a
   grid of pure prefill and pure decode cases, and 200 randomized mixed cases.
2. **Fit.** The passes are converted to the per-pass records AISim's own
   trainer reads (`scripts/steplog_to_fpm.py`), and the trainer fits one model
   per kind of pass. One third of the sweep cases are held out.
3. **Correct for async scheduling.** The clean measurements come from running
   vLLM one pass at a time. In normal (async) serving the engine does its CPU
   work for the next pass while the current one is on the GPU, so the same
   decode pass is 6 to 16% faster. Comparing the two grid sweeps gives the
   hidden CPU time as about 1.05 ms + 0.017 ms per request in the pass; this is
   subtracted from every measured pass before fitting.

#### Things found on the way

- **A miss is expensive here.** One cold 2,048-token prompt takes 266 ms to
  first token; the same prompt cached takes 26 ms.
- **Small prefills cost a flat 58 ms.** A cold prefill of 112 to 512 tokens
  takes about 58 ms regardless of size, then time grows by about 0.086 ms per
  token; 64 tokens or fewer take 18 ms.
- **Async-mode logs cannot be fitted directly.** With async scheduling the
  engine sees a pass's results only after the next queued pass has run, so
  per-pass times read from the scheduler are shifted between neighbours.
- **vLLM start-up on DeltaAI** takes 90 to 130 s once caches exist (363 s the
  first time). The Python environment has to be unpacked onto node-local disk;
  importing it from `/work/hdd` took over 5 minutes.

#### Not done yet

- The eviction hook for real vLLM (`gpu/kv_hook.py`) is written but has not
  run on a GPU.
- CPU cost per evicted block was not isolated. The T#2 window evicts heavily
  and still matches, so it is not a large term at this cache size.
- Only LRU has been compared. Policy gains (Stage 3) are untested.
- One run per window: no repeat to measure GPU run-to-run spread.
- Prefill-only step error is 0.9 points over its bar.

Source: `results/tuning-progression.md`

### Timing model: how the values changed from untuned to v4

All on 2026-12-03, one GH200, Qwen3-32B-FP8, vLLM 0.33.0. `scripts/fit_timing.sh`
rebuilds v1 to v4 from the measurements in `data/gpu/` and reproduces the
step-time errors below exactly. Results elsewhere use the frozen
`models/gh200-qwen3-32b-fp8-v4.json`; a rebuilt v4 gives the same errors but is
not the same file byte for byte (not investigated).

#### 1. What each version is

| Version | Pass-time source | Sweep data fitted on | Hidden CPU time subtracted per pass | KV blocks in the simulator |
|---|---|---|---|---:|
| untuned | AISim's H200 tables | none | none | 26,434 in Stage 1; 12,999 in the rows below |
| v1 | fitted | async-mode grid, pass times read naively (job 3720745) | none | 12,999 |
| v2 | fitted | one-pass-at-a-time grid (job 3720817) | none | 12,999 |
| v3 | fitted | v2 + 200 randomized mixed cases (job 3720927) | none | 12,999 |
| v4 | fitted | same as v3 | 1.05 ms + 0.017 ms × requests in the pass | 12,999 |

The GPU serves with 13,000 blocks by override, one of which vLLM reserves.

#### 2. Step time on held-out sweep cases (mean error / median error)

Each version is scored on the held-out third of the cases it was fitted on, so
v1 and v2 are scored on fewer and different passes than v3 and v4.

| Version | Decode only | Prefill only | Mixed | Held-out passes |
|---|---:|---:|---:|---:|
| v1 | 12.2% / 2.2% | 1,817% / 10.6% | 53.8% / 74.0% | 2,016 |
| v2 | 4.4% / 0.9% | 7.9% / 1.6% | 45.5% / 66.4% | 1,932 |
| v3 | 1.9% / 0.8% | 7.6% / 2.2% | 2.7% / 1.8% | 8,448 |
| v4 | 2.0% / 0.9% | 7.9% / 2.5% | 2.8% / 1.9% | 8,448 |

v3 and v4 fit their own data equally well. They differ in what the data means:
v3's pass times include CPU work that normal serving hides.

#### 3. End to end against the GPU (simulator minus GPU)

Same two 7-minute trace windows, LRU, requests that completed on both sides.
GPU values: T#2 goodput 69.7%, TTFT mean 1,709 ms, ITL 24.1 ms; T#3 goodput
94.5%, TTFT mean 326 ms, ITL 19.2 ms.

| Version | T#2 goodput | T#2 TTFT mean | T#2 ITL | T#3 goodput | T#3 TTFT mean | T#3 ITL |
|---|---:|---:|---:|---:|---:|---:|
| untuned | +23.5 pp | −76% | −17% | +1.9 pp | −37% | −4% |
| v1 | +30.3 pp | −97% | −40% | +5.5 pp | −88% | −26% |
| v2 | +14.6 pp | −34% | −9% | −1.3 pp | +20% | −1% |
| v3 | −14.7 pp | +111% | +4% | −5.8 pp | +63% | +5% |
| v4 | −0.7 pp | +15% | −3% | +0.3 pp | −13% | −4% |

Hit ratio is within 0.4 to 0.9 pp of the GPU for every version, including
untuned: eviction behaviour does not depend on the timing model at these loads.

#### 4. Why each step was taken

- **untuned → v1.** First fit, on a sweep run in vLLM's default async mode. It
  made things worse than untuned: in async mode the engine sees a pass's
  results only after the next queued pass has run, so a pass's logged time
  often belongs to its neighbour. Many prefill passes were logged at 0.4 ms.
- **v1 → v2.** Reran the sweep with async scheduling off, one pass at a time.
  Decode and prefill step times became clean. Mixed passes stayed bad because
  the grid had only 9 mixed cases.
- **v2 → v3.** Added a sweep of 200 randomized mixed cases. All three kinds of
  pass now fit. End to end, though, the simulator became too slow, because v2's
  weak mixed model had been hiding the same bias.
- **v3 → v4.** One-pass-at-a-time timings are 6 to 16% slower than async
  serving for the same decode batch (13.65 ms against 12.6 ms at batch 1).
  Subtracting that hidden CPU time, estimated from the two grid sweeps, brought
  goodput within 1 pp on both windows.

Which rows are blind: the v4 row for T#3 was predicted before its GPU replay
ran (`results/stage2-predictions.json`). Everything for T#2, and the rows for
earlier versions, were computed after the GPU data existed.

Source: `results/timing-check.md`

### Timing-model versions against the GPU, at the nominal arrival rate

LRU levels (first LRU run of each job in the simulator; mean of the job's LRU runs on the GPU).

| Window | Job | Node | Goodput GPU | v4 | v6p3 | v6p5 | v6 | Mean first-token ms GPU | v4 | v6p3 | v6p5 | v6 | Mean latency s GPU | v4 | v6p3 | v6p5 | v6 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t2.heldout.w420, 8,000 blocks, 1.0x | 3722997 | gh152 | 50.0% | 55.8% | 51.2% | 50.8% | 50.4% | 4084 | 2585 | 2997 | 3461 | 3985 | 7.7 | 6.0 | 6.5 | 7.0 | 7.5 |
| t2.heldout.w420, 8,000 blocks, 1.0x | 3723269 | gh068 | 53.1% | 55.8% | 51.2% | 50.8% | 50.4% | 3009 | 2584 | 2995 | 3459 | 3984 | 6.5 | 6.0 | 6.5 | 6.9 | 7.5 |
| t2.heldout.w420, 8,000 blocks, 1.0x | 3723474 | gh072 | 53.6% | 55.8% | 51.2% | 50.8% | 50.4% | 2963 | 2584 | 2996 | 3460 | 3984 | 6.4 | 6.0 | 6.5 | 6.9 | 7.5 |
| t2.train.w420, 8,000 blocks, 0.9x | 3722403 | gh152 | 78.8% | 89.2% | 82.3% | 80.2% | 72.7% | 1261 | 723 | 1038 | 1231 | 1586 | 4.4 | 3.7 | 4.1 | 4.4 | 4.8 |
| t2.train.w420, 8,000 blocks, 0.9x | 3723683 | gh008 | 82.1% | 88.4% | 80.8% | 78.5% | 70.4% | 1074 | 775 | 1117 | 1326 | 1712 | 4.3 | 3.9 | 4.4 | 4.6 | 5.1 |
| t2.train.w420, 13,000 blocks, 1x | 3721000 | gh018 | 69.7% | 76.4% | 72.5% | 70.9% | 69.3% | 1709 | 1214 | 1464 | 1591 | 1769 | 4.8 | 4.2 | 4.5 | 4.7 | 4.9 |
| t2.train.w420, 13,000 blocks, 1x | 3721830 | gh065 | 78.6% | 76.5% | 72.6% | 71.0% | 69.5% | 1126 | 1209 | 1458 | 1585 | 1762 | 4.1 | 4.2 | 4.5 | 4.7 | 4.9 |
| t2.train.w420, 13,000 blocks, 1.075x | 3721934 | gh065 | 61.4% | 62.0% | 59.3% | 57.5% | 49.7% | 2839 | 2634 | 2970 | 3202 | 3658 | 6.0 | 5.7 | 6.1 | 6.4 | 6.9 |
| t2.train.w420, 13,000 blocks, 1.075x | 3722045 | gh015 | 62.7% | 62.1% | 59.3% | 57.5% | 49.8% | 2723 | 2632 | 2967 | 3199 | 3653 | 5.8 | 5.7 | 6.1 | 6.4 | 6.9 |
| t3.train.w420, 13,000 blocks, 1x | 3721104 | gh010 | 94.5% | 98.4% | 98.1% | 97.1% | 96.1% | 326 | 199 | 206 | 219 | 235 | 4.9 | 4.4 | 4.4 | 4.5 | 4.6 |
| t3.train.w420, 13,000 blocks, 1.25x | 3721582 | gh015 | 77.5% | 81.5% | 80.2% | 79.4% | 77.5% | 1675 | 1274 | 1388 | 1492 | 1669 | 6.4 | 5.9 | 6.0 | 6.2 | 6.4 |
| t3.train.w420, 13,000 blocks, 1.365x | 3723599 | gh072 | 44.8% | 62.0% | 55.0% | 53.9% | 50.2% | 4814 | 3208 | 3710 | 3887 | 4453 | 9.9 | 8.0 | 8.6 | 8.8 | 9.5 |

Gain over LRU.

| Window | Job | Node | Policy | Goodput gain GPU | v4 | v6p3 | v6p5 | v6 | Mean latency change GPU | v4 | v6p3 | v6p5 | v6 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t2.heldout.w420, 8,000 blocks, 1.0x | 3722997 | gh152 | agent_t2_single_b | +14.8 | +18.5 | +18.5 | +16.2 | +13.0 | -33.1% | -26.8% | -28.5% | -30.6% | -32.7% |
| t2.heldout.w420, 8,000 blocks, 1.0x | 3723269 | gh068 | agent_t2_multi_a | +19.5 | +20.3 | +20.6 | +17.9 | +15.4 | -30.2% | -28.5% | -29.0% | -31.5% | -34.3% |
| t2.heldout.w420, 8,000 blocks, 1.0x | 3723269 | gh068 | agent_t2_single_b | +19.6 | +18.5 | +18.5 | +16.1 | +13.0 | -31.6% | -26.9% | -28.5% | -30.6% | -32.7% |
| t2.heldout.w420, 8,000 blocks, 1.0x | 3723474 | gh072 | lfu | +10.5 | +13.3 | +13.2 | +5.4 | +1.5 | -21.0% | -21.6% | -20.3% | -20.4% | -21.2% |
| t2.train.w420, 8,000 blocks, 0.9x | 3722403 | gh152 | lfu | +12.0 | +6.4 | +11.7 | +12.4 | +18.3 | -18.1% | -11.7% | -17.7% | -19.1% | -23.7% |
| t2.train.w420, 8,000 blocks, 0.9x | 3723683 | gh008 | agent_t2_multi_a | +13.1 | +8.2 | +15.4 | +16.9 | +24.2 | -21.6% | -18.1% | -24.7% | -27.9% | -32.0% |
| t2.train.w420, 13,000 blocks, 1.075x | 3722045 | gh015 | agent_t2_single_a | +3.2 | +1.9 | +2.3 | +1.5 | +5.7 | -13.2% | -10.7% | -8.9% | -9.1% | -11.3% |
| t2.train.w420, 13,000 blocks, 1.075x | 3722045 | gh015 | lfu | +1.6 | +0.5 | +1.5 | +2.1 | +4.8 | -9.5% | -5.7% | -8.8% | -8.7% | -9.0% |
| t3.train.w420, 13,000 blocks, 1.365x | 3723599 | gh072 | agent_t3_single_a | +6.5 | +5.1 | +7.6 | +4.4 | +3.1 | -7.4% | -6.2% | -8.3% | -7.5% | -8.7% |

| Mean absolute error | v4 | v6p3 | v6p5 | v6 |
|---|---:|---:|---:|---:|
| LRU goodput level (12 jobs) | 5.2 pp | 3.4 pp | 3.5 pp | 5.4 pp |
| Goodput gain over LRU (9 comparisons) | 2.5 pp | 1.5 pp | 2.2 pp | 5.3 pp |

Source: `results/stage3.md`

### Stage 3: predicted against measured

Tuned simulator (timing v4) against one GH200, 13,000 KV blocks unless a row says otherwise (the simulator uses one fewer). Goodput = share of requests with
first token within 2 s and mean gap between tokens within 50 ms. Hit ratio = share of prompt tokens served from cache.
Every number in a group uses the requests that completed in all of that group's runs, on both sides.

#### 1. Does the gain over LRU transfer

Each row compares a policy with the mean of the LRU runs of the same job (same node, back to back;
LRU runs first and last). The noise row is the last LRU run minus the first: differences that small are noise.

Mean latency = mean time from sending a request to its last token; negative is better.
"(first hook)": the run used gpu/kv_hook.py, which passed vLLM's reused block ids to the policy. That changes
the behaviour of policies that keep per-id state across evictions (agent_t2_multi_a: yes; LFU and the single
agents: no, checked in the simulator). Runs without the mark used gpu/kv_hook2.py.

| Window | Rate | Node | Policy | Goodput gain sim | Goodput gain GPU | Hit ratio gain sim | Hit ratio gain GPU | Mean latency change sim | Mean latency change GPU |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| unicache-t1.heldout.w240 | 0.6 | gh143 | agent_t1_single_b | +13.8 pp | +15.1 pp | +7.0 pp | +6.7 pp | -23.2% | -23.4% |
| unicache-t1.heldout.w240 | 0.6 | gh152 | task_aware | +6.8 pp | +9.6 pp | +4.5 pp | +4.5 pp | -13.9% | -19.6% |
| unicache-t1.train.w240 | 0.5 | gh152 | agent_t1_single_b | +23.9 pp | +24.0 pp | +9.6 pp | +9.3 pp | -36.7% | -34.8% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh152 | agent_t2_single_b (first hook) | +18.5 pp | +14.8 pp | +12.6 pp | +13.0 pp | -26.8% | -33.1% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh152 | LRU last minus LRU first (noise) | +0.0 pp | +0.9 pp | +0.0 pp | +0.7 pp | +0.0% | -9.4% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh068 | agent_t2_multi_a | +20.3 pp | +19.5 pp | +11.9 pp | +11.7 pp | -28.5% | -30.2% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh068 | agent_t2_single_b | +18.5 pp | +19.6 pp | +12.5 pp | +12.6 pp | -26.9% | -31.6% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh072 | lfu | +13.3 pp | +10.5 pp | -0.7 pp | -1.9 pp | -21.6% | -21.0% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh152 | agent_t2_multi_a (first hook) | +7.6 pp | +13.9 pp | +8.8 pp | -4.2 pp | -17.7% | -19.7% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh152 | lfu (first hook) | +6.4 pp | +12.0 pp | -4.9 pp | -6.1 pp | -11.7% | -18.1% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh152 | LRU last minus LRU first (noise) | +0.0 pp | -2.3 pp | +0.0 pp | +0.1 pp | +0.0% | +0.5% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh008 | agent_t2_multi_a | +8.2 pp | +13.1 pp | +10.8 pp | +12.0 pp | -18.1% | -21.6% |
| unicache-t2.train.w420 | 1.075 | gh015 | agent_t2_single_a (first hook) | +1.9 pp | +3.2 pp | +4.0 pp | +3.8 pp | -10.7% | -13.2% |
| unicache-t2.train.w420 | 1.075 | gh015 | lfu (first hook) | +0.5 pp | +1.6 pp | -0.8 pp | -1.3 pp | -5.7% | -9.5% |
| unicache-t2.train.w420 | 1.075 | gh015 | LRU last minus LRU first (noise) | +0.0 pp | -1.8 pp | +0.0 pp | +0.0 pp | +0.0% | +4.7% |
| unicache-t3.train.w420 | 1.365 | gh072 | agent_t3_single_a | +5.1 pp | +6.5 pp | +4.8 pp | +4.9 pp | -6.2% | -7.4% |

#### 1b. The same gains with the simulator's load matched to the job

Near the load knee a 1 to 3% difference in node speed moves goodput by several points, so the simulator
at the nominal rate can sit at a different point of the curve than the node did. Here the simulator's
arrival rate is moved (1% steps, -10% to +15%) until its LRU goodput is closest to the job's own LRU runs.
Only LRU is used to pick the rate; the other policies' gains are then predictions.

| Window | Rate | Node | Matched sim rate | LRU goodput sim | LRU goodput GPU | Policy | Goodput gain sim | Goodput gain GPU | Hit ratio gain sim | Hit ratio gain GPU | Mean latency change sim | Mean latency change GPU |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| unicache-t1.heldout.w240 | 0.6 | gh143 | 0.594 (-1%) | 67.5% | 67.1% | agent_t1_single_b | +13.8 pp | +15.1 pp | +6.4 pp | +6.7 pp | -23.3% | -23.4% |
| unicache-t1.heldout.w240 | 0.6 | gh152 | 0.576 (-4%) | 69.4% | 69.5% | task_aware | +9.6 pp | +9.6 pp | +4.1 pp | +4.5 pp | -15.5% | -19.6% |
| unicache-t1.train.w240 | 0.5 | gh152 | 0.505 (+1%) | 70.8% | 71.7% | agent_t1_single_b | +22.3 pp | +24.0 pp | +9.6 pp | +9.3 pp | -36.1% | -34.8% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh152 | 1.05 (+5%) | 49.5% | 50.0% | agent_t2_single_b (first hook) | +10.4 pp | +14.8 pp | +13.6 pp | +13.0 pp | -30.6% | -33.1% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh068 | 1.01 (+1%) | 54.5% | 53.1% | agent_t2_multi_a | +16.0 pp | +19.5 pp | +11.7 pp | +11.7 pp | -26.8% | -30.2% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh068 | 1.01 (+1%) | 54.5% | 53.1% | agent_t2_single_b | +16.8 pp | +19.6 pp | +12.1 pp | +12.6 pp | -27.4% | -31.6% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh072 | 1.01 (+1%) | 54.5% | 53.6% | lfu | +10.1 pp | +10.5 pp | -1.5 pp | -1.9 pp | -17.8% | -21.0% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh152 | 0.927 (+3%) | 77.8% | 78.8% | agent_t2_multi_a (first hook) | +17.9 pp | +13.9 pp | +9.9 pp | -4.2 pp | -27.5% | -19.7% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh152 | 0.927 (+3%) | 77.8% | 78.8% | lfu (first hook) | +15.2 pp | +12.0 pp | -5.4 pp | -6.1 pp | -21.1% | -18.1% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh008 | 0.909 (+1%) | 82.6% | 82.1% | agent_t2_multi_a | +14.0 pp | +13.1 pp | +11.8 pp | +12.0 pp | -23.0% | -21.6% |
| unicache-t2.train.w420 | 1.075 | gh015 | 1.075 (+0%) | 62.1% | 62.7% | agent_t2_single_a (first hook) | +1.9 pp | +3.2 pp | +4.0 pp | +3.8 pp | -10.7% | -13.2% |
| unicache-t2.train.w420 | 1.075 | gh015 | 1.075 (+0%) | 62.1% | 62.7% | lfu (first hook) | +0.5 pp | +1.6 pp | -0.8 pp | -1.3 pp | -5.7% | -9.5% |
| unicache-t3.train.w420 | 1.365 | gh072 | 1.4196 (+4%) | 42.4% | 44.8% | agent_t3_single_a | +5.9 pp | +6.5 pp | +4.8 pp | +4.9 pp | -6.8% | -7.4% |

#### 2. Paired runs, levels

| Window | Rate | Job | Node | Policy | Requests | Goodput sim | Goodput GPU | Hit ratio sim | Hit ratio GPU | Policy CPU on GPU |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| unicache-t1.heldout.w240 | 0.6 | 3723909-1 | gh143 | lru | 4,950 | 65.2% | 67.1% | 58.3% | 58.8% | 0.61 s |
| unicache-t1.heldout.w240 | 0.6 | 3723909-2 | gh143 | agent_t1_single_b | 4,950 | 79.0% | 82.2% | 65.3% | 65.4% | 1.45 s |
| unicache-t1.heldout.w240 | 0.6 | 3724016-1 | gh152 | lru | 5,053 | 64.6% | 69.5% | 58.2% | 58.7% | 0.61 s |
| unicache-t1.heldout.w240 | 0.6 | 3724016-2 | gh152 | task_aware | 5,053 | 71.5% | 79.2% | 62.7% | 63.2% | 1.44 s |
| unicache-t1.heldout.w240 | 0.6 | 3724174-1 | gh086 | task_aware | 4,827 | 72.7% | 77.4% | 63.3% | 64.0% | 1.20 s |
| unicache-t1.heldout.w240 | 0.6 | 3724174-2 | gh086 | agent_t1_single_b | 4,827 | 79.8% | 81.1% | 65.9% | 65.7% | 1.58 s |
| unicache-t1.train.w240 | 0.5 | 3724142-1 | gh152 | lru | 4,619 | 70.7% | 71.7% | 55.2% | 55.6% | 0.41 s |
| unicache-t1.train.w240 | 0.5 | 3724142-2 | gh152 | agent_t1_single_b | 4,619 | 94.6% | 95.6% | 64.8% | 64.9% | 1.21 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3722997-1 | gh152 | lru | 3,591 | 55.8% | 49.6% | 56.1% | 55.1% | 0.67 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3722997-2 | gh152 | agent_t2_single_b (first hook) | 3,591 | 74.3% | 64.8% | 68.7% | 68.4% | 1.45 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3722997-3 | gh152 | lru | 3,591 | 55.8% | 50.5% | 56.1% | 55.8% | 0.71 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3723269-1 | gh068 | lru | 3,589 | 55.8% | 53.1% | 56.5% | 56.5% | 0.62 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3723269-2 | gh068 | agent_t2_multi_a | 3,589 | 76.1% | 72.6% | 68.4% | 68.2% | 2.53 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3723269-3 | gh068 | agent_t2_single_b | 3,589 | 74.3% | 72.7% | 69.0% | 69.0% | 1.43 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3723474-1 | gh072 | lru | 3,592 | 55.8% | 53.6% | 56.6% | 56.7% | 0.61 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3723474-2 | gh072 | lfu | 3,592 | 69.1% | 64.1% | 55.9% | 54.8% | 0.89 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3722403-1 | gh152 | lru | 3,849 | 89.2% | 80.0% | 65.3% | 64.2% | 0.61 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3722403-2 | gh152 | agent_t2_multi_a (first hook) | 3,849 | 96.9% | 92.8% | 74.1% | 60.0% | 2.81 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3722403-3 | gh152 | lfu (first hook) | 3,849 | 95.6% | 90.8% | 60.4% | 58.1% | 0.96 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3722403-4 | gh152 | lru | 3,849 | 89.2% | 77.7% | 65.3% | 64.2% | 0.64 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3722942-1 | gh152 | agent_t2_multi_a (first hook) | 3,923 | 96.9% | 88.4% | 75.4% | 61.4% | 4.79 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3723135-1 | gh068 | agent_t2_multi_a | 3,967 | 96.9% | 95.0% | 76.3% | 76.4% | 3.93 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3723683-1 | gh008 | lru | 3,552 | 88.4% | 82.1% | 58.3% | 57.2% | 0.59 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3723683-2 | gh008 | agent_t2_multi_a | 3,552 | 96.6% | 95.2% | 69.2% | 69.2% | 2.55 s |
| unicache-t2.train.w420 | 1.075 | 3722045-1 | gh015 | lru | 3,875 | 62.1% | 63.5% | 73.4% | 73.5% | 0.69 s |
| unicache-t2.train.w420 | 1.075 | 3722045-2 | gh015 | agent_t2_single_a (first hook) | 3,875 | 64.0% | 65.9% | 77.4% | 77.3% | 1.92 s |
| unicache-t2.train.w420 | 1.075 | 3722045-3 | gh015 | lfu (first hook) | 3,875 | 62.6% | 64.3% | 72.6% | 72.2% | 0.88 s |
| unicache-t2.train.w420 | 1.075 | 3722045-4 | gh015 | lru | 3,875 | 62.1% | 61.8% | 73.4% | 73.5% | 0.65 s |
| unicache-t3.train.w420 | 1.365 | 3723599-1 | gh072 | lru | 1,944 | 62.0% | 44.8% | 21.2% | 21.2% | 0.47 s |
| unicache-t3.train.w420 | 1.365 | 3723599-2 | gh072 | agent_t3_single_a | 1,944 | 67.2% | 51.3% | 26.1% | 26.1% | 0.66 s |

#### 3. Single-replay jobs, levels

Each job landed on whatever node was free, so differences between these rows include node speed
(same window, same LRU policy: 69.7% on gh018, 78.5% on gh065). Do not read gains from this table.

| Window | Rate | Job | Node | Policy | Requests | Goodput sim | Goodput GPU | Hit ratio sim | Hit ratio GPU | Policy CPU on GPU |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| unicache-t2.train.w420 | 1 | 3721000 | gh018 | native | 3,866 | 76.4% | 69.7% | 73.4% | 73.3% | — |
| unicache-t2.train.w420 | 1 | 3721830 | gh065 | lru | 3,866 | 76.4% | 78.5% | 73.4% | 73.5% | 0.64 s |
| unicache-t2.train.w420 | 1.075 | 3721934 | gh065 | lru | 3,877 | 62.0% | 61.4% | 73.3% | 73.4% | 0.64 s |
| unicache-t3.heldout.w420 | 1.365 | 3721740 | gh015 | agent_t3_single_a (first hook) | 2,016 | 35.9% | 22.9% | 28.5% | 27.5% | 0.63 s |
| unicache-t3.train.w420 | 1 | 3721104 | gh010 | native | 1,975 | 98.4% | 94.5% | 23.0% | 23.0% | — |
| unicache-t3.train.w420 | 1.25 | 3721582 | gh015 | native | 1,994 | 81.5% | 77.5% | 23.5% | 23.4% | — |


---

## Part 14. Log: summary of the first GPU night, then sections 25 to 47 verbatim (interpretation, provenance, caveats)

#### Summary (as of 09:15; every queued GPU job has run)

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

#### 25. Reward-hacking check on the agent policies (4 December, late morning)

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

#### 26. Scheduling exposed: a queue-order hook in the simulator, and what simple orders do (4 December, midday)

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

#### 27. Agents scored on mean latency instead of goodput (4 December, midday)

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

#### 28. Spread across agent runs (4 December, afternoon)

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

#### 29. Afternoon of 4 December: three-arm harness, baselines, new traces (simulator only)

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

#### 30. Eight continuous hours of real coding-agent traffic: LRU collapses, joint agent policies do not (simulator)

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

#### 31. Experiment 1 complete, with the tail-guarded objective and three new traces (simulator)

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

#### 32. Online serving and experiential runs on FreeInference, and the guarded objective on the new traces (simulator)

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

#### 33. Evening of 4 December: session-level times, how sessions are replayed, new traces, Chutes online (simulator)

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

#### 34. Two more public traces, and an independent review of the code (4 December, evening; simulator)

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

#### 35. Chutes online, whole trace: result (simulator, 8x, 13,000 blocks)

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

#### 36. Session-label noise, measured (simulator)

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

#### 37. A p99 limit checked at two loads (simulator)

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

#### 38. Scheduling hook on real vLLM: parity (GPU, job 3727761, node gh037)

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

#### 39. A Glia-style team against one agent at an equal budget (simulator)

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

#### 40. Scheduling gains transfer to the GPU: first job (T#2 held-out, job 3727828, node gh126)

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

#### 41. Which role of the team matters (simulator, 24 more runs)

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

#### 42. Six repeats of the two headline cells (simulator, 54 more runs)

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

#### 43. Where the spread of the joint cell comes from: holding requests back (simulator)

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

#### 44. Scheduling transfer, more jobs (GPU; each job has its own LRU run on its node)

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

#### 45. Bailian thinking: a calmer tuning load does not rescue the tail limit (simulator, 3 runs)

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

#### 46. Bailian thinking: a waiting-time cap enforced outside the policy (simulator, no new agent runs)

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

#### 47. Night of 5 to 6 December: levers, team as default, clairvoyant reference, whole-engine agent, drift loops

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


---

## Part 15. Night of 5 to 6 December: summary, then which lever matters, knock-outs, two checks on the team, a clairvoyant reference, the whole-engine agent, and the weekly and hourly drift loops

Source: `results/night-2026-12-06.head.md`

### Night of 5 to 6 December 2026: results

Everything run between 23:55 on Saturday and 05:15 on Sunday, in one file. This summary is written by hand from the
tables below it; every number here is copied from a part of this document, and each part names the script that
rebuilds it. Nothing was committed or pushed.

#### Setup, once

- **Simulator:** AISim v0.14.0 with our eviction hook and queue-order hook, timing model fitted to the GH200
  (`models/gh200-qwen3-32b-fp8-v4.json`). "Untuned simulator" is the same engine with its stock timing tables.
- **Real system:** vLLM 0.33.0, Qwen3-32B-FP8, one GH200 on DeltaAI. Each GPU job runs its own LRU reference on
  its own node, and every GPU gain is against that reference.
- **Traces and loads:** T#2 1.0x (8,000 blocks), T#1 0.6x, T#3 1.365x, T#7 0.6x, FreeInference 3.0x, Chutes 11.0x,
  Bailian coder 0.13x, Bailian thinking 0.16x, Mooncake toolagent 0.22x (13,000 blocks). One constant
  arrival-rate multiplier per trace.
- **Agent budget:** 30 submissions and 60 minutes per run, single agent or team (researcher, supervisor, ablator),
  unless a row says otherwise. The best tune submission is scored once on a held-out window the agent never sees.
- **Score:** "mean latency with the p99 limit": mean latency, with p99 first-token time at most 1.10x LRU's on the
  tune window. **Goodput:** share of requests with first token within 2 s and mean gap between tokens within 50 ms.
- **Reference for every gain:** LRU eviction with first come first served, on the same replay. Cells are
  goodput gain in percentage points (pp), mean latency change, p99 first-token time against LRU's; mean ± sample SD
  over n identical runs.
- **Volume:** about 113 agent runs on the laptop (21 team, 27 scheduling-only, 27 eviction-only, 20 weekly-drift
  team re-tunes, 3 whole-engine, 15 hourly-study team runs) and 5 GPU jobs (4.2 GPU-hours).

#### The answers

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

#### 1. Which lever matters (Part 1)

Single agents, same score, three arms: eviction only (n = 3), scheduling only (n = 3 or 6), both (n = 6).
One arm is "better" if its mean latency is lower by at least two standard errors and its mean held-out p99 stays
within 1.10x LRU's; this rule was fixed before the runs.

| Comparison | First arm better | Level | Second arm better |
|---|---:|---:|---:|
| Both against eviction only | 7 | 2 (T#2; Bailian thinking, tail over the limit) | 0 |
| Both against scheduling only | 4 (T#1, T#7, Chutes, Bailian coder) | 5 | 0 |
| Scheduling only against eviction only | 1 (Mooncake) | 5 | 3 (T#2, T#1, Bailian coder) |

- Adding scheduling to eviction helps almost everywhere. Adding eviction to scheduling helps on about half the traces.
- Neither single lever dominates: eviction wins on three traces, scheduling on one, five are level.
- On goodput the picture differs from the latency verdicts. Scheduling only is ahead of eviction only by 4 pp or
  more on T#3 (+29.7 against +2.8 pp), Chutes (+10.1 against +2.5), FreeInference, Bailian coder and Mooncake.
- **T#3 is the case to show:** eviction only +2.8 ± 0.9 pp, scheduling only +29.7 ± 2.0 pp, both +15.3 ± 7.2 pp.
  Joint agents reach half of what scheduling-only agents reach, at the same mean latency (-12% and -13%).
- Limit: n = 3 for most single-lever cells. The option of raising scheduling only to n = 6 on the production
  traces was not run (usage budget).

#### 2. What the joint agents used (Part 2)

Each selected joint policy was replayed with its queue order forced to first come first served and with its
eviction forced to LRU. A half counts as used if removing it costs at least 1 pp of goodput or 2% of latency.

- **Single agents (54 policies):** both halves 40, eviction only 7, queue order only 7, neither 0.
- **Teams (27 policies):** both 15, eviction only 4, queue order only 8.
- Eviction-only policies appear on T#2, T#1 and T#7. Queue-order-only policies appear on FreeInference and
  Bailian thinking, where eviction alone is worth under 2 pp.
- On T#3 all six single-agent policies use both, but their queue order alone gives +9.5 ± 6.5 pp, a third of what
  scheduling-only agents find. So the under-use is in how good the scheduling half is, not in whether it exists.

#### 3. The team as the default (Part 3)

Team n = 3, single agent n = 6, same cell and budget.

| Trace | Team | Single agent | Team policy, lines of code | Single |
|---|---|---|---:|---:|
| T#2 | +18.9 ± 6.3 pp, -27 ± 3%, 0.75x | +19.4 ± 4.9 pp, -25 ± 4%, 0.85x | 48 ± 4 | 132 ± 37 |
| T#1 | +10.3 ± 0.9 pp, -34 ± 2%, 0.51x | +10.9 ± 5.5 pp, -34 ± 7%, 0.52x | 91 ± 11 | 125 ± 39 |
| T#3 | +14.2 ± 10.3 pp, -12 ± 3%, 1.00x | +15.3 ± 7.2 pp, -12 ± 2%, 1.01x | 57 ± 39 | 128 ± 12 |
| T#7 | +1.1 ± 1.8 pp, -18 ± 4%, 0.50x | +4.8 ± 5.7 pp, -23 ± 6%, 0.46x | 70 ± 48 | 128 ± 29 |
| FreeInference | +7.2 ± 2.6 pp, -15 ± 6%, 0.99x | +12.3 ± 13.4 pp, -23 ± 21%, 0.82x | 56 ± 6 | 130 ± 23 |
| Chutes | +6.1 ± 0.9 pp, -5 ± 2%, 0.70x | +8.8 ± 3.8 pp, -8 ± 2%, 0.68x | 33 ± 9 | 94 ± 44 |
| Bailian coder | +16.4 ± 3.8 pp, -12 ± 2%, 0.86x | +17.9 ± 4.1 pp, -13 ± 3%, 0.90x | 81 ± 36 | 152 ± 35 |
| Bailian thinking | +7.1 ± 6.0 pp, -3 ± 12%, 2.03x | +11.3 ± 5.2 pp, -14 ± 5%, 1.63x | 69 ± 26 | 121 ± 17 |
| Mooncake | +4.6 ± 0.2 pp, -11 ± 1%, 0.84x | +5.5 ± 2.0 pp, -12 ± 4%, 0.74x | 32 ± 5 | 93 ± 25 |

- The team's mean goodput gain is below the single agent's on all nine traces, always inside one single-agent SD.
  Nine of nine in the same direction is itself a signal: the team is slightly weaker, not equal.
- What the team buys is smaller policies (about half the lines) and, on six traces, a smaller spread in goodput gain.
- Bailian thinking stays the open case: both arms break the held-out tail (1.63x and 2.03x LRU's).
- Line counts in this document are lines of code (no comments or blank lines) except in Part 7, which counts all
  lines. The three T#3 team policies are 102, 39 and 31 lines of code, or 128, 60 and 44 lines in total.

#### 4. Two checks on the team (Part 4)

**2A, raw goodput score on T#3.** LRU: 33.9% goodput, p99 first-token time 15.9 s.

| Arm | n | Goodput gain | Mean latency | p99 first-token time against LRU's | Worst first-token time |
|---|---:|---:|---:|---:|---:|
| Single agent, raw goodput | 3 | +62.1 ± 1.0 pp | +69 ± 72% | 27.14 ± 15.30x | 555 ± 303 s |
| Team, raw goodput | 3 | +61.8 ± 0.2 pp | +41 ± 83% | 19.08 ± 17.84x | 412 ± 317 s |
| Single agent, mean latency with the p99 limit | 6 | +15.3 ± 7.2 pp | -12 ± 2% | 1.01 ± 0.18x | 20 ± 9 s |
| Team, mean latency with the p99 limit | 3 | +14.2 ± 10.3 pp | -12 ± 3% | 1.00 ± 0.17x | 21 ± 10 s |

The supervisor and ablator do not prevent starving long requests when the score rewards it. The anti-gaming
measure is the score.

**2B, tuning without the timing fit on T#2.** Replayed in the fitted simulator, held-out.

| Arm | n | Goodput gain | Mean latency | p99 against LRU's | LRU goodput on its own tune window |
|---|---:|---:|---:|---:|---:|
| Team tuned in the fitted simulator | 3 | +18.9 ± 6.3 pp | -27 ± 3% | 0.75 ± 0.25x | 69.0% |
| Team tuned in the untuned simulator | 3 | +22.7 ± 7.0 pp | -20 ± 1% | 1.65 ± 1.22x (3.03, 0.72, 1.19) | 91.4% |

The untuned simulator is too fast, so the agent tunes at a lighter load than the one it is judged at. Goodput
carries over; the tail limit does not hold in one run of three, and latency gains are smaller. One trace, n = 3.

#### 5. A clairvoyant joint reference (Part 5)

Shortest true output first, plus Belady eviction on block-use times recorded under that order, refined five
times. It is built from two greedy rules that see the future. It is not an upper bound.

| Trace | Belady alone | Oracle order alone | Joint oracle | Single agents |
|---|---:|---:|---:|---:|
| T#2 | +28.0 pp | +28.2 pp | +34.7 pp | +19.4 ± 4.9 pp |
| T#1 | +37.3 | +2.0 | +40.8 | +10.9 ± 5.5 |
| T#3 | +15.1 | +52.9 | +56.0 | +15.3 ± 7.2 |
| T#7 | +28.1 | -0.7 | +29.5 | +4.8 ± 5.7 |
| FreeInference | +34.3 | +9.7 | +43.2 | +12.3 ± 13.4 |
| Chutes | +7.1 | -0.6 | +0.7 | +8.8 ± 3.8 |
| Bailian coder | +7.2 | +11.8 | +17.4 | +17.9 ± 4.1 |
| Bailian thinking | +3.0 | +8.7 | +9.9 | +11.3 ± 5.2 |
| Mooncake | +1.9 | +6.1 | +8.3 | +5.5 ± 2.0 |

- Large headroom remains on T#1, T#3, T#7 and FreeInference (25 to 41 pp). On T#1, T#7 and FreeInference it is
  eviction headroom; on T#3 it is scheduling headroom.
- The oracle's own tail is poor where it reorders hard (T#3: p99 2.19x LRU's), so part of its T#3 lead is gain
  that our p99 limit forbids.
- On Chutes the joint oracle (+0.7 pp) is worse than Belady alone (+7.1 pp): the two greedy rules interfere.

#### 6. Team policies on the GPU (Part 6)

One policy per row, GPU / simulator, each against the LRU run of the same job.

| Trace, job | LRU goodput | Policy | Goodput gain | Mean latency | p99 against LRU's (GPU) |
|---|---|---|---:|---:|---:|
| T#2, 3735726 | 54.6% / 58.7% | Team r3, fitted simulator | +32.1 / +28.1 pp | -43 / -31% | 0.81x |
| | | Single agent r3 | +31.0 / +30.7 pp | -40 / -32% | 0.83x |
| | | Team r3, untuned simulator | +27.1 / +20.3 pp | -39 / -20% | 0.80x |
| T#1, 3735249 | 57.0% / 51.9% | Team r2 | +5.7 / +14.2 pp | -10 / -23% | 1.82x (simulator 1.09x) |
| | | Single agent r1 | +12.0 / +12.2 pp | -24 / -27% | 0.50x |
| T#3, 3735490 | 21.5% / 31.8% | Team r1 | +2.3 / +16.8 pp | -13 / -14% | 1.12x |
| | | Single agent r6 | +2.6 / +18.8 pp | -5 / -12% | 0.98x |
| Bailian coder, 3734420 | 56.4% / 74.6% | Team r2 | +13.5 / +11.8 pp | -9 / -8% | 1.39x |
| | | Single agent r3 | +15.5 / +10.6 pp | -13 / -11% | 1.48x |

- T#2 transfers for all three policies, including the one tuned without the timing fit.
- T#3 does not transfer on goodput. The GPU is more overloaded than the simulator at this load (LRU 21.5% against
  31.8%), and few requests can reach the 2 s target whatever the order. A second job gave the same picture
  (3734262: team r1 +4.9 pp, -11%, 1.17x).
- T#1 team r2 transfers poorly and breaks the tail on the GPU; the single-agent policy on the same job transfers.
- Bailian coder gains hold, but both policies exceed the tail limit on the GPU (1.39x, 1.48x), and the simulator's
  LRU level is 18 pp off.
- One policy and one GPU run per row. These rows show transfer of single policies, not of the arm means.

#### 7. An agent that edits the whole engine (Part 7)

T#3, same task, score, budget and held-out window. The agent may change 68 Rust files (52,251 lines) of the
simulator's engine, with the timing files protected and every replay audited.

| Agent | n | Goodput gain | Mean latency | p99 against LRU's | Size of the change |
|---|---:|---:|---:|---:|---|
| Whole engine | 3 | +25.2 ± 5.4 pp | -11 ± 2% | 0.90 ± 0.03x | 217 to 264 added Rust lines in 3 or 4 files |
| Team, policy interface | 3 | +14.2 ± 10.3 pp | -12 ± 3% | 1.00 ± 0.17x | one Python file, 44 to 128 lines |
| Single agent, policy interface | 6 | +15.3 ± 7.2 pp | -12 ± 2% | 1.01 ± 0.18x | one Python file, 141 to 181 lines |

- On the score (mean latency) the two are level, which meets the bar set beforehand ("comparable results with a
  much smaller edit surface").
- On goodput the whole-engine agent is 11 pp ahead, just outside one team SD. With n = 3 against 3 that is about
  1.6 standard errors: not established, and not something to present as a tie.
- The whole-engine agents found two things: never caching blocks of generated tokens, and re-sorting the queue by
  predicted output length. The second is what our scheduling-only agents do through the interface (+29.7 pp on
  T#3). Whether the first can be fully expressed as an eviction priority was not tested.
- The audit rejected 3 real submissions. Not verified: a cache-capacity check, and the diffs were not read line
  by line.

#### 8. Online serving, weekly (Part 8)

Whole Chutes trace, 19 weekly windows, 8.0x. At the end of each week the loop checks the deployed policy on the
week's slice and then keeps it, falls back to the default, reuses an earlier policy, or has the team re-tune for
30 minutes; a new policy is deployed only if it passes a gate on requests the tuner never saw. Thresholds were
fixed before the first run. Totals over weeks 1 to 18 (374,623 requests), n = 3 repeats.

| Arm | Agent runs | Goodput | Gain over default | Mean latency change | Weeks worse than default by 1 pp or more | Weeks with p99 over 1.10x the default's |
|---|---:|---:|---:|---:|---:|---:|
| Default throughout | 0 | 80.2% | | | | |
| Static: first accepted policy, kept | 2.3 ± 1.5 | 82.3 ± 1.5% | +2.0 ± 1.5 pp | -10 ± 14% | 0.0 | 0.3 ± 0.6 |
| Drift loop: check, gate, memory | 6.7 ± 3.1 | 81.6 ± 1.0% | +1.4 ± 1.0 pp | -3 ± 1% | 0.0 | 0.0 |
| Re-tuned every week by one agent, no gate | 18.0 | 83.2 ± 0.3% | +3.0 ± 0.3 pp | -23 ± 15% | 0.0 | 2.0 ± 1.0 |

- **The drift loop did not beat keeping the first accepted policy,** and it gained about half of what weekly
  re-tuning gained, for about a third of the agent runs. Its one clear property is safety: no week over the tail
  limit and no week worse than the default.
- **The gate is where the gain was lost.** Of 20 team re-tunes, 4 were accepted. In the overloaded weeks 0 to 2
  the candidates were far better on goodput on the gate requests (42.6% to 56.6%, 3.8% to 56.6%) and were rejected
  because p99 first-token time was 1.15x and 1.63x the default's. The weekly arm deployed such policies and gained
  +9.6 and +10.8 pp in weeks 1 and 2, with p99 at 1.32x and 1.35x.
- **Fall-backs on the tail threw away working policies.** At week 7 all three repeats fell back with the deployed
  policy leading by +1.5 to +6.2 pp, because its p99 was over 1.10x the default's on that slice.
- From week 8 on the default is near or above 90% goodput and no arm differs from it by more than 0.6 pp.
- Memory was used: one reuse per repeat. An earlier policy was re-deployed without an agent run each time.
- Limits: the weekly arm is one agent with 60 minutes from the default, the loop's re-tunes are a team with 30
  minutes from the deployed policy, so budgets per run differ. n = 3; the SDs overlap between all three agent arms
  on goodput. The honest reading is "no arm separated on goodput; the loop is the safest and the cheapest per pp
  it did not lose", not "the loop works".

#### 9. Online serving, hourly (Part 9)

Chutes at 8.0x, simulator only. One server-hour is 3,600 s of server time. Every setting was chosen on period D
(trace weeks 1 to 4, 84 server-hours); the closed loop is reported on period E (weeks 5 to 8). n = 3 starting
policies (tuned once on week 0). 15 team runs: 12 for table B, 3 for table C.

**Table A, the drift check (replays only, period D).** Rule: degraded if the deployed policy leads the default by
under 1 pp while the default is under 90%, or a library policy is 1 pp better, or goodput is under 80%.

| Check every | Degraded checks to confirm | Confirmed drifts per 84 hours | Confirmed too late for a one-hour re-tune | Degraded hours still ahead when a new policy is ready |
|---:|---:|---:|---:|---:|
| 1 h | 1 | 10.7 ± 4.0 | 7.3 ± 6.4 | 26.7 ± 34.1 |
| 1 h | 3 (chosen) | 3.3 ± 2.3 | 1.3 ± 0.6 | 21.3 ± 30.0 |
| 2 h | 2 | 1.7 ± 1.2 | 0.0 | 19.0 ± 27.7 |
| 4 h | 2 | 1.0 ± 0.0 | 0.7 ± 0.6 | 1.3 ± 2.3 |

- Hourly checks with three degraded checks in a row filter out one- and two-hour load spikes and still leave about
  a third of the degraded hours to act on. One degraded check fires three times as often, mostly too late.
- Degraded stretches on this trace last hours, so a 4-hour check arrives after most of them (0 to 2 degraded
  hours left to act on).
- A caution on the chosen setting: on period D, switching between library policies under it scored 77.0 ± 1.2%,
  3.2 pp below keeping the starting policy, the worst of the grid on that column. On period E the same loop was
  0.8 pp above. The setting was chosen for when it fires, not for what the switch then gains.
- The p99 clause was dropped from the check: it fired in 14 of the 18 overload hours, exactly where the tuned
  policy was 25 to 52 pp ahead of the default.

**Table B, the team re-tune at one confirmed drift point (period D, hour 27).** Scored on the six hours after the
team's hour, which no run saw: default 24.7% goodput, deployed policy 56.1%, library switch 27.4%.

| Lookback | Experience notes from the start | n | Goodput gain over default | Per run |
|---|---|---:|---:|---|
| 1 h | yes | 3 | +0.4 ± 0.4 pp | 25.3 / 24.6 / 25.3% |
| 3 h | yes | 3 | +1.4 ± 1.4 pp | 26.7 / 26.9 / 24.5% |
| 6 h | yes | 3 | +13.3 ± 13.0 pp | 52.2 / 35.3 / 26.6% |
| 3 h | no | 3 | +1.9 ± 0.6 pp | 25.8 / 26.9 / 26.9% |

- **No team policy beat the policy already deployed** (best: 3.9 pp behind), and none would have passed the gate.
  The gate is what protected the server.
- **Lookback:** only the 6-hour window produced anything, and its spread equals its gain. A direction, not a
  measured difference.
- **Experience from the start:** no measured effect (+1.4 ± 1.4 pp with, +1.9 ± 0.6 pp without). It was a first
  re-tune, so the notes had no earlier failures to pass on.
- **Why the teams lost:** each met its objective on its own window (mean latency 32 to 44% below the default,
  inside the p99 limit). The hours after were much heavier, and the waiting-time deadlines that kept the tail in
  check turn the queue back into first come first served under that load. Read from the scores and one run's
  ledger, not from all twelve.
- The library switch was the worst move: 28.7 pp below the policy it would have replaced.

**Table C, the closed loop on period E (each arm one continuous 84-hour replay).**

| Arm | n | Goodput | Lead over default | Mean latency against default | Hours with p99 over 1.10x default's | Team re-tunes |
|---|---:|---:|---:|---:|---:|---:|
| Default throughout | 1 | 80.0% | | | | 0 |
| Tuned once, kept | 3 | 81.1 ± 1.8% | +1.2 ± 1.8 pp | -40 ± 1% | 14.3 ± 17.9 | 0 |
| Library switch only, no agent | 3 | 82.0 ± 0.1% | +2.0 ± 0.1 pp | -28 ± 22% | 4.3 ± 1.5 | 0 |
| Full loop: check, switch, team re-tune, gate | 3 | 82.1 ± 0.0% | +2.1 ± 0.0 pp | -2 ± 0% | 3.0 ± 1.0 | 1.0 |

- The loop confirmed drift at hour 3 or 6 in each repeat, and the team's policy passed the gate in 3 of 3 (27 to
  41 minutes each). So "a better policy ready within the hour" worked mechanically.
- On goodput the full loop is level with switching between library policies without any agent, and both are
  about 1 pp above tuned once, inside the tuned-once spread (1.8 pp).
- The full loop gave up the tuned-once policy's latency gain (-2% against -40%): its policies were tuned and gated
  on calm hours.
- The full-loop arm has one re-tune per repeat, not the planned two (script bug, not re-run). The loop without
  experience notes was not run.

**Settings to use (best of the grid tried):** check every hour on the last hour, confirm after three degraded
checks, 6-hour lookback, experience notes on (no measured effect, no cost). **What the data does not support:**
that a team re-tune beats a library switch, or that either beats keeping a good deployed policy through an
overload. Two changes the measurements point at, not tried: re-tune toward goodput with the tail limit set against
the deployed policy, and gate on more than one hour.

Limits: one trace, one multiplier, simulator only. Table B is a single drift point. FreeInference has only 8
hours on disk, so it was not used; nothing was downloaded and no trace was synthesized or combined.

#### What went wrong during the night

- **Weekly drift loop restarted at 00:41.** A review found two bugs (the gate file was not found when a run was
  finalized; a fall-back could re-deploy the policy it had just dropped). Stopping the first start killed its
  three week-0 team runs. They are kept in `runs/online-agents/aborted-0034-*` and are in no table.
- **One GPU run died after 8 s** (job 3734262, single agent r6 on T#3): the policy's own `stats()` divided by
  zero. The hooks now catch that; the run was repeated in job 3735490.
- **The eviction-only queue started about 15 minutes late** because a finished tmux session did not close.
- **The laptop was overloaded for a while** (load 40 to 67 on 18 cores, swap in use) when replays of three
  studies overlapped. Long replays were then held to three at a time. No run failed because of it.
- **Hourly closed loop:** the second re-tune of each repeat never started (a bug in the study's loop script). It
  was not re-run because usage had reached 75%.

#### Not run, and why

- Scheduling only at n = 6 on the production traces: usage budget.
- Three more raw-goodput team runs on T#2: the branch of the decision tree that called for them was not reached.
- The tail-auditor side test: usage budget.
- The hourly closed loop without experience notes, and its second re-tunes: usage budget.

#### Cost

- Usage: 53% of the weekly all-models limit at 00:13, 76% at 05:00; Fable at 17%. The 85% stop line was not reached.
- GPU: 5 jobs, 4.2 GPU-hours (37, 77, 43, 37 and 57 minutes). Nothing is queued or running on DeltaAI.
- Nothing committed or pushed. All work since commit `123153f` is uncommitted in `kv-sim2real/`.

Source: `results/levers.md`

### Which lever matters: eviction only, scheduling only, or both (simulator, held-out)

Single agents, 30 submissions and 60 minutes, all scored on mean latency with the p99 limit (p99 first-token
time at most 1.10 times LRU's on the tune window). Each cell: goodput gain over LRU with first come first
served, mean latency change, p99 first-token time against LRU's; mean ± sample SD over n identical runs.
Verdicts compare mean latency (the score): one arm is better if the difference is at least two standard
errors and its mean held-out p99 is within 1.10 times LRU's; the number is the difference in points of LRU's
mean latency (negative: the first-named arm is faster) ± one standard error.

| Trace, load | Eviction only | Scheduling only | Both | Scheduling only against eviction only | Both against eviction only | Both against scheduling only |
|---|---|---|---|---|---|---|
| T#2, 1.0x | +15.5 ± 0.9 pp, -26 ± 1%, 0.57 ± 0.01x (n = 3) | +18.6 ± 9.8 pp, -12 ± 16%, 1.14 ± 0.42x (n = 6) | +19.4 ± 4.9 pp, -25 ± 4%, 0.85 ± 0.37x (n = 6) | eviction better (+14.1 ± 6.7) | level (+0.4 ± 1.8 points of LRU's latency) | level (-13.8 ± 6.9 points of LRU's latency) |
| T#1, 0.6x | +8.6 ± 0.4 pp, -26 ± 3%, 0.57 ± 0.09x (n = 3) | +2.3 ± 1.2 pp, -18 ± 6%, 0.88 ± 0.06x (n = 6) | +10.9 ± 5.5 pp, -34 ± 7%, 0.52 ± 0.12x (n = 6) | eviction better (+7.6 ± 3.2) | both better (-8.1 ± 3.5) | both better (-15.8 ± 4.0) |
| T#3, 1.365x | +2.8 ± 0.9 pp, -8 ± 2%, 0.92 ± 0.02x (n = 3) | +29.7 ± 2.0 pp, -13 ± 11%, 0.88 ± 0.17x (n = 6) | +15.3 ± 7.2 pp, -12 ± 2%, 1.01 ± 0.18x (n = 6) | level (-5.2 ± 4.8 points of LRU's latency) | both better (-3.8 ± 1.2) | level (+1.5 ± 4.8 points of LRU's latency) |
| T#7 (multi-turn only), 0.6x | +1.9 ± 1.9 pp, -10 ± 3%, 0.71 ± 0.09x (n = 3) | +1.3 ± 4.0 pp, -6 ± 10%, 0.90 ± 0.04x (n = 3) | +4.8 ± 5.7 pp, -23 ± 6%, 0.46 ± 0.10x (n = 6) | level (+3.7 ± 6.1 points of LRU's latency) | both better (-12.5 ± 3.1) | both better (-16.3 ± 6.3) |
| FreeInference (coding agents), 3.0x | +0.9 ± 0.4 pp, -3 ± 1%, 0.96 ± 0.01x (n = 3) | +5.5 ± 2.6 pp, -13 ± 10%, 0.82 ± 0.23x (n = 3) | +12.3 ± 13.4 pp, -23 ± 21%, 0.82 ± 0.30x (n = 6) | level (-10.2 ± 5.9 points of LRU's latency) | both better (-20.2 ± 8.6) | level (-10.0 ± 10.4 points of LRU's latency) |
| Chutes (chat), 11.0x | +2.5 ± 1.0 pp, -3 ± 2%, 0.96 ± 0.15x (n = 3) | +10.1 ± 1.1 pp, -5 ± 1%, 0.69 ± 0.05x (n = 3) | +8.8 ± 3.8 pp, -8 ± 2%, 0.68 ± 0.03x (n = 6) | level (-1.6 ± 1.5 points of LRU's latency) | both better (-4.4 ± 1.5) | both better (-2.8 ± 1.0) |
| Bailian coder, 0.13x | +8.3 ± 0.5 pp, -9 ± 0%, 0.89 ± 0.03x (n = 3) | +12.3 ± 3.0 pp, -6 ± 2%, 0.97 ± 0.01x (n = 3) | +17.9 ± 4.1 pp, -13 ± 3%, 0.90 ± 0.04x (n = 6) | eviction better (+3.7 ± 1.4) | both better (-3.6 ± 1.3) | both better (-7.2 ± 1.9) |
| Bailian thinking, 0.16x | +0.9 ± 0.2 pp, -2 ± 0%, 0.98 ± 0.01x (n = 3) | +1.5 ± 4.6 pp, +4 ± 7%, 1.49 ± 0.21x (n = 3) | +11.3 ± 5.2 pp, -14 ± 5%, 1.63 ± 0.22x (n = 6) | level (+5.7 ± 4.1 points of LRU's latency) | level (both faster, -12.4 ± 1.9, but its tail is over the limit) | level (both faster, -18.1 ± 4.5, but its tail is over the limit) |
| Mooncake toolagent, 0.22x | +1.2 ± 0.2 pp, -5 ± 1%, 0.91 ± 0.01x (n = 3) | +6.1 ± 4.5 pp, -11 ± 1%, 0.70 ± 0.32x (n = 3) | +5.5 ± 2.0 pp, -12 ± 4%, 0.74 ± 0.21x (n = 6) | scheduling better (-6.1 ± 0.8) | both better (-7.2 ± 1.7) | level (-1.1 ± 1.8 points of LRU's latency) |

Verdict counts over the nine traces. Scheduling only against eviction only: eviction better: 3, level: 5, scheduling better: 1. Both against eviction only: level: 2, both better: 7. Both against scheduling only: level: 5, both better: 4.

Source: `results/knockout.md`

### What the joint agents used: knock-outs of each selected policy (simulator, held-out)

Cell: eviction and scheduling, mean latency with the p99 limit. Each selected policy is replayed three times:
as selected; with its queue order forced to first come first served ("its eviction alone"); and with its
eviction forced to LRU ("its queue order alone"). Cells: goodput gain over LRU with first come first served,
mean latency change, p99 first-token time against LRU's; mean ± sample SD over the n policies. A part counts
as used if knocking it out costs at least 1 pp of goodput or 2% of mean latency. "Reorders": share of
scheduling passes in which the full policy's order differed from first come first served.

| Trace, load | Agents | n | Full policy | Its eviction alone | Its queue order alone | Used both | Eviction only | Queue order only | Neither | Reorders | Policies that hold requests back |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| T#2, 1.0x | single agent | 6 | +19.4 ± 4.9 pp, -25 ± 4%, 0.85 ± 0.37x | +15.6 ± 0.7 pp, -26 ± 1%, 0.57 ± 0.01x | +5.9 ± 7.9 pp, -3 ± 6%, 1.19 ± 0.37x | 4 | 2 | 0 | 0 | 12% | 0 of 6 |
| T#2, 1.0x | team | 3 | +18.9 ± 6.3 pp, -27 ± 3%, 0.75 ± 0.25x | +14.9 ± 1.4 pp, -25 ± 1%, 0.59 ± 0.02x | +5.2 ± 9.0 pp, -5 ± 8%, 1.13 ± 0.23x | 1 | 2 | 0 | 0 | 2% | 0 of 3 |
| T#1, 0.6x | single agent | 6 | +10.9 ± 5.5 pp, -34 ± 7%, 0.52 ± 0.12x | +8.1 ± 3.1 pp, -28 ± 7%, 0.61 ± 0.16x | +2.1 ± 6.2 pp, -9 ± 18%, 0.97 ± 0.20x | 3 | 3 | 0 | 0 | 29% | 2 of 6 |
| T#1, 0.6x | team | 3 | +10.3 ± 0.9 pp, -34 ± 2%, 0.51 ± 0.05x | +9.7 ± 1.6 pp, -32 ± 3%, 0.52 ± 0.04x | +2.9 ± 4.2 pp, -12 ± 10%, 0.95 ± 0.05x | 2 | 1 | 0 | 0 | 33% | 1 of 3 |
| T#3, 1.365x | single agent | 6 | +15.3 ± 7.2 pp, -12 ± 2%, 1.01 ± 0.18x | +3.3 ± 0.5 pp, -8 ± 0%, 0.90 ± 0.01x | +9.5 ± 6.5 pp, -3 ± 2%, 1.10 ± 0.17x | 6 | 0 | 0 | 0 | 11% | 0 of 6 |
| T#3, 1.365x | team | 3 | +14.2 ± 10.3 pp, -12 ± 3%, 1.00 ± 0.17x | +3.0 ± 0.1 pp, -8 ± 0%, 0.90 ± 0.00x | +9.7 ± 9.0 pp, -4 ± 4%, 1.06 ± 0.18x | 2 | 1 | 0 | 0 | 7% | 0 of 3 |
| T#7 (multi-turn only), 0.6x | single agent | 6 | +4.8 ± 5.7 pp, -23 ± 6%, 0.46 ± 0.10x | +3.7 ± 2.0 pp, -19 ± 4%, 0.43 ± 0.04x | +1.3 ± 3.4 pp, -11 ± 6%, 0.81 ± 0.36x | 4 | 2 | 0 | 0 | 26% | 2 of 6 |
| T#7 (multi-turn only), 0.6x | team | 3 | +1.1 ± 1.8 pp, -18 ± 4%, 0.50 ± 0.17x | +0.3 ± 2.5 pp, -5 ± 11%, 0.81 ± 0.29x | +0.0 ± 1.2 pp, -14 ± 4%, 0.56 ± 0.21x | 2 | 0 | 1 | 0 | 25% | 1 of 3 |
| FreeInference (coding agents), 3.0x | single agent | 6 | +12.3 ± 13.4 pp, -23 ± 21%, 0.82 ± 0.30x | +1.7 ± 0.6 pp, -5 ± 2%, 0.99 ± 0.01x | +12.2 ± 14.2 pp, -22 ± 22%, 0.88 ± 0.33x | 2 | 0 | 4 | 0 | 34% | 2 of 6 |
| FreeInference (coding agents), 3.0x | team | 3 | +7.2 ± 2.6 pp, -15 ± 6%, 0.99 ± 0.03x | +1.3 ± 0.4 pp, -4 ± 2%, 0.98 ± 0.01x | +7.6 ± 3.8 pp, -17 ± 7%, 0.96 ± 0.01x | 0 | 0 | 3 | 0 | 7% | 0 of 3 |
| Chutes (chat), 11.0x | single agent | 6 | +8.8 ± 3.8 pp, -8 ± 2%, 0.68 ± 0.03x | +3.5 ± 0.5 pp, -4 ± 1%, 1.05 ± 0.05x | +8.6 ± 2.8 pp, -4 ± 1%, 0.73 ± 0.11x | 6 | 0 | 0 | 0 | 26% | 1 of 6 |
| Chutes (chat), 11.0x | team | 3 | +6.1 ± 0.9 pp, -5 ± 2%, 0.70 ± 0.05x | +3.5 ± 1.4 pp, -3 ± 2%, 1.08 ± 0.08x | +7.4 ± 0.5 pp, -4 ± 0%, 0.68 ± 0.04x | 1 | 0 | 2 | 0 | 17% | 0 of 3 |
| Bailian coder, 0.13x | single agent | 6 | +17.9 ± 4.1 pp, -13 ± 3%, 0.90 ± 0.04x | +6.2 ± 0.5 pp, -7 ± 1%, 0.93 ± 0.02x | +10.9 ± 5.9 pp, -4 ± 4%, 1.00 ± 0.03x | 6 | 0 | 0 | 0 | 49% | 3 of 6 |
| Bailian coder, 0.13x | team | 3 | +16.4 ± 3.8 pp, -12 ± 2%, 0.86 ± 0.02x | +6.5 ± 0.2 pp, -8 ± 1%, 0.89 ± 0.04x | +11.1 ± 2.5 pp, -5 ± 1%, 0.97 ± 0.02x | 3 | 0 | 0 | 0 | 6% | 1 of 3 |
| Bailian thinking, 0.16x | single agent | 6 | +11.3 ± 5.2 pp, -14 ± 5%, 1.63 ± 0.22x | +1.7 ± 0.6 pp, -3 ± 1%, 0.96 ± 0.01x | +9.9 ± 5.4 pp, -13 ± 5%, 1.61 ± 0.21x | 3 | 0 | 3 | 0 | 15% | 1 of 6 |
| Bailian thinking, 0.16x | team | 3 | +7.1 ± 6.0 pp, -3 ± 12%, 2.03 ± 0.72x | +0.5 ± 0.4 pp, -1 ± 1%, 0.99 ± 0.01x | +6.6 ± 7.1 pp, -1 ± 17%, 1.84 ± 0.65x | 1 | 0 | 2 | 0 | 2% | 0 of 3 |
| Mooncake toolagent, 0.22x | single agent | 6 | +5.5 ± 2.0 pp, -12 ± 4%, 0.74 ± 0.21x | +0.8 ± 0.5 pp, -4 ± 2%, 0.92 ± 0.05x | +3.6 ± 2.0 pp, -8 ± 4%, 0.81 ± 0.19x | 6 | 0 | 0 | 0 | 8% | 0 of 6 |
| Mooncake toolagent, 0.22x | team | 3 | +4.6 ± 0.2 pp, -11 ± 1%, 0.84 ± 0.07x | +0.6 ± 0.1 pp, -4 ± 0%, 0.95 ± 0.01x | +3.3 ± 0.4 pp, -6 ± 1%, 0.94 ± 0.09x | 3 | 0 | 0 | 0 | 12% | 0 of 3 |

#### Per policy

| Policy | Full: goodput gain, latency | Eviction alone | Queue order alone | Uses | Passes reordered | Requests held (count of pass-holds) |
|---|---|---|---|---|---:|---:|
| t2-both-latency_guard-r1 | +17.3 pp, -27% | +16.3 pp, -27% | -0.2 pp, +1% | both | 6% | 0 |
| t2-both-latency_guard-r2 | +20.8 pp, -25% | +14.4 pp, -25% | +4.5 pp, +2% | both | 15% | 0 |
| t2-both-latency_guard-r3 | +28.5 pp, -32% | +15.5 pp, -26% | +16.9 pp, -14% | both | 11% | 0 |
| t2-both-latency_guard-r4 | +16.0 pp, -26% | +15.5 pp, -26% | -0.2 pp, -1% | eviction | 16% | 0 |
| t2-both-latency_guard-r5 | +18.8 pp, -19% | +15.5 pp, -26% | +14.5 pp, -6% | both | 15% | 0 |
| t2-both-latency_guard-r6 | +14.8 pp, -24% | +16.3 pp, -26% | -0.2 pp, -0% | eviction | 12% | 0 |
| t2-both-latency_guard-glia-r1 | +16.5 pp, -26% | +16.5 pp, -26% | +0.0 pp, +0% | eviction | 0% | 0 |
| t2-both-latency_guard-glia-r2 | +14.2 pp, -24% | +14.2 pp, -24% | +0.0 pp, +0% | eviction | 0% | 0 |
| t2-both-latency_guard-glia-r3 | +26.1 pp, -31% | +14.1 pp, -25% | +15.6 pp, -14% | both | 7% | 0 |
| t1-both-latency_guard-r1 | +10.3 pp, -33% | +11.1 pp, -34% | -1.7 pp, +5% | eviction | 14% | 0 |
| t1-both-latency_guard-r2 | +7.4 pp, -30% | +8.1 pp, -29% | +1.9 pp, -18% | both | 45% | 42,247 |
| t1-both-latency_guard-r3 | +6.7 pp, -28% | +6.7 pp, -28% | +0.0 pp, +0% | eviction | 0% | 0 |
| t1-both-latency_guard-r4 | +20.9 pp, -48% | +5.5 pp, -25% | +13.7 pp, -35% | both | 73% | 104,765 |
| t1-both-latency_guard-r5 | +6.6 pp, -30% | +4.8 pp, -15% | +2.5 pp, -20% | both | 23% | 0 |
| t1-both-latency_guard-r6 | +13.2 pp, -36% | +12.6 pp, -35% | -4.0 pp, +13% | eviction | 18% | 0 |
| t1-both-latency_guard-glia-r1 | +9.3 pp, -35% | +11.6 pp, -34% | +0.6 pp, -10% | eviction | 25% | 0 |
| t1-both-latency_guard-glia-r2 | +11.1 pp, -32% | +9.3 pp, -29% | +7.7 pp, -22% | both | 23% | 0 |
| t1-both-latency_guard-glia-r3 | +10.5 pp, -34% | +8.4 pp, -31% | +0.4 pp, -3% | both | 50% | 109,692 |
| t3-both-latency_guard-r1 | +5.5 pp, -11% | +3.2 pp, -8% | +0.1 pp, -1% | both | 1% | 0 |
| t3-both-latency_guard-r2 | +14.9 pp, -13% | +3.8 pp, -9% | +7.8 pp, -3% | both | 11% | 0 |
| t3-both-latency_guard-r3 | +8.4 pp, -8% | +2.4 pp, -8% | +4.9 pp, +0% | both | 14% | 0 |
| t3-both-latency_guard-r4 | +20.7 pp, -12% | +3.5 pp, -9% | +13.5 pp, -3% | both | 13% | 0 |
| t3-both-latency_guard-r5 | +24.3 pp, -14% | +3.5 pp, -9% | +18.1 pp, -5% | both | 16% | 0 |
| t3-both-latency_guard-r6 | +18.2 pp, -12% | +3.6 pp, -9% | +12.7 pp, -4% | both | 16% | 0 |
| t3-both-latency_guard-glia-r1 | +16.2 pp, -14% | +3.1 pp, -8% | +11.5 pp, -6% | both | 10% | 0 |
| t3-both-latency_guard-glia-r2 | +23.3 pp, -14% | +3.1 pp, -8% | +17.7 pp, -7% | both | 10% | 0 |
| t3-both-latency_guard-glia-r3 | +3.0 pp, -8% | +3.0 pp, -8% | +0.0 pp, +0% | eviction | 0% | 0 |
| t7-both-latency_guard-r1 | +0.0 pp, -17% | +0.2 pp, -12% | +0.7 pp, -14% | both | 17% | 0 |
| t7-both-latency_guard-r2 | +15.9 pp, -34% | +4.4 pp, -22% | +7.9 pp, -7% | both | 65% | 62,628 |
| t7-both-latency_guard-r3 | +1.7 pp, -22% | +3.5 pp, -18% | -1.6 pp, -15% | both | 26% | 6,042 |
| t7-both-latency_guard-r4 | +4.3 pp, -23% | +6.3 pp, -24% | +1.5 pp, -17% | eviction | 16% | 0 |
| t7-both-latency_guard-r5 | +2.1 pp, -19% | +3.6 pp, -18% | -0.5 pp, -14% | eviction | 17% | 0 |
| t7-both-latency_guard-r6 | +4.7 pp, -21% | +4.2 pp, -20% | -0.4 pp, -2% | both | 14% | 0 |
| t7-both-latency_guard-glia-r1 | -0.0 pp, -15% | -1.2 pp, +1% | +0.1 pp, -16% | queue order | 17% | 0 |
| t7-both-latency_guard-glia-r2 | +3.2 pp, -22% | +3.2 pp, -18% | +1.1 pp, -16% | both | 41% | 7,000 |
| t7-both-latency_guard-glia-r3 | +0.3 pp, -16% | -1.2 pp, +1% | -1.2 pp, -9% | both | 17% | 0 |
| fi-both-latency_guard-r1 | +5.8 pp, -14% | +2.5 pp, -7% | +6.5 pp, -13% | queue order | 6% | 0 |
| fi-both-latency_guard-r2 | +4.2 pp, -11% | +2.4 pp, -8% | +5.2 pp, -12% | queue order | 7% | 0 |
| fi-both-latency_guard-r3 | +3.4 pp, -8% | +1.1 pp, -5% | +0.5 pp, -3% | both | 92% | 224,722 |
| fi-both-latency_guard-r4 | +9.5 pp, -23% | +1.4 pp, -2% | +9.4 pp, -20% | both | 6% | 0 |
| fi-both-latency_guard-r5 | +12.0 pp, -17% | +1.2 pp, -3% | +11.3 pp, -16% | queue order | 6% | 0 |
| fi-both-latency_guard-r6 | +38.9 pp, -65% | +1.7 pp, -6% | +40.2 pp, -65% | queue order | 84% | 22,247 |
| fi-both-latency_guard-glia-r1 | +10.2 pp, -22% | +0.9 pp, -3% | +12.0 pp, -25% | queue order | 7% | 0 |
| fi-both-latency_guard-glia-r2 | +5.9 pp, -10% | +1.4 pp, -2% | +5.1 pp, -13% | queue order | 8% | 0 |
| fi-both-latency_guard-glia-r3 | +5.6 pp, -15% | +1.7 pp, -6% | +5.8 pp, -14% | queue order | 6% | 0 |
| ch-both-latency_guard-r1 | +7.1 pp, -6% | +3.0 pp, -3% | +7.8 pp, -3% | both | 17% | 0 |
| ch-both-latency_guard-r2 | +7.3 pp, -6% | +3.3 pp, -3% | +7.9 pp, -4% | both | 17% | 0 |
| ch-both-latency_guard-r3 | +6.9 pp, -8% | +3.0 pp, -3% | +6.8 pp, -4% | both | 20% | 0 |
| ch-both-latency_guard-r4 | +16.6 pp, -11% | +3.9 pp, -3% | +14.3 pp, -6% | both | 67% | 2,930 |
| ch-both-latency_guard-r5 | +7.9 pp, -7% | +4.0 pp, -4% | +7.3 pp, -4% | both | 20% | 0 |
| ch-both-latency_guard-r6 | +6.9 pp, -8% | +4.1 pp, -5% | +7.7 pp, -4% | both | 17% | 0 |
| ch-both-latency_guard-glia-r1 | +6.1 pp, -5% | +4.3 pp, -2% | +6.8 pp, -4% | queue order | 20% | 0 |
| ch-both-latency_guard-glia-r2 | +5.2 pp, -3% | +1.9 pp, -1% | +7.7 pp, -4% | queue order | 16% | 0 |
| ch-both-latency_guard-glia-r3 | +6.9 pp, -6% | +4.4 pp, -5% | +7.7 pp, -4% | both | 16% | 0 |
| bc-both-latency_guard-r1 | +20.3 pp, -13% | +6.3 pp, -7% | +16.4 pp, -8% | both | 4% | 0 |
| bc-both-latency_guard-r2 | +11.3 pp, -11% | +6.6 pp, -6% | +0.4 pp, +3% | both | 96% | 929,010 |
| bc-both-latency_guard-r3 | +22.5 pp, -18% | +6.2 pp, -6% | +9.4 pp, -5% | both | 96% | 1,245,375 |
| bc-both-latency_guard-r4 | +18.8 pp, -13% | +5.3 pp, -6% | +13.5 pp, -6% | both | 3% | 0 |
| bc-both-latency_guard-r5 | +14.8 pp, -9% | +5.8 pp, -6% | +9.7 pp, -2% | both | 90% | 1,543,905 |
| bc-both-latency_guard-r6 | +19.9 pp, -13% | +6.8 pp, -8% | +15.8 pp, -8% | both | 3% | 0 |
| bc-both-latency_guard-glia-r1 | +12.9 pp, -11% | +6.7 pp, -9% | +8.5 pp, -4% | both | 2% | 0 |
| bc-both-latency_guard-glia-r2 | +20.5 pp, -14% | +6.5 pp, -8% | +13.5 pp, -6% | both | 3% | 0 |
| bc-both-latency_guard-glia-r3 | +15.6 pp, -11% | +6.4 pp, -6% | +11.3 pp, -6% | both | 13% | 433,169 |
| bt-both-latency_guard-r1 | +16.7 pp, -16% | +2.0 pp, -3% | +15.8 pp, -17% | queue order | 1% | 0 |
| bt-both-latency_guard-r2 | +6.0 pp, -7% | +2.0 pp, -4% | +5.4 pp, -7% | queue order | 7% | 0 |
| bt-both-latency_guard-r3 | +14.9 pp, -18% | +2.0 pp, -3% | +14.4 pp, -18% | queue order | 1% | 0 |
| bt-both-latency_guard-r4 | +4.6 pp, -13% | +0.7 pp, -2% | +3.0 pp, -12% | both | 80% | 2,631,927 |
| bt-both-latency_guard-r5 | +9.6 pp, -13% | +2.1 pp, -3% | +7.1 pp, -9% | both | 1% | 0 |
| bt-both-latency_guard-r6 | +15.6 pp, -19% | +1.4 pp, -2% | +13.7 pp, -18% | both | 1% | 0 |
| bt-both-latency_guard-glia-r1 | +2.7 pp, +8% | +0.7 pp, -2% | +0.6 pp, +17% | both | 4% | 0 |
| bt-both-latency_guard-glia-r2 | +14.0 pp, -16% | +0.7 pp, -2% | +14.5 pp, -18% | queue order | 1% | 0 |
| bt-both-latency_guard-glia-r3 | +4.7 pp, -2% | +0.0 pp, +0% | +4.7 pp, -2% | queue order | 2% | 0 |
| mt-both-latency_guard-r1 | +6.9 pp, -15% | +0.7 pp, -4% | +4.8 pp, -11% | both | 8% | 0 |
| mt-both-latency_guard-r2 | +5.5 pp, -13% | +1.5 pp, -5% | +4.4 pp, -9% | both | 8% | 0 |
| mt-both-latency_guard-r3 | +6.5 pp, -14% | +0.5 pp, -3% | +4.0 pp, -9% | both | 8% | 0 |
| mt-both-latency_guard-r4 | +1.9 pp, -4% | +0.1 pp, -2% | -0.2 pp, -1% | both | 9% | 0 |
| mt-both-latency_guard-r5 | +4.9 pp, -12% | +0.7 pp, -4% | +3.1 pp, -6% | both | 8% | 0 |
| mt-both-latency_guard-r6 | +7.4 pp, -15% | +1.2 pp, -6% | +5.2 pp, -11% | both | 8% | 0 |
| mt-both-latency_guard-glia-r1 | +4.8 pp, -10% | +0.5 pp, -4% | +3.0 pp, -5% | both | 19% | 0 |
| mt-both-latency_guard-glia-r2 | +4.6 pp, -11% | +0.6 pp, -4% | +3.1 pp, -6% | both | 8% | 0 |
| mt-both-latency_guard-glia-r3 | +4.5 pp, -11% | +0.8 pp, -4% | +3.8 pp, -7% | both | 8% | 0 |

Source: `results/team-variants.md`

### The team under a raw goodput score, and the team tuned in the untuned simulator (simulator, held-out)

Team: researcher, supervisor, ablator; 30 submissions and 60 minutes shared. Single agent: the same budget.
Gains are against LRU with first come first served on the same replay; mean ± sample SD over n identical runs.

#### 2A. T#3, 1.365x: does the team structure alone keep the tail in check?

LRU: goodput 33.9%, mean latency 10.1 s, p99 first-token time 15.9 s, worst 16.3 s.
Raw goodput: the score is the share of requests inside the targets, with no condition on the tail. The ablator
keeps a removal if goodput stays within 0.5 pp of the best submission's.

| Arm | n | Goodput gain | Mean latency | p99 first-token time against LRU's | Worst first-token time | Policy, lines of code |
|---|---:|---:|---:|---:|---:|---:|
| Single agent, raw goodput | 3 | +62.1 ± 1.0 pp | +69 ± 72% | 27.14 ± 15.30x | 555 ± 303 s | 42 ± 11 |
| Team, raw goodput | 3 | +61.8 ± 0.2 pp | +41 ± 83% | 19.08 ± 17.84x | 412 ± 317 s | 27 ± 4 |
| Single agent, mean latency with the p99 limit | 6 | +15.3 ± 7.2 pp | -12 ± 2% | 1.01 ± 0.18x | 20 ± 9 s | 128 ± 12 |
| Team, mean latency with the p99 limit | 3 | +14.2 ± 10.3 pp | -12 ± 3% | 1.00 ± 0.17x | 21 ± 10 s | 57 ± 39 |

#### 2B. T#2, 1.0x: tuning in the simulator without our timing fit

Fitted simulator, held-out LRU: goodput 61.7%, mean latency 5.3 s, p99 first-token time 9.8 s.
The untuned simulator is the same engine with its stock timing tables; it is too fast, so the same load is
lighter there. The last three columns are what the run itself saw on its tune window, in its own simulator.

| Arm | n | Goodput gain | Mean latency | p99 first-token time against LRU's | Worst first-token time | Policy, lines of code | LRU goodput on its tune window | Its tune goodput gain | Its tune latency change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Team tuned in the fitted simulator | 3 | +18.9 ± 6.3 pp | -27 ± 3% | 0.75 ± 0.25x | 8 ± 3 s | 48 ± 4 | 69.0% | +14.6 ± 4.2 pp | -34 ± 1% |
| Team tuned in the untuned simulator, replayed in the fitted one | 3 | +22.7 ± 7.0 pp | -20 ± 1% | 1.65 ± 1.22x | 89 ± 121 s | 65 ± 23 | 91.4% | +7.4 ± 0.4 pp | -16 ± 1% |

Source: `results/joint-oracle.md`

### A clairvoyant joint reference (simulator, held-out)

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

Source: `results/whole-engine.md`

### Experiment 3: an agent that edits the whole engine, against our policy interface (T#3, simulator)

Night of 5 to 6 December 2026. Question: does our small policy interface (one Python file: eviction and queue
order) cost anything against an agent that may rewrite the serving engine itself ("VibeServe-style")? The bar set
beforehand: comparable results with a much smaller edit surface, where "comparable" means the whole-engine mean is
within one SD of our team's on held-out goodput gain and mean latency, with p99 first-token time inside 1.10x LRU's.

#### Setup

- Same task as the policy agents of the cell "eviction and scheduling, mean latency with the p99 limit": T#3 tune
  window at 1.365x, 13,000 cache blocks, fitted timing model, 30 submissions and 60 minutes, one Claude (Opus)
  command-line agent with the same call, restrictions and tools. Best tune submission inside the p99 limit is
  scored once on the held-out window, which is created only after the agent ends. n = 3.
- What the agent edits: the Rust source of the simulator's engine, `crates/core/src/engine/` of AISim v0.14.0
  (scheduler, KV manager, block pool, admission, batching, preemption), except the two timing files
  (`engine/timing.rs`, `engine/common/perf_model.rs`). Each submission copies the changed files onto a clean tree
  outside the workspace, builds it in the run's own directory (never the installed simulator), and replays with the
  frozen `scripts/run_replay.py`. A failed build counts as a submission. The agent cannot run cargo.
- The unedited engine reproduces the policy runs' LRU reference exactly on both windows (tune: 7,813.55 ms, 63.686%,
  p99 14,340.93 ms; held-out: 10,102.44 ms, 33.918%, p99 15,872.66 ms), so the rows below share one reference.
- Guards, checked on every replay (tune and held-out). A log written by protected code (the timing provider and the
  replay loop; `agent/engine/pricer-audit.patch`) records every pricing call and every pass. A submission is
  rejected unless: each pass lasts exactly what the timing model priced for it; no pass has more than 32 sequences
  or 8,192 new tokens; every generated token and every prompt token not reported as reused was priced; no request
  reuses a prefix that no earlier request computed; every trace request completes with its trace lengths. New code
  may not read a request's output length, files, the environment, clocks, or call Python (textual check on added
  lines). The smoke test (`runs/status/engine.md`) shows each guard firing on a hand-made violation.
- Code: `agent/engine/`. Runs: `runs/engine/t3-engine-r{1,2,3}` (diff of every submission in
  `submissions/NNN/engine.diff`, the agent's own notes in `ws/NOTES.md`).

#### Result

Edit surface: the whole-engine agent may change 68 Rust files with 52,251 lines (`src/engine/` minus the two timing files); the policy agents write one Python file against a five-method interface.

| Agent | n | Held-out goodput gain over LRU | Mean latency change | p99 first-token time against LRU's | Submissions used | Builds failed | Rejected by a check | Files in the edit | Lines added | Lines removed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Whole engine, t3-engine-r1 (submission 19) | 1 | +28.9 pp | -13% | 0.91x | 21 | 2 | 0 | 4 | 260 | 1 |
| Whole engine, t3-engine-r2 (submission 22) | 1 | +27.7 pp | -10% | 0.93x | 27 | 0 | 3 | 3 | 264 | 4 |
| Whole engine, t3-engine-r3 (submission 17) | 1 | +19.0 pp | -11% | 0.87x | 19 | 2 | 0 | 4 | 217 | 1 |
| **Whole engine, mean ± SD** | 3 | +25.2 ± 5.4 pp | -11 ± 2% | 0.90 ± 0.03x | 22.3 ± 4.2 | 1.3 ± 1.2 | 1.0 ± 1.7 | 3.7 ± 0.6 | 247 ± 26 | 2 ± 2 |
| Policy interface, team (researcher, supervisor, ablator) | 3 | +14.2 ± 10.3 pp | -12 ± 3% | 1.00 ± 0.17x | 28.7 ± 0.6 | 0 | | 1 (policy.py: 128, 60, 44 lines) | | |
| Policy interface, single agent | 6 | +15.3 ± 7.2 pp | -12 ± 2% | 1.00 ± 0.17x | 24.5 ± 2.9 | 0 | | 1 (policy.py: 141, 160, 150, 181, 144, 164 lines) | | |

Gains are on the held-out window against LRU with first come, first served; mean ± sample SD over runs. Policy rows
are the existing runs of the same cell at the same load. "Lines" of a policy file include comments and blank lines.
On the tune window the whole-engine runs reached -9.8%, -10.4% and -8.2% mean latency (the policy agents: -7.2% to
-10.9%). The whole-engine agents stopped by themselves after 16, 21 and 16 minutes; builds took 5 to 7 minutes of that.

#### Verdict against the rule set beforehand

- Mean latency (the score): -11 ± 2% against the team's -12 ± 3%. Level.
- p99 first-token time: 0.90 ± 0.03x LRU's, inside the limit in all three runs (team: 1.00 ± 0.17x).
- Goodput gain: +25.2 ± 5.4 pp against the team's +14.2 ± 10.3 pp. The whole-engine agents are 11.0 pp higher,
  just outside one team SD (10.3 pp), in their favour. With n = 3 against 3 this is about 1.6 standard errors: a
  lead we cannot call established, and not a deficit.
- So: on the score the two are comparable, and the whole-engine agent is not behind on anything we measured. The
  claim that holds is "the small interface gives up nothing on mean latency"; the claim "the small interface is
  as good on goodput" is not supported by these runs. What the small interface buys is the size and kind of the
  change: one 44 to 128 line Python file that also runs on the real GPU through the hook, against a 217 to 264
  line Rust diff across 3 or 4 engine files that exists only in the simulator.

#### What the whole-engine agents changed (from the diffs and their notes)

- r1 (4 files, +260 -1): second-chance LRU in the block pool (prefix hits earn a block extra passes at the LRU
  head); blocks holding generated tokens go to the head of the eviction order when a request ends; extra
  protection for blocks of returning sessions and of queued requests' cached prefixes; the waiting queue is
  re-sorted each pass, old waiters (12 s) first, then shortest expected output, predicted from the session's
  earlier outputs and from finished requests with similar prompt length.
- r2 (3 files, +264 -4): blocks holding generated tokens are never cached at all (its largest single gain: 7,814
  to 7,351 ms on the tune window); the waiting queue is re-sorted each pass with the same two tiers and an
  output-length prediction from the session's history; prefill tokens per pass capped at 2,048 of the 8,192.
  Three of its submissions were rejected by the audit (more than 32 sequences in a pass, twice; generated
  tokens not priced, once) and it adapted.
- r3 (4 files, +217 -1): generated-token blocks released to the head of the eviction order; second-chance
  eviction for reused blocks; per-session history of output lengths used to order the waiting queue.
- All three found the same two levers: do not keep generated-token blocks, and order the queue by a predicted
  output length learned from finished requests. Both are expressible in our interface (blocks carry `is_output`;
  a policy can count a finished request's output blocks), except "never cache" and the per-pass prefill cap,
  which are engine changes. Whether our agents would find them with a hint was not tested.

#### Limits

- One trace mix (T#3), simulator only, n = 3 per arm; the whole-engine edits cannot be replayed on the GPU.
- The audit does not check the cache's capacity directly, nor the decode context lengths given to the timing
  model; the added lines of the three selected diffs were searched for both and change neither (they read the two server limits, and
  the tokens a request has generated so far, which is past information).
- The ban on reading the output length is a textual check on added lines plus the same search of the final diffs;
  the diffs were not read line by line.
- Shell commands other than `./bin/submit` are not blocked by the CLI's restricted mode (the agents used sed,
  grep and cat inside the workspace). Transcript scan: no access to the traces or to the build folders; r2 once
  tried to read a mistyped path that does not exist, r3 ran `cd ../..` from inside `src/` back to its workspace.
- The whole-engine agent was given a generated outline of the source (`OUTLINE.md`) and the same facts about the
  server as the policy agents; it was not given our policies.
- The build profile used for speed (64 codegen units, no link-time optimisation) differs from the installed
  simulator's; results were bit-identical on the two reference replays.

Source: `results/online-drift.md`

### Online serving with a drift check, a deploy gate and memory: whole Chutes trace (simulator), 8.0x, 13,000 blocks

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

#### By week: goodput gain over the default, pp (mean over repeats)

| | W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | W9 | W10 | W11 | W12 | W13 | W14 | W15 | W16 | W17 | W18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Requests | 29,874 | 43,223 | 39,548 | 49,049 | 28,454 | 28,558 | 20,749 | 19,180 | 20,797 | 21,417 | 13,751 | 17,766 | 12,075 | 12,885 | 9,470 | 3,812 | 1,642 | 2,373 |
| Default goodput, % | 73.3 | 42.2 | 79.5 | 90.6 | 71.0 | 81.3 | 81.5 | 89.0 | 92.2 | 89.7 | 93.9 | 95.3 | 93.2 | 91.2 | 90.6 | 93.4 | 90.7 | 94.4 |
| Static: the loop's first deployed policy, kept | +2.6 | +7.6 | +1.8 | +1.4 | +1.7 | +4.4 | +1.3 | +0.2 | +0.3 | +0.5 | -0.1 | +0.1 | -0.0 | +0.0 | +0.0 | +0.1 | +0.0 | -0.0 |
| Drift loop: check, gate, memory (team re-tunes on a trigger) | +2.6 | +3.6 | +1.6 | +1.3 | +1.5 | +3.1 | +1.4 | +0.0 | +0.2 | +0.4 | -0.1 | +0.1 | +0.0 | +0.1 | +0.1 | +0.0 | +0.0 | +0.0 |
| Re-tuned every week by one agent, from the default, no gate | +9.6 | +10.8 | +2.0 | +1.0 | +1.7 | +3.6 | +1.7 | +0.5 | +0.6 | +0.5 | +0.1 | +0.3 | +0.3 | +0.5 | +0.6 | +0.4 | +0.3 | +0.1 |

#### By week: p99 first-token time against the default's (mean over repeats)

| | W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | W9 | W10 | W11 | W12 | W13 | W14 | W15 | W16 | W17 | W18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static: the loop's first deployed policy, kept | 0.98 | 1.22 | 0.75 | 0.33 | 0.43 | 0.52 | 0.43 | 0.75 | 0.93 | 0.49 | 1.00 | 0.98 | 1.01 | 0.99 | 1.00 | 1.00 | 0.99 | 1.00 |
| Drift loop: check, gate, memory (team re-tunes on a trigger) | 0.98 | 1.00 | 0.74 | 0.33 | 0.70 | 0.65 | 0.32 | 1.00 | 0.98 | 0.65 | 1.00 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |
| Re-tuned every week by one agent, from the default, no gate | 1.32 | 1.35 | 0.66 | 0.50 | 0.98 | 1.04 | 0.74 | 0.80 | 0.93 | 1.01 | 1.00 | 0.98 | 1.00 | 0.98 | 0.99 | 1.00 | 0.99 | 0.99 |

#### What the loop did at the end of each week

"keep": no agent run. "tune: rejected": the team ran and its policy did not pass the gate, so the current policy stayed.

| Repeat | W0 | W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | W9 | W10 | W11 | W12 | W13 | W14 | W15 | W16 | W17 | Agent runs | Accepted | Reused from memory | Fall-backs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---:|---:|---:|---:|
| r1 | tune: rejected | tune: rejected | tune: rejected | tune: accepted | keep | FALL BACK, tune: rejected | reuse | FALL BACK, tune: rejected | tune: rejected | tune: rejected | tune: rejected | keep | keep | keep | keep | keep | keep | tune: rejected | 10 | 1 | 1 | 2 |
| r2 | tune: rejected | tune: accepted | keep | keep | keep | keep | keep | FALL BACK, tune: rejected | tune: rejected | reuse | tune: rejected | FALL BACK | keep | keep | keep | keep | keep | tune: rejected | 6 | 1 | 1 | 2 |
| r3 | tune: accepted | FALL BACK, tune: accepted | keep | keep | keep | keep | keep | FALL BACK, tune: rejected | reuse | keep | keep | keep | keep | keep | keep | keep | keep | tune: rejected | 4 | 2 | 1 | 2 |

#### Every decision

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

Source: `results/online-hourly.md`

### Online serving with an hourly drift check: which settings, and does a one-hour team re-tune help? (simulator)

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

#### Setup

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

#### Table A. Drift check: how often, how many degraded checks, which window (period D, replays only)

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

##### A1. The three rules at an hourly check, three degraded checks, one-hour window

| Rule | Check every | Degraded checks to confirm | Window | Confirmed drifts | With no better library policy (a re-tune is the only move) | Hours from the start of the degraded stretch to confirmation | Confirmed too late (stretch over before a new policy could serve) | Of those, on a 1 to 2 hour load spike | Degraded hours still ahead when a new policy is ready | Share of all degraded hours | Library-switch loop: goodput | Its lead over the starting policy kept | The same loop without the tail condition on the switch | Checks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| design: no lead, regret or tail | 1 h | 3 | 1 h | 3.7 ± 1.2 | 1.0 ± 0.0 | 3 | 2.0 ± 0.0 | 0.0 ± 0.0 | 23.3 ± 32.6 | 37 ± 35% | 77.3 ± 0.7% | -2.9 pp | 78.0 ± 0.5% (-2.3 pp) | 84 |
| no lead or regret | 1 h | 3 | 1 h | 1.7 ± 2.9 | 0.0 ± 0.0 | 3 | 0.7 ± 1.2 | 0.0 ± 0.0 | 12.7 ± 21.9 | 19 ± 34% | 79.2 ± 2.6% | -1.1 pp | 79.7 ± 1.8% (-0.6 pp) | 84 |
| no lead, regret, or goodput under 70% | 1 h | 3 | 1 h | 3.0 ± 3.5 | 0.7 ± 0.6 | 3 | 1.0 ± 1.7 | 0.0 ± 0.0 | 17.7 ± 26.3 | 29 ± 31% | 78.0 ± 2.4% | -2.2 pp | 79.0 ± 1.3% (-1.3 pp) | 84 |
| no lead, regret, or goodput under 80% | 1 h | 3 | 1 h | 3.3 ± 2.3 | 0.7 ± 1.2 | 3 | 1.3 ± 0.6 | 0.0 ± 0.0 | 21.3 ± 30.0 | 34 ± 33% | 77.0 ± 1.2% | -3.2 pp | 78.0 ± 0.5% (-2.3 pp) | 84 |
| no lead, regret, or goodput under 90% | 1 h | 3 | 1 h | 3.3 ± 2.3 | 1.3 ± 0.6 | 3 | 1.3 ± 0.6 | 0.0 ± 0.0 | 22.0 ± 29.4 | 35 ± 32% | 79.1 ± 2.9% | -1.2 pp | 80.0 ± 1.3% (-0.3 pp) | 84 |

##### A2. Grid for the rule "no lead, regret, or goodput under 80%"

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

##### A3. The same grid on period E (not used to choose anything)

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

#### Table B. Team re-tune at a confirmed drift point: lookback and experience (period D, hour 27)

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

#### Table C. Closed loop on period E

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

#### Recommended settings, and what this does not cover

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

#### Files

- Scripts: `scripts/online2/` (`hourly.py`, `detect.py`, `tune_setup.py`, `score_tune.py`, `loop.py`, `table_b.py`, `table_c.py`, `report.py`).
- Hourly scores: `runs/online2/cont/<period>/<policy>/hours.json`. Team runs: `runs/online2/agents/`. Loop logs: `runs/online2/loop/`.
- Rebuild this file: `cd scripts/online2 && ../../aisim/python/aisim/.venv/bin/python report.py`.
