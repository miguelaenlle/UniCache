# Agent optimization of mean QTTFT at the knee loads

Status (2026-11-28): **run, one run per trace.** The agent cuts held-out mean QTTFT by 18.0 % against
LRU on T#1 and matches UniCache (the best heuristic) there, 1.5 % behind it. On T#2 it is 8.8 % below
LRU, short of the 10 % bar, and 3.4 % behind UniCache. On T#3 it is 2.6 % below LRU, a negative
result. It does not beat the best heuristic on any trace's eval half. NONE and OPT come from the load
sweep (`docs/qttft-load-sweep.md`); every other number comes from the three runs. Deviations are
listed under "Deviations from the design".

## Question

Starting from LRU, can a coding agent write an eviction policy that lowers **mean QTTFT** on the
held-out half of each Hybrid trace, at the load where LRU starts to queue? How does it compare with
LRU, the best existing heuristic, and OPT?

QTTFT is the time from a request's arrival to its first token, including queueing.

How we will read the result (eval half, T#1 first):

| Agent's eval mean QTTFT | Reading |
|---|---|
| At least 10 % below LRU | The agent lowers held-out QTTFT |
| Within 5 % of the best heuristic | The agent matches the best heuristic |
| More than 5 % below the best heuristic | The agent beats the best heuristic |
| Within 5 % of LRU, or above it | Negative result |

## Experimental design

### Traces and loads

Each trace runs at one load: the lowest swept load where LRU's mean QTTFT is above 0.5 s on both
halves.

| Trace | Load | LRU mean QTTFT, tune / eval | Requests, tune / eval |
|---|---:|---:|---:|
| T#1 (500 ALFRED sessions) | ×2 | 5.01 s / 1.07 s | 13,428 / 13,621 |
| T#2 (100 ALFRED sessions) | ×2.5 | 1.30 s / 0.52 s | 5,595 / 5,593 |
| T#3 (no ALFRED) | ×3 | 2.91 s / 1.37 s | 3,469 / 3,496 |

T#1 is the main trace: it is the only one where OPT is well below UniCache on both halves. On T#2
and T#3 even OPT is only 14 % and 5.5 % below LRU on eval, so expect small gains there.

### Setup

| Item | Choice |
|---|---|
| Simulator | Llama-3.2-3B-Instruct, 8-token blocks, 66,355 KV blocks, aiconfigurator `a100_sxm` timing (uncalibrated), batch cap 32 |
| Splits | `TaskData/Hybrid/test{1,2,3}/agent-splits/hybrid-t{1,2,3}/{tune,eval}.yaml`, each half replayed from a cold cache |
| Objective | Mean QTTFT on the tune half. Nothing else |
| Selection | The submission with the lowest tune mean QTTFT |
| Eval | Reported once, for the selected submission only |
| Budget | 30 submissions per run. Failed submissions count. Local tests are free |
| Runs | One per trace (three runs) |
| Coding model | `claude:opus` |
| Starting policy | LRU |
| Policy interface | v2 (`policy_agent/v2_api.md`) |

Replays are deterministic: with no calibration file, policy CPU time is not charged to the
simulated clock, so sandbox overhead cannot change a score.

v2 is used because v1 with an LRU start gives the policy only block id, content hash, depth and last
access time. v2 also gives the workload class and prefill/decode state, which is what UniCache uses.

### Agent loop

1. The runner replays the baselines on tune and eval.
2. The runner replays unchanged LRU through the sandbox. It must match built-in LRU exactly, or the
   run stops before the agent starts.
3. The agent reads the workspace, edits `policy.py`, and can run offline tests that use no traces.
4. The agent submits. The runner replays tune and eval, and returns **tune** feedback only.
5. Steps 3–4 repeat until 30 submissions or until the agent stops.
6. The runner selects the best tune submission and reports its eval score.

Each step is shown with real examples in
[How the agent works, step by step](#how-the-agent-works-step-by-step).

### Correctness checks

A submission gets a score only if all of these pass. Otherwise it is marked failed, gets no score,
and still uses an attempt.

| Check | What it catches | Where |
|---|---|---|
| Every request completes once, with the trace's prompt and response lengths | Dropped, repeated or truncated requests | `policy_agent/replay.py`, `runner.py` |
| Hit tokens are counted for exactly the trace's requests, 0 ≤ hit ≤ prompt, and the totals match the simulator summary | Broken or inflated hit accounting | `runner.py` |
| The latency summary covers every request, with none unfinished | A mean QTTFT taken over part of the trace | `runner.py` (added 2026-11-28) |
| Each victim is `{block_id, generation}` with integers, the block is evictable now, and the generation is current | Evicting a block in use, a block not in the cache, or a reused block id | `v2_bridge.py`, `v2_worker.py` |
| Events are delivered in order and acknowledged before each eviction | A policy deciding on stale state | `v2_bridge.py`, `v2_worker.py` |
| The policy runs under Seatbelt: no network, no fork, no file writes, reads only Python and numpy/scipy | Reading traces, eval data or OPT maps | `bridge.py` |
| 30 s per callback batch, 600 CPU-seconds per replay, 1,800 s per replay | Hangs and runaway policies | `bridge.py`, `v2_worker.py`, `runner.py` |

Before the agent starts, the runner also checks:

| Check | What it catches |
|---|---|
| Unchanged LRU through the sandbox matches built-in LRU on both halves: hit tokens, request count, and mean and p90 QTTFT (QTTFT added 2026-11-28) | The editable interface changing the result by itself |
| LRU and UniCache baselines replay without error | Starting an agent run with no reference |

The runner sets the submission number and budget, strips eval fields from all feedback, and selects
by tune score only. The 63 unit tests in `policy_agent/test_*.py` cover the sandbox and the victim
checks; they pass (2026-11-28).

Not checked: policy CPU time is not charged to the simulated clock, so a slow policy is not
penalised beyond the limits above.

### Exposed policies

| Policy | What the agent gets |
|---|---|
| LRU | Full source, as the `policy.py` it edits |
| UniCache, LFU, FIFO, LeCaR, ARC, WA | Nothing: no source, no scores |
| OPT, NONE | Nothing: no source, no scores, no future-use map |

### Agent workspace

| File | Role |
|---|---|
| `policy.py` | The policy; starts as LRU |
| `policy_api.md` | The v2 contract: events, `evict(context)`, limits |
| `prompt.md` | The task prompt below |
| `run_context.json` | Trace name, model, budget, block size, KV blocks, objective, load, batch cap, tune request count |
| `history.jsonl`, `feedback/` | Per submission: status, tune mean and p90 QTTFT, tune hit ratio, attempts left, error text |
| `submit.py`, `smoke_test.py`, `run_local.py`, `tests/` | Submit and offline tests |
| `rationale.md` | The agent's reason for each change |

Not in the workspace: eval scores, trace files, baseline scores, other policies' source, OPT, and
simulator code. Tools are Read, Edit, Write, and Bash limited to the three scripts above. No web.
Submitted policies run offline under Seatbelt, with 30 s per callback batch and 600 CPU-seconds per
replay.

### Prompts

These are the runner's existing prompts, unchanged.

System prompt addition:

```
Improve policy.py to reduce mean time to first token (TTFT, arrival to first token, including queueing) on the tune split.
Read policy_api.md and run_context.json. Use past and current cache information only.
Check your policy with: python smoke_test.py
You may write custom Python tests and run: python run_local.py tests/my_test.py
Local tests are offline, use no traces, and do not consume submission attempts.
Explain each change briefly in rationale.md, then run:
python submit.py --rationale-file rationale.md
Read the feedback and history.jsonl, then iterate. You get 30 attempts;
accepted failures count. Eval results are hidden. Your best tune submission is kept.
Finish early: python submit.py --done --reason "<why you are stopping>"
```

User message:

```
Read policy_api.md, run_context.json and policy.py. Follow the task prompt.
```

### Comparisons

| Reference | Definition |
|---|---|
| LRU | The starting point |
| Best heuristic | Whichever of LRU, LFU, FIFO, LeCaR, ARC, WA and UniCache has the lowest tune mean QTTFT. Its eval score is the reference |
| OPT | Bélády on hit ratio, refined; taken from the load sweep. Shows the remaining headroom |
| NONE | No caching; the floor |

### Command

```bash
./policy-agent run --trace <hybrid-t1|hybrid-t2|hybrid-t3> --load <2|2.5|3> \
  --serving_model llama-3.2-3b-instruct --coding_model claude:opus \
  --policy-interface v2 --start-policy LRU --objective ttft \
  --timing aic --aic-system a100_sxm --gpu-blocks 66355 --block-size 8 --max-num-seqs 32 \
  --compare UniCache,LRU,LFU,FIFO,LeCaR,ARC,WA --require-baselines LRU UniCache \
  --max-submissions 30 --debug
```

Expected time per run: about 30 min of baselines, then 4 to 4.5 min of replay per submission at
built-in speed. The three runs can run side by side.

### Before running

These were the open points before the runs. What happened:

- **v2 had not been run at this size.** All three submission-0 replays finished well inside the
  limits, so neither limit was raised. Wall times for unchanged LRU through the sandbox, tune / eval:
  T#1 410 s / 301 s, T#2 248 s / 150 s, T#3 216 s / 116 s (built-in LRU: 145 / 103, 98 / 59,
  87 / 49 s).
- **Baselines.** The runner's LRU and UniCache match `load-sweep.csv` to its printed precision (six
  significant figures) on both halves of all three traces: mean and p90 QTTFT, hit ratio and request
  count. The comparison is in `result/paper-repro/agent-qttft/baseline-vs-sweep.txt`.
- **Submission-0 parity.** Unchanged LRU through the v2 sandbox equals built-in LRU exactly on hit
  tokens, prompt tokens, requests, and mean and p90 QTTFT, on both halves of all three traces
  (`submission0-parity.txt`). This is the first time the QTTFT part of the check ran for v2.
- **The runner was not committed.** `git rev-parse HEAD` and `git diff policy_agent/` were saved to
  `result/paper-repro/agent-qttft/code-state.txt` before launch instead.

## How the agent works, step by step

This section follows one pass of the loop, with examples from the T#1 run
(`result/policy-agent/2026-11-28/011221-750865-hybrid-t1`). The agent is the Claude Code CLI
(`claude:opus`) started inside the workspace folder. The runner is a separate process outside it
that owns the simulator, the scores and the budget.

```text
        agent (inside the workspace)                 runner (outside the workspace)
        ---------------------------                 ------------------------------
  read prompt, API document, policy.py
  edit policy.py, write rationale.md
  python smoke_test.py / run_local.py   ------->    run the script in an offline sandbox
  python submit.py --rationale-file ... ------->    replay tune (with correctness checks)
                                                    replay eval (kept private)
  read feedback/submission-NNNN.json    <-------    write tune feedback
  decide the next change, repeat
  python submit.py --done --reason ...  ------->    select the best tune submission
```

### 1. The workspace

```text
sandbox/
  prompt.md          the task (also appended to the system prompt)
  policy_api.md      the policy contract: events, evict(), limits
  run_context.json   the run's settings
  policy.py          the policy the agent edits; starts as LRU (260 lines)
  rationale.md       the agent's reason for the current change
  submit.py          submit policy.py, or stop the run
  smoke_test.py      built-in synthetic checks
  run_local.py       run one of the agent's own test scripts
  tests/             the agent's test scripts
  history.jsonl      one line per submission so far
  feedback/          submission-NNNN.json, one per submission
  requests/, local_client.py, bin/, home/, tmp/, local-output/    plumbing for the three scripts
```

`run_context.json` for T#1:

```json
{"trace": "hybrid-t1", "serving_model": "llama-3.2-3b-instruct", "starting_policy": "LRU",
 "policy_interface": "v2", "max_submissions": 30, "block_size": 8, "gpu_blocks": 66355,
 "cpu_blocks": 50000, "objective": "ttft", "timing": "aic", "arrival_scale": 1.0, "load": 2.0,
 "max_num_seqs": 32, "slice_sessions": null,
 "split": "50/50 by simulated session start, whole sessions, cold caches",
 "tune_requests": 13428, "source_session_limit": 6400}
```

The agent's tools are Read, Edit, Write, and Bash for `submit.py`, `smoke_test.py` and
`run_local.py`. Trace files, simulator code, baseline scores, other policies' source, OPT and all
eval results are outside the workspace.

### 2. The policy it edits

`policy.py` defines one class with three methods. Everything in the file is the agent's to change,
and there is no fallback policy behind it.

| Method | Called | Must do |
|---|---|---|
| `Policy(config)` | Once per replay | Set up state. `config` gives the capacity in blocks, block size, model and scheduler limits |
| `on_event(event)` | For every cache and request event, in order | Update the policy's own bookkeeping |
| `evict(context)` | Whenever the cache needs a free block | Return `{"block_id": ..., "generation": ...}` for a block that is evictable now |

The events the policies in this experiment relied on:

| Event | What it tells the policy |
|---|---|
| `eligibility_changed` | A block became evictable, or stopped being evictable; gives its content hash and prefix depth |
| `block_activated` | A cached block was reused by a request |
| `sequence_step` | A request ran a step: `workload_class`, prefill or decode, prompt and output token counts, the blocks it holds, the time |
| `sequence_release` | A request released its blocks |
| `request_admitted` | A request entered the queue, with the prefix hashes it will look up |
| `lookup` | A prefix lookup hit or missed |
| `block_evicted` | The eviction was carried out |
| `cache_reset` | The cache was emptied |

The full list is in `policy_agent/v2_api.md`. Every event carries the simulated time. Nothing about
later turns or requests that have not arrived is ever delivered.

The starting file holds an LRU queue (a heap ordered by last access), the bookkeeping that turns
events into queue updates, and this decision:

```python
def evict(self, context):
    GLOBAL_TIMER.now = context['now']
    block_id, _ = self.algorithm.evict()          # pop the least recently used block
    return {'block_id': block_id, 'generation': self.blocks[block_id]['generation']}
```

It also contains workload-category code from the shared template that LRU does not use (see
Caveats).

Allocation, prefix matching, scheduling and scoring are fixed. The policy only chooses the victim.

### 3. Testing before a submission

Both commands are free and use no traces:

* `python smoke_test.py` runs the built-in synthetic checks of the policy contract.
* `python run_local.py tests/<script>.py` runs a script the agent wrote, in an offline sandbox with
  10 CPU-seconds.

In the T#1 run the agent ran the smoke test 18 times and its own scripts 14 times. One of them,
`tests/sim.py`, is a small synthetic prefix-cache simulator that compares its policy with LRU.

### 4. Submitting

The agent writes its reason into `rationale.md` and runs:

```bash
python submit.py --rationale-file rationale.md
```

`submit.py` puts the source of `policy.py` and the rationale into `requests/<id>.json` and waits
for `feedback/<id>.json`. It sends nothing else, and it cannot set the submission number or the
budget. The runner then:

1. copies the source to its private `internal/submission-NNNN/`;
2. replays the tune half with the policy in the Seatbelt sandbox and applies the correctness checks;
3. replays the eval half and keeps that score private;
4. appends the tune result to `history.jsonl` and writes `feedback/submission-NNNN.json`.

The command returns when both replays are done, roughly 10 to 12 minutes on T#1.

### 5. What comes back

`submit.py` prints a summary (values from submission 1 of the T#1 run):

```text
Submission 1: OK
Tune mean TTFT: 2909.93 ms (p90 6428.30 ms)
Tune hit ratio: 88.89%
Hit tokens: 23,345,360 / 26,264,058
Requests: 13,428
Attempts left: 29
Feedback: feedback/submission-0001.json
```

The feedback file, also appended to `history.jsonl`:

```json
{
  "submission": 1,
  "policy_sha256": "b19242be...",
  "rationale": "v1: Class-aware reuse-probability eviction (replaces LRU). ...",
  "attempts_used": 1,
  "attempts_remaining": 29,
  "tune": {
    "token_weighted_hit_ratio": 0.8889,
    "hit_tokens": 23345360,
    "prompt_tokens": 26264058,
    "requests": 13428,
    "ttft_mean_s": 2.910, "ttft_p90_s": 6.428,
    "itl_mean_s": 0.0133, "itl_p90_s": 0.0204,
    "e2e_mean_s": 3.946, "e2e_p90_s": 8.691
  },
  "status": "ok"
}
```

These ten tune numbers are all the agent learns about the workload's response to its policy. There
is no breakdown by workload class or by request, and no baseline or OPT score to compare with. A
later variant adds both breakdowns: see
[qttft-agent-feedback-experiment.md](qttft-agent-feedback-experiment.md).

If a check fails, `status` is `correctness_failed` or `validity_failed`, there is no `tune` block,
and `error` carries the policy's own traceback lines. The attempt is still used.

### 6. Continuing the loop

The agent reads the feedback and `history.jsonl`, decides the next change, edits `policy.py`,
rewrites `rationale.md`, tests and submits again. The first steps of the T#1 run:

| Submission | Change (from the agent's rationale) | Tune mean QTTFT |
|---:|---|---:|
| 0 | Unchanged LRU, submitted by the runner | 5.007 s |
| 1 | Label blocks by workload class and prefill/decode; evict by learned reuse probability | 2.910 s |
| 2 | Add a reuse-frequency bucket to the class | 2.980 s |
| 3 | Drop the bucket; value blocks by expected hits per second in the cache | 2.911 s |
| 4 | Protect blocks that a queued request is about to look up | 2.725 s |
| 5–16 | One constant or one small addition at a time | 2.687–2.798 s |

The loop ends after 30 submissions or when the agent runs

```bash
python submit.py --done --reason "<why>"
```

In all three runs the agent stopped itself (after 16, 23 and 22 submissions). The runner then
selects the submission with the lowest tune mean QTTFT, the earliest on ties, copies it to the run
folder as `policy.py`, and reports that submission's eval score. The agent never sees it.

## Results

Runs (2026-11-28), in `result/policy-agent/2026-11-28/`: T#1 `011221-750865-hybrid-t1`, T#2
`011212-764512-hybrid-t2`, T#3 `011206-863092-hybrid-t3`. Tables, figures and CSVs are regenerated
from the run artifacts by

```bash
.venv-sim312/bin/python scripts/paper_repro/agent_qttft_report.py \
  result/policy-agent/2026-11-28/011221-750865-hybrid-t1 \
  result/policy-agent/2026-11-28/011212-764512-hybrid-t2 \
  result/policy-agent/2026-11-28/011206-863092-hybrid-t3
```

which writes `results.csv`, `summary.csv`, `submissions.csv`, `hit-ratio-vs-qttft.csv` and
`figures/` in `result/paper-repro/agent-qttft/`. It also re-derives the selection from
`submissions.jsonl` and stops if `selection.json` disagrees.

### Mean QTTFT (s)

| Trace, load | Split | NONE | LRU | UniCache | LFU | FIFO | LeCaR | ARC | WA | Agent | OPT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T#1, ×2 | Tune | 12.12 | 5.01 | 2.77 | 7.94 | 6.41 | 5.31 | 5.05 | 8.85 | 2.69 | 2.06 |
| T#1, ×2 | Eval | 9.23 | 1.07 | 0.87 | 5.57 | 2.62 | 1.85 | 1.07 | 6.47 | 0.88 | 0.69 |
| T#2, ×2.5 | Tune | 8.14 | 1.30 | 1.21 | 2.91 | 1.57 | 1.94 | 1.30 | 1.53 | 1.23 | 1.16 |
| T#2, ×2.5 | Eval | 4.58 | 0.52 | 0.46 | 0.81 | 0.62 | 0.75 | 0.52 | 0.60 | 0.48 | 0.45 |
| T#3, ×3 | Tune | 8.96 | 2.91 | 2.13 | 3.03 | 3.06 | 2.93 | 2.90 | 3.00 | 2.17 | 2.02 |
| T#3, ×3 | Eval | 2.79 | 1.37 | 1.30 | 1.37 | 1.40 | 1.35 | 1.37 | 1.38 | 1.34 | 1.30 |

On tune, the agent is 46.3 % (T#1), 5.6 % (T#2) and 25.4 % (T#3) below LRU. Against UniCache on
tune it is −2.9 %, +1.8 % and +1.9 %.

The same numbers as a chart (NONE left out). The second number next to each bar is the policy's
token-weighted hit ratio.

![Mean QTTFT by policy](../result/paper-repro/agent-qttft/figures/qttft-by-policy.png)

### Agent against the references (eval)

| Trace, load | Best heuristic | Agent's selected submission | Agent vs LRU | Agent vs best heuristic | UniCache vs LRU | OPT vs LRU |
|---|---|---:|---:|---:|---:|---:|
| T#1, ×2 | UniCache | 9 | −18.0 % | +1.5 % | −19.2 % | −36.1 % |
| T#2, ×2.5 | UniCache | 20 | −8.8 % | +3.4 % | −11.8 % | −14.0 % |
| T#3, ×3 | UniCache | 19 | −2.6 % | +2.8 % | −5.3 % | −5.5 % |

UniCache has the lowest tune mean QTTFT of the seven heuristics on all three traces.

### p99 QTTFT (s) and hit ratio (%)

| Trace, load | Split | p99: LRU | p99: UniCache | p99: Agent | p99: OPT | Hit: LRU | Hit: UniCache | Hit: Agent | Hit: OPT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T#1, ×2 | Tune | 16.87 | 11.86 | 11.81 | 11.12 | 81.4 | 89.2 | 89.5 | 91.9 |
| T#1, ×2 | Eval | 4.58 | 4.15 | 4.20 | 3.83 | 88.4 | 89.9 | 90.0 | 92.6 |
| T#2, ×2.5 | Tune | 9.31 | 8.89 | 8.95 | 8.71 | 79.2 | 81.9 | 80.9 | 85.4 |
| T#2, ×2.5 | Eval | 2.83 | 2.61 | 2.66 | 2.61 | 78.3 | 81.9 | 80.5 | 84.8 |
| T#3, ×3 | Tune | 10.48 | 10.07 | 10.10 | 10.07 | 41.5 | 52.3 | 52.7 | 58.2 |
| T#3, ×3 | Eval | 6.57 | 6.42 | 6.54 | 6.42 | 42.7 | 55.2 | 53.3 | 58.0 |

No selected policy comes near OPT: its hit ratio is 2.5–5.6 pp below OPT's and its mean QTTFT is
3–30 % above OPT's on every half, so nothing triggered the suspected-bug check.

### Does a higher hit ratio mean a lower QTTFT?

Mostly, but not strictly. Each panel plots the nine policies of one half (NONE left out).

![Mean QTTFT against hit ratio](../result/paper-repro/agent-qttft/figures/hit-ratio-vs-qttft.png)

| Rank correlation of hit ratio with mean QTTFT (Spearman ρ) | T#1 | T#2 | T#3 |
|---|---:|---:|---:|
| 9 policies, tune | −0.93 | −1.00 | −0.95 |
| 9 policies, eval | −0.97 | −1.00 | −0.75 |
| Agent's submissions, tune (17 / 24 / 23 points) | −0.87 | −0.75 | −0.99 |

ρ = −1 means the policy with more hits always has the lower QTTFT. That holds exactly on T#2.
Large hit-ratio gaps predict the order on every half: UniCache, the agent and OPT have the most
hits and the lowest QTTFT everywhere. The exceptions:

* **T#1, WA against LFU.** WA has far more hits (71.8 % against 46.8 % on tune, 67.5 % against
  49.9 % on eval) but a higher mean QTTFT (8.85 s against 7.94 s, 6.47 s against 5.57 s).
* **Gaps under about 1 pp do not predict the order.** On T#1 eval and on T#3 tune the agent has
  slightly more hits than UniCache (90.0 % against 89.9 %, 52.7 % against 52.3 %) and a slightly
  higher QTTFT (0.880 s against 0.868 s, 2.17 s against 2.13 s). On T#1 tune LeCaR matches LRU's
  hit ratio (81.5 % against 81.4 %) but is 0.3 s slower.
* **T#3 eval is flat.** OPT has 2.8 pp more hits than UniCache for 0.2 % less QTTFT, and the six
  plain heuristics sit within 39.9–42.8 % and 1.35–1.40 s in no clear order.

The agent's own submissions show the same pattern on tune: more hits usually meant a lower QTTFT,
most loosely on T#2 (ρ = −0.75). The eval scores of unselected submissions are left out of this
check. A likely reason for the exceptions, not tested here: the hit ratio counts tokens, while
mean QTTFT is an average over requests that includes queueing, so which requests miss and when
matters as well as how many tokens miss.

### Tune mean QTTFT by submission

Submission 0 is unchanged LRU. The star is the submission selected by tune score. No submission
failed in any run.

![T#1](../result/paper-repro/agent-qttft/figures/hybrid-t1-tune-by-submission.png)
![T#2](../result/paper-repro/agent-qttft/figures/hybrid-t2-tune-by-submission.png)
![T#3](../result/paper-repro/agent-qttft/figures/hybrid-t3-tune-by-submission.png)

### What each run did

All three selected policies use the hints left in the LRU template. They read `workload_class`
and sort it with the template's `_category` prefixes (ShareGPT multi-turn, `alfred_`), and they mark
prompt and decode blocks with the template's `is_decode` logic or from `prompt_tokens_len`. All
three also protect the cached prefixes of requests that are admitted but not yet prefilled, using
`request_admitted.prefix_hashes`. That is current queue state, not future information.

**T#1, ×2.** Selected: submission 9 of 16. None failed. The agent stopped itself and said that "the
last 7 variants were neutral or worse". The policy keeps one LRU queue per class: the template's
categories (text, agentic, random, single) crossed with prompt and decode. It learns each class's
reuse-gap histogram online, from hits and from misses on recently evicted hashes. At each eviction
it compares the oldest block of each class and evicts the one with the fewest expected reuses per
second of cache residency. That rate is taken over a look-ahead of 0.25× the typical LRU age.
Blocks that admitted, waiting requests still need are skipped, up to 80 % of capacity. The big gain
came early. Submission 1 (class-aware reuse probability) took tune from 5.01 s to 2.91 s, and the
queued-request protection in submission 4 took it to 2.73 s. Submissions 5–16 tried smaller
changes: the look-ahead length, finer classes, depth buckets, decaying statistics and orphan-first
eviction. The selected submission 9 differs from submission 4 in behaviour only by a shorter
look-ahead (0.25× instead of 1×) and a higher protection cap (80 % instead of 30 %; the higher cap
alone changed nothing), which took tune from 2.73 s to 2.69 s. Reading: the agent **lowers held-out QTTFT** (−18.0 % against LRU) and **matches the
best heuristic** (+1.5 % against UniCache). It beats UniCache on tune by 2.9 %, but not on eval.

**T#2, ×2.5.** Selected: submission 20 of 23. None failed. Submission 23 scored exactly the same
tune mean, and the earlier one is kept. The agent stopped itself, saying the remaining changes were
noise. The policy is a class-aware LRU on 1 s access-time bins, with the deepest block first within
a bin. Each block's age is shifted by its group (raw `workload_class`, prompt or decode, hit before
or not). Outputs of single-turn requests go first. So do prompt tails of single-turn requests that
almost never get reused, a rate the policy learns online. Single-turn blocks that were hit before
are kept longer, more so the more hits they had. Multi-turn blocks are aged slightly faster
(+0.25× the eviction age), and prefixes of waiting requests are held back. A learned hit-density
version (submissions 2–5) had more hits than submission 1's class-aware LRU but a worse mean QTTFT,
so the agent went back to offset LRU.
Reading: −8.8 % against LRU on eval. That is short of the 10 % bar, so it does **not** count as
lowering held-out QTTFT. It is within 5 % of UniCache (+3.4 %), and on tune it is 1.8 % behind
UniCache.

**T#3, ×3.** Selected: submission 19 of 22. None failed. The agent stopped itself, saying further
tuning "risks overfitting the tune split". The policy splits blocks into buckets by class
(the template prefixes, plus one class per single-turn dataset name), by how often the content has
been reused (0 to 8+), and by prompt or decode. Each bucket keeps its own LRU order. Per bucket and
idle age, the policy learns online how likely a block is to be reused within the next 0.3× eviction
age, shrunk toward the pooled estimate. These values are forced to be at least as high for prefix
ancestors as for their descendants. It evicts the bucket head with the lowest value and holds back
prefixes of waiting requests. Tune fell from 2.91 s to 2.17 s, which is 25.4 % below LRU and 1.9 %
behind UniCache. On eval it is only 2.6 % below LRU. Reading: **negative result** (within 5 % of
LRU). On this half, UniCache and OPT are themselves only 5.3 % and 5.5 % below LRU, so this half
cannot show the 10 % gain.

All three agents stopped early, citing noise. With no calibration file the replays are
deterministic, so the spread between neighbouring parameter values is a real response of the
queue to small changes in eviction order, not measurement noise.

### Checks after the runs

| Check | Result |
|---|---|
| Selection recomputed from `submissions.jsonl` (lowest tune mean among `ok` rows, earliest on ties) | Agrees with `selection.json` on all three. Exact ties: T#1 submissions 9 and 14, T#2 20 and 23. The top-level `policy.py` equals the selected submission's file |
| No eval in the agent's workspace | No `eval` or `eval_error` key in `sandbox/history.jsonl` or `sandbox/feedback/*.json`. No traces, split files, OPT maps, baseline scores or latency files in `sandbox/` |
| Agent tool calls (`claude.log`) | Every Read, Write and Edit stayed inside `sandbox/`. Bash calls that reached outside it (`ls ../`, `cat ../*.md`) were denied, as were Bash writes such as `cp` and `sed -i`. See deviation 4 |
| Suspected bug: hit ratio > OPT + 1 pp, or mean QTTFT > 5 % below OPT | Not triggered on any half |
| Failed submissions (`correctness_failed`, `validity_failed`) | 0 of 16 (T#1), 0 of 23 (T#2), 0 of 22 (T#3). No eval replay errors |
| Stop reason | All three agents finished early with `submit.py --done` (16, 23 and 22 of 30 attempts) |

### Deviations from the design

1. **`--normal-cli-auth`** was added to the command for the Claude CLI login. No credentials were
   written to files.
2. **The runner was not committed when the runs started.** `policy_agent/runner.py` had the
   uncommitted `--load`, `--max-num-seqs` and latency-coverage changes. The commit hash and the full
   diff of `policy_agent/` were saved in `result/paper-repro/agent-qttft/code-state.txt` before
   launch. The same changes were committed afterwards, together with this document.
3. **All three runs started together,** a few seconds apart, with T#3 first, rather than T#3 alone
   first. Three concurrent replays used about 1–2 GB each. No limit was raised, and nothing in
   `policy_agent/` or `vllm/` was changed.
4. **Bash was not limited to the three scripts.** Claude Code also auto-allowed read-only commands
   (`cat`, `ls`, `grep`, `git log`) inside the workspace. The agents used these to read workspace
   files, which the Read tool allows anyway. Commands that reached the parent folder, which holds
   the baseline scores, were denied. One `git log`/`git status` on the workspace ran and printed
   nothing, because `result/` is gitignored.

## Caveats

- **One agent run per trace.** The result describes that run, not the agent in general.
- **Uncalibrated timing.** The seconds and the loads are simulator values, not GPU predictions.
- **Tune is more congested than eval at the same load** (T#1: LRU 5.0 s against 1.07 s).
- **OPT maximises hit ratio, not QTTFT.** It shows headroom; it is not a proven bound.
