# Experiment 3: an agent that edits the whole engine, against our policy interface (T#3, simulator)

Night of 5 to 6 December 2026. Question: does our small policy interface (one Python file: eviction and queue
order) cost anything against an agent that may rewrite the serving engine itself ("VibeServe-style")? The bar set
beforehand: comparable results with a much smaller edit surface, where "comparable" means the whole-engine mean is
within one SD of our team's on held-out goodput gain and mean latency, with p99 first-token time inside 1.10x LRU's.

## Setup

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

## Result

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

## Verdict against the rule set beforehand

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

## What the whole-engine agents changed (from the diffs and their notes)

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

## Limits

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
