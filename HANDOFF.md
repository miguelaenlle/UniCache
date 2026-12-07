# Handoff: kv-sim2real, state on Sunday 6 December 2026, 05:30

Project: coding agents that write prefix-cache (KV) eviction and request-scheduling policies for an LLM server
(CS 498). This folder is the git worktree `kv-sim2real/` on branch `experiment/aisim-kv-sim2real` of
`miguelaenlle/UniCache` (a public fork). Experiments end Monday 7 December; the presentation is Wednesday
9 December. All paths below are relative to this folder unless they start with `../`.

## 1. Where things stand

- **Nothing is running** on the laptop or on DeltaAI. The overnight queue of 5 to 6 December is finished.
- **Nothing from the last two days is committed.** The last commit is `123153f`. `git status` shows 12 modified
  and 236 untracked files (most untracked files are agent policies in `kvpolicy/policies/`).
- **`runs/` and the third-party traces are not in git** (see `.gitignore`). They exist only on this laptop. The
  tables in `results/` are kept in git and can be rebuilt only where `runs/` exists.
- **`README.md` is stale** (its status block is from 3 December). Use this file and the documents in section 2.
- **Usage:** 76% of the weekly all-models limit, 17% of Fable (resets Tuesday 8 December, 06:00 CST).

## 2. Read these first

| File | What it is |
|---|---|
| [results/night-2026-12-06.md](results/night-2026-12-06.md) | Last night's results: an answers table, a section per experiment, then every table in full |
| [results/presentation-data.md](results/presentation-data.md) | Every current result of the project in one file (15 parts). Part 15 is last night. Its section 0 lists setup, claims and weak spots |
| [results/overnight-2026-12-04.md](results/overnight-2026-12-04.md) | Running log, sections 1 to 47: interpretation, provenance, caveats. Section 47 is last night |
| [runs/status/now.md](runs/status/now.md) | Short current-state note with the rebuild command of each table |
| [../CLAUDE.md](../CLAUDE.md) | Project instructions: goal, hypotheses, layout of the parent folder, conventions |
| [../docs/kv-sim2real-plan.md](../docs/kv-sim2real-plan.md) | Plan for this branch (stages 1 to 3) |
| [../docs/results-and-wrapup-plan.md](../docs/results-and-wrapup-plan.md) | Plan for the final week's results and wrap-up |
| [../docs/mid-semester-report.pdf](../docs/mid-semester-report.pdf) | The canonical earlier writeup (text extract: `../docs/mid-semester-report.txt`) |

## 3. Last night's experiments: table, script, runs

Run every script from `scripts/` with `PY=../aisim/python/aisim/.venv/bin/python`. Replays are cached, so
rebuilding a table is fast unless noted.

| Experiment | Result table | Built by | Agent runs | Launched by |
|---|---|---|---|---|
| Which lever matters (eviction, scheduling, both) | [results/levers.md](results/levers.md) | `$PY arms_table.py --jobs 3 && $PY lever_table.py` | `runs/arms/<trace>-{kv,sched,both}-latency_guard-r<k>` | [scripts/night/launch_queue_order.sh](scripts/night/launch_queue_order.sh), [scripts/night/launch_evict.sh](scripts/night/launch_evict.sh) |
| Every agent cell (arm x score) | [results/arms.md](results/arms.md) | `$PY arms_table.py --jobs 3` | `runs/arms/` | [scripts/make_arm_runs.sh](scripts/make_arm_runs.sh), [scripts/night/make_runs.sh](scripts/night/make_runs.sh), [scripts/night/make_sched_runs.sh](scripts/night/make_sched_runs.sh) |
| What the joint agents used (knock-outs) | [results/knockout.md](results/knockout.md) | `$PY knockout.py` | replays in `runs/knockout/` | no agent runs |
| Team against single agent, nine traces | [results/multi-agent.md](results/multi-agent.md) | `$PY glia_table.py` | `runs/glia/<trace>-both-latency_guard-glia[-nosup,-noabl]-r<k>` | [scripts/night/launch_teams.sh](scripts/night/launch_teams.sh), [scripts/make_glia_runs.sh](scripts/make_glia_runs.sh) |
| Team with a raw goodput score (2A), team tuned in the untuned simulator (2B) | [results/team-variants.md](results/team-variants.md) | `$PY team_variants_table.py` | `runs/glia/t3-both-goodput-glia-r<k>`, `runs/glia/t2-both-latency_guard-glia-untuned-r<k>` | [scripts/night/launch_teams.sh](scripts/night/launch_teams.sh) |
| Clairvoyant joint reference | [results/joint-oracle.md](results/joint-oracle.md) | `$PY joint_oracle.py` | replays in `runs/baselines-eval/<trace>-x<load>-joint-oracle-p<k>` | no agent runs |
| Policies on the GPU against the simulator | [results/sched-transfer.md](results/sched-transfer.md) | `$PY sched_transfer.py --jobs 3727761 3727828 3728375 3728517 3728861 3728965 3729230 3734262 3734420 3735249 3735490 3735726` | `runs/gpu/replay-<job>-<n>` | section 6 below |
| Agent that edits the whole engine (T#3) | [results/whole-engine.md](results/whole-engine.md), [results/whole-engine-table.md](results/whole-engine-table.md) | [agent/engine/engine_table.py](agent/engine/engine_table.py) | `runs/engine/t3-engine-r{1,2,3}` (diffs in `submissions/NNN/engine.diff`) | [agent/engine/launch_t3.sh](agent/engine/launch_t3.sh); notes in [runs/status/engine.md](runs/status/engine.md) |
| Weekly drift loop with gate and memory (Chutes) | [results/online-drift.md](results/online-drift.md) | `$PY online_drift_table.py --speedup 8.0 --jobs 4` (replays whole weeks, slow the first time) | `runs/online-agents/chw-drift-w<k>-r<rep>`; decisions in `runs/online-drift/r<rep>/log.jsonl` | [scripts/night/launch_drift.sh](scripts/night/launch_drift.sh), loop in [scripts/online_drift.py](scripts/online_drift.py) |
| Hourly drift study (tables A, B, C) | [results/online-hourly.md](results/online-hourly.md) | `cd scripts/online2 && ../../aisim/python/aisim/.venv/bin/python report.py` | `runs/online2/agents/` (15 team runs), loops in `runs/online2/loop/`, hourly scores in `runs/online2/cont/` | [scripts/online2/lane.sh](scripts/online2/lane.sh), [scripts/online2/c_lane.sh](scripts/online2/c_lane.sh); notes in [runs/status/online2.md](runs/status/online2.md) |
| The night's document | [results/night-2026-12-06.md](results/night-2026-12-06.md) | `$PY build_night_report.py` (summary source: [results/night-2026-12-06.head.md](results/night-2026-12-06.head.md), written by hand) | | |
| Presentation data | [results/presentation-data.md](results/presentation-data.md) | `$PY build_presentation_data.py` | | |

## 4. Earlier results still in use

| Topic | Table | Script |
|---|---|---|
| Headline simulator tables (agents against baselines, nine traces) | [results/summary-tables.md](results/summary-tables.md) | [scripts/summary_table.py](scripts/summary_table.py) |
| Hand-written baselines on the agent's interface | [results/baselines.md](results/baselines.md) | [scripts/baselines_table.py](scripts/baselines_table.py) |
| Policies that hold requests back | [results/hold-back.md](results/hold-back.md) | [scripts/cross_apply.py](scripts/cross_apply.py) |
| GPU against simulator, eviction policies (3 to 4 December) | [results/transfer-summary.md](results/transfer-summary.md) | [scripts/transfer_summary.py](scripts/transfer_summary.py) |
| Online serving, weekly single-agent re-tunes (Chutes, FreeInference) | [results/online-chutes.md](results/online-chutes.md), [results/online.md](results/online.md) | [scripts/online_weeks_table.py](scripts/online_weeks_table.py), [scripts/online_table.py](scripts/online_table.py) |
| Who pays for the gain on the GPU; session-level times | [results/reward-check.md](results/reward-check.md), [results/sessions.md](results/sessions.md) | [scripts/reward_check.py](scripts/reward_check.py), [scripts/session_table.py](scripts/session_table.py) |
| Checks and negative results | [results/age-cap.md](results/age-cap.md), [results/label-noise.md](results/label-noise.md), [results/sched-sweep.md](results/sched-sweep.md), [results/gain-sweep.md](results/gain-sweep.md) | `scripts/age_cap.py`, `label_noise.py`, `sched_sweep.py`, `gain_sweep_table.py` |
| Simulator fidelity: timing fit, predicted against measured | [results/stage2.md](results/stage2.md), [results/tuning-progression.md](results/tuning-progression.md), [results/timing-check.md](results/timing-check.md), [results/stage3.md](results/stage3.md) | [scripts/fit_timing.sh](scripts/fit_timing.sh), [scripts/timing_check.py](scripts/timing_check.py), [scripts/stage3_table.py](scripts/stage3_table.py) |

Superseded and not to be quoted: `results/summary-2026-12-04.md`, `results/agent-runs.md`, `results/stage1.md`,
`results/stage3-before-reject-fix.md`, `results/policy-table*.md`.

## 5. The system

| Part | Files |
|---|---|
| Simulator build | [setup.sh](setup.sh) clones AISim v0.14.0 and applies [aisim-kv-evict-hook.patch](aisim-kv-evict-hook.patch) into `aisim/`; `aisim-sched/` is a second build with [aisim-sched-hook.patch](aisim-sched-hook.patch) (queue-order hook). Neither build folder is in git |
| Timing model | [models/gh200-qwen3-32b-fp8-v4.json](models/gh200-qwen3-32b-fp8-v4.json), fitted to one GH200. "Untuned" means running without `--timing-model` |
| Policy interfaces | Eviction: [kvpolicy/api.py](kvpolicy/api.py), bridge [kvpolicy/entry.py](kvpolicy/entry.py). Queue order: [kvpolicy/sched_api.py](kvpolicy/sched_api.py), bridge [kvpolicy/sched_entry.py](kvpolicy/sched_entry.py) |
| Policies | `kvpolicy/policies/` (baselines `lru`, `fifo`, `lfu`, `lecar`, `opt`, ... and every selected agent policy as `agent_<trace>_<arm>_<score>[_glia]_r<k>.py`); scheduling-only policies in `kvpolicy/sched/` |
| One replay | [scripts/run_replay.py](scripts/run_replay.py) (trace x policy x cache size x load, writes `summary.json`) |
| Loads and held-out windows per trace | `MAIN` in [scripts/summary_table.py](scripts/summary_table.py), `EVAL` in [scripts/arms_table.py](scripts/arms_table.py) |
| Single-agent harness | [agent/make_run.py](agent/make_run.py) (workspace and private files), [agent/submit.py](agent/submit.py) (one submission), [agent/finalize.py](agent/finalize.py) (held-out score), [agent/run_agent.sh](agent/run_agent.sh), [agent/run_one.sh](agent/run_one.sh), [agent/run_queue.sh](agent/run_queue.sh), [agent/policy_check.py](agent/policy_check.py) |
| Team harness (researcher, supervisor, ablator) | [agent/run_glia.sh](agent/run_glia.sh), [agent/run_one_glia.sh](agent/run_one_glia.sh), [agent/run_queue_glia.sh](agent/run_queue_glia.sh), [agent/glia_pick.py](agent/glia_pick.py) |
| Whole-engine harness | [agent/engine/](agent/engine/): `make_engine_run.py`, `engine_submit.py`, `finalize_engine.py`, `run_engine_agent.sh`, `pricer-audit.patch` (the audit of every replay) |
| A run folder | `<run>/ws/` (what the agent sees: `TASK.md`, `policy.py`, `reports/`, `NOTES.md`, team `EXPLAIN.md`), `<run>/private/` (traces, never shown), `<run>/submissions/NNN/{policy.py,report.json}`, `<run>/result.json` (selected submission and held-out score) |

## 6. GPU (DeltaAI)

| Item | Where |
|---|---|
| Run a command on the login node | [scripts/delta/dssh](scripts/delta/dssh) `'<cmd>'`. It uses an SSH connection that the user opens by hand (password and Duo); no credential is stored |
| Work folder on the cluster | `/work/hdd/bcjw/maenlle2/kvsim` (called `$K`) |
| Queue driver | [gpu/driver.sh](gpu/driver.sh) on the login node reads `$K/queue.txt` one line at a time. It is still running with every line done and no job queued; `touch $K/STOP` ends it |
| Job script | [gpu/replay_multi.sbatch](gpu/replay_multi.sbatch) `SPEEDUP BLOCKS TRACE:POLICY[:joint] ...` (first entry is the LRU reference) |
| vLLM hooks | [gpu/kv_hook2.py](gpu/kv_hook2.py) (eviction), [gpu/sched_hook.py](gpu/sched_hook.py) (queue order); client [gpu/replay_client.py](gpu/replay_client.py) |
| Fetch a finished job | [scripts/delta/fetch_job.sh](scripts/delta/fetch_job.sh) `'<queue line fragment>'` waits and copies to `runs/gpu/replay-<job>-<n>` |
| Before queueing a policy | Copy its file to `$K/kvpolicy/policies/` on the cluster |
| Known cluster facts | vLLM hangs without `VLLM_HOST_IP=127.0.0.1`. Last night: 5 jobs, 4.2 GPU-hours |

## 7. Traces

| Files | What |
|---|---|
| `traces/unicache-t{1,2,3,7}.{train,heldout}*.jsonl` | UniCache mixes in Mooncake format (in git); `.w240` and `.w420` are the windows the agents use |
| `traces/fi.*`, `ch.*`, `bc.*`, `bt.*`, `mt.*` | FreeInference, Chutes, Bailian coder, Bailian thinking, Mooncake toolagent. Not in git: rebuild with [scripts/convert_prefixcache.py](scripts/convert_prefixcache.py), [scripts/convert_text_window.py](scripts/convert_text_window.py), [scripts/convert_public_trace.py](scripts/convert_public_trace.py) |
| `traces/online/` (`ch-all.jsonl`, `chw-w<k>`, `chw-t<k>[-tune,-gate]`) | Whole Chutes trace in 19 weekly windows and each week's tune and gate slices; built by [scripts/make_online_windows.py](scripts/make_online_windows.py) and `split()` in [scripts/online_drift.py](scripts/online_drift.py). `traces/chw-t<k>-gate.jsonl` are symlinks into it |
| `traces/online2/` (`ch-D.jsonl`, `ch-E.jsonl`, `D-h*`, `E-h*`) | Periods D and E of the hourly study and their hour windows; built by [scripts/online2/make_periods.py](scripts/online2/make_periods.py) |
| `traces/raw/` | Downloaded sources (Bailian, Mooncake). Not in git |

## 8. Open items

- **Commit.** All work since `123153f` is uncommitted. The fork is public, so check that no trace derived from a
  third-party dataset and no credential is staged. Commit or push only when Miguel asks.
- **Not run, for usage budget:** scheduling only at n = 6 on the production traces; the tail-auditor side test;
  the hourly closed loop without experience notes.
- **Known bug, not fixed:** in [scripts/online2/loop.py](scripts/online2/loop.py) and
  [scripts/online2/lib.py](scripts/online2/lib.py) the second re-tune of a closed loop never starts (the loop
  passes the newly accepted policy's name to the setup script, which does not know it). Table C of the hourly
  study therefore has one team re-tune per repeat.
- **Two changes the drift results point at, not tried:** re-tune toward goodput with the tail limit set against
  the deployed policy; gate on more than one hour (or relax the 1.10x p99 gate under overload, where it rejected
  candidates with +14 to +53 pp of goodput).
- **Not verified in the whole-engine study:** a cache-capacity check; the diffs were not read line by line.
- **Slides.** Existing slide files and figures are in `../docs/` (`*.pptx`, `../docs/presentation-figures/`,
  `../docs/deck-with-citations/`). None has last night's numbers yet.
- **Aborted runs kept on disk, in no table:** `runs/online-agents/aborted-0034-chw-drift-w0-r{1,2,3}`.

## 9. Rules that apply to anyone continuing

- Keep held-out traces, held-out scores and the OPT oracle out of agent workspaces. Scan transcripts for reads
  outside the workspace; restricted CLI agents can still run read-only shell commands.
- Start agent runs only from the Terminal panel or tmux (`tmux -L night`); the CLI is not logged in from a
  sandboxed shell. Never kill a tmux session that has runs under it. Do not edit `agent/*` while runs are in flight.
- A finished queue session can stay open because watchdog `sleep` subshells hold its pipe. Check that no run
  process is left, then close it.
- Keep long replays to about 3 at a time on this 48 GB laptop.
- Stop starting agent runs at 85% of the weekly all-models limit.
- Do not use or copy SysPilot code. Do not synthesize or combine traces.
- Never put credentials in repo files. The user types the DeltaAI password and Duo himself.
- Report gains against LRU with n, mean ± sample SD, and the lead over the best baseline; state the result format
  before running an experiment.
- Standing preferences are also saved as memory files in
  `~/.claude/projects/-Users-miguel-Documents-Agentic-KV-Eviction/memory/` (index: `MEMORY.md`).
