# Offline v3 KV-cache agent runs

User-requested batch: Hybrid T1, T2, T3, **30 candidate submissions each**.
Objective: minimum mean **tune** TTFT using frozen offline v3 calibration.
Scheduling is fixed native FCFS; no GPU jobs are launched by this runner.

## Configuration

- Frozen bundled tune/eval splits and existing load settings, not re-split data.
- Llama-3.2-3B-Instruct architecture, 4096 x 16-token KV blocks (~7 GiB),
  zero CPU cache blocks, batch cap 32, maximum model length 131072.
- Pristine pilot engine plus timing-only v3 changes, under
  `result/a100-offline-v3-engine`; scheduling extensions are excluded.
- Native LRU/LFU/FIFO/LeCaR/UniCache tune comparisons. Best heuristic is chosen
  only on tune and used as the editable starting source.
- Starting-policy parity uses a separate zero-worker-cost calibration so native
  and ported algorithms see identical virtual timings. Actual optimization
  restores the full v3 worker-call charge; it may change closed-loop arrivals.
- Starting reference is submission 0. The 30 subsequent attempts, including
  invalid policies, count toward the budget.

## Coding agent and isolation

Claude Code and Claude credentials are unavailable locally. The run uses the
installed, authenticated **Codex CLI** as a structured proposal agent. Each call
receives the v2 API, current best source, last proposal and aggregate tune
history. It returns complete source and rationale as JSON. The host runs smoke
and simulator checks. This is not an exact reproduction of Miguel's Claude
interactive-tool setup.

The Codex client runs in a separate temporary directory under a Seatbelt file
allowlist. Shell, apps, browser, computer-use, image generation and multi-agent
tools are disabled; child processes are denied. Any observed tool event rejects
the proposal. Only the normal Codex auth file and system/runtime resources are
permitted outside that temporary directory. No credentials are copied into the
repo or sent in model prompts. The authenticated sandbox connectivity test passed.
Policy code executes separately in the existing offline v2 worker sandbox.

No raw trace, eval result, OPT source/map, evaluator directory, or parent
conversation enters the proposal context. Temporary coding contexts are removed
after each call. Tune history supplies continuity across proposals.

## Selection and eval

The controller sets `tune_only=True` on the trusted Evaluator. A regression test
ensures eviction submissions never request eval in this mode. The old default
runner behavior is retained for existing callers.

After all 30 candidates, selection is frozen using tune mean TTFT only and policy
and calibration SHA-256 values are recorded. The selected agent is scored once
on CPU eval. Native LRU and the best heuristic selected on tune are also scored
on eval for comparison. Eval never returns to the coding agent, including the
next trace's fresh optimization context. No policy is chosen using eval.

This does not resolve calibration uncertainty: v3 still has low-load error and
CPU/GPU output-processing differences. Arbitrary policy compute is not fully
priced by the reference RPC charge. Selected policies are candidates for later
GPU transfer, not established GPU improvements.

## Run and artifacts

```bash
.venv-sim312/bin/python scripts/run_offline_kv_agent.py \
  --out result/policy-agent-offline-v3/2026-11-29-all \
  --traces hybrid-t1 hybrid-t2 hybrid-t3 --submissions 30
```

The batch now runs up to three independent trace processes concurrently, with
sequential adaptive proposals inside each trace. Per-trace file locks prevent
duplicate submissions when supervisors join existing workers. NumPy/OpenMP
threads are capped at one per process. This changes experiment orchestration,
not native FCFS request scheduling. The original T1 controller is handed off
only at an unsubmitted-proposal checkpoint; active replays and completed scores
are preserved. See `parallel-handoff.json`, `parallel-t2-t3.log`, and
`parallel-main.log` in the batch folder. A partial trace worker cannot mark the
whole batch complete; all three trace statuses must be complete. Root artifacts include `run-plan.json`, frozen
`calibration.json`, and `run.log`. Each trace writes:

- `status.json`, baseline tune results and `submissions.jsonl`;
- candidate source/rationale and private replay logs under `internal/`;
- selected `policy.py`, `selection.json`, `frozen-selection.json`;
- tune/eval comparison CSVs and plots;
- coding-client usage records, without raw model conversation logs.

`--prepare-only` freezes the plan without executing replays or coding calls.
Completed scores are checkpointed. Incomplete replay directories fail closed
and require inspection before restarting; do not blindly rerun an eval whose
score may already have been produced. The final policy and its calibration
must remain frozen for any later GPU replay.

Parallelism was enabled after observing a 10-core, 32-GiB Mac and a mostly
single-core replay bottleneck. The per-trace budgets remain 30, calibration and
input hashes are unchanged, and eval remains once per selected policy.
