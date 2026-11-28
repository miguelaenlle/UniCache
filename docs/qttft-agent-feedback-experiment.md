# Does more tune feedback help the agent?

Status (2026-11-28): A2, D1 and D2 started at 10:45, results pending. Follow-up to
[qttft-agent-experiment.md](qttft-agent-experiment.md).

## Question

On T#1 at ×2, the agent matched UniCache but did not beat it. It saw ten aggregate numbers per
submission and no view of the workload. Does the same agent reach a lower mean QTTFT when its tune
feedback is also broken down by workload class and by request?

## Experimental design

One thing changes between the two arms: the tune feedback returned after each submission.

| | Aggregate (original) | Detailed (new) |
|---|---|---|
| Runner flag | `--feedback aggregate` (the default) | `--feedback detailed` |
| Feedback JSON | Hit ratio, hit and prompt tokens, requests; mean and p90 of TTFT, ITL, E2E | The same, plus `tune_by_class` |
| Per-request file | None | `feedback/submission-NNNN-requests.csv` |
| Prompt | Original | Original plus seven lines that describe the new data |

Everything else is the T#1 setup of the first experiment: Hybrid T#1 at ×2, A100-3B (66,355 blocks,
batch cap 32, uncalibrated `aic` timing), v2 interface, start from LRU, `claude:opus`, 30
submissions, objective mean QTTFT, selection by tune score, eval scored once and never shown.

### What the detailed arm sees

`tune_by_class` has one entry per workload class (ALFRED, MASH-QA, CodeParrot, APPS, ShareGPT):
requests, share of prompt tokens, prompt / hit / miss tokens, hit ratio and mean TTFT, each also
split into first turns and follow-up turns. A class is the leading letters of the
`workload_class` string the policy already receives, so the policy can act on it.

The CSV has one row per tune request:
`class, session, turn, arrival_s, prompt_tokens, hit_tokens, output_tokens, ttft_s, e2e_s`.
The agent can analyse it with its own scripts through `run_local.py` (offline sandbox, 10 s CPU).

The added prompt text:

```text
Detailed tune feedback: each feedback JSON has tune_by_class (per workload class, and
first turn vs follow-up turn: requests, prompt, hit and miss tokens, mean TTFT), and
feedback/submission-NNNN-requests.csv has one row per tune request (class, session, turn,
arrival_s, prompt_tokens, hit_tokens, output_tokens, ttft_s, e2e_s). A class is the leading
letters of the workload_class your policy sees. Session numbers are anonymous. You may analyse
these files with scripts run through run_local.py. The policy itself must not embed per-request
or per-session data from them.
```

### Guards

Request-level tune data makes it possible to memorise the tune trace, so:

* **Tune only.** The detail is built from the tune replay. Nothing from eval reaches the workspace.
* **Anonymous sessions.** Session keys are replaced by numbers in a salted order that changes per
  run, so rows cannot be joined to the request ids a policy sees at run time.
* **No run-time access.** The policy worker cannot read the workspace during a replay.
* **Consistency check.** The per-class totals must add up to the tune score, or the submission
  fails.
* **Audit afterwards.** The selected policies are read for embedded trace data, and a large
  tune-to-eval gap is treated as a sign of memorising.

A policy could still match first-turn arrival times to the CSV. The prompt forbids embedding such
data, the audit looks for it, and it would not carry over to the eval half.

### Runs

Agent runs differ from one another even with the same inputs, so each arm gets two runs.

| Run | Arm | Run folder (`result/policy-agent/2026-11-28/`) |
|---|---|---|
| A1 | Aggregate | `011221-750865-hybrid-t1` (the first experiment's T#1 run) |
| A2 | Aggregate | `104548-105503-hybrid-t1` |
| D1 | Detailed | `104538-058129-hybrid-t1` |
| D2 | Detailed | `104543-162188-hybrid-t1` |

A1 ran before the flag existed. The default mode builds the same workspace now: prompt, API
document, run context and starting policy are byte-identical to A1's.

### Reading the result

Set before the runs:

* **Detailed feedback helps** if both detailed runs have a lower eval mean QTTFT than both
  aggregate runs.
* **No conclusion** if the two arms overlap. Two runs per arm cannot separate a small effect from
  run-to-run variation.
* Reported separately: whether a detailed run beats UniCache on eval (0.868 s).

### Reverting

The original configuration is commit `33c5adc`, tagged `qttft-agent-aggregate-feedback`. The new
mode is opt-in, so leaving out `--feedback detailed` gives the original behaviour.

## Results

Mean QTTFT in seconds. LRU 5.007 / 1.074, UniCache 2.766 / 0.868, OPT 2.062 / 0.686 (tune / eval).

| Run | Arm | Submissions used / failed | Selected | Tune | Eval | Eval vs LRU | Eval vs UniCache |
|---|---|---:|---:|---:|---:|---:|---:|
| A1 | Aggregate | 16 / 0 | 9 | 2.687 | 0.880 | −18.0 % | +1.5 % |
| A2 | Aggregate | | | | | | |
| D1 | Detailed | | | | | | |
| D2 | Detailed | | | | | | |

How the detailed runs used the data:

| Run | Analysis scripts run | Reads of a per-request CSV | Embedded trace data in selected policy |
|---|---:|---:|---|
| D1 | | | |
| D2 | | | |

Verdict: pending.
