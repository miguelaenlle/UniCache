# Online Adaptation — Parallel Run Instructions (GH200 / Multi-Core Server)

Branch: `experiment/online-adaptation`

## Prerequisites

- 32+ GB RAM (two vLLM instances run simultaneously)
- 8+ free CPU cores
- Python 3.12 virtualenv set up (`bash setup-simulator312.sh`)
- `chutes-test` trace unpacked under `TaskData/OnlineServing/chutes-test/`
- Claude CLI authenticated (`claude auth login`)

## Run

```bash
git checkout experiment/online-adaptation
source .venv-sim312/bin/activate

python scripts/online_runner.py \
  --trace TaskData/OnlineServing/chutes-test \
  --serving-model llama-3.2-1b-instruct \
  --coding-model claude:opus \
  --start-policy LRU \
  --policy-interface v2 \
  --gpu-blocks 33177 \
  --block-size 16 \
  --normal-cli-auth \
  --max-submissions 3 \
  --fast-budget 5 \
  --batch-workers 2 \
  --time-limit 3600
```

Or use the shell script (change `--batch-workers 1` to `--batch-workers 2`):

```bash
sed 's/--batch-workers 1/--batch-workers 2/' scripts/run_overnight_chutes.sh | bash
```

## Key flags

| Flag | Value | Why |
|---|---|---|
| `--batch-workers 2` | 2 | Runs `submit_batch` policies in parallel. Requires 32+ GB RAM. |
| `--fast-budget 5` | 5 | Free exploration attempts per window (tune-only, no budget cost). |
| `--max-submissions 3` | 3 | Official attempts per window (tune + eval, counts against budget). |
| `--time-limit 3600` | 1 hour | Hard cut-off per window. |
| `--gpu-blocks 33177` | 33177 | 530K token cache (Chutes trace config). |
| `--block-size 16` | 16 | Required for Chutes trace. |

## What the agent sees

Inside its sandbox the agent has:

- `fast_submit.py` — test a single policy for free: `python fast_submit.py [--policy-file variants/x.py]`
- `submit_batch.py` — compare up to 4 policies in one call (runs 2 at a time with `--batch-workers 2`):
  ```bash
  python submit_batch.py --policies '[{"name":"freq_lru","file":"variants/freq_lru.py"},{"name":"slru","file":"variants/slru.py"}]'
  ```
- `submit.py` — official submission: `python submit.py --rationale-file rationale.md`

## Expected timing (GH200)

These are estimates — measure on your machine and update this table.

| Operation | Mac (8 GB) | GH200 (expected) |
|---|---|---|
| Single replay (688 sessions) | ~2.9 min | TBD |
| `submit_batch` 2 policies, `--batch-workers 1` | ~5.8 min | TBD |
| `submit_batch` 2 policies, `--batch-workers 2` | ~14.6 min (memory-bound) | TBD (~2.9 min if not memory-bound) |

On Mac, `--batch-workers 2` causes memory pressure (8 GB RAM, two vLLM instances) and is **2.5x slower** than sequential. On GH200 with ample RAM it should give a **~1.96x speedup**.

## Results

Output lands in `result/online-agent/<date>/<timestamp>/`. Each window folder has:

- `window_results.csv` — tune and eval hit ratios per submission
- `sandbox/experience.md` — agent's accumulated notes across windows
- `sandbox/policy.py` — best policy found this window
