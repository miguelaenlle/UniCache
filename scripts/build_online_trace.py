"""Build a synthetic shifting-workload trace for online policy adaptation.

Loads sessions from multiple workload JSONL files and assigns each workload
to a numbered time window, writing per-window YAML configs that the online
runner feeds to Evaluator.replay().  Session offsets ensure no session appears
in two windows of the same workload.

Usage
-----
  python scripts/build_online_trace.py \\
      --schedule sharegpt:100 alfred:100 codeparrot:100 alfred:100 \\
      --output result/online-trace/pilot-4w \\
      --lambda-rate 0.05 \\
      --seed 42

The --lambda-rate controls how many sessions arrive per simulated second.
0.05 means one session every 20 s, so 100 sessions span ~2000 s (~33 min).
Adjust to taste; just document it.

Each workload's sessions are drawn in order (after any --session-offset).
Two windows of the same workload use consecutive, non-overlapping slices.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WORKLOAD_CONFIGS = {
    'sharegpt': {
        'data_path': 'TaskData/SharedGPT-multi-turn/ShareGPT_cleaned_valid_deduplicated_session_data.jsonl',
        'name': 'ShareGPT-Multi-Turn',
        'task_id': 0,
        'mu': 4.15,
        'sigma': 0.971,
    },
    'alfred': {
        'data_path': 'TaskData/AgentBankData/AgentBank_alfred_session_data.jsonl',
        'name': 'AgentBank_alfred',
        'task_id': 1,
        'mu': 1.81,
        'sigma': 1.092,
    },
    'codeparrot': {
        'data_path': 'TaskData/Codeparrot/Code_session_data.jsonl',
        'name': 'Codeparrot',
        'task_id': 2,
        'mu': 1.81,
        'sigma': 1.092,
    },
    'mashqa': {
        'data_path': 'TaskData/mashqa_data/mashqa_session_data.jsonl',
        'name': 'mashqa',
        'task_id': 3,
        'mu': 1.81,
        'sigma': 1.092,
    },
    'apps': {
        'data_path': 'TaskData/AgentBankData/AgentBank_apps_session_data.jsonl',
        'name': 'AgentBank_apps',
        'task_id': 4,
        'mu': 1.81,
        'sigma': 1.092,
    },
}


def _digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _load_sessions(data_path, n, offset):
    """Return exactly n sessions starting at `offset` from a JSONL file."""
    sessions = []
    with open(data_path) as f:
        for line in f:
            for sid, data in json.loads(line).items():
                if data.get('id', sid) != sid:
                    raise ValueError(f'Inconsistent session id: {sid}')
                if data.get('num_turns', 0) < 1:
                    continue
                sessions.append((sid, data))
            if len(sessions) >= offset + n:
                break
    if len(sessions) < offset + n:
        raise ValueError(
            f'{data_path}: need {offset}+{n} sessions, found {len(sessions)}'
        )
    return sessions[offset: offset + n]


def _build_expected(sessions):
    """Build the expected dict that Evaluator uses for correctness checks."""
    expected = {}
    for sid, data in sessions:
        for t in range(1, data['num_turns'] + 1):
            turn = data[f'turn_{t}']
            key = f'id_{sid}_turn_{t}'
            expected[key] = (len(turn['input_ids']), len(turn['response_ids']))
    return expected


def _assign_arrivals(n, lambda_rate, seed):
    """Poisson inter-arrivals; first session arrives at t=0."""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / lambda_rate, n)
    times = np.cumsum(gaps) - gaps[0]
    return times.tolist()


def _write_window(window_id, workload_name, sessions, arrivals, task_cfg, out_dir, lambda_rate):
    wdir = out_dir / f'window_{window_id:03d}'
    wdir.mkdir(parents=True, exist_ok=True)

    # sessions.jsonl
    sessions_path = wdir / 'sessions.jsonl'
    with sessions_path.open('w') as f:
        for sid, data in sessions:
            f.write(json.dumps({sid: data}) + '\n')

    frozen = {sid: float(a) for (sid, _), a in zip(sessions, arrivals)}

    task = {
        'name': task_cfg['name'],
        'task_id': task_cfg['task_id'],
        'data_path': str(sessions_path),
        'lambda_rate': lambda_rate,
        'mu': task_cfg['mu'],
        'sigma': task_cfg['sigma'],
        'max_trace_duration': -1,
        'seed': 42,
        'max_record': len(sessions),
        'frozen_arrivals': frozen,
    }
    config_path = wdir / 'config.yaml'
    config_path.write_text(yaml.safe_dump({'tasks': [task]}))

    expected = _build_expected(sessions)
    (wdir / 'expected.json').write_text(json.dumps(expected))

    duration = arrivals[-1] if arrivals else 0.0
    return {
        'window_id': window_id,
        'workload': workload_name,
        'n_sessions': len(sessions),
        'simulated_duration_s': round(duration, 1),
        'config': str(config_path),
        'sessions': str(sessions_path),
        'sessions_sha256': _digest(sessions_path),
        'config_sha256': _digest(config_path),
    }


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        '--schedule', nargs='+', required=True,
        help='Workload windows as "name:n_sessions", e.g. sharegpt:100 alfred:100',
    )
    p.add_argument('--output', required=True, help='Output directory')
    p.add_argument(
        '--lambda-rate', type=float, default=0.05,
        help='Session arrival rate (sessions per simulated second, default 0.05)',
    )
    p.add_argument('--seed', type=int, default=42)
    p.add_argument(
        '--session-offset', type=int, default=0,
        help='Skip first N sessions in every workload (useful to avoid overlap with existing splits)',
    )
    p.add_argument(
        '--config-file', default=None,
        help='JSON file mapping workload names to {data_path, name, task_id, mu, sigma}. '
             'Overrides the built-in WORKLOAD_CONFIGS for the named workloads.',
    )
    args = p.parse_args()

    workload_configs = dict(WORKLOAD_CONFIGS)
    if args.config_file:
        extra = json.loads(Path(args.config_file).read_text())
        workload_configs.update(extra)

    schedule = []
    for item in args.schedule:
        parts = item.split(':')
        if len(parts) != 2 or not parts[1].isdigit():
            p.error(f'Schedule items must be "workload:n_sessions", got: {item}')
        name, n = parts[0], int(parts[1])
        if name not in workload_configs:
            p.error(f'Unknown workload "{name}". Available: {sorted(workload_configs)}')
        schedule.append((name, n))

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Track per-workload offsets so each window gets unique sessions.
    workload_offsets = {}
    windows = []

    for window_id, (workload_name, n_sessions) in enumerate(schedule):
        cfg = workload_configs[workload_name]
        data_path = ROOT / cfg['data_path']
        offset = workload_offsets.get(workload_name, args.session_offset)

        print(f'Window {window_id}: {workload_name} × {n_sessions} sessions (source offset {offset})')
        sessions = _load_sessions(data_path, n_sessions, offset)
        workload_offsets[workload_name] = offset + n_sessions

        arrivals = _assign_arrivals(n_sessions, args.lambda_rate, seed=args.seed + window_id)
        meta = _write_window(window_id, workload_name, sessions, arrivals, cfg, out_dir, args.lambda_rate)
        windows.append(meta)
        print(f'  → window_{window_id:03d}/  ({n_sessions} sessions, ~{meta["simulated_duration_s"]:.0f} s simulated)')

    manifest = {
        'n_windows': len(windows),
        'lambda_rate': args.lambda_rate,
        'seed': args.seed,
        'schedule': [
            {'window_id': i, 'workload': w, 'n_sessions': n}
            for i, (w, n) in enumerate(schedule)
        ],
        'windows': windows,
        'construction_note': (
            'Synthetic shifting-workload trace. '
            'Each window draws sessions from one workload dataset. '
            'Sessions within a window receive Poisson arrival times relative to window start=0. '
            'Cold-cache approximation: each window replay starts with an empty cache. '
            'Consecutive windows of the same workload use non-overlapping session slices.'
        ),
    }
    manifest_path = out_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f'\nManifest: {manifest_path}')
    print(f'Windows: {len(windows)}  |  Pairs (tune→deploy): {len(windows) - 1}')


if __name__ == '__main__':
    main()
