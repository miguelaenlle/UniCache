"""Build a sub-sampled 'chutes-fast' trace for quick agent iteration.

Takes the first --max-sessions sessions from each window of an existing
chutes-test trace and writes them to a new directory, so tune replays
finish in under a minute instead of 20-30 minutes.

Usage:
  python scripts/setup_chutes_fast.py \
      --source TaskData/OnlineServing/chutes-test \
      --dest   TaskData/OnlineServing/chutes-fast \
      --windows w1 w2 w3 w4 w5 w6 \
      --max-sessions 50
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _build_expected(sessions):
    expected = {}
    for sid, data in sessions.items():
        for t in range(1, data['num_turns'] + 1):
            turn = data[f'turn_{t}']
            expected[f'id_{sid}_turn_{t}'] = (
                len(turn['input_ids']),
                len(turn['response_ids']),
            )
    return expected


def subsample_window(src_dir, dst_dir, window_id, workload, max_sessions):
    src_dir = Path(src_dir).resolve()
    dst_dir = Path(dst_dir).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Load source config.
    src_cfg_path = src_dir / 'tasks_config.yaml'
    cfg = yaml.safe_load(src_cfg_path.read_text())

    # Read first max_sessions lines from sessions.jsonl.
    src_sessions_path = src_dir / 'sessions.jsonl'
    sessions = {}
    with open(src_sessions_path) as f:
        for i, line in enumerate(f):
            if i >= max_sessions:
                break
            sessions.update(json.loads(line))

    kept_ids = set(sessions.keys())
    n = len(sessions)

    # Write sub-sampled sessions.jsonl (one session per line to match original format).
    dst_sessions_path = dst_dir / 'sessions.jsonl'
    with open(dst_sessions_path, 'w') as f:
        for sid, data in sessions.items():
            f.write(json.dumps({sid: data}) + '\n')

    # Filter frozen_arrivals and update max_record.
    task = cfg['tasks'][0]
    task['data_path'] = str(dst_sessions_path)
    task['frozen_arrivals'] = {
        k: v for k, v in task['frozen_arrivals'].items() if k in kept_ids
    }
    task['max_record'] = n

    dst_cfg_path = dst_dir / 'tasks_config.yaml'
    dst_cfg_path.write_text(yaml.safe_dump(cfg))

    # Build expected.json.
    expected = _build_expected(sessions)
    (dst_dir / 'expected.json').write_text(json.dumps(expected))

    return {
        'window_id': window_id,
        'workload': workload,
        'n_sessions': n,
        'config': str(dst_cfg_path),
        'sessions': str(dst_sessions_path),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', required=True,
                   help='Source trace dir (e.g. TaskData/OnlineServing/chutes-test)')
    p.add_argument('--dest', required=True,
                   help='Destination trace dir (e.g. TaskData/OnlineServing/chutes-fast)')
    p.add_argument('--windows', nargs='+', required=True,
                   help='Window subdirectory names (e.g. w1 w2 w3 w4 w5 w6)')
    p.add_argument('--max-sessions', type=int, default=50,
                   help='Sessions to keep per window (default: 50)')
    p.add_argument('--workload', default='chutes')
    args = p.parse_args()

    src_base = (ROOT / args.source).resolve()
    dst_base = (ROOT / args.dest).resolve()
    dst_base.mkdir(parents=True, exist_ok=True)

    windows = []
    for i, name in enumerate(args.windows):
        src_wdir = src_base / name
        dst_wdir = dst_base / name
        if not src_wdir.exists():
            p.error(f'Source window not found: {src_wdir}')
        print(f'Sub-sampling {name} → {dst_wdir} ({args.max_sessions} sessions) ...')
        meta = subsample_window(src_wdir, dst_wdir, i, args.workload, args.max_sessions)
        windows.append(meta)
        print(f'  kept {meta["n_sessions"]} sessions, expected.json written')

    manifest = {
        'n_windows': len(windows),
        'workload': args.workload,
        'windows': windows,
    }
    manifest_path = dst_base / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f'\nManifest written: {manifest_path}')
    print(f'Windows: {len(windows)}  |  Pairs (tune→deploy): {len(windows) - 1}')


if __name__ == '__main__':
    main()
