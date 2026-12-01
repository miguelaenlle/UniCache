"""Set up the Chutes online-serving trace for online_runner.py.

Fixes the data_path in each window's tasks_config.yaml to an absolute path,
builds expected.json for correctness checking, and writes a manifest.json
that WindowSlicer can read.

Usage:
  python scripts/setup_chutes_trace.py \\
      --trace TaskData/OnlineServing/chutes-test \\
      --windows w1 w2 w3 w4 w5 w6

Writes manifest.json into the trace directory.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _build_expected(sessions_path):
    expected = {}
    with open(sessions_path) as f:
        for line in f:
            for sid, data in json.loads(line).items():
                for t in range(1, data['num_turns'] + 1):
                    turn = data[f'turn_{t}']
                    expected[f'id_{sid}_turn_{t}'] = (
                        len(turn['input_ids']),
                        len(turn['response_ids']),
                    )
    return expected


def setup_window(window_dir, window_id, workload):
    window_dir = Path(window_dir).resolve()
    sessions_path = window_dir / 'sessions.jsonl'
    config_path = window_dir / 'tasks_config.yaml'

    # Fix data_path in tasks_config.yaml to absolute path.
    cfg = yaml.safe_load(config_path.read_text())
    cfg['tasks'][0]['data_path'] = str(sessions_path)
    config_path.write_text(yaml.safe_dump(cfg))

    # Build expected.json.
    expected = _build_expected(sessions_path)
    (window_dir / 'expected.json').write_text(json.dumps(expected))

    n_sessions = cfg['tasks'][0]['max_record']
    return {
        'window_id': window_id,
        'workload': workload,
        'n_sessions': n_sessions,
        'config': str(config_path),
        'sessions': str(sessions_path),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--trace', required=True,
                   help='Directory containing window subdirs (e.g. TaskData/OnlineServing/chutes-test)')
    p.add_argument('--windows', nargs='+', required=True,
                   help='Window subdirectory names in order (e.g. w1 w2 w3 w4 w5 w6)')
    p.add_argument('--workload', default='chutes',
                   help='Workload name to use in manifest (default: chutes)')
    args = p.parse_args()

    trace_dir = (ROOT / args.trace).resolve()
    if not trace_dir.exists():
        p.error(f'Trace directory not found: {trace_dir}')

    windows = []
    for i, name in enumerate(args.windows):
        wdir = trace_dir / name
        if not wdir.exists():
            p.error(f'Window directory not found: {wdir}')
        print(f'Setting up {name} (window {i}) ...')
        meta = setup_window(wdir, i, args.workload)
        windows.append(meta)
        print(f'  {meta["n_sessions"]} sessions, expected.json written')

    manifest = {
        'n_windows': len(windows),
        'workload': args.workload,
        'windows': windows,
    }
    manifest_path = trace_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f'\nManifest written: {manifest_path}')
    print(f'Windows: {len(windows)}  |  Pairs (tune→deploy): {len(windows) - 1}')


if __name__ == '__main__':
    main()
