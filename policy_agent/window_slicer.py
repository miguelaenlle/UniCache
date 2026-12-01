"""Window slicer for online policy adaptation.

Reads a manifest produced by scripts/build_online_trace.py and returns
per-window (tune, eval) config pairs compatible with Evaluator.replay().
"""
import json
from pathlib import Path


class WindowSlicer:
    def __init__(self, manifest_path):
        self.root = Path(manifest_path).resolve().parent
        self.manifest = json.loads(Path(manifest_path).read_text())
        self.windows = self.manifest['windows']

    def n_pairs(self):
        """Number of (tune → deploy) window pairs available."""
        return len(self.windows) - 1

    def schedule_summary(self):
        lines = []
        for w in self.windows:
            lines.append(f"  Window {w['window_id']}: {w['workload']} ({w['n_sessions']} sessions)")
        return '\n'.join(lines)

    def pair(self, i):
        """Return (tune_config, eval_config, tune_expected, eval_expected) for pair i.

        tune = window i  — what the agent optimises on (past).
        eval = window i+1 — the deployment window, hidden from the agent, scored once.
        """
        if i >= self.n_pairs():
            raise IndexError(f'Window pair {i} out of range (n_pairs={self.n_pairs()})')
        tune_w = self.windows[i]
        eval_w = self.windows[i + 1]
        tune_config = Path(tune_w['config'])
        eval_config = Path(eval_w['config'])
        tune_expected = json.loads((Path(tune_w['sessions']).parent / 'expected.json').read_text())
        eval_expected = json.loads((Path(eval_w['sessions']).parent / 'expected.json').read_text())
        return tune_config, eval_config, tune_expected, eval_expected

    def workload_at(self, i):
        return self.windows[i]['workload']
