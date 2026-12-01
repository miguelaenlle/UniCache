"""--eval-timing: which replays each submission runs, and that eval never reaches the workspace."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from policy_agent.runner import Evaluator

# Policy source -> tune mean TTFT. Lower is better; submission 2 is the best.
TUNE_TTFT = {'start': 5.0, 'worse': 6.0, 'best': 2.0}


class StubEvaluator(Evaluator):
    """Replays nothing: records (submission, split) and returns a score built from the policy source."""
    fail_eval = False

    def replay(self, policy, split, folder, candidate=None, use_map=None):
        folder.mkdir(parents=True)
        self.calls.append((int(folder.parent.name.split('-')[1]), split))
        if split == 'eval' and self.fail_eval:
            raise RuntimeError('eval replay failed')
        ttft = TUNE_TTFT[Path(candidate).read_text()] + (0.5 if split == 'eval' else 0)
        return {'token_weighted_hit_ratio': 0.5, 'hit_tokens': 1, 'prompt_tokens': 2, 'requests': 1,
                'ttft_mean_s': ttft}, folder


class EvalTiming(unittest.TestCase):
    def run_loop(self, timing, sources=('start', 'worse', 'best'), fail_eval=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        for name in ['sandbox/feedback', 'internal']:
            (out/name).mkdir(parents=True)
        args = SimpleNamespace(max_submissions=len(sources) - 1, start_policy='LRU', feedback='aggregate',
                               objective='ttft', eval_timing=timing)
        ev = StubEvaluator(args, out, {}, {})
        ev.calls, ev.fail_eval = [], fail_eval
        for n, source in enumerate(sources):
            ev.submit(source, 'r', n)
        workspace = {p: p.read_bytes() for p in (out/'sandbox').rglob('*') if p.is_file()}
        if timing == 'end':
            ev.eval_selected()
        ev.artifacts()
        # Nothing after the loop touches the workspace.
        self.assertEqual(workspace, {p: p.read_bytes() for p in (out/'sandbox').rglob('*') if p.is_file()})
        return ev, out

    def rows(self, out):
        return [json.loads(line) for line in (out/'submissions.jsonl').read_text().splitlines()]

    def test_each_mode_replays_tune_and_eval_for_every_submission(self):
        ev, out = self.run_loop('each')
        self.assertEqual(ev.calls, [(0, 'tune'), (0, 'eval'), (1, 'tune'), (1, 'eval'), (2, 'tune'), (2, 'eval')])
        self.assertTrue(all('eval' in r for r in self.rows(out)))

    def test_end_mode_replays_eval_for_submission_zero_and_the_selected_one_only(self):
        ev, out = self.run_loop('end')
        self.assertEqual(ev.calls, [(0, 'tune'), (0, 'eval'), (1, 'tune'), (2, 'tune'), (2, 'eval')])
        rows = self.rows(out)
        self.assertEqual(json.loads((out/'selection.json').read_text())['submission'], 2)
        self.assertEqual([('eval' in r) for r in rows], [True, False, True])
        self.assertEqual(rows[2]['eval']['ttft_mean_s'], 2.5)

    def test_end_mode_no_extra_replay_when_submission_zero_is_selected(self):
        ev, out = self.run_loop('end', sources=('start', 'worse'))
        self.assertEqual(ev.calls, [(0, 'tune'), (0, 'eval'), (1, 'tune')])
        ev.eval_selected()   # idempotent
        self.assertEqual(len(ev.calls), 3)

    def test_end_mode_records_an_eval_error_on_the_selected_row(self):
        _, out = self.run_loop('end', fail_eval=True)
        self.assertEqual(self.rows(out)[2]['eval_error'], 'eval replay failed')

    def test_no_eval_field_in_the_workspace(self):
        for timing in ('each', 'end'):
            _, out = self.run_loop(timing)
            sandbox = out/'sandbox'
            records = [json.loads(line) for line in (sandbox/'history.jsonl').read_text().splitlines()]
            records += [json.loads(p.read_text()) for p in (sandbox/'feedback').glob('*.json')]
            self.assertEqual(len(records), 6)
            for record in records:
                self.assertFalse({'eval', 'eval_error'} & set(record), (timing, record))


if __name__ == '__main__':
    unittest.main()
