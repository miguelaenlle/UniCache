"""Detailed tune feedback: totals must match the score, and no session id or workload label may leak."""
import csv
import tempfile
import unittest
from pathlib import Path

from policy_agent.runner import DETAIL_COLUMNS, tune_detail

REQUESTS = {  # request id -> (hit tokens, prompt tokens, ttft)
    'id_alfred_7-abc_turn_1': (0, 100, 1.0),
    'id_alfred_7-abc_turn_2': (96, 200, 3.0),
    'id_QA-ee01_turn_1': (40, 80, 2.0),
}


class TuneDetail(unittest.TestCase):
    def detail(self, score=None, salt='s'):
        with tempfile.TemporaryDirectory() as tmp:
            with (Path(tmp)/'latency_requests.csv').open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['request_id', 'arrival_s', 'prompt_tokens', 'output_tokens', 'ttft_s', 'tpot_s', 'e2e_s'])
                for i, (rid, (_, prompt, ttft)) in enumerate(REQUESTS.items()):
                    w.writerow([rid, float(i), prompt, 5, ttft, 0.01, ttft + 1])
            meta = {'request_id_2_hit_count_map': {k: v[:2] for k, v in REQUESTS.items()},
                    'request_id_2_conv_key_map': {k: k for k in REQUESTS}}
            score = score or {'requests': 3, 'prompt_tokens': 380, 'hit_tokens': 136, 'ttft_mean_s': 2.0}
            return tune_detail(Path(tmp), meta, score, salt)

    def test_rows(self):
        rows = self.detail()
        self.assertEqual(list(rows[0]), DETAIL_COLUMNS)
        self.assertEqual([(r['turn'], r['prompt_tokens'], r['hit_tokens']) for r in rows], [(1, 100, 0), (2, 200, 96), (1, 80, 40)])
        self.assertEqual(rows[0]['session'], rows[1]['session'])

    def test_no_session_ids_or_workload_labels(self):
        text = repr(self.detail())
        for leak in ('abc', 'ee01', 'alfred', 'QA', 'class'):
            self.assertNotIn(leak, text)
        self.assertNotIn('class', DETAIL_COLUMNS)

    def test_rejects_totals_that_do_not_match_the_score(self):
        with self.assertRaises(RuntimeError):
            self.detail({'requests': 3, 'prompt_tokens': 380, 'hit_tokens': 137, 'ttft_mean_s': 2.0})


if __name__ == '__main__':
    unittest.main()
