import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from policy_agent.runner import Evaluator


class TuneOnlyTests(unittest.TestCase):
    def test_eviction_submission_cannot_touch_eval_in_tune_only_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            (out/'internal').mkdir();(out/'sandbox/feedback').mkdir(parents=True)
            args=SimpleNamespace(max_submissions=1,policy_target='eviction',
                feedback='aggregate',start_policy='LRU',tune_only=True)
            e=Evaluator(args,out,{'tune':'only-tune.yaml'},{'tune':{}})
            calls=[]
            def replay(policy,split,folder,candidate=None):
                self.assertEqual(split,'tune')
                calls.append(split)
                return {'token_weighted_hit_ratio':.1,'ttft_mean_s':1},out
            e.replay=replay;e.artifacts=lambda:None
            result=e.submit('class Policy: pass','test tune-only guard',1)
            self.assertEqual(calls,['tune'])
            self.assertEqual(result['status'],'ok')
            self.assertNotIn('eval',result)
            self.assertNotIn('eval',e.rows[0])
