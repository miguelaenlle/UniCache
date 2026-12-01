import copy
import unittest
from scripts.run_offline_kv_agent import public_tune_history
from scripts.aic_timing.sweep_tune_arrival_rates import scale_config,select_transition


class AgentAuditControls(unittest.TestCase):
    def test_feedback_whitelist_excludes_eval_oracle_and_paths(self):
        row={'submission':1,'tune':{'ttft_mean_s':1},'rationale':'candidate',
             'eval':{'secret':'PRIVATE_EVAL'},'oracle':'PRIVATE_OPT','trace_path':'PRIVATE_PATH'}
        public=public_tune_history([row])[0]
        self.assertEqual(set(public),{'submission','tune','rationale'})
        self.assertNotIn('PRIVATE',str(public))

    def test_rate_changes_only_first_arrivals(self):
        original={'tasks':[{'frozen_arrivals':{'a':0.,'b':8.},'mu':1.2,'sigma':.8,
                            'seed':42,'data_path':'same.jsonl','max_record':2}]}
        untouched=copy.deepcopy(original)
        scaled=scale_config(original,.25)
        self.assertEqual(original,untouched)
        self.assertEqual(scaled['tasks'][0]['frozen_arrivals'],{'a':0.,'b':32.})
        for key in ['mu','sigma','seed','data_path','max_record']:
            self.assertEqual(scaled['tasks'][0][key],original['tasks'][0][key])
        with self.assertRaises(ValueError):scale_config(original,0)

    def test_transition_is_predeclared_lru_only_rule(self):
        scores={r:{'ttft_mean_s':t} for r,t in [(.125,.1),(.25,.15),(.5,.25),(1.,3)]}
        self.assertEqual(select_transition(scores),(.5,True))
        scores={r:{'ttft_mean_s':.1} for r in scores}
        self.assertEqual(select_transition(scores),(1.,False))
