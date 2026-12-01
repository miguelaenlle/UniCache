import unittest
import numpy as np
from scripts.aic_timing.fit_a100_calibration import fit_phase, matched_pair
from scripts.aic_timing.refine_a100_calibration import features, predict, shape_fit
from scripts.aic_timing.score_a100_validation import fit_admission
from vllm.simulator.step_timing import Calibration, StepBatch


class CalibrationChecks(unittest.TestCase):
    def test_cached_interaction_and_branch_are_per_sequence(self):
        cal = Calibration(linear={
            'prefill': {'const': 100},
            'prefill_high_cache': {'const': 5, 'per_cached_prompt': 2,
                                   'per_1m_new_cached': 3, 'min_cache_fraction': .9}})
        batch = StepBatch(prefill_new_tokens=[1, 10], prefill_cached_tokens=[1000, 2000])
        self.assertAlmostEqual(cal.linear_ms(batch), 5+4+3*(1000+20000)/1e6)
        # A mixed cold/high-hit batch retains the ordinary model.
        batch = StepBatch(prefill_new_tokens=[1, 1000], prefill_cached_tokens=[1000, 0])
        self.assertEqual(cal.linear_ms(batch), 100)
        self.assertEqual(cal.linear_ms(StepBatch(prefill_new_tokens=[100], prefill_cached_tokens=[0])),100)

    def test_admission_cost_units_and_separate_length_fit(self):
        rows = [dict(prompt_tokens=str(n), measured_ms=str(0.5+2*n/1000))
                for n in [128, 512, 2048, 8192] for _ in range(3)]
        cost, groups = fit_admission(rows)
        self.assertAlmostEqual(cost['const'], .5)
        self.assertAlmostEqual(cost['per_1k'], 2)
        self.assertEqual(len(groups), 4)
        with self.assertRaises(ValueError):
            fit_admission([dict(prompt_tokens='', measured_ms='1')])

    def test_shape_features_match_simulator_with_unequal_prompts(self):
        batch = StepBatch(prefill_new_tokens=[128, 384], prefill_cached_tokens=[512, 1024])
        linear = {'const': 3., 'per_prompt': 2., 'per_1k_new': 7., 'per_1k_cached': 4.}
        row = dict(batch.summary(), phase='prefill')
        self.assertAlmostEqual(predict(linear, [row])[0],
                               Calibration(linear={'prefill': linear}).linear_ms(batch))
        decode = StepBatch(decode_kv_tokens=[128, 1024, 4096])
        model = {'const': 4., 'per_seq': .5, 'per_1k_kv': .3}
        self.assertAlmostEqual(predict(model, [dict(decode.summary(), phase='decode')])[0],
                               Calibration(linear={'decode': model}).linear_ms(decode))

    def test_shape_model_recovers_independent_known_costs(self):
        rows = []
        coef = np.array([2., 3., 5., 7.])
        for prompts, new, cached in [(1, 128, 0), (2, 512, 0), (1, 2048, 512),
                                     (4, 1024, 2048), (3, 4096, 128)]:
            row = dict(phase='prefill', num_prefill=prompts,
                       prefill_new_tokens=new, prefill_cached_tokens=cached)
            row['measured_ms'] = float(np.dot(features(row), coef))
            rows.append(row)
        fitted = shape_fit([rows], 'prefill')
        np.testing.assert_allclose(predict(fitted, rows), [r['measured_ms'] for r in rows], rtol=1e-7)

    def test_recovers_known_costs(self):
        x = np.array([1., 3., 9., 20.])
        scale, overhead = fit_phase(x, 2.5*x+3)
        self.assertAlmostEqual(scale, 2.5)
        self.assertAlmostEqual(overhead, 3)

    def test_no_negative_cost_for_decreasing_measurements(self):
        scale, overhead = fit_phase(np.array([1., 2., 3.]), np.array([9., 8., 7.]))
        self.assertEqual(scale, 0)
        self.assertGreaterEqual(overhead, 0)

    def test_ipc_pair_rejects_queue_or_shape_difference(self):
        row = dict(phase='prefill', num_prefill='1', prefill_new_tokens='512',
                   prefill_cached_tokens='0', num_decode='0', decode_kv_tokens='0',
                   evictions='32', num_waiting='2')
        self.assertTrue(matched_pair([row], [dict(row, measured_ms='100')]))
        for key in ['prefill_cached_tokens', 'num_waiting', 'evictions']:
            self.assertFalse(matched_pair([row], [dict(row, **{key: '99'})]))
        self.assertFalse(matched_pair([row], [row, row]))
