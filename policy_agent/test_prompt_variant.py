"""--prompt-variant: the default prompt is unchanged; guided appends exactly the four approved lines."""
import hashlib
import unittest

from policy_agent.runner import GOALS, PROMPT, guided_prompt

# sha256 of prompt.md in A1 (result/policy-agent/2026-11-28/011221-750865-hybrid-t1/sandbox/prompt.md).
DEFAULT_SHA256 = 'f9a4c98ec4eab4e8ba6f12d89c1f5c19f6243e4dd94fc04c87f2ad3450db9e77'
APPROVED = [
    'Your final policy is judged once on a held-out eval split of the same workload, which you never see. '
    'Prefer changes that should generalise over ones that only fit the tune split.',
    'For reference, the best existing heuristic scores 2.766 s mean TTFT on this tune split. Aim to beat it.',
    'When parameter tweaks stop helping, try a structurally different idea before stopping.',
    'Do not assume a miss is unavoidable: different sessions can share prompt prefixes, '
    'so first-turn requests can hit too.',
]


class PromptVariant(unittest.TestCase):
    def default(self):
        return PROMPT.format(budget=30, goal=GOALS['ttft'])

    def test_default_prompt_is_byte_identical_to_a1(self):
        self.assertEqual(hashlib.sha256(self.default().encode()).hexdigest(), DEFAULT_SHA256)

    def test_guided_adds_exactly_the_four_approved_lines_with_the_measured_number(self):
        # T#1's UniCache tune mean TTFT (baseline-results.json of A2); shown to three decimals.
        full = self.default() + guided_prompt(2.7661500922475346)
        self.assertEqual(full.splitlines(), self.default().splitlines() + APPROVED)
        self.assertTrue(full.endswith('\n'))

    def test_number_is_rounded_to_three_decimals(self):
        self.assertIn(' 1.208 s ', guided_prompt(1.2075481))
        self.assertIn(' 2.130 s ', guided_prompt(2.1297610))


if __name__ == '__main__':
    unittest.main()
