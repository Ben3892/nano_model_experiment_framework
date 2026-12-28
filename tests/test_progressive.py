"""Fixed design and acceptance-boundary checks for the A/B study."""
import math
import unittest

from src.models.qwen35_progressive import gate_value


class ProgressiveTests(unittest.TestCase):
    def test_gate_at_every_optimizer_step(self):
        for step in range(1, 61):
            self.assertEqual(gate_value("A", step), 0)
            expected = math.cos(math.pi * (step - 1) / 30) ** 2 if step < 16 else 0
            self.assertAlmostEqual(gate_value("B", step), expected)
        self.assertEqual(gate_value("B", 1), 1)
        self.assertEqual(gate_value("B", 16), 0)
        for arm, step in (("A", 0), ("C", 12)):
            with self.assertRaises(ValueError):
                gate_value(arm, step)

    def test_inclusive_effect_and_guardrails_strict_ci_bound(self):
        from scripts.progressive.analysis import thresholds

        def doc(hits, missing, rate, nll):
            return dict(sampled=dict(scores=[dict(correct=hits, no_eos=missing)]),
                        fixed_decode=dict(tokens_per_second=rate), gold_nll=nll)

        a = doc(140, 50, 1000, 0.7)
        b = doc(176, 62, 950, 0.7)
        self.assertTrue(all(thresholds(a, b, 0.001).values()))
        self.assertFalse(thresholds(a, b, 0)["paired_lower_positive"])
        self.assertFalse(any(thresholds(a, doc(175, 63, 949, 0.701), -0.001).values()))
