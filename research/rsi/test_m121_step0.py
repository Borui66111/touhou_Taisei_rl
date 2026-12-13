"""Tests for research/rsi/m121_step0.py (M121 step 0): declared constants, the gate rule, death-set membership and the
guard sample (no native library needed)."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m121_step0 as s0  # noqa: E402


class Rules(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(s0.RATE_MAX, 0.025)
        self.assertEqual(s0.H_SHIELD, 30)
        self.assertEqual(s0.OFFSET, 5)
        self.assertEqual(s0.BUDGET, 1_200_000)
        self.assertEqual(s0.NAMES, ('v1', 'fork2', 'tele', 'comb'))

    def test_gate(self):
        self.assertTrue(s0.gate(0.025))
        self.assertTrue(s0.gate(0.0))
        self.assertFalse(s0.gate(0.0251))
        self.assertFalse(s0.gate(None))

    def test_within(self):
        self.assertFalse(s0.within(0))
        self.assertTrue(s0.within(1))
        self.assertTrue(s0.within(30))
        self.assertFalse(s0.within(31))

    def test_sets(self):
        d = lambda kind, c: {'killer': {'kind': kind}, 'class': c}   # noqa: E731
        self.assertTrue(s0.in_m119_set(d('bullet', 'B')))
        self.assertTrue(s0.in_m119_set(d('laser', 'C')))
        self.assertFalse(s0.in_m119_set(d('laser', 'A')))
        self.assertTrue(s0.in_m120_set(d('laser', 'A')))
        self.assertTrue(s0.in_m120_set(d('laser', 'C')))
        self.assertFalse(s0.in_m120_set(d('bullet', 'C')))
        self.assertFalse(s0.in_m120_set(d('laser', 'B')))

    def test_guard_sample(self):
        g = s0.guard_sample()
        self.assertEqual(len(g), 24)
        self.assertIn('m100-run-20261211/run-48500/final/s3e/m75_arm_of_48500/bomb/125000', g)
        self.assertIn('m98-run-20261211/run-48700/final/s1h/m75_arm_of_48700/bomb/135003', g)
        self.assertTrue(all(not (43000 <= int(x.rsplit('/', 1)[1]) <= 43099) for x in g))

    def test_cov(self):
        ds = [{'f': {5: {'comb': 3, 'v1': 0}}}, {'f': {5: {'comb': 0, 'v1': 0}}}, {'f': {5: None}}]
        self.assertAlmostEqual(s0._cov(ds, 'comb', 5), 1 / 3)
        self.assertEqual(s0._cov(ds, 'v1', 5), 0)
        self.assertIsNone(s0._cov([], 'comb', 5))


if __name__ == '__main__':
    unittest.main()
