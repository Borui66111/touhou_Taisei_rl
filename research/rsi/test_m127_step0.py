"""Tests for research/rsi/m127_step0.py (M127 step 0): declared constants, the selection / gate rule, the gated
death set (M124 U-linear) and the guard sample (no native library needed)."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m127_step0 as s0  # noqa: E402


class Rules(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(s0.RATE_MAX, 0.030)
        self.assertEqual(s0.COVERAGE_MIN, 0.30)
        self.assertEqual(s0.H_SHIELD, 30)
        self.assertEqual(s0.OFFSET, 5)
        self.assertEqual(s0.BUDGET, 1_200_000)
        self.assertEqual(s0.MARGINS, (0.5, 1.0, 1.5))
        self.assertEqual(s0.NAMES, ('v1', 'comb', 'margin_0.5', 'margin_1', 'margin_1.5'))
        self.assertEqual([s0.MARGIN_OF[n] for n in s0.NAMES[1:]], [0.0, 0.5, 1.0, 1.5])

    def test_select(self):
        r = {'v1': 0.0, 'comb': 0.021, 'margin_0.5': 0.024, 'margin_1': 0.029, 'margin_1.5': 0.031}
        c = {'comb': 0.0, 'margin_0.5': 0.2, 'margin_1': 0.35, 'margin_1.5': 0.5}
        self.assertEqual(s0.select(r, c), ('margin_1', 'PASS'))
        self.assertEqual(s0.select(r, dict(c, margin_1=0.29)), ('margin_1', 'FALSIFIED at step 0'))
        self.assertEqual(s0.select(dict(r, margin_1=0.030), c), ('margin_1', 'PASS'))       # <= 3.0 % inclusive
        self.assertEqual(s0.select(r, dict(c, margin_1=0.30)), ('margin_1', 'PASS'))         # >= 0.30 inclusive
        self.assertEqual(s0.select({n: 0.05 for n in r}, c), (None, 'FALSIFIED at step 0'))
        self.assertEqual(s0.select(dict(r, **{'margin_1.5': 0.01}), c), ('margin_1.5', 'PASS'))

    def test_within(self):
        self.assertFalse(s0.within(0))
        self.assertTrue(s0.within(1))
        self.assertTrue(s0.within(30))
        self.assertFalse(s0.within(31))
        self.assertTrue(s0.within(59, s0.H_U))

    def test_gated(self):
        d = {'sample': 'primary', 'class': 'U', 'entity_type': 'projectile/linear'}
        self.assertTrue(s0.is_gated(d))
        self.assertFalse(s0.is_gated(dict(d, entity_type='projectile/nonlinear')))
        self.assertFalse(s0.is_gated(dict(d, entity_type='laser')))
        self.assertFalse(s0.is_gated(dict(d, **{'class': 'E-sel'})))
        self.assertFalse(s0.is_gated(dict(d, sample='report')))

    def test_m124_sample(self):
        losses = s0.m124_losses()
        self.assertEqual(len(losses), 70)
        self.assertEqual(sum(s0.is_gated(d) for d in losses), 21)
        ds = s0.death_sample(losses)
        self.assertEqual(len(ds), 24)
        self.assertEqual(sum(len(v) for v in ds.values()), 70)
        self.assertTrue(all('/s6e/m121_comb_of_' in ep for ep in ds))

    def test_guard_sample(self):
        g = s0.guard_sample()
        self.assertEqual(len(g), 24)
        self.assertIn('m100-run-20261211/run-48500/final/s3e/m75_arm_of_48500/bomb/125000', g)
        self.assertTrue(all(not (43000 <= int(x.rsplit('/', 1)[1]) <= 43099) for x in g))

    def test_cov(self):
        ds = [{'f': {5: {'comb': 3, 'v1': 0}}}, {'f': {5: {'comb': 45, 'v1': 0}}}, {'f': {5: None}}]
        self.assertAlmostEqual(s0._cov(ds, 'comb', 5), 1 / 3)
        self.assertAlmostEqual(s0._cov(ds, 'comb', 5, s0.H_U), 2 / 3)
        self.assertEqual(s0._cov(ds, 'v1', 5), 0)
        self.assertIsNone(s0._cov([], 'comb', 5))

    def test_row_ok(self):
        t = [None] * 18
        t[3], t[4] = 12, 25
        self.assertTrue(s0.row_ok(t, [4, 3, 0, 1, 1], [3, 3, 0, 12, None, 0]))
        self.assertTrue(s0.row_ok(t, [4, 3, 0, 1, 1], [3, 4, 1, 12, 25, 0]))
        self.assertFalse(s0.row_ok(t, [4, 3, 0, 1, 1], [3, 4, 1, 12, 24, 0]))
        self.assertFalse(s0.row_ok(t, [4, 3, 0, 1, 1], [3, 3, 0, 11, None, 0]))


if __name__ == '__main__':
    unittest.main()
