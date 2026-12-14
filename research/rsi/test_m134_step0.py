"""Tests for research/rsi/m134_step0.py (M134 step 0): declared constants, the rebinding of the pinned m129_step0
(members, increment line, coverage gate), the selection rule, the guard exclusion window, the guard sample and the gated
death set (M128 R1 moving-laser deaths). No native library, numpy or torch needed."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m134_step0 as m  # noqa: E402
import m129_step0 as s0  # noqa: E402


class Constants(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(m.INC_MAX, 0.025)
        self.assertEqual(m.COVERAGE_MIN, 0.50)
        self.assertEqual(m.EXCLUDE, 60)
        self.assertEqual((m.H_SHIELD, m.OFFSET), (30, 5))
        self.assertEqual(m.NAMES, ('v1', 'comb', 'lm_fd1_m0', 'lm_fd1_m1'))
        self.assertEqual(m.MEMBER_OF, {'lm_fd1_m0': ('fd1', 0.0), 'lm_fd1_m1': ('fd1', 1.0)})
        self.assertEqual(m.BUDGET, 960_000)

    def test_pinned_s0_rebound(self):
        self.assertTrue(m.sha256(HERE / 'm129_step0.py').startswith(m.S0_SHA))
        m.bind()
        self.assertEqual(s0.NAMES, m.NAMES)
        self.assertEqual(s0.MEMBER_OF, m.MEMBER_OF)
        self.assertEqual((s0.RATE_MAX, s0.COVERAGE_MIN), (0.025, 0.50))


class Rules(unittest.TestCase):
    def test_select(self):
        c = {'lm_fd1_m0': 0.80, 'lm_fd1_m1': 0.857}
        self.assertEqual(m.select({'lm_fd1_m0': 0.010, 'lm_fd1_m1': 0.012}, c), ('lm_fd1_m1', 'PASS'))
        self.assertEqual(m.select({'lm_fd1_m0': 0.010, 'lm_fd1_m1': 0.026}, c), ('lm_fd1_m0', 'PASS'))
        self.assertEqual(m.select({'lm_fd1_m0': 0.025, 'lm_fd1_m1': 0.0251}, c), ('lm_fd1_m0', 'PASS'))  # <= inclusive
        self.assertEqual(m.select({'lm_fd1_m0': 0.03, 'lm_fd1_m1': 0.03}, c), (None, 'FALSIFIED at step 0'))
        tie = {'lm_fd1_m0': 0.6, 'lm_fd1_m1': 0.6}
        self.assertEqual(m.select({'lm_fd1_m0': 0.02, 'lm_fd1_m1': 0.01}, tie), ('lm_fd1_m1', 'PASS'))  # lower inc
        self.assertEqual(m.select({'lm_fd1_m0': 0.01, 'lm_fd1_m1': 0.01}, tie), ('lm_fd1_m0', 'PASS'))  # then order
        self.assertEqual(m.select({'lm_fd1_m0': 0.01, 'lm_fd1_m1': 0.01}, {'lm_fd1_m0': 0.5, 'lm_fd1_m1': 0.49}),
                         ('lm_fd1_m0', 'PASS'))                                                       # >= 0.50
        self.assertEqual(m.select({'lm_fd1_m0': 0.01, 'lm_fd1_m1': 0.01}, {'lm_fd1_m0': 0.49, 'lm_fd1_m1': 0.4}),
                         ('lm_fd1_m0', 'FALSIFIED at step 0'))

    def test_excluded(self):
        ex = m.excluded([100, 130])
        self.assertIn(40, ex)
        self.assertNotIn(39, ex)
        self.assertIn(100, ex)          # the fatal decision itself belongs to the death
        self.assertIn(130, ex)
        self.assertNotIn(131, ex)
        self.assertEqual(len(ex), 91)
        self.assertEqual(m.excluded([10]), set(range(0, 11)))
        self.assertTrue(m.is_guard(39, 1, ex))
        self.assertFalse(m.is_guard(40, 1, ex))
        self.assertFalse(m.is_guard(200, 0, ex))


class Samples(unittest.TestCase):
    def test_guard_sample(self):
        gs = m.guard_sample()
        self.assertEqual(len(gs), 48)
        self.assertEqual(len(set(gs)), 48)
        self.assertIn('m121-cp1-20261213/cp1-48600/cp1/s5e/m121_comb_of_48600/bomb/146000', gs)
        self.assertIn('m121-cp1-20261213/cp1-48700/cp1/s6e/m121_comb_of_48700/bomb/146107', gs)
        self.assertEqual(sum(m.stage_of(e) == 's5e' for e in gs), 24)
        for e in m.SMOKE:
            self.assertNotIn(e, gs)

    def test_deaths(self):
        p = s0.M128_DIR / 'per_life_loss.jsonl.gz'
        if not p.exists():
            self.skipTest('M128 evidence absent')
        ls = s0.m128_losses()
        self.assertEqual(sum(1 for d in ls if s0.is_gated(d)), 35)
        ds = m.death_sample(ls)
        self.assertTrue(set(ds) <= set(m.guard_sample()))
        self.assertEqual(sum(len(v) for v in ds.values()), 67)


if __name__ == '__main__':
    unittest.main()
