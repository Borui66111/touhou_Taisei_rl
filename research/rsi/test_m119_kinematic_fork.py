"""Tests for research/rsi/m119_kinematic_fork.py (M119: CP1 / CP2 rules verbatim from brief 2026-12-12-f, CP2 launch,
arms / candidates, seed gate wiring, mechanism count). Needs the pinned M115 / M112 drivers (imports only)."""
import pathlib
import sys
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m119_kinematic_fork as m  # noqa: E402


def vals(s5, s6, s3, ref=(100, 100, 100), n=4):
    return {'s5e': {m.REF: [ref[0]] * n, m.ARM: [s5] * n}, 's6e': {m.REF: [ref[1]] * n, m.ARM: [s6] * n},
            's3n': {m.REF: [ref[2]] * n, m.ARM: [s3] * n}}


class Rules(unittest.TestCase):
    def test_cp1(self):
        r = m.cp1_rule(vals(103, 115, 100), True)
        self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertEqual(m.cp1_rule(vals(103, 114, 100), True)['verdict'], 'PASS_STOP')
        self.assertEqual(m.cp1_rule(vals(100, 108, 97), True)['verdict'], 'PASS_STOP')
        self.assertEqual(m.cp1_rule(vals(100, 115, 99), True)['verdict'], 'PASS_STOP')      # S3N < 1.00
        self.assertEqual(m.cp1_rule(vals(103, 115, 100), False)['verdict'], 'MISS_STOP')     # a non-genuine clear
        self.assertEqual(m.cp1_rule(vals(99, 120, 100), True)['verdict'], 'MISS_STOP')       # S5E < 1.00
        self.assertEqual(m.cp1_rule(vals(100, 107, 100), True)['verdict'], 'MISS_STOP')
        self.assertEqual(m.cp1_rule(vals(120, 99, 120), True)['verdict'], 'FALSIFIED')       # S6E < 1.00
        self.assertEqual(m.cp1_rule(vals(100, 115, 96), True)['verdict'], 'MISS_STOP')

    def test_final(self):
        ok = m.final_rule(vals(108, 108, 97), 9, True)
        self.assertEqual(ok['verdict'], 'SUPPORTED')
        self.assertEqual(ok['pooled_s56_ratio'], F(108, 100))
        self.assertEqual(m.final_rule(vals(108, 108, 97), 8, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(108, 108, 96), 9, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(108, 108, 97), 9, False)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(99, 99, 120), 20, True)['verdict'], 'FALSIFIED')
        # pooled = sum of ARM S5+S6 / sum of REF S5+S6 (not the mean of the two ratios)
        r = m.final_rule(vals(200, 100, 100, ref=(200, 50, 100)), 9, True)
        self.assertEqual(r['pooled_s56_ratio'], F(300, 250))

    def test_capability_and_launch(self):
        self.assertTrue(m.s6_capability(3, True))
        self.assertFalse(m.s6_capability(2, True) or m.s6_capability(5, False))
        ok, stop, _ = m.cp2_launch(3_500_000, {p: 380_000 for p in m.PARENTS})
        self.assertTrue(ok)
        self.assertEqual(stop, 1_280_720)
        ok, stop, _ = m.cp2_launch(4_200_000, {p: 380_000 for p in m.PARENTS})
        self.assertEqual(stop, (7_800_000 - 4_200_000 - 140_075) // 3)
        self.assertFalse(m.cp2_launch(3_500_000, {48500: 700_000, 48600: 1, 48700: 1})[0])

    def test_mechanism(self):
        tr = [[0, 0, 0, 1, 1, 0]] * 50 + [[0, 0, 1, 1, 1, 0]] + [[0, 0, 0, 1, 1, 0]] * 10 + [[0, 0, 0, 1, 0, 0]]
        tr += [[0, 0, 0, 0, 0, 1]] * 5 + [[0, 0, 0, 1, 1, 1]] * 40 + [[0, 0, 0, 1, 0, 1]]
        self.assertEqual(m.mech_override_before_death(tr), (2, 1))


class Wiring(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(m.STAGES['s5e'][3], list(range(139000, 139008)))
        self.assertEqual(m.STAGES['s6e'][3], list(range(139100, 139108)))
        self.assertEqual(m.STAGES['s3n'][3], list(range(139200, 139208)))
        self.assertEqual((m.CP1_JOB_WORST, m.CP2_ARM_JOB_WORST, m.IDENTITY_WORST), (1_280_720, 1_280_720, 80_045))
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (6_500_000, 7_800_000))
        self.assertEqual(m.CP2_S5_CLEARS, 9)
        self.assertEqual(m.m112.TASK_ID, 'M119')

    def test_arms_same_model(self):
        for p in m.PARENTS:
            self.assertEqual(m.model_path(m.cand(p, m.REF)), m.model_path(m.cand(p, m.ARM)))
            self.assertEqual(m.who_of_arm(m.cand(p, m.ARM)), m.ARM)
            self.assertEqual(m.who_of_arm(m.cand(p, m.V1)), m.V1)
        with self.assertRaises(ValueError):
            m.who_of_arm('m106_bomb_of_48600')

    def test_queues(self):
        q1 = m.run_specs('cp1', 48500)
        self.assertEqual(len(q1), 48)
        self.assertEqual(sum(1 for x in q1 if m.who_of_arm(x[1]) == m.ARM), 24)
        q2 = m.run_specs('cp2', 48500)
        self.assertEqual(len(q2), 48)
        self.assertTrue(all(m.who_of_arm(x[1]) == m.ARM and x[5] for x in q2))
        self.assertEqual(sorted({x[4] for x in q2}), list(range(42152, 42168)))


if __name__ == '__main__':
    unittest.main()
