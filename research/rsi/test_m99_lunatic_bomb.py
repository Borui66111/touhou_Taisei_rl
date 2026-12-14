"""Tests for m99_lunatic_bomb.py (M99 Lunatic probe with the M98 Bomb rule) -- pure, no native Taisei."""
import pathlib
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m98_shield_bomb as m98  # noqa: E402
import m99_lunatic_bomb as m99  # noqa: E402


class TestM99(unittest.TestCase):
    def test_m98_pinned(self):
        self.assertEqual(m98.sha256(HERE / 'm98_shield_bomb.py'), m99.M98_SHA)

    def test_cp1_rule(self):
        self.assertTrue(m99.cp1_rule(2, 2)['pass'])
        self.assertFalse(m99.cp1_rule(1, 1)['pass'])
        self.assertFalse(m99.cp1_rule(3, 4)['pass'])            # a non-genuine reported clear fails CP1
        self.assertTrue(m99.cp1_rule(0, 0)['falsified'])

    def test_final_rule(self):
        self.assertEqual(m99.final_rule(0), 'FALSIFIED')
        self.assertEqual(m99.final_rule(1), 'INDETERMINATE')
        self.assertEqual(m99.final_rule(2, 3, True), 'SUPPORTED')
        self.assertEqual(m99.final_rule(2, 3, False), 'INDETERMINATE')
        self.assertEqual(m99.final_rule(2, 2, True), 'INDETERMINATE')

    def test_specs(self):
        s1 = m99.specs('cp1')
        self.assertEqual(len(s1), 48)
        self.assertEqual({x[5] for x in s1[:24]}, {'bomb'})
        self.assertEqual({x[5] for x in s1[24:]}, {'s30f'})
        self.assertTrue(all(x[2:4] == (1, 4) and x[4] in m99.SEEDS and not x[6] for x in s1))
        s2 = m99.specs('cp2')
        self.assertEqual(len(s2), 48)
        self.assertTrue(all(x[5] == 'bomb' and x[6] and x[4] in m99.DEV_SEEDS for x in s2))

    def test_seed_gate_closed_without_ledger_events(self):
        a = types.SimpleNamespace(seed=135500, arm='bomb', cand='m75_arm_of_48500', dev=False, identity=False,
                                  stage=1, difficulty=4, check=False)
        orig = (m99.m98_result, m98.prereg_id, m99.cp1_passed)
        try:
            m99.m98_result, m98.prereg_id, m99.cp1_passed = (lambda: 'INDETERMINATE'), (lambda: 'T-x'), (lambda: False)
            self.assertTrue(m99.seed_allowed(a))
            a.difficulty = 3
            self.assertFalse(m99.seed_allowed(a))
            a.difficulty, a.dev, a.seed = 4, True, 42152
            self.assertFalse(m99.seed_allowed(a))           # CP2 needs a passed CP1
            m99.cp1_passed = lambda: True
            self.assertTrue(m99.seed_allowed(a))
            a.arm = 's30f'
            self.assertFalse(m99.seed_allowed(a))           # dev: BOMB only
            a.arm, a.dev, a.seed = 'bomb', False, 135500
            m99.m98_result = lambda: 'FALSIFIED'
            self.assertFalse(m99.seed_allowed(a))           # skipped on M98 FALSIFIED
            m99.m98_result = lambda: 'INDETERMINATE'
            a.seed = 43000
            self.assertFalse(m99.seed_allowed(a))
        finally:
            m99.m98_result, m98.prereg_id, m99.cp1_passed = orig

    def test_budget(self):
        self.assertLessEqual(m99.CP1_HARD_STOP + m99.CP2_HARD_STOP + m99.REPLAY_LIMIT, m99.TOTAL_HARD_STOP)


if __name__ == '__main__':
    unittest.main()
