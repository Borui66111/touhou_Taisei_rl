"""Tests for m103_new_stages_bomb.py (M103 Stage 2 / Stage 4 Easy probe with the M98 Bomb rule) -- pure."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m98_shield_bomb as m98  # noqa: E402
import m103_new_stages_bomb as m103  # noqa: E402


class TestM103(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(m98.sha256(HERE / 'm98_shield_bomb.py'), m103.M98_SHA)
        self.assertEqual(m98.sha256(HERE / 'm89_hard_probe.py'), m103.M89_SHA)

    def test_cp1_rule(self):
        self.assertEqual(m103.cp1_rule(0, 0), {'pass': False, 'unambiguous': False, 'genuine': 0, 'reported': 0})
        self.assertTrue(m103.cp1_rule(1, 1)['pass'])
        self.assertFalse(m103.cp1_rule(1, 1)['unambiguous'])
        self.assertTrue(m103.cp1_rule(2, 2)['unambiguous'])
        self.assertFalse(m103.cp1_rule(3, 4)['pass'])

    def test_stage_verdict(self):
        f = Fraction
        self.assertEqual(m103.stage_verdict(5, f(15000), f(9000), 3, True), 'SUPPORTED')
        self.assertEqual(m103.stage_verdict(5, f(15000), f(9000), 3, False), 'INDETERMINATE')
        self.assertEqual(m103.stage_verdict(5, f(15000), f(9000), 2, True), 'INDETERMINATE')
        self.assertEqual(m103.stage_verdict(0, f(10000), f(9000)), 'FALSIFIED')
        self.assertEqual(m103.stage_verdict(0, f(10800), f(9000)), 'INDETERMINATE')
        self.assertEqual(m103.stage_verdict(1, f(5000), f(9000)), 'INDETERMINATE')

    def test_seed_gate(self):
        ok = m103.seed_ok
        self.assertTrue(ok(2, 135690, 'bomb', check=True))
        self.assertFalse(ok(2, 135690, 'none', check=True))
        self.assertFalse(ok(2, 135790, 'bomb', check=True))
        self.assertFalse(ok(2, 135600, 'bomb'))                         # val needs the prereg
        self.assertTrue(ok(2, 135600, 'bomb', prereg='T'))
        self.assertTrue(ok(4, 135707, 'none', prereg='T'))
        self.assertFalse(ok(4, 135600, 'bomb', prereg='T'))             # stage / block mismatch
        self.assertFalse(ok(3, 135600, 'bomb', prereg='T'))
        self.assertFalse(ok(2, 42152, 'bomb', dev=True, prereg='T'))    # CP2 not opened
        self.assertTrue(ok(2, 42152, 'bomb', dev=True, prereg='T', opened=[2]))
        self.assertFalse(ok(4, 42152, 'bomb', dev=True, prereg='T', opened=[2]))
        self.assertFalse(ok(2, 42152, 'none', dev=True, prereg='T', opened=[2]))
        self.assertFalse(ok(2, 43000, 'bomb', prereg='T'))

    def test_specs(self):
        s = m103.specs(48600, 'cp1')
        self.assertEqual(len(s), 32)
        self.assertEqual({x[5] for x in s[:16]}, {'bomb'})
        self.assertEqual({x[5] for x in s[16:]}, {'none'})
        self.assertTrue(all(x[3] == 1 and x[4] in m103.VAL[x[2]] and x[0] == m103.GROUP[x[2]] for x in s))

    def test_budget(self):
        self.assertLessEqual(m103.CHECKS_LIMIT + 3 * (m103.CP1_JOB + m103.CP2_JOB) + 2 * m103.REPLAY_LIMIT,
                             m103.TOTAL_HARD_STOP)


if __name__ == '__main__':
    unittest.main()
