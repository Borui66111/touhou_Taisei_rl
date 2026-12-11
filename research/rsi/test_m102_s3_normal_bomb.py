"""Tests for research/rsi/m102_s3_normal_bomb.py (pure parts; no simulator, no torch)."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m102_s3_normal_bomb as m  # noqa: E402

m98 = m.apply('cp1')


def _a(seed, arm='bomb', cand='m75_arm_of_48500', stage=3, diff=2, dev=False, check=False, identity=False):
    return argparse.Namespace(seed=seed, arm=arm, cand=cand, stage=stage, difficulty=diff, dev=dev, check=check,
                              identity=identity)


class Pins(unittest.TestCase):
    def test_pins_match_files(self):
        for f, h in (('m98_shield_bomb.py', m.M98_SHA), ('tti_shield_bomb.py', m.TSB_SHA),
                     ('m97_s3_clear_confirm.py', m.M97_SHA), ('m93_shield_sweep.py', m.M93_SHA),
                     ('m100_s3_bomb.py', m.M100_SHA)):
            self.assertEqual(m98.sha256(HERE / f), h)

    def test_rule_unchanged(self):
        self.assertEqual((m98.tsb.H, m98.tsb.FALLBACK, m98.tsb.T_BOMB), (30, True, 10))
        self.assertTrue(m98.tsb.bomb_rule(1, 10, 1, 0))
        self.assertFalse(m98.tsb.bomb_rule(1, 11, 1, 0))
        self.assertFalse(m98.tsb.bomb_rule(1, 5, 0, 0))
        self.assertFalse(m98.tsb.bomb_rule(1, 5, 2, 1))
        self.assertFalse(m98.tsb.bomb_rule(0, 5, 2, 0))


class Binding(unittest.TestCase):
    def test_constants(self):
        m.apply('cp1')
        self.assertEqual((m98.TASK_ID, m98.STAGE, m98.DIFF, m98.GROUP, m98.CP), ('M102', 3, 2, 's3n', 'cp1'))
        self.assertEqual(m98.SEEDS, list(range(125600, 125608)))
        self.assertEqual(m98.CHECK_SEED, 125690)
        self.assertEqual(m98.OUT_DIR.name, 'm102_s3_normal_bomb_20261211')
        self.assertIs(m98.seed_allowed, m.seed_allowed)
        self.assertIs(m98.seed_scan, m.seed_scan)
        self.assertEqual(m98.IDENTITY, ('m75_arm_of_48700', 3, 1, 125001))
        self.assertTrue(pathlib.Path(f'{m.IDENTITY_REF}.json').exists())
        m.apply('cp2')
        self.assertEqual((m98.SEEDS, m98.CP), (list(range(42152, 42168)), 'cp2'))
        m.apply('cp1')

    def test_seeds_in_block_not_crossing(self):
        for s in m.VAL_SEEDS + [m.CHECK_SEED]:
            self.assertTrue(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1])
            self.assertFalse(43000 <= s <= 43099 or 125500 <= s <= 125599 or 130000 <= s <= 139999)
            self.assertFalse(125700 <= s <= 125899)

    def test_seed_gate_before_prereg(self):
        with mock.patch.object(m98, 'prereg_id', return_value=None):
            self.assertTrue(m.seed_allowed(_a(125690, check=True)))
            self.assertFalse(m.seed_allowed(_a(125690, check=True, diff=1)))
            self.assertFalse(m.seed_allowed(_a(125600)))
            self.assertTrue(m.seed_allowed(_a(125001, cand='m75_arm_of_48700', diff=1, identity=True)))
            self.assertFalse(m.seed_allowed(_a(125001, cand='m75_arm_of_48700', diff=1, identity=True, arm='s30f')))
            self.assertFalse(m.seed_allowed(_a(125001, cand='m75_arm_of_48500', diff=1, identity=True)))

    def test_seed_gate_after_prereg(self):
        with mock.patch.object(m98, 'prereg_id', return_value='T-x'):
            with mock.patch.object(m, 'cp1_unambiguous_pass', return_value=False):
                self.assertTrue(m.seed_allowed(_a(125607)))
                self.assertTrue(m.seed_allowed(_a(125600, arm='s30f')))
                self.assertFalse(m.seed_allowed(_a(125608)))
                self.assertFalse(m.seed_allowed(_a(125600, diff=1)))
                self.assertFalse(m.seed_allowed(_a(125600, stage=1)))
                self.assertFalse(m.seed_allowed(_a(125600, arm='s30')))
                self.assertFalse(m.seed_allowed(_a(42152, dev=True)))
                self.assertFalse(m.seed_allowed(_a(43000)))
            with mock.patch.object(m, 'cp1_unambiguous_pass', return_value=True):
                self.assertTrue(m.seed_allowed(_a(42152, dev=True)))
                self.assertTrue(m.seed_allowed(_a(42167, dev=True, cand='m75_arm_of_48700')))
                self.assertFalse(m.seed_allowed(_a(42152, dev=True, arm='s30f')))
                self.assertFalse(m.seed_allowed(_a(42168, dev=True)))
                self.assertFalse(m.seed_allowed(_a(125600, dev=True)))

    def test_cp1_gate_reads_metrics(self):
        ev = [{'kind': 'measurement', 'status': 'succeeded',
               'metrics': {'task': 'M102', 'checkpoint': 'CP1', 'cp1_pass': True, 'cp1_unambiguous': False}}]
        with mock.patch.object(m, '_events', return_value=ev):
            self.assertFalse(m.cp1_unambiguous_pass())
        ev[0]['metrics']['cp1_unambiguous'] = True
        with mock.patch.object(m, '_events', return_value=ev):
            self.assertTrue(m.cp1_unambiguous_pass())
        ev[0]['status'] = 'failed'
        with mock.patch.object(m, '_events', return_value=ev):
            self.assertFalse(m.cp1_unambiguous_pass())


class Rules(unittest.TestCase):
    def test_cp1(self):
        r = m.cp1_rule(0, 0, Fraction(1049), Fraction(1000))
        self.assertEqual((r['cp1_pass'], r['cp1_unambiguous'], r['falsified']), (False, False, True))
        r = m.cp1_rule(0, 0, Fraction(1050), Fraction(1000))
        self.assertEqual((r['cp1_pass'], r['falsified']), (False, False))
        r = m.cp1_rule(1, 1, Fraction(900), Fraction(1000))
        self.assertEqual((r['cp1_pass'], r['cp1_unambiguous'], r['falsified']), (True, False, False))
        r = m.cp1_rule(2, 3, Fraction(900), Fraction(1000))
        self.assertEqual((r['cp1_pass'], r['cp1_unambiguous']), (True, True))

    def test_final(self):
        f = m.cp1_rule(0, 0, Fraction(1000), Fraction(1000))
        self.assertEqual(m.final_rule(f), 'FALSIFIED')
        ok = m.cp1_rule(2, 2, Fraction(1000), Fraction(1000))
        self.assertEqual(m.final_rule(ok, 3, True), 'SUPPORTED')
        self.assertEqual(m.final_rule(ok, 2, True), 'INDETERMINATE')
        self.assertEqual(m.final_rule(ok, 5, False), 'INDETERMINATE')
        self.assertEqual(m.final_rule(m.cp1_rule(0, 0, Fraction(1100), Fraction(1000))), 'INDETERMINATE')

    def test_budget(self):
        self.assertGreaterEqual(m.JOB_HARD_STOP, 16 * m.EP_WORST)
        self.assertLessEqual(m.STEP0_LIMIT + 6 * m.JOB_HARD_STOP + m.REPLAY_LIMIT, m.TOTAL_HARD_STOP)
        self.assertTrue(m.cp2_launch_ok(1_000_000))
        self.assertFalse(m.cp2_launch_ok(1_500_001))

    def test_specs(self):
        s1 = m.specs('cp1', 48600)
        self.assertEqual(len(s1), 16)
        self.assertEqual([x[5] for x in s1[:2]], ['bomb', 's30f'])
        self.assertTrue(all(x[2:4] == (3, 2) and not x[6] and x[1] == 'm75_arm_of_48600' for x in s1))
        s2 = m.specs('cp2', 48700)
        self.assertEqual(len(s2), 16)
        self.assertTrue(all(x[5] == 'bomb' and x[6] and 42152 <= x[4] <= 42167 for x in s2))


if __name__ == '__main__':
    unittest.main()
