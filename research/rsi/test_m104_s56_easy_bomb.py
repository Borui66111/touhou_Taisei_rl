"""Tests for research/rsi/m104_s56_easy_bomb.py (pure parts; no simulator, no torch)."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m104_s56_easy_bomb as m  # noqa: E402

m98 = m.apply(5, 'cp1')


def _a(seed, arm='bomb', cand='m75_arm_of_48500', stage=5, diff=1, dev=False, check=False, identity=False):
    return argparse.Namespace(seed=seed, arm=arm, cand=cand, stage=stage, difficulty=diff, dev=dev, check=check,
                              identity=identity)


class Pins(unittest.TestCase):
    def test_pins_match_files(self):
        for f, h in (('m98_shield_bomb.py', m.M98_SHA), ('tti_shield_bomb.py', m.TSB_SHA),
                     ('m97_s3_clear_confirm.py', m.M97_SHA), ('m93_shield_sweep.py', m.M93_SHA),
                     ('m89_hard_probe.py', m.M89_SHA)):
            self.assertEqual(m98.sha256(HERE / f), h)

    def test_rule_unchanged(self):
        self.assertEqual((m98.tsb.H, m98.tsb.FALLBACK, m98.tsb.T_BOMB), (30, True, 10))


class Binding(unittest.TestCase):
    def test_constants_per_stage(self):
        for st, g, v, c in ((5, 's5e', 125700, 125790), (6, 's6e', 125800, 125890)):
            m.apply(st, 'cp1')
            self.assertEqual((m98.TASK_ID, m98.STAGE, m98.DIFF, m98.GROUP, m98.CP), ('M104', st, 1, g, 'cp1'))
            self.assertEqual(m98.SEEDS, list(range(v, v + 8)))
            self.assertEqual((m98.CHECK_SEED, m.m89.CHECK_SEED, m.m89.STAGE, m.m89.HARD), (c, c, st, 1))
            self.assertEqual(m.m89.CP1_SEEDS, list(range(v, v + 8)))
            self.assertIs(m98.seed_allowed, m.seed_allowed)
        m.apply(6, 'cp2')
        self.assertEqual((m98.SEEDS, m98.CP), (list(range(42152, 42168)), 'cp2'))
        m.apply(5, 'cp1')

    def test_seeds_in_block_not_crossing(self):
        for st in m.STAGES.values():
            for s in st['val'] + [st['check']]:
                self.assertTrue(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1])
                self.assertFalse(43000 <= s <= 43099 or 125600 <= s <= 125699 or 130000 <= s <= 139999)

    def test_seed_gate(self):
        with mock.patch.object(m, 'prereg_id', return_value=None):
            self.assertTrue(m.seed_allowed(_a(125790, check=True)))
            self.assertTrue(m.seed_allowed(_a(125890, check=True, stage=6, arm='none')))
            self.assertFalse(m.seed_allowed(_a(125890, check=True, stage=5)))
            self.assertFalse(m.seed_allowed(_a(125700)))
            self.assertFalse(m.seed_allowed(_a(125790, check=True, diff=2)))
            self.assertFalse(m.seed_allowed(_a(125790, check=True, arm='s30f')))
            self.assertFalse(m.seed_allowed(_a(125790, check=True, identity=True)))
        with mock.patch.object(m, 'prereg_id', return_value='T-x'):
            with mock.patch.object(m, 'cp1_unambiguous_pass', return_value=False):
                self.assertTrue(m.seed_allowed(_a(125707)))
                self.assertTrue(m.seed_allowed(_a(125807, stage=6, arm='none')))
                self.assertFalse(m.seed_allowed(_a(125807, stage=5)))
                self.assertFalse(m.seed_allowed(_a(125700, stage=3)))
                self.assertFalse(m.seed_allowed(_a(42152, dev=True)))
                self.assertFalse(m.seed_allowed(_a(43000)))
            with mock.patch.object(m, 'cp1_unambiguous_pass', side_effect=lambda s: s == 6):
                self.assertTrue(m.seed_allowed(_a(42152, dev=True, stage=6)))
                self.assertFalse(m.seed_allowed(_a(42152, dev=True, stage=5)))
                self.assertFalse(m.seed_allowed(_a(42152, dev=True, stage=6, arm='none')))
                self.assertFalse(m.seed_allowed(_a(42168, dev=True, stage=6)))

    def test_cp1_gate_per_stage(self):
        ev = [{'kind': 'measurement', 'status': 'succeeded',
               'metrics': {'task': 'M104', 'checkpoint': 'CP1-S5', 'cp1_pass': True, 'cp1_unambiguous': True}}]
        with mock.patch.object(m, '_events', return_value=ev):
            self.assertTrue(m.cp1_unambiguous_pass(5))
            self.assertFalse(m.cp1_unambiguous_pass(6))


class Rules(unittest.TestCase):
    def test_cp1_and_final(self):
        r = m.cp1_rule(0, 0, Fraction(1199), Fraction(1000))
        self.assertTrue(r['falsified'])
        self.assertEqual(m.final_rule(r), 'FALSIFIED')
        r = m.cp1_rule(0, 0, Fraction(1200), Fraction(1000))
        self.assertEqual(m.final_rule(r), 'INDETERMINATE')
        r = m.cp1_rule(1, 1, Fraction(500), Fraction(1000))
        self.assertEqual((r['cp1_pass'], r['cp1_unambiguous'], r['falsified']), (True, False, False))
        r = m.cp1_rule(2, 2, Fraction(500), Fraction(1000))
        self.assertTrue(r['cp1_unambiguous'])
        self.assertEqual(m.final_rule(r, 3, True), 'SUPPORTED')
        self.assertEqual(m.final_rule(r, 3, False), 'INDETERMINATE')
        self.assertEqual(m.final_rule(r, 2, True), 'INDETERMINATE')

    def test_stage_ok(self):
        rec = {'at_reset': 5, 'values': [5], 'snapshots': 10}
        self.assertTrue(m.stage_ok(rec, {'final': {'stage_id': 5}}, 5))
        self.assertFalse(m.stage_ok(rec, {'final': {'stage_id': 6}}, 5))
        self.assertFalse(m.stage_ok(dict(rec, values=[5, 6]), {'final': {'stage_id': 5}}, 5))
        self.assertFalse(m.stage_ok(None, {'final': {'stage_id': 5}}, 5))

    def test_budget_and_specs(self):
        self.assertGreaterEqual(m.CP1_JOB_STOP, 32 * m.EP_WORST)
        self.assertGreaterEqual(m.CP2_JOB_STOP, 16 * m.EP_WORST)
        self.assertLessEqual(m.STEP0_LIMIT + 3 * m.CP1_JOB_STOP + 25_000, m.TOTAL_HARD_STOP)
        self.assertTrue(m.cp2_launch_ok(1_200_000, 2))
        self.assertFalse(m.cp2_launch_ok(1_600_000, 2))
        s = m.specs('cp1', 48500)
        self.assertEqual(len(s), 32)
        self.assertEqual({x[5] for x in s[:16]}, {'bomb'})
        self.assertEqual({x[5] for x in s[16:]}, {'none'})
        s2 = m.specs('cp2', 48700, (6,))
        self.assertTrue(len(s2) == 16 and all(x[2] == 6 and x[5] == 'bomb' and x[6] for x in s2))


if __name__ == '__main__':
    unittest.main()
