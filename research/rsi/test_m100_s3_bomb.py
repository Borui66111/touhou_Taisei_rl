"""Tests for research/rsi/m100_s3_bomb.py (pure parts; no simulator, no torch)."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m100_s3_bomb as m  # noqa: E402

m.apply()
m98 = m.m98


def _a(seed, arm='bomb', cand='m75_arm_of_48500', stage=3, diff=1, dev=False, check=False, identity=False):
    return argparse.Namespace(seed=seed, arm=arm, cand=cand, stage=stage, difficulty=diff, dev=dev, check=check,
                              identity=identity)


class Pins(unittest.TestCase):
    def test_pins_match_files(self):
        for f, h in (('m98_shield_bomb.py', m.M98_SHA), ('tti_shield_bomb.py', m.TSB_SHA),
                     ('m97_s3_clear_confirm.py', m.M97_SHA), ('m93_shield_sweep.py', m.M93_SHA)):
            self.assertEqual(m98.sha256(HERE / f), h)

    def test_rule_is_lane_as(self):
        self.assertEqual((m98.tsb.H, m98.tsb.FALLBACK, m98.tsb.T_BOMB), (30, True, 10))
        self.assertTrue(m98.tsb.bomb_rule(1, 10, 1, 0))
        self.assertFalse(m98.tsb.bomb_rule(1, 11, 1, 0))
        self.assertFalse(m98.tsb.bomb_rule(1, 5, 0, 0))
        self.assertFalse(m98.tsb.bomb_rule(1, 5, 2, 1))
        self.assertFalse(m98.tsb.bomb_rule(0, 5, 2, 0))


class Binding(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((m98.TASK_ID, m98.STAGE, m98.DIFF, m98.GROUP), ('M100', 3, 1, 's3e'))
        self.assertEqual(m98.SEEDS, list(range(125000, 125032)))
        self.assertEqual(m98.CHECK_SEED, 125090)
        self.assertEqual((m98.RATIO_SUPPORT, m98.RATIO_FALSIFY), (Fraction(108, 100), Fraction(102, 100)))
        self.assertEqual((m98.CLEAR_MARGIN, m98.FALSIFY_GAIN), (10, 2))
        self.assertEqual(m98.OUT_DIR.name, 'm100_s3_bomb_20261211')
        self.assertIs(m98.seed_scan, m.seed_scan)
        self.assertEqual(m98.IDENTITY, ('m75_arm_of_48500', 3, 1, 134100))
        for s in m.SEEDS + [m.CHECK_SEED]:
            self.assertTrue(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1])
            self.assertFalse(43000 <= s <= 43099 or 125500 <= s <= 125599 or 130000 <= s <= 139999)

    def test_seed_gate(self):
        with mock.patch.object(m98, 'prereg_id', return_value=None):
            self.assertTrue(m98.seed_allowed(_a(125090, check=True)))
            self.assertFalse(m98.seed_allowed(_a(125000)))
            self.assertTrue(m98.seed_allowed(_a(134100, arm='s30f', identity=True)))
            self.assertFalse(m98.seed_allowed(_a(134100, arm='bomb', identity=True)))
        with mock.patch.object(m98, 'prereg_id', return_value='T-x'):
            self.assertTrue(m98.seed_allowed(_a(125031)))
            self.assertTrue(m98.seed_allowed(_a(125031, arm='s30f')))
            self.assertFalse(m98.seed_allowed(_a(125032)))
            self.assertFalse(m98.seed_allowed(_a(125000, stage=1, diff=3)))
            self.assertFalse(m98.seed_allowed(_a(42152, dev=True)))
            self.assertFalse(m98.seed_allowed(_a(125000, arm='s30')))

    def test_verdict_thresholds(self):
        v = m98.verdict(96, 30, 20, Fraction(1080), Fraction(1000), 30, True, 0)
        self.assertEqual(v['verdict'], 'SUPPORTED')
        self.assertEqual(m98.verdict(96, 30, 20, Fraction(1079), Fraction(1000), 30, True, 0)['verdict'],
                         'INDETERMINATE')
        self.assertEqual(m98.verdict(96, 22, 20, Fraction(1200), Fraction(1000), 22, True, 0)['verdict'], 'FALSIFIED')
        self.assertEqual(m98.verdict(96, 30, 20, Fraction(1019), Fraction(1000), 30, True, 0)['verdict'], 'FALSIFIED')
        self.assertEqual(m98.verdict(96, 30, 20, Fraction(1020), Fraction(1000), 30, True, 0)['verdict'],
                         'INDETERMINATE')
        self.assertEqual(m98.verdict(96, 30, 20, Fraction(1100), Fraction(1000), 30, False, 0)['verdict'],
                         'INDETERMINATE')
        with self.assertRaises(RuntimeError):
            m98.verdict(96, 30, 20, Fraction(1100), Fraction(1000), 30, True, 1)

    def test_specs_both_arms_per_seed(self):
        s = m98.run_specs(48600)
        self.assertEqual(len(s), 64)
        self.assertEqual([x[5] for x in s[:2]], ['bomb', 's30f'])
        self.assertTrue(all(x[0] == 's3e' and x[2] == 3 and x[3] == 1 for x in s))

    def test_genuine_reading(self):
        ep = {'report': {'cleared': True, 'frames': 17000}, 'bombs': 2, 'difficulty_values': [1]}
        obs = {'final': {'episode_status': 2, 'stage_clear': 1, 'game_over': 0, 'practice_mode': 0,
                         'continues_used': 0, 'bombs_used': 2}, 'config_stock': True}
        self.assertTrue(m98.genuine(ep, obs, 'bomb')[0])
        self.assertFalse(m98.genuine(ep, obs, 's30f')[0])
        self.assertFalse(m98.genuine(dict(ep, difficulty_values=[3]), obs, 'bomb')[0])


if __name__ == '__main__':
    unittest.main()
