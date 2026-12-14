"""Tests for research/rsi/m101_s3_normal_probe.py (pure parts; no simulator, no torch)."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m101_s3_normal_probe as m  # noqa: E402


def _a(seed, arm='s30', cand='m75_arm_of_48500', stage=3, diff=2, dev=False, check=False, identity=False):
    return argparse.Namespace(seed=seed, arm=arm, cand=cand, stage=stage, difficulty=diff, dev=dev, check=check,
                              identity=identity)


class Constants(unittest.TestCase):
    def test_seeds(self):
        self.assertEqual(m.CP1_SEEDS, list(range(125500, 125508)))
        self.assertEqual(m.CHECK_SEED, 125590)
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))
        self.assertTrue(m.SCAN_BLOCK[0] <= min(m.CP1_SEEDS) and m.CHECK_SEED <= m.SCAN_BLOCK[1])
        self.assertTrue(m.LANE_B[0] <= m.SCAN_BLOCK[0] and m.SCAN_BLOCK[1] <= m.LANE_B[1])
        for s in m.CP1_SEEDS + [m.CHECK_SEED]:
            self.assertFalse(s in m.SEALED or 124000 <= s <= 124099 or 125000 <= s <= 125099)
        self.assertEqual((m.STAGE, m.NORMAL, m.ARM), (3, 2, 's30'))

    def test_budget(self):
        self.assertGreaterEqual(m.JOB_HARD_STOP, 16 * m.EP_WORST)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (1_500_000, 1_800_000))
        self.assertTrue(m.cp2_launch_ok(m.STEP0_LIMIT + 3 * 140_000))
        self.assertFalse(m.cp2_launch_ok(m.STEP0_LIMIT + 3 * m.JOB_HARD_STOP))

    def test_pins_match_files(self):
        for f, h in (('m97_s3_clear_confirm.py', m.M97_SHA), ('m93_shield_sweep.py', m.M93_SHA),
                     ('m89_hard_probe.py', m.M89_SHA)):
            self.assertEqual(m.m97.sha256(HERE / f), h)


class Rules(unittest.TestCase):
    def test_cp1(self):
        r = m.cp1_rule(1, 0, Fraction(9000), Fraction(5000))
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous'])
        r = m.cp1_rule(2, 0, Fraction(9000), Fraction(5000))
        self.assertTrue(r['pass'] and r['unambiguous'])
        self.assertFalse(m.cp1_rule(3, 1, Fraction(9000), Fraction(5000))['pass'])
        self.assertEqual(m.cp1_rule(0, 0, Fraction(5999), Fraction(5000))['verdict_if_stop'], 'FALSIFIED')
        self.assertEqual(m.cp1_rule(0, 0, Fraction(6000), Fraction(5000))['verdict_if_stop'], 'INDETERMINATE')
        self.assertEqual(m.cp1_rule(1, 2, Fraction(1000), Fraction(5000))['verdict_if_stop'], 'INDETERMINATE')

    def test_cp2(self):
        self.assertEqual(m.cp2_rule(3, True), 'SUPPORTED')
        self.assertEqual(m.cp2_rule(3, False), 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(2, True), 'INDETERMINATE')

    def test_death_decisions(self):
        tr = [[0, 0, 0, 1, 1, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 0, 1]]
        self.assertEqual(m.death_decisions(tr), [1, 4])

    def test_value20(self):
        self.assertEqual(m.value20({'cleared': True, 'alive_frames': 17000}), 20000)
        self.assertEqual(m.value20({'cleared': False, 'alive_frames': 9000}), 9000)


class Gates(unittest.TestCase):
    def test_combo_gate(self):
        with mock.patch.object(m, 'prereg_id', return_value=None), \
                mock.patch.object(m, 'cp1_unambiguous_pass', return_value=False):
            self.assertTrue(m.combo_allowed(_a(125590, check=True)))
            self.assertFalse(m.combo_allowed(_a(125500)))
            self.assertFalse(m.combo_allowed(_a(125591, check=True)))
            self.assertTrue(m.combo_allowed(_a(108000, cand='m75_arm_of_48600', diff=1, identity=True)))
            self.assertFalse(m.combo_allowed(_a(108000, cand='m75_arm_of_48500', diff=1, identity=True)))
        with mock.patch.object(m, 'prereg_id', return_value='T-x'), \
                mock.patch.object(m, 'cp1_unambiguous_pass', return_value=False):
            self.assertTrue(m.combo_allowed(_a(125507)))
            self.assertFalse(m.combo_allowed(_a(125508)))
            self.assertFalse(m.combo_allowed(_a(125500, diff=1)))
            self.assertFalse(m.combo_allowed(_a(125500, arm='s30f')))
            self.assertFalse(m.combo_allowed(_a(42152, dev=True)))
            self.assertFalse(m.combo_allowed(_a(43000)))
        with mock.patch.object(m, 'prereg_id', return_value='T-x'), \
                mock.patch.object(m, 'cp1_unambiguous_pass', return_value=True):
            self.assertTrue(m.combo_allowed(_a(42152, dev=True)))
            self.assertFalse(m.combo_allowed(_a(43005, dev=True)))

    def test_none_gate(self):
        with mock.patch.object(m, 'prereg_id', return_value='T-x'):
            self.assertTrue(m.none_allowed(_a(125500, arm='none')))
            self.assertTrue(m.none_allowed(_a(125590, arm='none', check=True)))
            self.assertFalse(m.none_allowed(_a(42152, arm='none', dev=True)))
            self.assertFalse(m.none_allowed(_a(125500, arm='none', diff=1)))

    def test_apply_rebinds_constants_only(self):
        m.apply()
        self.assertEqual((m.m97.TASK_ID, m.m97.EASY, m.m97.SEEDS), ('M101', 2, m.CP1_SEEDS))
        self.assertIs(m.m97.seed_allowed, m.combo_allowed)
        self.assertEqual((m.m89.STAGE, m.m89.HARD, m.m89.DEV_SEEDS), (3, 2, []))
        ok, failed = m.m97.genuine_clear(
            {'report': {'cleared': True, 'frames': 18000}, 'bombs': 0, 'difficulty_values': [2]},
            {'final': {'episode_status': 2, 'stage_clear': 1, 'game_over': 0, 'practice_mode': 0, 'continues_used': 0,
                       'bombs_used': 0}, 'config_stock': True})
        self.assertTrue(ok, failed)
        ok, failed = m.m97.genuine_clear(
            {'report': {'cleared': True, 'frames': 18000}, 'bombs': 0, 'difficulty_values': [1]},
            {'final': {'episode_status': 2, 'stage_clear': 1, 'game_over': 0, 'practice_mode': 0, 'continues_used': 0,
                       'bombs_used': 0}, 'config_stock': True})
        self.assertFalse(ok)

    def test_specs(self):
        s = m.cp1_specs(48600)
        self.assertEqual(len(s), 16)
        self.assertEqual([x[2] for x in s[:8]], ['s30'] * 8)
        self.assertEqual([x[2] for x in s[8:]], ['none'] * 8)
        self.assertTrue(all(x[3] for x in m.cp2_specs(48700)))
        self.assertEqual(len(m.cp2_specs(48700)), 16)


if __name__ == '__main__':
    unittest.main()
