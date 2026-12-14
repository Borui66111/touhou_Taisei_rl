"""Tests for research/rsi/m105_s56_cap30.py (pure parts; no simulator, no torch). Run in its own process: importing
m105 rebinds the pinned M104 driver's module constants (as the M99 / M100 / M104 tests do for theirs)."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m105_s56_cap30 as m  # noqa: E402

m104 = m.m104
m98 = m.apply(5, 'cp1')
import m93_shield_sweep as m93  # noqa: E402


def _a(seed, arm='bomb', cand='m75_arm_of_48500', stage=5, diff=1, dev=False, check=False, identity=False):
    return argparse.Namespace(seed=seed, arm=arm, cand=cand, stage=stage, difficulty=diff, dev=dev, check=check,
                              identity=identity)


def _ep(frames, cleared=True, bombs=0):
    return {'report': {'cleared': cleared, 'frames': frames, 'alive_frames': frames}, 'difficulty_values': [1],
            'bombs': bombs, 'difficulty': 1}


def _obs(won=True):
    return {'final': {'episode_status': m.m97.STATUS_WON if won else 0, 'stage_clear': int(won), 'game_over': 0,
                      'practice_mode': 0, 'continues_used': 0, 'bombs_used': 2}, 'config_stock': True}


class Pins(unittest.TestCase):
    def test_pins_match_files(self):
        for f, h in (('m104_s56_easy_bomb.py', m.M104_SHA), ('m100_s3_bomb.py', m.M100_SHA),
                     ('m98_shield_bomb.py', m104.M98_SHA), ('tti_shield_bomb.py', m104.TSB_SHA),
                     ('m97_s3_clear_confirm.py', m104.M97_SHA), ('m93_shield_sweep.py', m104.M93_SHA),
                     ('m89_hard_probe.py', m104.M89_SHA)):
            self.assertEqual(m98.sha256(HERE / f), h)

    def test_rule_unchanged(self):
        self.assertEqual((m98.tsb.H, m98.tsb.FALLBACK, m98.tsb.T_BOMB), (30, True, 10))


class CapRebinds(unittest.TestCase):
    def test_cap_bound_everywhere(self):
        for st in (5, 6):
            m.apply(st, 'cp1')
            self.assertEqual((m93.CAP, m.m89.CAP, m98.CAP, m98.EP_WORST, m98.REPLAY_LIMIT),
                             (30_000, 30_000, 30_000, 30_015, 30_015))
            self.assertIs(m93.value20, m.value_cap)
            self.assertIs(m98.genuine, m.genuine30)
            self.assertIs(m104.apply, m.apply)
        m.apply(5, 'cp1')

    def test_value_cap(self):
        self.assertEqual(m.value_cap({'cleared': True, 'alive_frames': 25_000}), 30_000)
        self.assertEqual(m.value_cap({'cleared': False, 'alive_frames': 25_000}), 25_000)
        self.assertEqual(m.m89.value20({'cleared': True, 'alive_frames': 9}), 30_000)

    def test_genuine30_differs_only_in_cap(self):
        orig = m._ORIG['m98_genuine']
        for fr in (100, 19_999, 20_000, 25_000, 29_999, 30_000, 30_010):
            for won in (True, False):
                for arm in ('bomb', 'none'):
                    ep, ob = _ep(fr), _obs(won)
                    ok30, f30 = m.genuine30(ep, ob, arm, 1)
                    _, f20 = orig(ep, ob, arm, 1)
                    self.assertEqual(set(f30) - {'before_cap'}, set(f20) - {'before_cap'})
                    self.assertEqual('before_cap' in f30, fr >= 30_000)
                    self.assertEqual('before_cap' in f20, fr >= 20_000)
        self.assertTrue(m.genuine30(_ep(25_000), _obs(), 'bomb', 1)[0])
        self.assertFalse(m.genuine30(_ep(25_000), _obs(), 'none', 1)[0])      # NONE: Bombs not allowed (bombs_used 2)
        self.assertFalse(m.genuine30(_ep(25_000), _obs(), 'bomb', 2)[0])      # difficulty must be [1]


class Binding(unittest.TestCase):
    def test_constants_per_stage(self):
        for st, g, v, c in ((5, 's5e', 126000, 126090), (6, 's6e', 126100, 126190)):
            m.apply(st, 'cp1')
            self.assertEqual((m98.TASK_ID, m98.STAGE, m98.DIFF, m98.GROUP, m98.CP), ('M105', st, 1, g, 'cp1'))
            self.assertEqual(m98.SEEDS, list(range(v, v + 8)))
            self.assertEqual((m98.CHECK_SEED, m.m89.CHECK_SEED, m.m89.STAGE, m.m89.HARD), (c, c, st, 1))
            self.assertEqual(m98.OUT_DIR, m.OUT_DIR)
            self.assertIs(m98.seed_allowed, m104.seed_allowed)
            self.assertIs(m98.seed_scan, m.seed_scan)
        m.apply(6, 'cp2')
        self.assertEqual((m98.SEEDS, m98.CP), (list(range(42152, 42168)), 'cp2'))
        m.apply(5, 'cp1')
        self.assertEqual((m104.TASK_ID, m104.PREREG_MARK, m104.JOBS['cp1']), ('M105', 'M105 preregistration',
                                                                              'm105-cp1-20261211'))

    def test_seeds_in_block_not_crossing(self):
        for st in m.STAGES.values():
            for s in st['val'] + [st['check']]:
                self.assertTrue(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1])
                self.assertFalse(43000 <= s <= 43099 or 125000 <= s <= 125999 or 126200 <= s <= 126399
                                 or 136000 <= s <= 136999)

    def test_seed_gate(self):
        with mock.patch.object(m104, 'prereg_id', return_value=None):
            self.assertTrue(m104.seed_allowed(_a(126090, check=True)))
            self.assertTrue(m104.seed_allowed(_a(126190, check=True, stage=6, arm='none')))
            self.assertFalse(m104.seed_allowed(_a(126190, check=True, stage=5)))
            self.assertFalse(m104.seed_allowed(_a(125790, check=True)))
            self.assertFalse(m104.seed_allowed(_a(126000)))
        with mock.patch.object(m104, 'prereg_id', return_value='T-x'):
            with mock.patch.object(m104, 'cp1_unambiguous_pass', return_value=False):
                self.assertTrue(m104.seed_allowed(_a(126007)))
                self.assertTrue(m104.seed_allowed(_a(126107, stage=6, arm='none')))
                self.assertFalse(m104.seed_allowed(_a(125700)))
                self.assertFalse(m104.seed_allowed(_a(42152, dev=True)))
            with mock.patch.object(m104, 'cp1_unambiguous_pass', side_effect=lambda s: s == 6):
                self.assertTrue(m104.seed_allowed(_a(42152, dev=True, stage=6)))
                self.assertFalse(m104.seed_allowed(_a(42152, dev=True, stage=5)))

    def test_cp1_gate_reads_m105_events_only(self):
        ev = [{'kind': 'measurement', 'status': 'succeeded',
               'metrics': {'task': 'M104', 'checkpoint': 'CP1-S5', 'cp1_pass': True, 'cp1_unambiguous': True}},
              {'kind': 'measurement', 'status': 'succeeded',
               'metrics': {'task': 'M105', 'checkpoint': 'CP1-S6', 'cp1_pass': True, 'cp1_unambiguous': True}}]
        with mock.patch.object(m104, '_events', return_value=ev):
            self.assertFalse(m104.cp1_unambiguous_pass(5))
            self.assertTrue(m104.cp1_unambiguous_pass(6))


class Rules(unittest.TestCase):
    def test_rules_unchanged_from_m104(self):
        r = m104.cp1_rule(0, 0, Fraction(1199), Fraction(1000))
        self.assertEqual(m104.final_rule(r), 'FALSIFIED')
        r = m104.cp1_rule(1, 1, Fraction(500), Fraction(1000))
        self.assertEqual((r['cp1_pass'], r['cp1_unambiguous']), (True, False))
        r = m104.cp1_rule(2, 2, Fraction(500), Fraction(1000))
        self.assertEqual(m104.final_rule(r, 3, True), 'SUPPORTED')
        self.assertEqual(m104.final_rule(r, 2, True), 'INDETERMINATE')

    def test_budget_and_specs(self):
        self.assertGreaterEqual(m.CP1_JOB_STOP, 16 * m.EP_WORST)      # all BOMB episodes fit; NONE cut first
        self.assertGreaterEqual(m.CP2_JOB_STOP, 16 * m.EP_WORST)
        self.assertEqual((m104.CP1_JOB_STOP, m104.CP2_JOB_STOP, m104.EP_WORST), (700_000, 490_000, 30_015))
        self.assertLessEqual(m.STEP0_LIMIT + 3 * m.CP1_JOB_STOP + 3 * m.CP2_JOB_STOP, m.TOTAL_HARD_STOP)
        self.assertGreaterEqual(m.STEP0_LIMIT, 6 * m.EP_WORST)
        self.assertTrue(m.cp2_launch_ok(1_400_000, 2))
        self.assertFalse(m.cp2_launch_ok(1_600_000, 2))
        s = m104.specs('cp1', 48500)
        self.assertEqual(len(s), 32)
        self.assertEqual({x[5] for x in s[:16]}, {'bomb'})
        self.assertEqual({x[5] for x in s[16:]}, {'none'})
        self.assertEqual(sorted({x[4] for x in s}), list(range(126000, 126008)) + list(range(126100, 126108)))

    def test_request_breakdown(self):
        b = {'life_losses': [{'step': 100, 'stock_before': 3}, {'step': 300, 'stock_before': 2}],
             'requests': [[1], [2], [3]],
             'bombs': [{'step': 90, 'bombs_used_delta': 1, 'alive': [True, True]},
                       {'step': 120, 'bombs_used_delta': 0, 'alive': [False, False]},
                       {'step': 101, 'bombs_used_delta': 1, 'alive': [False, True]}]}
        r = m.bomb_request_breakdown([b])
        self.assertEqual((r['alive_confirmed'], r['dead_no_effect'], r['dead_confirmed']), (1, 1, 1))
        self.assertEqual(r['dead_no_effect_steps_since_life_loss'], [20])
        self.assertEqual(r['life_losses_stock_gt0_no_confirmed_bomb_prior_30'], 1)


if __name__ == '__main__':
    unittest.main()
