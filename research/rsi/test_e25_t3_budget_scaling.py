#!/usr/bin/env python3
"""Pure tests for research/rsi/e25_t3_budget_scaling.py (M55 / E25) and the opt-in torch_ppo game_seed_block."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))

import e25_t3_budget_scaling as m  # noqa: E402


def cands(clears, means=None, bombs=0, fo=0):
    means = means or m.REF_MEAN
    return {p: {'clears': c, 'mean_alive': means[p], 'bombs': bombs if p == 48500 else 0,
                'fatal_outward': fo if p == 48500 else 0} for p, c in zip(m.PARENTS, clears)}


class TestPure(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(m.PPO_DECISIONS, 301_056)
        self.assertEqual(m.LC_STEPS, (100_352, 200_704))
        self.assertEqual(m.REF_CLEARS, {48500: 11, 48600: 8, 48700: 10})
        self.assertEqual(sum(m.REF_CLEARS.values()), 29)
        self.assertEqual((m.SUPPORT_TOTAL, m.FALSIFY_TOTAL, m.ALIVE_FLOOR), (35, 29, 0.95))
        self.assertEqual(m.HARD_STOP, 1_300_000)

    def test_reference_matches_committed_m51(self):
        r = json.loads((m.M51_DIR / 'result.json').read_text())['primary_maskon']
        for p in m.PARENTS:
            self.assertEqual(r[f'e23_{p}']['clears'], m.REF_CLEARS[p])
            self.assertEqual(r[f'e23_{p}']['mean_alive'], m.REF_MEAN[p])

    def test_seed_audit(self):
        blocks = m.seed_audit()
        self.assertEqual(blocks['e25_48500'], [66500, 67499])
        self.assertEqual(blocks['e25_48600'], [67600, 68599])
        self.assertEqual(blocks['e25_48700'], [68700, 69699])
        old = dict(m.SEED_BASE)
        try:
            m.SEED_BASE[48600] = 67000
            with self.assertRaises(ValueError):
                m.seed_audit()
        finally:
            m.SEED_BASE.clear()
            m.SEED_BASE.update(old)

    def test_verdict_supported(self):
        v, ev = m.verdict(cands([12, 12, 11]), True)
        self.assertEqual(v, 'SUPPORTED')
        self.assertEqual(ev['total_clears'], 35)

    def test_verdict_supported_needs_two_ge_reference(self):
        v, _ = m.verdict(cands([16, 7, 12]), True)          # 35 total, 48600 below ref, 2/3 ge -> SUPPORTED
        self.assertEqual(v, 'SUPPORTED')
        v, _ = m.verdict(cands([21, 7, 9]), True)           # 37 total, only 1/3 ge -> not SUPPORTED
        self.assertEqual(v, 'INDETERMINATE')

    def test_verdict_alive_floor_bombs_wall(self):
        low = dict(m.REF_MEAN)
        low[48700] = 0.949 * m.REF_MEAN[48700]
        self.assertEqual(m.verdict(cands([12, 12, 11], low), True)[0], 'INDETERMINATE')
        ok = dict(m.REF_MEAN)
        ok[48700] = 0.95 * m.REF_MEAN[48700]
        self.assertEqual(m.verdict(cands([12, 12, 11], ok), True)[0], 'SUPPORTED')
        self.assertEqual(m.verdict(cands([12, 12, 11], bombs=1), True)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict(cands([12, 12, 11], fo=1), True)[0], 'INDETERMINATE')

    def test_verdict_falsified(self):
        lower = {p: v - 1 for p, v in m.REF_MEAN.items()}
        self.assertEqual(m.verdict(cands([10, 9, 10], lower), True)[0], 'FALSIFIED')      # 29, all lower
        self.assertEqual(m.verdict(cands([10, 9, 10]), True)[0], 'FALSIFIED')             # equal = "<= reference"
        higher = {p: v + 1 for p, v in m.REF_MEAN.items()}
        self.assertEqual(m.verdict(cands([10, 9, 10], higher), True)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict(cands([10, 10, 10], lower), True)[0], 'INDETERMINATE')  # 30

    def test_verdict_incomplete(self):
        self.assertEqual(m.verdict(cands([16, 16, 16]), False)[0], 'INDETERMINATE')
        c = cands([16, 16, 16])
        del c[48700]
        self.assertEqual(m.verdict(c, True)[0], 'INDETERMINATE')

    def test_clear_as_cap(self):
        ps = [{'won': True, 'alive': 12000}, {'won': False, 'alive': 9000}]
        self.assertEqual(m.clear_as_cap(ps), 14500)

    def test_card_sample(self):
        flags = [i % 3 != 0 for i in range(1000)]
        s1, s2 = m.card_sample(flags), m.card_sample(flags)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 100)
        self.assertTrue(all(flags[i] for i in s1))
        self.assertEqual(s1, sorted(s1))

    def test_worst(self):
        self.assertEqual(m.worst('eval'), 320_000)
        self.assertEqual(m.worst('maskoff'), 80_000)
        self.assertEqual(m.worst('lc'), 160_000)
        # the preregistered blocks fit under the hard stop with the largest E23 step log (140,832)
        self.assertLessEqual(140_832 + m.PPO_DECISIONS + m.worst('eval') + m.worst('maskoff') + m.worst('lc'),
                             m.HARD_STOP)

    def test_start_checkpoints_listed(self):
        for p in m.PARENTS:
            self.assertEqual(len(m.start_sha(p)), 64)


class TestSeedBlock(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest('torch not installed')

    def _train(self, **kw):
        from native_rl import torch_ppo
        from native_rl.env import EnvConfig, REWARD_PRESETS
        cfg = EnvConfig(library_path='/nonexistent', **REWARD_PRESETS['v2.1'])
        return torch_ppo.train(cfg, total_steps=1024, gamma=0.999, policy_type='skill', **kw)

    def test_default_guard_unchanged(self):
        with self.assertRaisesRegex(ValueError, '47000-47999'):
            self._train(game_seed_base=66500)

    def test_block_guards(self):
        for base, blk in ((66500, (66500, 67000)), (42100, (42100, 43200)), (42900, (42900, 43999)),
                          (None, (66500, 67499))):
            with self.assertRaisesRegex(ValueError, 'game_seed_block'):
                self._train(game_seed_base=base, game_seed_block=blk)

    def test_block_accepted_reaches_env(self):
        # a valid block passes the guard; the run then fails only when opening the (nonexistent) library
        with self.assertRaises(Exception) as cm:
            self._train(game_seed_base=66500, game_seed_block=(66500, 67499))
        self.assertNotIn('game_seed_block', str(cm.exception))


if __name__ == '__main__':
    unittest.main()
