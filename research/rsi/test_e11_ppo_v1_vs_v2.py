#!/usr/bin/env python3
"""Source tests for e11_ppo_v1_vs_v2.py (pure helpers; no simulator, no torch)."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import e11_ppo_v1_vs_v2 as e11  # noqa: E402

SEEDS = e11.TRAIN_SEEDS
PASS = {s: 'PASS' for s in SEEDS}
ZERO = {s: 0 for s in SEEDS}


def means(v1, v2):
    return {'v1': dict(zip(SEEDS, v1)), 'v2': dict(zip(SEEDS, v2))}


class Verdict(unittest.TestCase):
    def test_supported(self):
        self.assertEqual(e11.verdict(means([1000, 1000, 1000], [1500, 1600, 1500]), PASS, ZERO, True)[0], 'SUPPORTED')

    def test_supported_needs_freeze_and_wall(self):
        m = means([1000, 1000, 1000], [2000, 2000, 2000])
        self.assertEqual(e11.verdict(m, {**PASS, 48900: 'FAIL'}, ZERO, True)[0], 'INDETERMINATE')
        self.assertEqual(e11.verdict(m, PASS, {**ZERO, 49000: 2}, True)[0], 'INDETERMINATE')
        self.assertEqual(e11.verdict(m, PASS, {**ZERO, 49000: 1}, True)[0], 'SUPPORTED')

    def test_ratio_boundaries(self):
        self.assertEqual(e11.verdict(means([1000] * 3, [1499, 1500, 1500]), PASS, ZERO, True)[0], 'INDETERMINATE')
        self.assertEqual(e11.verdict(means([1000] * 3, [1100] * 3), PASS, ZERO, True)[0], 'FALSIFIED')
        self.assertEqual(e11.verdict(means([1000] * 3, [1101] * 3), PASS, ZERO, True)[0], 'INDETERMINATE')

    def test_two_losses_falsify(self):
        self.assertEqual(e11.verdict(means([1000, 1000, 1000], [999, 999, 5000]), PASS, ZERO, True)[0], 'FALSIFIED')
        self.assertEqual(e11.verdict(means([1000, 1000, 1000], [1000, 999, 5000]), PASS, ZERO, True)[0],
                         'INDETERMINATE')  # a tie is not a loss, nor a win

    def test_incomplete(self):
        self.assertEqual(e11.verdict(None, None, None, False)[0], 'INDETERMINATE')


class Helpers(unittest.TestCase):
    def test_divergence(self):
        a = [{'action_index': i, 'movement_action': m} for i, m in enumerate([0, 1, 2, 3])]
        b = [{'action_index': i, 'movement_action': m} for i, m in enumerate([0, 1, 4])]
        self.assertEqual(e11.divergence_step(a, b), 2)
        self.assertIsNone(e11.divergence_step(a, a[:2]))

    def test_shaping_share(self):
        self.assertAlmostEqual(e11.shaping_share({'survival': 90.0, 'death': -9.0, 'shaping': 1.0}), 0.01)
        self.assertEqual(e11.shaping_share({}), 0.0)

    def test_protocol_constants(self):
        self.assertEqual(e11.S, 29.4489)
        self.assertTrue(set(e11.EVAL_SEEDS).isdisjoint(e11.SEALED))
        self.assertEqual(e11.EVAL_SEEDS, list(range(42152, 42160)))
        self.assertLessEqual(e11.TRAIN_DECISIONS + len(e11.EVAL_SEEDS) * e11.MAX_EPISODE, e11.CAP)
        self.assertTrue(47000 <= e11.GAME_SEED_BASE <= 47999)
        self.assertEqual(e11.ARM_CFG['v1'], dict(gamma=0.995, entropy_coef=0.01, movement_mask=False, env={}))
        self.assertEqual(e11.ARM_CFG['v2']['gamma'], 0.999)
        self.assertEqual(e11.ARM_CFG['v2']['env']['shaping_gamma'], 0.999)
        self.assertTrue(e11.ARM_CFG['v2']['movement_mask'])


if __name__ == '__main__':
    unittest.main()
