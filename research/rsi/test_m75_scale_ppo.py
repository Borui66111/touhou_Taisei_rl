"""Pure tests for research/rsi/m75_scale_ppo.py (no simulator, no torch)."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m75_scale_ppo as m  # noqa: E402


class Pins(unittest.TestCase):
    def test_pins(self):
        self.assertTrue(m.m68_file_ok())
        self.assertTrue(m.m68.m67_file_ok())
        self.assertTrue(m.m67.m61_file_ok())
        self.assertTrue(m.m67.m65_file_ok())

    def test_recipe_unchanged(self):
        self.assertEqual(m.m61.LR, 1e-4)        # apply() is not called in tests
        self.assertEqual((m.m61.GAMMA, m.m61.GAE_LAMBDA, m.m61.ENTROPY), (0.999, 0.95, 0.01))
        self.assertEqual((m.m61.LAMBDA_AUX, m.m61.AUX_BATCH, m.m61.BUFFER_CAP), (1.0, 64, 200_000))
        self.assertEqual(m.m61.PHASE, 25_088)
        self.assertEqual(m.m61.TRAIN_CAP, {3: 10_000, 1: 20_000})


class Constants(unittest.TestCase):
    def test_brief_constants(self):
        self.assertEqual(m.BLOCK, {48500: 104000, 48600: 105000, 48700: 106000})
        self.assertEqual(m.VAL['s3e'], (3, 1, list(range(107000, 107008))))
        self.assertEqual(m.VAL['s1n'], (1, 2, list(range(107100, 107108))))
        self.assertEqual(m.VAL['s1e'], (1, 1, list(range(107200, 107204))))
        self.assertEqual(m.CP_LAST, {1: 23, 2: 47, 3: 107})
        self.assertEqual(m.START_INDEX, 6)
        self.assertEqual(m.TORCH_SEED_OFFSET, 5_000_000)
        self.assertEqual(m.TOTAL_BUDGET, 16_000_000)
        self.assertEqual((m.CP1_RATIO, m.COLLAPSE, m.GUARD_MARGIN), (Fraction(1), Fraction(8, 10), 2))
        self.assertEqual((m.CP2_RATIO, m.CP2_VS_CP1), (Fraction(105, 100), Fraction(97, 100)))

    def test_budget_lines_cover_worst_cases(self):
        v = 8 * 10_015 + 8 * 20_015 + 4 * 20_015
        self.assertEqual(v, 320_300)
        self.assertGreaterEqual(m.CP0_HARD_STOP, 6 * v + 10_015)
        self.assertGreaterEqual(m.CP1_HARD_STOP, 18 * 25_088 * 3 + 3 * v)
        self.assertGreaterEqual(m.CP2_HARD_STOP, 24 * 25_088 * 3 + 3 * v)
        self.assertGreaterEqual(m.CHECKS_HARD_STOP, 450_000 + 3 * (50_176 + 5 * 25_088) + 2 * 2048)

    def test_stage_schedule_and_seeds(self):
        self.assertEqual([m.stage_of(j) for j in range(6, 12)], [3, 1, 3, 1, 3, 1])
        self.assertEqual(m.stage_of(107), 1)
        self.assertEqual(m.torch_seed(48500, 6), 9_850_006)
        self.assertEqual(m.torch_seed(48700, 107), 9_870_107)
        # M68 CONTROL phases 0-5 used offset 3,000,000 -> no collision with the new seeds
        self.assertNotIn(m.torch_seed(48500, 6), {100 * 48500 + j + 3_000_000 for j in range(12)})

    def test_blocks(self):
        self.assertEqual(m.blocks_ok(), [])
        for lo, hi in m.NEW_BLOCKS:
            self.assertFalse(lo <= 43050 <= hi)
            self.assertTrue(104000 <= lo and hi <= 109999)


class Fifo(unittest.TestCase):
    def test_m54_drop_is_exact(self):
        m54_sizes = [25_000] * 6
        ph = [50_176] + [25_088] * 5                    # M68 phases 0-5 = 175,616
        self.assertFalse(m.m54_droppable(ph))          # index 6 needs 24,384 M54 states
        plan6 = m.m61.buffer_plan(m54_sizes + ph)
        self.assertEqual(plan6[0], (5, 25_000 - 24_384, 25_000))
        ph7 = ph + [25_088]
        self.assertTrue(m.m54_droppable(ph7))
        full = m.m61.buffer_plan(m54_sizes + ph7)
        self.assertTrue(all(i >= 6 for i, _, _ in full))
        dropped = m.m61.buffer_plan(ph7)
        self.assertEqual([(i + 6, a, b) for i, a, b in dropped], full)
        for k in range(8, 40):
            phk = ph + [25_088] * (k - 6)
            self.assertEqual([(i + 6, a, b) for i, a, b in m.m61.buffer_plan(phk)], m.m61.buffer_plan(m54_sizes + phk))


def _v(score, s3, e, bombs=0, fo=0):
    return {'score': Fraction(score), 's3': Fraction(s3), 'e_clears': e, 'bombs': bombs, 'fatal_outward': fo}


REF = {48500: _v('10000', '7000', 4), 48600: _v('9000', '7000', 4), 48700: _v('8000', '6000', 4)}


class CP1(unittest.TestCase):
    def test_pass_unambiguous(self):
        arm = {48500: _v('10500', '7400', 4), 48600: _v('9500', '7100', 4), 48700: _v('8500', '6100', 3)}
        r = m.cp1_check(arm, REF)
        self.assertTrue(r['pass'])
        self.assertTrue(r['unambiguous_pass'])

    def test_score_equal_passes_but_ambiguous(self):
        arm = {48500: _v('10000', '7000', 4), 48600: _v('9000', '7000', 4), 48700: _v('8000', '6000', 4)}
        r = m.cp1_check(arm, REF)
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])        # 0 % margin and guard margin 2 is fine but score is not

    def test_collapse(self):
        arm = {48500: _v('12000', '5599', 4), 48600: _v('9500', '7100', 4), 48700: _v('8500', '6100', 4)}
        r = m.cp1_check(arm, REF)
        self.assertEqual(r['collapsed'], ['48500'])
        self.assertFalse(r['pass'])
        arm[48500] = _v('12000', '5600', 4)
        self.assertTrue(m.cp1_check(arm, REF)['pass'])

    def test_guard(self):
        arm = {48500: _v('10500', '7400', 3), 48600: _v('9500', '7100', 4), 48700: _v('8500', '6100', 3)}
        self.assertTrue(m.cp1_check(arm, REF)['pass'])         # 10 >= 12 - 2
        self.assertFalse(m.cp1_check(arm, REF)['unambiguous_pass'])   # margin 0 counts
        arm[48600] = _v('9500', '7100', 3)
        self.assertFalse(m.cp1_check(arm, REF)['pass'])

    def test_bombs_fatal(self):
        arm = {48500: _v('10500', '7400', 4, bombs=1), 48600: _v('9500', '7100', 4), 48700: _v('8500', '6100', 4)}
        self.assertFalse(m.cp1_check(arm, REF)['pass'])
        arm[48500] = _v('10500', '7400', 4, fo=1)
        self.assertFalse(m.cp1_check(arm, REF)['pass'])


class CP2(unittest.TestCase):
    def test_cp2(self):
        arm = {48500: _v('10600', '7400', 4), 48600: _v('9600', '7100', 4), 48700: _v('8400', '6100', 4)}
        r = m.cp2_check(arm, REF, Fraction('9000'))           # mean 9533.3 vs 1.05 x 9000 = 9450
        self.assertTrue(r['conditions']['score_vs_ref'])
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])               # 0.88 % margin < 2 %
        r = m.cp2_check(arm, REF, Fraction('9900'))           # 0.97 x 9900 = 9603 > 9533
        self.assertFalse(r['conditions']['score_vs_cp1'])
        self.assertFalse(r['pass'])


class Final(unittest.TestCase):
    def test_stage3(self):
        e28 = m.FINAL['e28r_s16']
        self.assertEqual(sum(e28.values(), Fraction(0)) / 3, m.m67.PARENT_S16_ARM)
        hi = {p: Fraction('7500') for p in m.PARENTS}
        self.assertEqual(m.verdict_stage3(hi), 'SUPPORTED')
        self.assertEqual(m.verdict_stage3({p: Fraction('6890.08') for p in m.PARENTS}), 'FALSIFIED')
        self.assertEqual(m.verdict_stage3({p: Fraction('7000') for p in m.PARENTS}), 'INDETERMINATE')
        one_win = {48500: Fraction('9000'), 48600: Fraction('7000'), 48700: Fraction('6200')}   # mean 7400 < 7430.48
        self.assertEqual(m.verdict_stage3(one_win), 'INDETERMINATE')

    def test_normal_guard_h75(self):
        self.assertEqual(m.verdict_normal(34, 79), 'SUPPORTED')
        self.assertEqual(m.verdict_normal(34, 80), 'INDETERMINATE')
        self.assertEqual(m.verdict_normal(29, 50), 'FALSIFIED')
        self.assertTrue(m.guard_final(46, 24, 0, 0))
        self.assertFalse(m.guard_final(45, 24, 0, 0))
        self.assertEqual(m.verdict_h75('SUPPORTED', 'INDETERMINATE', True), 'SUPPORTED')
        self.assertEqual(m.verdict_h75('SUPPORTED', 'INDETERMINATE', False), 'INDETERMINATE')
        self.assertEqual(m.verdict_h75('FALSIFIED', 'FALSIFIED', True), 'FALSIFIED')
        self.assertEqual(m.verdict_h75('SUPPORTED', 'SUPPORTED', True, complete=False), 'INDETERMINATE')


class Resume(unittest.TestCase):
    def test_window_indices(self):
        sizes = [50_176] + [25_088] * 23                   # indices 0..23 -> window for index 24 (CP2 start)
        self.assertEqual(m.window_indices(sizes), list(range(16, 24)))
        self.assertTrue(m.m54_droppable(sizes))
        sizes = [50_176] + [25_088] * 47                   # indices 0..47 -> window for index 48 (CP3 start)
        self.assertEqual(m.window_indices(sizes), list(range(40, 48)))

    def test_resume_budget_covers_window(self):
        self.assertGreaterEqual(m.RESUME_HARD_STOP, 3 * 8 * m.m61.PHASE)

    def test_labels_source(self):
        self.assertIn('m68_ctrl_of_48500', str(m.phase_labels_file(48500, 5)))
        self.assertIn('m75_arm_of_48500', str(m.phase_labels_file(48500, 6)))


if __name__ == '__main__':
    unittest.main()
