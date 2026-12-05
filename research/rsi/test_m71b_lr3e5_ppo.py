"""Pure tests for research/rsi/m71b_lr3e5_ppo.py (no simulator, no torch)."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m71b_lr3e5_ppo as m  # noqa: E402


class Pins(unittest.TestCase):
    def test_pins(self):
        self.assertTrue(m.m68_file_ok())
        self.assertTrue(m.m68.m67_file_ok())
        self.assertTrue(m.m67.m61_file_ok())
        self.assertTrue(m.m67.m65_file_ok())

    def test_recipe_lr_and_one_change(self):
        self.assertEqual(m.m61.LR, 1e-4)   # apply() is not called in tests
        self.assertEqual(m.RECIPE_LR, 1e-4)
        self.assertEqual(m.ARM_LR, 3e-5)
        src = (HERE / 'm61_stage3_ppo.py').read_text()
        self.assertIn('LR, GAMMA, GAE_LAMBDA, ENTROPY, ROLLOUT = 1e-4, 0.999, 0.95, 0.01, 512', src)
        self.assertIn('learning_rate=LR', src)

    def test_constants_from_brief(self):
        self.assertEqual((m.CP1_SCORE_FACTOR, m.CP1_NORMAL_CLEARS_MIN, m.COLLAPSE),
                         (Fraction(103, 100), 11, Fraction(8, 10)))
        self.assertEqual((m.CP1_HARD_STOP, m.CP2_HARD_STOP, m.TOTAL_BUDGET), (1_800_000, 1_700_000, 3_500_000))
        self.assertEqual(m.LAST_PHASE, 5)
        self.assertEqual(m.m67.BLOCK, {48500: 97000, 48600: 90000, 48700: 91000})
        self.assertEqual(m.m67.VAL_SEEDS, {3: [96200, 96201, 96202, 96203], 1: [96300, 96301, 96302, 96303]})

    def test_m68_reference(self):
        ref = m.m68_ctrl_reference()
        self.assertEqual(ref['ctrl_val_score'], {48500: 10178.75, 48600: 9198.25, 48700: 12309.5})
        self.assertEqual(ref['ctrl_normal_clears'], {48500: 4, 48600: 1, 48700: 4})
        self.assertAlmostEqual(float(ref['ctrl_mean']), 10562.1667, places=3)
        self.assertAlmostEqual(float(m.CP1_SCORE_FACTOR * ref['ctrl_mean']), 10879.03, places=2)
        self.assertEqual(ref['parent_val_s3'], {48500: 7647.0, 48600: 7497.25, 48700: 6237.0})
        self.assertEqual(ref['ctrl_model_sha256'][48500][:8], '478200d4')
        self.assertEqual(ref['ctrl_model_sha256'][48600][:8], 'e907fad6')
        self.assertEqual(ref['ctrl_model_sha256'][48700][:8], 'd139dfc3')


class LR(unittest.TestCase):
    def test_lr_ok(self):
        self.assertTrue(m.lr_ok([3e-5]))
        self.assertTrue(m.lr_ok([3e-5, 3e-5]))
        self.assertFalse(m.lr_ok([1e-4]))
        self.assertFalse(m.lr_ok([3e-5, 1e-4]))
        self.assertFalse(m.lr_ok([]))


class CP1(unittest.TestCase):
    ref_parent = {48500: Fraction('7647'), 48600: Fraction('7497.25'), 48700: Fraction('6237')}
    ctrl_mean = (Fraction('10178.75') + Fraction('9198.25') + Fraction('12309.5')) / 3

    def test_score_signal(self):
        r = m.cp1_pass({48500: 11000, 48600: 11000, 48700: 11000}, {48500: 3, 48600: 1, 48700: 3},
                       {48500: 7000, 48600: 7000, 48700: 6000}, self.ref_parent, self.ctrl_mean)
        self.assertTrue(r['signal_ok'])
        self.assertTrue(r['pass'])
        self.assertEqual(r['collapsed'], [])

    def test_exact_threshold(self):
        # 10,879.0 (the brief's rounded number) is below 1.03 x 10,562.1667 = 10,879.0317 -> no score signal
        r = m.cp1_pass({48500: Fraction('10879'), 48600: Fraction('10879'), 48700: Fraction('10879')},
                       {48500: 3, 48600: 1, 48700: 3}, {48500: 7000, 48600: 7000, 48700: 6000},
                       self.ref_parent, self.ctrl_mean)
        self.assertFalse(r['signal_ok'])
        self.assertAlmostEqual(r['threshold'], 10879.031666, places=5)

    def test_clears_signal(self):
        r = m.cp1_pass({48500: 9000, 48600: 9000, 48700: 9000}, {48500: 4, 48600: 3, 48700: 4},
                       {48500: 7000, 48600: 7000, 48700: 6000}, self.ref_parent, self.ctrl_mean)
        self.assertTrue(r['signal_ok'])
        self.assertEqual(r['arm_normal_val_clears'], 11)

    def test_collapse(self):
        # floor 0.80 x 7,647 = 6,117.6; 6,117.5 collapses, 6,117.75 does not
        r = m.cp1_pass({48500: 12000, 48600: 12000, 48700: 12000}, {48500: 4, 48600: 4, 48700: 4},
                       {48500: Fraction('6117.5'), 48600: 7000, 48700: 6000}, self.ref_parent, self.ctrl_mean)
        self.assertEqual(r['collapsed'], ['48500'])
        self.assertFalse(r['pass'])
        r = m.cp1_pass({48500: 12000, 48600: 12000, 48700: 12000}, {48500: 4, 48600: 4, 48700: 4},
                       {48500: Fraction('6117.75'), 48600: 7000, 48700: 6000}, self.ref_parent, self.ctrl_mean)
        self.assertTrue(r['pass'])

    def test_ctrl_vs_itself_fails(self):
        r = m.cp1_pass({48500: 10178.75, 48600: 9198.25, 48700: 12309.5}, {48500: 4, 48600: 1, 48700: 4},
                       {48500: 6178.75, 48600: 8198.25, 48700: 8309.5}, self.ref_parent, self.ctrl_mean)
        self.assertFalse(r['pass'])
        self.assertAlmostEqual(r['ratio'], 1.0)


class Final(unittest.TestCase):
    def test_stage3(self):
        c = {p: Fraction(7000) for p in (1, 2, 3)}
        self.assertEqual(m.verdict_stage3({1: Fraction(8000), 2: Fraction(8000), 3: Fraction(7200)}, c), 'SUPPORTED')
        self.assertEqual(m.verdict_stage3({1: Fraction(8000), 2: Fraction(8000), 3: Fraction(7200)}, c, guard=False),
                         'INDETERMINATE')
        self.assertEqual(m.verdict_stage3({p: Fraction(7140) for p in (1, 2, 3)}, c), 'FALSIFIED')   # <= 1.02 x
        self.assertEqual(m.verdict_stage3({p: Fraction(6700) for p in (1, 2, 3)}, {p: Fraction(5000) for p in (1, 2, 3)}),
                         'FALSIFIED')   # < 6,754.979
        self.assertEqual(m.verdict_stage3({p: Fraction(7400) for p in (1, 2, 3)}, c), 'INDETERMINATE')
        self.assertEqual(m.verdict_stage3({1: Fraction(9000), 2: Fraction(6000), 3: Fraction(6000)}, c, complete=False),
                         'INDETERMINATE')

    def test_normal(self):
        self.assertEqual(m.verdict_normal(36, 30, 70), 'SUPPORTED')
        self.assertEqual(m.verdict_normal(36, 30, 80), 'INDETERMINATE')
        self.assertEqual(m.verdict_normal(30, 30, 10), 'FALSIFIED')
        self.assertEqual(m.verdict_normal(29, 20, 10), 'FALSIFIED')
        self.assertEqual(m.verdict_normal(34, 30, 10), 'INDETERMINATE')

    def test_guard(self):
        self.assertTrue(m.guard_ok(45, 30, 0, 0))
        self.assertFalse(m.guard_ok(44, 30, 0, 0))
        self.assertFalse(m.guard_ok(45, 31, 0, 0))
        self.assertFalse(m.guard_ok(48, 0, 1, 0))


class SeedScan(unittest.TestCase):
    def test_declarations_vs_played(self):
        obj = {'seed_scan': {'scan': {'90000': {'first': [[90000, 90999]]}}}, 'game_seeds': [90005, 12],
               'm61_seed_audit': {'forbidden': [[97000, 97999]]}, 'per_seed': [{'seed': 7}]}
        got = list(m._seed_ints(obj))
        decl = [v for kp, v in got if m.is_declaration(kp)]
        played = [v for kp, v in got if not m.is_declaration(kp)]
        self.assertEqual(sorted(decl), [90000, 90999, 97000, 97999])
        self.assertEqual(sorted(played), [7, 12, 90005])


class Telemetry(unittest.TestCase):
    def test_alive_and_updates(self):
        rows = [{'phase': 0, 'critic_only': True, 'finished_episode_alive_frames': [100]},
                {'phase': 0, 'critic_only': False, 'finished_episode_alive_frames': [300],
                 'grad_telemetry': {'minibatches': 32, 'clipped_share': 1.0}},
                {'phase': 1, 'critic_only': False, 'finished_episode_alive_frames': [],
                 'grad_telemetry': {'minibatches': 32, 'clipped_share': 0.5}}]
        al = m.phase_alive_means(rows)
        self.assertEqual(al['0'], {'episodes': 2, 'mean_alive': 200.0})
        self.assertEqual(al['1'], {'episodes': 0, 'mean_alive': None})
        up = m.phase_updates(rows)
        self.assertEqual(up['0'], {'updates': 2, 'ppo_updates': 1, 'clipped_share': 1.0})
        self.assertEqual(up['1']['clipped_share'], 0.5)


if __name__ == '__main__':
    unittest.main()
