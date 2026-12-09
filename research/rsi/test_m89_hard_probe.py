"""Tests for research/rsi/m89_hard_probe.py (pure parts; no simulator, no torch)."""
import ast
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m89_hard_probe as m  # noqa: E402

SRC = (HERE / 'm89_hard_probe.py').read_text()


def rep(cleared, alive=5000, deaths=3, bombs=0):
    return {'cleared': cleared, 'alive_frames': alive, 'deaths': deaths, 'bombs_used': bombs}


class Seeds(unittest.TestCase):
    def test_blocks(self):
        self.assertEqual(m.CP1_SEEDS, list(range(120000, 120008)))
        self.assertTrue(m.BLOCK[0] <= m.CHECK_SEED <= m.BLOCK[1])
        self.assertNotIn(m.CHECK_SEED, m.CP1_SEEDS)
        self.assertTrue(m.LANE_B[0] <= m.BLOCK[0] and m.BLOCK[1] <= m.LANE_B[1])
        self.assertFalse(set(m.CP1_SEEDS) & set(range(104000, 110000)))
        self.assertFalse(set(m.CP1_SEEDS + m.DEV_SEEDS) & set(range(43000, 43100)))
        self.assertEqual((m.HARD, m.STAGE, m.CAP), (3, 1, 20000))

    def test_budget_lines(self):
        self.assertLessEqual(48 * (m.CAP + m.EP_SLACK), m.CP1_LIMIT)
        self.assertLessEqual(48 * (m.CAP + m.EP_SLACK), m.CP2_LIMIT)
        self.assertLessEqual(m.CHECKS_LIMIT + m.CP1_LIMIT + m.CP2_LIMIT, m.M89_BUDGET)


class Rules(unittest.TestCase):
    def test_value(self):
        self.assertEqual(m.value20(rep(True, 12000)), 20000)
        self.assertEqual(m.value20(rep(False, 12000)), 12000)

    def test_select_and_cp1(self):
        st = {'none': m.arm_stats([rep(True)] * 3 + [rep(False)] * 21),
              'combo': m.arm_stats([rep(True)] * 4 + [rep(False)] * 20)}
        r = m.cp1_rule(st)
        self.assertEqual(r['selected_arm'], 'combo')
        self.assertTrue(r['pass'] and r['unambiguous_pass'])
        st = {'none': m.arm_stats([rep(True)] * 3 + [rep(False, 6000)] * 21),
              'combo': m.arm_stats([rep(True)] * 3 + [rep(False, 5000)] * 21)}
        r = m.cp1_rule(st)
        self.assertEqual(r['selected_arm'], 'none')
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])
        st = {'none': m.arm_stats([rep(False)] * 24), 'combo': m.arm_stats([rep(False)] * 24)}
        self.assertEqual(m.select_arm(st), 'none')          # full tie -> NONE
        self.assertFalse(m.cp1_rule(st)['pass'])
        st = {'none': m.arm_stats([rep(True)] * 5 + [rep(False)] * 19),
              'combo': m.arm_stats([rep(False, bombs=1)] * 24)}
        self.assertFalse(m.cp1_rule(st)['pass'])
        self.assertEqual(m.arm_stats([rep(True, 13000), rep(False, 7000)])['mean_value20'], Fraction(27000, 2))

    def test_cp2(self):
        self.assertEqual(m.cp2_rule(8), 'SUPPORTED')
        self.assertEqual(m.cp2_rule(7), 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(3), 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(2), 'FALSIFIED')
        self.assertEqual(m.cp2_rule(20, cp1_pass=False), 'FALSIFIED')


class Gates(unittest.TestCase):
    def _src(self, name):
        f = next(n for n in ast.walk(ast.parse(SRC)) if isinstance(n, ast.FunctionDef) and n.name == name)
        return ast.get_source_segment(SRC, f)

    def test_episode_gates_before_env(self):
        s = self._src('cmd_episode')
        for g in ('prereg_id()', 'cp1_selected()', 'committed_model_sha', 'SEALED'):
            self.assertLess(s.index(g), s.index('reps = torch_ppo.evaluate'))
        self.assertIn('make_observer(torch_ppo.TaiseiEnv, prefix, HARD', s)
        self.assertIn('force_skill_none=True', s)
        self.assertIn('sampled=False', s)

    def test_v4_unchanged_and_guarded(self):
        s = self._src('_v4_setup')
        self.assertIn("'difficulty': HARD", s)
        self.assertIn('CP1_SEEDS', s)
        self.assertNotIn('DEV_SEEDS', s)


if __name__ == '__main__':
    unittest.main()
