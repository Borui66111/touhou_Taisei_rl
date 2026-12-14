"""Tests for research/rsi/m87_shield_distill.py (pure parts; no simulator, no torch)."""
import ast
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m87_shield_distill as m  # noqa: E402

SRC = (HERE / 'm87_shield_distill.py').read_text()


class Seeds(unittest.TestCase):
    def test_lane_b_blocks(self):
        val = [s for _, _, seeds in m.VAL87.values() for s in seeds]
        blocks = [(b, b + m.BLOCK_WIDTH87 - 1) for b in m.BLOCK87.values()]
        for lo, hi in blocks:
            self.assertTrue(119000 <= lo and hi <= 119999)
            self.assertFalse(any(lo <= s <= hi for s in val))
        for (l1, h1), (l2, h2) in zip(blocks, blocks[1:]):
            self.assertLess(h1, l2)
        self.assertEqual(val, list(range(119200, 119208)) + list(range(119300, 119308)) + list(range(119400, 119404)))
        self.assertFalse(set(val) & set(range(42152, 42168)))

    def test_indices(self):
        self.assertEqual((m.START, m.LO, m.HI), (47, 48, 71))
        self.assertEqual(m.HI - m.LO + 1, 24)


class ShieldPatch(unittest.TestCase):
    def _fn(self, name):
        for n in ast.walk(ast.parse(SRC)):
            if isinstance(n, ast.FunctionDef) and n.name == name:
                return n
        raise KeyError(name)

    def test_no_oracle_in_shield_patch(self):
        f = self._fn('install_shield')
        names = {n.attr for n in ast.walk(f) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(f) if isinstance(n, ast.Name)}
        self.assertFalse(names & {'get_state', 'fork', 'fork_lookahead', 'oracle', 'continuation', 'prev'})
        self.assertIn('shield_action', names)
        src = ast.get_source_segment(SRC, f)
        self.assertIn('super().sample(sample_shape)', src)       # the policy sample is always drawn first
        self.assertIn('fail closed', src)

    def test_pins(self):
        import hashlib
        self.assertEqual(hashlib.sha256((HERE / 'tti_shield.py').read_bytes()).hexdigest(), m.TTI_SHIELD_SHA256)
        self.assertEqual(len(m.M75_SHA256), 64)


class Rules(unittest.TestCase):
    @staticmethod
    def vals(ctrl, shield, s3=(9000, 9000, 9000), easy=(4, 4, 4), bombs=0):
        return {p: {'ctrl': {'score': c, 's3_mean': 8000, 'e_clears': 4, 'bombs': 0},
                    'shield': {'score': s, 's3_mean': x, 'e_clears': e, 'bombs': bombs}}
                for p, c, s, x, e in zip(m.PARENTS, ctrl, shield, s3, easy)}

    def test_pass_unambiguous(self):
        r = m.cp1_rule(self.vals([14000] * 3, [15500] * 3))
        self.assertTrue(r['pass'])
        self.assertTrue(r['unambiguous_pass'])

    def test_ratio_fail(self):
        r = m.cp1_rule(self.vals([14000] * 3, [14500] * 3))
        self.assertFalse(r['conditions']['arm_ratio'])

    def test_collapse_and_guard(self):
        floor = m.COLLAPSE * m.INDEX47_S3_VAL[48500]
        self.assertEqual(floor, Fraction(816725, 100) * Fraction(8, 10))
        r = m.cp1_rule(self.vals([14000] * 3, [16000] * 3, s3=(6000, 9000, 9000)))
        self.assertFalse(r['conditions']['no_collapse'])
        r = m.cp1_rule(self.vals([14000] * 3, [16000] * 3, easy=(3, 3, 3)))
        self.assertFalse(r['conditions']['easy_guard'])
        r = m.cp1_rule(self.vals([14000] * 3, [16000] * 3, easy=(4, 3, 3)))
        self.assertTrue(r['conditions']['easy_guard'])
        self.assertFalse(r['unambiguous_by_condition']['easy_guard'])
        self.assertFalse(m.cp1_rule(self.vals([14000] * 3, [16000] * 3, bombs=1))['pass'])

    def test_improved(self):
        r = m.cp1_rule(self.vals([14000] * 3, [17000, 17000, 13000]))
        self.assertEqual(r['improved'], 2)
        self.assertTrue(r['conditions']['improved'])
        self.assertFalse(r['unambiguous_by_condition']['improved'])

    def test_rollout_consistency(self):
        steps = [{'move': 1, 'v31': 3, 'alive': True}, {'move': 5, 'v31': 5, 'alive': True}]
        rows = [[1, 1, 0, None], [2, 5, 1, 4]]
        c = m.check_rollout_rows(steps, rows)
        self.assertTrue(c['ok'])
        self.assertEqual((c['overrides'], c['alive_overrides']), (1, 1))
        self.assertFalse(m.check_rollout_rows(steps, [[1, 1, 0, None], [2, 6, 1, 4]])['ok'])
        self.assertFalse(m.check_rollout_rows([{'move': 1, 'v31': 3, 'alive': True}, {'move': 5, 'v31': 4, 'alive': True}],
                                              rows)['ok'])
        self.assertFalse(m.check_rollout_rows(steps[:1], rows)['ok'])


class CP2(unittest.TestCase):
    @staticmethod
    def vals(c3, s3, nc=(6, 6, 6), ns=(6, 6, 6), e=(16, 16, 16)):
        return {p: {'ctrl': {'s3_values': [a] * 16, 'n_clears': x},
                    'shield': {'s3_values': [b] * 16, 'n_clears': y, 'e_clears': z}}
                for p, a, b, x, y, z in zip(m.PARENTS, c3, s3, nc, ns, e)}

    def test_design_amendment_a(self):
        eps = m.cp2_episodes()
        self.assertEqual(len(eps), 80)                                      # per lineage: CONTROL 32 + ARM 48
        self.assertFalse([e for e in eps if e[0] == 'ctrl' and e[1] == 's1e'])
        self.assertEqual(sum(1 for e in eps if e[0] == 'shield' and e[1] == 's1e'), 16)
        self.assertEqual({e[2] for e in eps}, set(range(42152, 42168)))
        self.assertEqual(m.DEV87['s1n'][:2], (1, 2))
        self.assertEqual((m.CP2_HARD_STOP, m.M87_TOTAL_HARD_STOP, 3 * m.CP2_JOB_HARD_STOP), (3_150_000, 9_650_000, 3_150_000))
        self.assertLessEqual(m.M87_USED_THROUGH_CP1 + m.CP2_HARD_STOP, m.M87_TOTAL_HARD_STOP)

    def test_values(self):
        self.assertEqual(m.value20({'cleared': True, 'alive_frames': 14000, 'frames': 15000}), 20000)
        self.assertEqual(m.value20({'cleared': False, 'alive_frames': 14000, 'frames': 20000}), 14000)
        self.assertEqual(m.value10({'cleared': False, 'alive_frames': 9000, 'frames': 12000}), 10000)
        self.assertEqual(m.value10({'cleared': False, 'alive_frames': 9000, 'frames': 9500}), 9000)

    def test_rule(self):
        self.assertEqual(m.cp2_rule(self.vals((10000,) * 3, (10500,) * 3))['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(self.vals((10000,) * 3, (10499,) * 3))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(self.vals((10000,) * 3, (9999,) * 3))['verdict'], 'FALSIFIED')
        self.assertEqual(m.cp2_rule(self.vals((10000,) * 3, (11000,) * 3, ns=(6, 6, 5)))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(self.vals((10000,) * 3, (11000,) * 3, e=(16, 15, 15)))['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(self.vals((10000,) * 3, (11000,) * 3, e=(16, 15, 14)))['verdict'],
                         'INDETERMINATE')
        r = m.cp2_rule(self.vals((10000, 8000, 12000), (11000, 8000, 12000)))
        self.assertEqual(r['arm_mean_20k']['ctrl'], 10000)
        self.assertEqual(r['s3_ratio'], Fraction(31000, 30000))

    def test_dev_child_gates_first(self):
        f = next(n for n in ast.walk(ast.parse(SRC)) if isinstance(n, ast.FunctionDef) and n.name == 'cmd_dev_episode')
        src = ast.get_source_segment(SRC, f)
        self.assertLess(src.index('addendum_id()'), src.index('m54.cmd_episode'))
        self.assertLess(src.index('index71_model('), src.index('m54.cmd_episode'))
        self.assertIn('DEV_SEEDS', src)


if __name__ == '__main__':
    unittest.main()
