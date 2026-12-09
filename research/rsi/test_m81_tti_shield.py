"""Tests for research/rsi/tti_shield.py and research/rsi/m81_tti_shield.py (pure parts; no simulator, no torch).

Step 0 of M81 (brief 2026-12-09-d, fail closed): the shield reads only the observation vector given to the policy and
the policy's own masked logits / chosen action -- checked here by AST (imports and attribute names) and by calling it
with inputs that raise on any access other than indexing / iteration."""
import ast
import math
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import tti_shield as ts  # noqa: E402
import m81_tti_shield as m  # noqa: E402

INF = math.inf


def vec(tti):
    """A 612-vector whose TTI block encodes the given first-hit frames (None = no hit)."""
    x = [0.5] * 612
    for a, t in enumerate(tti):
        x[ts.TTI_OFFSET + a] = 0.0 if t is None else 1.0 - t / 60.0
    return x


class Step0ObservationOnly(unittest.TestCase):
    SRC = (HERE / 'tti_shield.py').read_text()

    def test_imports_only_math(self):
        tree = ast.parse(self.SRC)
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module)
        self.assertEqual(mods - {'__future__'}, {'math'})

    def test_no_simulator_names(self):
        tree = ast.parse(self.SRC)
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        banned = {'get_state', 'fork', 'prev', 'native', 'env', 'oracle', 'snapshot', 'continuation', 'step', 'reset',
                  'replay_to', 'fork_lookahead', 'os', 'sys', 'subprocess', 'torch'}
        self.assertFalse(names & banned, names & banned)

    def test_poisoned_inputs(self):
        class Vec:
            """Supports only integer indexing (like the policy's input vector); any attribute access raises."""
            def __init__(self, data):
                object.__setattr__(self, 'd', data)

            def __getitem__(self, i):
                return object.__getattribute__(self, 'd')[i]

            def __getattribute__(self, k):
                if k in ('__getitem__', '__class__'):
                    return object.__getattribute__(self, k)
                raise AssertionError(f'shield touched .{k}')
        tti = [5] + [None] * 17
        a, over, _ = ts.shield_action(Vec(vec(tti)), [1.0] + [0.0] * 17, 0, 15)
        self.assertEqual((a, over), (1, True))


class ShieldRule(unittest.TestCase):
    def test_decode(self):
        t = ts.predicted_first_hit(vec([1, 8, 15, 30, 59, None] + [None] * 12))
        self.assertEqual(t[:6], [1, 8, 15, 30, 59, None])
        with self.assertRaises(ValueError):
            ts.predicted_first_hit([0.0] * 552 + [1.5] + [0.0] * 59)

    def test_keep_when_safe(self):
        x = vec([20] + [None] * 17)
        self.assertEqual(ts.shield_action(x, [1.0] + [0.0] * 17, 0, 15)[:2], (0, False))   # 20 > h
        self.assertEqual(ts.shield_action(x, [1.0] + [0.0] * 17, 0, 30)[:2], (1, True))    # 20 <= h = 30

    def test_override_latest_then_logit_order(self):
        tti = [10, 12, None, None, 40] + [9] * 13
        lg = [5.0, 4.0, 1.0, 3.0, 2.0] + [0.0] * 13
        a, over, info = ts.shield_action(vec(tti), lg, 0, 15)
        self.assertEqual((a, over), (3, True))          # actions 2 and 3 predict none; 3 has the higher logit
        self.assertEqual(info['reason'], 'override')

    def test_latest_hit_beats_earlier(self):
        tti = [10, 20, 40] + [5] * 15
        a, over, _ = ts.shield_action(vec(tti), [3.0, 2.0, 1.0] + [0.0] * 15, 0, 15)
        self.assertEqual((a, over), (2, True))

    def test_no_escape_keeps(self):
        tti = [10] + [12] * 17
        a, over, info = ts.shield_action(vec(tti), [1.0] + [0.0] * 17, 0, 15)
        self.assertEqual((a, over, info['reason']), (0, False, 'no_escape'))

    def test_wall_mask_kept(self):
        tti = [10, None] + [12] * 16
        lg = [1.0, -INF] + [0.0] * 16
        a, over, info = ts.shield_action(vec(tti), lg, 0, 15)
        self.assertEqual((a, over), (0, False))         # the only escape is masked
        with self.assertRaises(ValueError):
            ts.shield_action(vec(tti), lg, 1, 15)       # a masked chosen action is refused

    def test_h_choices(self):
        with self.assertRaises(ValueError):
            ts.shield_action(vec([None] * 18), [0.0] * 18, 0, 20)


class Cp1Rules(unittest.TestCase):
    def test_select(self):
        def r(sh15, ov):
            return {'15': {'shield_safe': sh15, 'n': 71}, 'alive': {'overrides': ov, 'n': 400}}
        per = {8: r(40, 10), 15: r(50, 30), 30: r(60, 61)}
        self.assertEqual(m.cp1_select(per), 15)        # h = 30 exceeds 15 % (61/400)
        per = {8: r(50, 10), 15: r(50, 30), 30: r(45, 60)}
        self.assertEqual(m.cp1_select(per), 8)         # tie -> smaller h
        self.assertIsNone(m.cp1_select({8: r(1, 61), 15: r(1, 70), 30: r(1, 99)}))

    def test_rule(self):
        def k(sh, ex, n):
            return {'shield_safe': sh, 'executed_safe': ex, 'n': n}
        base = {'1': k(10, 10, 72), '15': k(49, 38, 71), '60': k(53, 53, 69), 'alive': {'overrides': 60, 'n': 400}}
        g = m.cp1_rule(base)                            # 38 + 0.15 * 71 = 48.65 <= 49
        self.assertTrue(g['pass'])
        self.assertFalse(g['unambiguous_pass'])
        self.assertFalse(m.cp1_rule(dict(base, **{'15': k(48, 38, 71)}))['pass'])
        self.assertFalse(m.cp1_rule(dict(base, **{'1': k(9, 10, 72)}))['pass'])
        self.assertFalse(m.cp1_rule(dict(base, alive={'overrides': 61, 'n': 400}))['pass'])
        g = m.cp1_rule({'1': k(12, 10, 72), '15': k(55, 38, 71), '60': k(55, 53, 69), 'alive': {'overrides': 20, 'n': 400}})
        self.assertTrue(g['unambiguous_pass'])

    def test_plan_cost_and_sample(self):
        hits = [{'cand': 'e24_s3cur_of_48500', 'seed': 42152, 'hit': 100,
                 'safe': {'1': [0], '15': [1], '60': None}}]
        plan = m.cp1_plan(hits, [('e24_s3cur_of_48500', 42152, 7), ('e24_s3cur_of_48600', 42153, 3)])
        self.assertEqual(plan[('e24_s3cur_of_48500', 42152)], [7, 85, 99])
        self.assertEqual(m.cp1_cost(plan), 100 + 4)
        try:
            import numpy  # noqa: F401
        except ImportError:
            return
        pool = [('c', 1, i) for i in range(1000)]
        self.assertEqual(m.alive_sample(pool, 10, 8100), m.alive_sample(pool, 10, 8100))


class Cp2Rules(unittest.TestCase):
    def test_rule(self):
        v = {c: {'none': [5000] * 16, 'shield': [5500] * 16, 'bombs': 0} for c in m.E28R}
        g = m.cp2_rule(v)
        self.assertTrue(g['pass'])
        self.assertEqual(g['arm_ratio'], Fraction(11, 10))
        v[m.E28R[0]]['shield'] = [4800] * 16                       # 0.96 < 0.97 floor
        self.assertFalse(m.cp2_rule(v)['pass'])
        v = {c: {'none': [5000] * 16, 'shield': [5400] * 16, 'bombs': 0} for c in m.E28R}
        self.assertTrue(m.cp2_rule(v)['pass'])                     # exactly 1.08
        self.assertFalse(m.cp2_rule(v)['unambiguous_pass'])
        v[m.E28R[1]]['bombs'] = 1
        self.assertFalse(m.cp2_rule(v)['pass'])

    def test_value(self):
        self.assertEqual(m.episode_value({'truncated': True, 'alive_frames': 9000}), 10_000)
        self.assertEqual(m.episode_value({'truncated': False, 'alive_frames': 9000}), 9000)
        self.assertEqual(m.bombs({'bomb_attempts': 0, 'bomb_uses_confirmed': 0, 'bombs_used': 0}), 0)
        self.assertEqual(m.bombs({'bomb_attempts': 1}), 1)

    def test_seed_blocks(self):
        for s in m.CP2_S3 + m.CP2_N + [m.CHECK_SEED]:
            self.assertTrue(m.BLOCK[0] <= s <= m.BLOCK[1])
            self.assertNotIn(s, m.SEALED)
            self.assertFalse(104000 <= s <= 109999)                # lane A's block


class Run2Addendum(unittest.TestCase):
    """M81 run 2 (supervisor Cycle 50): CP3 split, CP3 rule, report-only mechanism."""

    def test_split_constant_matches_m63(self):
        self.assertEqual(m.m63_split_arm_mean(), m.M63_SPLIT_ARM_MEAN)
        self.assertEqual(m.CP3_SPLIT, list(range(42160, 42168)))
        self.assertTrue(set(m.CP3_SPLIT) <= set(m.CP3_DEV))
        self.assertFalse(set(m.CP3_SPLIT) & set(m.DEV_SEEDS_M59))

    def test_cp3_rule(self):
        good = {c: [7400] * 16 for c in m.E28R}
        split = {c: [7000] * 8 for c in m.E28R}
        easy = {'clears': 47, 'deaths': 24, 'episodes': 48}
        self.assertEqual(m.cp3_rule(good, split, easy, Fraction(11, 10))['verdict'], 'SUPPORTED')
        low_split = {c: [6959] * 8 for c in m.E28R}
        self.assertEqual(m.cp3_rule(good, low_split, easy, Fraction(11, 10))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp3_rule(good, split, dict(easy, clears=46), Fraction(11, 10))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp3_rule(good, split, easy, Fraction(99, 100))['verdict'], 'FALSIFIED')
        bad = {c: [6754] * 16 for c in m.E28R}
        self.assertEqual(m.cp3_rule(bad, split, easy, Fraction(11, 10))['verdict'], 'FALSIFIED')
        edge = {c: [7295] * 16 for c in m.E28R}        # 7,295 < 7,295.377
        self.assertFalse(m.cp3_rule(edge, split, easy, Fraction(11, 10))['conditions']['s3_ratio'])

    def test_trace_mechanism(self):
        # rows [action, before_guard, override, pre_alive, post_alive, pre_deaths]
        tr = [[0, 0, 0, 1, 1, 0], [3, 3, 0, 1, 1, 0], [4, 2, 1, 1, 1, 0], [4, 4, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1],
              [0, 0, 0, 1, 1, 1]]
        r = m.trace_mechanism(tr)
        self.assertEqual(r['alive_decisions'], 5)
        self.assertEqual(r['alive_pairs'], 3)
        self.assertEqual(r['action_changes'], 2)
        self.assertEqual(r['stay'], 2)
        self.assertEqual(r['hits'], 1)
        self.assertEqual(r['overrides'], 1)
        self.assertEqual(r['overrides_then_hit_60'], 1)
        self.assertEqual(m.trace_mechanism(tr, window=1)['overrides_then_hit_60'], 0)


if __name__ == '__main__':
    unittest.main()
