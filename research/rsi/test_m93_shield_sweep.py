"""Tests for research/rsi/tti_shield_ext.py and the pure rules of research/rsi/m93_shield_sweep.py (no simulator).

Step 0 of M93 (brief 2026-12-10-d): the new shield path reads only the policy's observation vector and its own masked
logits / chosen action (AST + poisoned inputs, as M81's tests), and with fallback off and h in {8, 15, 30} it equals
tti_shield.shield_action exactly."""
import ast
import math
import pathlib
import random
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import tti_shield as ts  # noqa: E402
import tti_shield_ext as tx  # noqa: E402

INF = math.inf


def vec(tti):
    x = [0.5] * 612
    for a, t in enumerate(tti):
        x[ts.TTI_OFFSET + a] = 0.0 if t is None else 1.0 - t / 60.0
    return x


class Step0ObservationOnly(unittest.TestCase):
    SRC = (HERE / 'tti_shield_ext.py').read_text()

    def test_imports(self):
        mods = set()
        for n in ast.walk(ast.parse(self.SRC)):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module)
        self.assertEqual(mods - {'__future__'}, {'math', 'tti_shield'})

    def test_no_simulator_names(self):
        tree = ast.parse(self.SRC)
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        banned = {'get_state', 'fork', 'prev', 'native', 'env', 'oracle', 'snapshot', 'continuation', 'step', 'reset',
                  'replay_to', 'fork_lookahead', 'os', 'sys', 'subprocess', 'torch'}
        self.assertFalse(names & banned, names & banned)

    def test_poisoned_inputs(self):
        class Vec:
            def __init__(self, data):
                object.__setattr__(self, 'd', data)

            def __getitem__(self, i):
                return object.__getattribute__(self, 'd')[i]

            def __getattribute__(self, k):
                if k in ('__getitem__', '__class__'):
                    return object.__getattribute__(self, k)
                raise AssertionError(f'shield touched .{k}')
        a, over, _ = tx.shield_action_ext(Vec(vec([5] + [None] * 17)), [1.0] + [0.0] * 17, 0, 45, True)
        self.assertEqual((a, over), (1, True))


class Equivalence(unittest.TestCase):
    def test_equals_m81_rule_for_m81_horizons(self):
        rng = random.Random(9301)
        for _ in range(4000):
            tti = [rng.choice([None, None] + list(range(1, 60))) for _ in range(18)]
            lg = [rng.choice([-INF] + [round(rng.uniform(-3, 3), 3) for _ in range(5)]) for _ in range(18)]
            valid = [i for i in range(18) if lg[i] != -INF]
            if not valid:
                continue
            chosen = rng.choice(valid)
            for h in (8, 15, 30):
                self.assertEqual(tx.shield_action_ext(vec(tti), lg, chosen, h, False),
                                 ts.shield_action(vec(tti), lg, chosen, h))

    def test_fallback_only_when_no_escape(self):
        tti = [10] + [12] * 16 + [20]
        lg = [1.0] + [0.0] * 17
        self.assertEqual(tx.shield_action_ext(vec(tti), lg, 0, 30, False)[:2], (0, False))     # M81: no escape
        a, over, info = tx.shield_action_ext(vec(tti), lg, 0, 30, True)
        self.assertEqual((a, over, info['reason']), (17, True, 'fallback'))                     # latest hit (20)
        # with an escape the fallback arm behaves exactly like M81
        tti2 = [10, None] + [12] * 16
        self.assertEqual(tx.shield_action_ext(vec(tti2), lg, 0, 30, True)[:2], ts.shield_action(vec(tti2), lg, 0, 30)[:2])

    def test_fallback_ties_and_mask(self):
        tti = [10, 20, 20] + [5] * 15
        lg = [3.0, 1.0, 2.0] + [0.0] * 15
        self.assertEqual(tx.shield_action_ext(vec(tti), lg, 0, 30, True)[0], 2)                # tie -> higher logit
        lg2 = [3.0, 1.0, -INF] + [0.0] * 15
        self.assertEqual(tx.shield_action_ext(vec(tti), lg2, 0, 30, True)[0], 1)               # masked never chosen
        tti3 = [5, 10] + [10] * 16
        self.assertEqual(tx.shield_action_ext(vec(tti3), [1.0] + [0.0] * 17, 0, 30, True)[0], 1)  # equal t, logit 0 -> index

    def test_longer_horizons(self):
        tti = [40] + [None] * 17
        lg = [1.0] + [0.0] * 17
        self.assertEqual(tx.shield_action_ext(vec(tti), lg, 0, 30)[:2], (0, False))
        self.assertEqual(tx.shield_action_ext(vec(tti), lg, 0, 45)[:2], (1, True))
        self.assertEqual(tx.shield_action_ext(vec([59] + [None] * 17), lg, 0, 59)[:2], (1, True))
        for bad in (0, 60, 100):
            with self.assertRaises(ValueError):
                tx.shield_action_ext(vec(tti), lg, 0, bad)
        with self.assertRaises(ValueError):
            tx.shield_action_ext(vec(tti), [-INF] + [0.0] * 17, 0, 30)


class Rules(unittest.TestCase):
    @staticmethod
    def st(s3, hard, nclears, ov=Fraction(3, 100), bombs=0):
        return {'s3e': {'mean_value20': Fraction(s3)}, 's1h': {'mean_value20': Fraction(hard)},
                's1n': {'clears': nclears}, 'override_rate': ov, 'bombs': bombs}

    def test_cp1_selection_and_pass(self):
        import m93_shield_sweep as m
        st = {'s30': self.st(12000, 13000, 12), 's45': self.st(13000, 14000, 12),
              's59': self.st(12500, 13800, 12), 's30f': self.st(12100, 13100, 12)}
        r = m.cp1_rule(st)
        self.assertEqual(r['selected_arm'], 's45')
        self.assertTrue(r['pass'])                     # 27000 / 25000 = 1.08 >= 1.04
        self.assertTrue(r['unambiguous_pass'])         # 1.08 >= 1.0608; S3 1.083, Hard 1.077 >= 1.02
        st['s45'] = self.st(13000, 12900, 12)          # Hard below S30
        r = m.cp1_rule(st)
        self.assertEqual(r['selected_arm'], 's59')     # S45 score 25900 < S59 26300
        self.assertTrue(r['pass'])                     # 26300 / 25000 = 1.052 >= 1.04
        self.assertFalse(r['unambiguous_pass'])        # 1.052 < 1.04 x 1.02
        st = {'s30': self.st(12000, 13000, 12), 's45': self.st(12000, 13000, 12),
              's59': self.st(12000, 13000, 12), 's30f': self.st(12000, 13000, 12)}
        r = m.cp1_rule(st)
        self.assertEqual(r['selected_arm'], 's45')     # tie -> S45 first
        self.assertFalse(r['pass'])

    def test_cp1_guards(self):
        import m93_shield_sweep as m
        base = {'s30': self.st(12000, 13000, 12), 's59': self.st(10000, 10000, 12), 's30f': self.st(10000, 10000, 12)}
        r = m.cp1_rule(dict(base, s45=self.st(14000, 14000, 10)))
        self.assertFalse(r['conditions']['normal'])    # 10 < 12 - 1
        r = m.cp1_rule(dict(base, s45=self.st(14000, 14000, 11)))
        self.assertTrue(r['conditions']['normal'])
        self.assertFalse(r['unambiguous_by_condition']['normal'])
        r = m.cp1_rule(dict(base, s45=self.st(14000, 14000, 12, ov=Fraction(16, 100))))
        self.assertFalse(r['conditions']['override'])
        r = m.cp1_rule(dict(base, s45=self.st(14000, 14000, 12, bombs=1)))
        self.assertFalse(r['conditions']['bombs'])

    def test_cp2(self):
        import m93_shield_sweep as m

        def st(s3, hard, n, e, ed, b=0):
            return {'s3e': {'mean_value20': Fraction(s3)}, 's1h': {'mean_value20': Fraction(hard)},
                    's1n': {'clears': n}, 's1e': {'clears': e, 'deaths': ed}, 'bombs': b}
        self.assertEqual(m.S3_SUPPORT, Fraction(13909.5075).limit_denominator(10000))
        self.assertEqual(m.cp2_rule(st(13910, 13053.6, 47, 46, 12))['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(st(13909, 14000, 48, 48, 0))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(st(13247, 14000, 48, 48, 0))['verdict'], 'FALSIFIED')
        self.assertEqual(m.cp2_rule(st(14000, 13053, 48, 48, 0))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(st(14000, 14000, 48, 48, 13))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(st(14000, 14000, 48, 48, 0), cp1_pass=False)['verdict'], 'FALSIFIED')

    def test_value10(self):
        import m93_shield_sweep as m
        self.assertEqual(m.value10({'frames': 12000, 'alive_frames': 11000}), 10000)
        self.assertEqual(m.value10({'frames': 9000, 'alive_frames': 8800}), 8800)


if __name__ == '__main__':
    unittest.main()
