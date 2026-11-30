"""Tests for M40 / E22b (research/rsi/e22b_v3m3_aux.py).
Pure tests need only the stdlib (+ numpy where marked); the dispatcher / recompute tests run where numpy (+ torch)
are installed."""
import importlib.util
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import e22b_v3m3_aux as m  # noqa: E402
import idle_audit as ia  # noqa: E402

HAS_NUMPY = importlib.util.find_spec('numpy') is not None
HAS_TORCH = importlib.util.find_spec('torch') is not None and HAS_NUMPY
EVIDENCE = HERE / 'evidence' / 'e22b_v3m3_aux_20261130'
P = m.PARENTS


def d(*v):
    return dict(zip(P, v))


CTRL = (6509.6875, 5125.6875, 6102.5625)


def scaled(*f):
    return d(*(c * x for c, x in zip(CTRL, f)))


class Constants(unittest.TestCase):
    def test_spec(self):
        self.assertEqual((m.SUPPORT_MEAN, m.SUPPORT_MIN, m.MASKOFF_OUTWARD_MAX, m.BUDGET, m.TOTAL_BUDGET, m.MARGIN),
                         (0.05, -0.10, 0.05, 800_000, 2_400_000, 3.0))
        self.assertEqual(m.CONTROL_MEANS, d(*CTRL))
        self.assertEqual(m.EVAL_SEEDS, list(range(42152, 42168)))
        self.assertEqual(m.MASKOFF_SEEDS, list(range(42152, 42160)))
        self.assertEqual(m.V3_SEEDS, (47600, 47601, 47602, 47603))
        self.assertFalse(set(m.V3_SEEDS) & (set(m.EVAL_SEEDS) | m.SEALED))
        self.assertLessEqual(m.N_V3, 100)
        self.assertEqual(m.V3_WORST_PER_STATE, 4440)

    def test_c0_identical(self):
        c0 = json.loads((m.C0_DIR / 'detcheck.json').read_text())
        self.assertTrue(c0['identical'])

    def test_u3_ref_committed(self):
        self.assertAlmostEqual(json.loads(m.M39_RESULT.read_text())['U3_ref'], 0.0036948076980102603, places=12)


class Verdict(unittest.TestCase):
    MO = d(0.004, 0.003, 0.006)

    def test_supported(self):
        v, ev = m.verdict(scaled(1.10, 1.02, 1.05), self.MO, 0, True)
        self.assertEqual(v, 'SUPPORTED')
        self.assertAlmostEqual(ev['mean_rel'], (0.10 + 0.02 + 0.05) / 3)

    def test_mean_too_small(self):
        self.assertEqual(m.verdict(scaled(1.04, 1.04, 1.04), self.MO, 0, True)[0], 'INDETERMINATE')

    def test_one_parent_below_minus_10(self):
        self.assertEqual(m.verdict(scaled(1.20, 1.10, 0.89), self.MO, 0, True)[0], 'INDETERMINATE')

    def test_only_one_improves(self):
        self.assertEqual(m.verdict(scaled(1.30, 0.99, 0.98), self.MO, 0, True)[0], 'INDETERMINATE')

    def test_bombs_block(self):
        self.assertEqual(m.verdict(scaled(1.10, 1.10, 1.10), self.MO, 1, True)[0], 'INDETERMINATE')

    def test_maskoff_outward_blocks(self):
        self.assertEqual(m.verdict(scaled(1.10, 1.10, 1.10), d(0.004, 0.051, 0.0), 0, True)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict(scaled(1.10, 1.10, 1.10), d(0.004, 0.05, 0.0), 0, True)[0], 'SUPPORTED')

    def test_falsified(self):
        self.assertEqual(m.verdict(scaled(1.0, 1.0, 1.0), self.MO, 0, True)[0], 'FALSIFIED')
        self.assertEqual(m.verdict(scaled(1.05, 0.97, 0.97), self.MO, 0, True)[0], 'FALSIFIED')

    def test_incomplete(self):
        self.assertEqual(m.verdict(scaled(0.5, 0.5, 0.5), self.MO, 0, False)[0], 'INDETERMINATE')
        s = scaled(1.2, 1.2, 1.2)
        s.pop(P[0])
        self.assertEqual(m.verdict(s, self.MO, 0, True)[0], 'INDETERMINATE')


class Helpers(unittest.TestCase):
    def test_collapsed_gap_ignores_duplicate_stay(self):
        s = [0.0] * 18
        s[9] = 0.0
        s[4] = -0.5
        for a in range(18):
            if a not in (0, 9, 4):
                s[a] = -10.0
        self.assertEqual(m.collapsed_gap(s), 0.5)
        self.assertTrue(m.is_stay(0) and m.is_stay(9) and not m.is_stay(4))

    def test_fatal_while_safe(self):
        oc = {str(a): {'alive': a != 0} for a in range(18)}
        self.assertTrue(m.fatal_while_safe({'move': 0, 'outcomes': oc}))
        self.assertFalse(m.fatal_while_safe({'move': 3, 'outcomes': oc}))
        none = {str(a): {'alive': False} for a in range(18)}
        self.assertFalse(m.fatal_while_safe({'move': 0, 'outcomes': none}))

    @staticmethod
    def _rollout(n=400, hit_at=(150, 390), seed=1):
        import random
        rng = random.Random(seed)
        steps, deaths, alive = [], 0, True
        for i in range(n):
            move = rng.choice([0, 0, 0, 9, 3, 5])
            sc = [round(rng.uniform(-20, 0), 4) for _ in range(18)]
            alive_now = alive
            post_alive = not (i in hit_at)
            steps.append({'i': i, 'move': move, 'alive': alive_now, 'invulnerable': False, 'pre_deaths': deaths,
                          'post_deaths': deaths, 'scores': sc,
                          'flag': bool(move % 9 == 0 and max(sc) - sc[move] > 5.0)})
            alive = True
        for i in hit_at:           # alive drop at i -> next row not alive
            if i + 1 < n:
                steps[i + 1]['alive'] = False
        return steps

    def test_v3_select_deterministic_and_consistent(self):
        ro = {47600: self._rollout(seed=1), 47601: self._rollout(seed=2)}
        c1, s1, p1 = m.v3_select(ro, n=5)
        c2, s2, p2 = m.v3_select(ro, n=5)
        self.assertEqual((c1, s1, p1), (c2, s2, p2))
        self.assertEqual(set(s1), set(ia.V3_CELLS))
        for c, ks in s1.items():
            self.assertLessEqual(len(ks), 5)
            self.assertEqual(len(ks), min(5, c1['stays'][c]))
        for seed, states in p1.items():
            for st in states:
                self.assertEqual(st['stratum'], 'U' if st['cell'].endswith('/flagged') else 'J')
                self.assertEqual(st['pre_hit'], st['cell'].startswith('pre_hit'))
        self.assertEqual(sum(c1['stays'].values()) + sum(c1['moves'].values()), c1['vulnerable'])

    def test_v3_cells_rejects_flag_mismatch(self):
        st = self._rollout()
        k = next(i for i, r in enumerate(st) if r['alive'] and r['move'] == 0)
        st[k]['flag'] = not st[k]['flag']
        with self.assertRaises(ValueError):
            m.v3_cells(st)


@unittest.skipUnless(HAS_NUMPY, 'numpy needed (risk_aware_scores_geom)')
class Dispatcher(unittest.TestCase):
    def test_reward_score_fn_is_real_e2(self):
        import risk_aware_teacher as rat
        self.assertIs(m._real_e2(), rat.risk_aware_scores)


@unittest.skipUnless(HAS_NUMPY and EVIDENCE.joinpath('result.json').exists(), 'evidence not committed yet')
class Recompute(unittest.TestCase):
    def test_recompute(self):
        import argparse
        self.assertEqual(m.cmd_recompute(argparse.Namespace(evidence_dir=str(EVIDENCE))), 0)


if __name__ == '__main__':
    unittest.main()
