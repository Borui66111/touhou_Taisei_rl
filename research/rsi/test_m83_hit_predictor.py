"""Tests for research/rsi/m83_hit_predictor.py (pure parts; no simulator, no torch). numpy-dependent groups skip when
numpy is missing (they run in the torch step of the workflow)."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'fanout'))
import m83_hit_predictor as m  # noqa: E402
import plan  # noqa: E402

try:
    import numpy  # noqa: F401
    HAVE_NP = True
except ImportError:
    HAVE_NP = False


class Seeds(unittest.TestCase):
    def test_blocks(self):
        alls = [s for c in m.E28R for s in m.TRAIN[c] + m.HELD[c]]
        self.assertEqual(len(alls), 42)
        self.assertEqual(len(set(alls)), 42)
        self.assertEqual(sorted(s for c in m.E28R for s in m.TRAIN[c]), list(range(116000, 116030)))
        self.assertEqual(sorted(s for c in m.E28R for s in m.HELD[c]), list(range(117000, 117012)))
        for s in alls + m.CL_SEEDS + [m.CHECK_SEED]:
            self.assertTrue(m.BLOCK[0] <= s <= m.BLOCK[1])
            self.assertNotIn(s, m.SEALED)
            self.assertNotIn(s, m.DEV)
        self.assertFalse(set(m.CL_SEEDS) & set(alls))
        self.assertNotIn(m.CHECK_SEED, alls + m.CL_SEEDS)

    def test_allowed(self):
        self.assertTrue(m.allowed_seed(116000))
        self.assertFalse(m.allowed_seed(116500))
        self.assertTrue(m.allowed_seed(116500, check=True))
        self.assertFalse(m.allowed_seed(43000))
        self.assertFalse(m.allowed_seed(42160))
        self.assertFalse(m.allowed_seed(105000))
        self.assertEqual(m.child_of_seed(116015), m.E28R[1])
        self.assertEqual(m.child_of_seed(117011), m.E28R[2])


class Pure(unittest.TestCase):
    def test_pack(self):
        x = [0.0, 1.5, -2.25, 1e-3] * 153
        y = m.unpack_x(m.pack_x(x))
        self.assertEqual(len(y), 612)
        self.assertEqual(y[:3], [0.0, 1.5, -2.25])
        self.assertAlmostEqual(y[3], 1e-3, places=6)

    def test_decode_tti(self):
        v = [0.0] * 18
        v[3] = 1 - 10 / 60
        v[5] = 1 - 59 / 60
        t = m.decode_tti(v)
        self.assertEqual(t[3], 10)
        self.assertEqual(t[5], 59)
        self.assertEqual(sum(1 for q in t if q), 2)

    def test_hits(self):
        self.assertTrue(m.true_hit(30))
        self.assertFalse(m.true_hit(31))
        self.assertFalse(m.true_hit(None))
        self.assertTrue(m.v1_hit(1))
        self.assertTrue(m.v1_hit(30))
        self.assertFalse(m.v1_hit(0))
        self.assertFalse(m.v1_hit(31))

    def test_confusion_threshold(self):
        c = m.confusion([True, False, True, False], [True, True, False, False])
        self.assertEqual(c, {'tp': 1, 'misses': 1, 'false_alarms': 1, 'tn': 1})
        self.assertEqual(m.threshold_from_slice([0.9, 0.1, 0.5, 0.7], 2), 0.5)
        self.assertEqual(m.threshold_from_slice([0.9, 0.1], 5), 0.0)
        neg = [0.9, 0.1, 0.5, 0.7]
        tau = m.threshold_from_slice(neg, 2)
        self.assertEqual(sum(1 for p in neg if p > tau), 2)

    def test_cp1_rule(self):
        v1 = {'misses': 100, 'false_alarms': 200, 'tp': 0, 'tn': 0}
        self.assertTrue(m.cp1_rule({'misses': 60, 'false_alarms': 220}, v1)['pass'])
        self.assertFalse(m.cp1_rule({'misses': 61, 'false_alarms': 100}, v1)['pass'])
        self.assertFalse(m.cp1_rule({'misses': 10, 'false_alarms': 221}, v1)['pass'])
        r = m.cp1_rule({'misses': 60, 'false_alarms': 220}, v1)
        self.assertFalse(r['unambiguous_pass'])
        self.assertTrue(m.cp1_rule({'misses': 50, 'false_alarms': 200}, v1)['unambiguous_pass'])
        self.assertEqual(r['miss_ratio'], Fraction(3, 5))

    def test_auc(self):
        self.assertEqual(m.auc([0.1, 0.4, 0.35, 0.8], [False, False, True, True]), 0.75)
        self.assertEqual(m.auc([0.5, 0.5], [False, True]), 0.5)
        self.assertIsNone(m.auc([0.5], [True]))

    def test_fidelity_action(self):
        self.assertEqual(m.fidelity_action([None] * 18), 0)
        t = [None] * 18
        t[4], t[7] = 20, 12
        self.assertEqual(m.fidelity_action(t), 7)

    def test_slice(self):
        self.assertEqual(sum(m.slice_mask(3000)), 300)


@unittest.skipUnless(HAVE_NP, 'numpy')
class Selection(unittest.TestCase):
    def rows(self):
        import random
        rnd = random.Random(1)
        out = {}
        for c in m.E28R:
            for s in m.TRAIN[c] + m.HELD[c]:
                n = 400
                out[(c, s)] = [{'k': k, 'alive': rnd.random() < 0.95, 'invulnerable': rnd.random() < 0.05,
                                'tti': [rnd.choice([0, 0, 0, 12]) for _ in range(18)]} for k in range(n)]
        return out

    def test_select(self):
        r = self.rows()
        a, pa = m.select_states(r)
        b, _ = m.select_states(r)
        self.assertEqual(a, b)
        self.assertEqual(len(a['train']), 3000)
        self.assertEqual(len(a['held']), 600)
        self.assertEqual(sum(1 for e in a['train'] if e[3] == 'hazard'), 1500)
        self.assertEqual(sum(1 for e in a['held'] if e[3] == 'hazard'), 300)
        keys = [tuple(e[:3]) for e in a['train'] + a['held']]
        self.assertEqual(len(keys), len(set(keys)))
        for c, s, k, kind in a['train']:
            self.assertIn(s, m.TRAIN[c])
            row = r[(c, s)][k]
            self.assertTrue(m.eligible(row))
            if kind == 'hazard':
                self.assertTrue(m.hazard(row))
        for c, s, k, kind in a['held']:
            self.assertIn(s, m.HELD[c])
        f = m.fidelity_states(a)
        self.assertEqual(len(f), 20)
        self.assertEqual(f, m.fidelity_states(a))


class FanoutSpec(unittest.TestCase):
    def test_spec_allowed(self):
        spec = {'job_id': 'm83-rollouts-20261209', 'entry': 'research/rsi/m83_hit_predictor.py', 'timeout_minutes': 120,
                'label_procs': 4, 'matrix': [{'name': f'roll-{p}', 'args': ['m83-rollouts', '--cand', f'e28r_s3ppo_of_{p}']}
                                             for p in m.PARENTS]}
        self.assertEqual(plan.validate(spec), [])
        self.assertEqual(m.rollout_dir(m.E28R[0]).name, 'roll-48500')
        self.assertEqual(m.label_dir(m.E28R[2]).name, 'label-48700')
        bad = dict(spec, matrix=[{'name': 'x', 'args': ['rollout', '--cand', 'e28r_s3ppo_of_48500']}])
        self.assertTrue(plan.validate(bad))


class LearnedRule(unittest.TestCase):
    def test_rule(self):
        inf = float('-inf')
        lg = [0.0] * 18
        lg[2] = 5.0
        p = [0.9] * 18
        self.assertEqual(m.learned_shield_action(p, lg, 2, 0.5), (2, False))       # no escape
        p[7], p[9] = 0.1, 0.1
        lg[9] = 1.0
        self.assertEqual(m.learned_shield_action(p, lg, 2, 0.5), (9, True))        # tie -> higher logit
        p2 = list(p)
        p2[2] = 0.4
        self.assertEqual(m.learned_shield_action(p2, lg, 2, 0.5), (2, False))      # chosen not in danger
        lg2 = list(lg)
        lg2[9] = inf
        self.assertEqual(m.learned_shield_action(p, lg2, 2, 0.5), (7, True))       # masked escape ignored
        lg3 = list(lg2)
        lg3[7] = inf
        self.assertEqual(m.learned_shield_action(p, lg3, 2, 0.5), (2, False))
        with self.assertRaises(ValueError):
            m.learned_shield_action(p, lg3, 7, 0.5)


if __name__ == '__main__':
    unittest.main()
