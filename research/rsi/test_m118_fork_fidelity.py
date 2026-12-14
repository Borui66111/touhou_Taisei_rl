"""Tests for research/rsi/m118_fork_fidelity.py (M118: S5/S6 fork-fidelity diagnosis; pure geometry, classes, decision
rule, declared sample)."""
import importlib.util
import math
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m118_fork_fidelity as m  # noqa: E402

PROJ = {'kind': 'projectile', 'id': 7}


def ref(t_const=None, t_exact=None, present=True, d=11):
    return {'d': d, 't_const': t_const, 't_exact': t_exact, 'killer_present': present}


class Geometry(unittest.TestCase):
    def test_ellipse_metric(self):
        self.assertAlmostEqual(m.ellipse_metric(0, 0, 0, 0, 6, 12, 0.0), 0.0)
        # on the boundary of a circle of diameter 6 (axes 6, 6): radius 3 -> metric 0.25 (contact)
        self.assertAlmostEqual(m.ellipse_metric(3, 0, 0, 0, 6, 6, 0.3), 0.25)
        self.assertGreater(m.ellipse_metric(10, 0, 0, 0, 6, 6, 0.0), 0.25)
        self.assertEqual(m.ellipse_metric(0, 0, 0, 0, 0, 6, 0.0), math.inf)

    def test_seg_dist(self):
        self.assertAlmostEqual(m.seg_dist(0, 5, -10, 0, 10, 0), 5.0)
        self.assertAlmostEqual(m.seg_dist(13, 4, -10, 0, 10, 0), 5.0)
        self.assertAlmostEqual(m.seg_dist(1, 1, 0, 0, 0, 0), math.sqrt(2))

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'obs_tskill3 needs numpy (absent in the light CI job)')
    def test_exact_path(self):
        from native_rl import obs_tskill3 as t3
        p = m.exact_path(240.0, 300.0, [0, 4, 4], 4)          # stay, right, right, (held) right
        self.assertEqual(p[0], (240.0, 300.0))
        self.assertAlmostEqual(p[1][0], 240.0 + t3.SPEED_UNFOCUSED)
        self.assertAlmostEqual(p[3][0], 240.0 + 3 * t3.SPEED_UNFOCUSED)
        q = m.exact_path(t3.X_MAX - 1, 300.0, [4] * 3, 3)       # clamped at the wall every step
        self.assertTrue(all(x == t3.X_MAX for x, _ in q))
        # held action == obs_tskill3.player_paths for that action (before any clamp)
        pp = t3.player_paths(240.0, 300.0, horizon=5)
        for a in (1, 6, 13):
            e = m.exact_path(240.0, 300.0, [a], 5)
            for t in range(5):
                self.assertAlmostEqual(e[t][0], pp[a, t, 0])
                self.assertAlmostEqual(e[t][1], pp[a, t, 1])


class Classes(unittest.TestCase):
    def test_predicts(self):
        self.assertTrue(m.predicts(11, 11))
        self.assertTrue(m.predicts(13, 11))
        self.assertFalse(m.predicts(14, 11))
        self.assertFalse(m.predicts(None, 11))

    def test_classify_order(self):
        self.assertEqual(m.classify({'kind': 'enemy', 'id': 1}, ref(t_const=3)), 'D')
        self.assertEqual(m.classify({'kind': 'unidentified', 'id': None}, ref()), 'D')
        self.assertEqual(m.classify(PROJ, ref(t_const=11, present=False)), 'S')
        self.assertEqual(m.classify(PROJ, ref(present=False, t_exact=5)), 'A')
        self.assertEqual(m.classify(PROJ, ref(t_exact=12)), 'B')
        self.assertEqual(m.classify(PROJ, ref(t_exact=20)), 'C')
        self.assertEqual(m.classify({'kind': 'laser', 'id': 3}, ref()), 'C')

    def test_classify_any(self):
        f1 = dict(ref(present=False), d=11)
        f2 = dict(ref(present=True, t_exact=3), d=3)
        self.assertEqual(m.classify_any(PROJ, [f1, f2]), 'B')
        self.assertEqual(m.classify_any(PROJ, [f1]), 'A')
        self.assertEqual(m.classify_any(PROJ, [f1, dict(ref(t_const=2), d=2)]), 'S')
        self.assertEqual(m.classify_any(PROJ, [dict(ref(present=True), d=5)]), 'C')

    def test_decision_rule(self):
        self.assertEqual(m.decision_rule({'C': 3, 'B': 3, 'A': 4})['verdict'], 'fork fidelity gap on S5/S6')
        r = m.decision_rule({'C': 2, 'B': 3, 'A': 5})
        self.assertEqual(r['verdict'], 'action-hold blind spot')
        self.assertEqual(r['triggered'], ['action-hold blind spot', 'reaction-horizon limit'])
        self.assertEqual(m.decision_rule({'A': 5, 'S': 5})['verdict'], 'reaction-horizon limit')
        self.assertEqual(m.decision_rule({'A': 4, 'S': 3, 'D': 3})['verdict'], 'mix')
        self.assertEqual(m.decision_rule({})['verdict'], 'mix')


class Sample(unittest.TestCase):
    def test_bomb_rounds(self):
        r0 = m.bomb_round('s6e', 0)
        self.assertEqual(len(r0), 12)
        self.assertIn('m115-cp1-20261212/cp1-48500/cp1/s6e/m106_bomb_of_48500/bomb/141100', r0)
        self.assertIn('m112-cp1-20261212/cp1-48700/cp1/s6e/m75_arm_of_48700/bomb/129100', r0)
        self.assertIn('m115-cp1-20261212/cp1-48600/cp1/s5e/m111_late_of_48600/bomb/141001', m.bomb_round('s5e', 1))
        seeds = {int(x.rsplit('/', 1)[1]) for g in ('s5e', 's6e') for r in range(6) for x in m.bomb_round(g, r)}
        self.assertFalse(seeds & set(range(42152, 42168)))          # val only, never dev
        self.assertFalse(seeds & set(range(43000, 43100)))
        self.assertTrue(all(141000 <= s <= 141107 or 129000 <= s <= 129107 for s in seeds))

    def test_s1_sources_val_only(self):
        self.assertNotIn('m114', ''.join(m.S1_SOURCES))
        for x in m.s1_sample():
            self.assertIn('/val_phase', x)
            self.assertIn('/s1e/', x)
            self.assertNotIn('dev', x)


if __name__ == '__main__':
    unittest.main()
