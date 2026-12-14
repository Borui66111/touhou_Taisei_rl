"""Tests for research/rsi/tti_fork_comb.py (M121 combined fork = fork2 fd2_m0 + tele_r6, per-action min): the union
rule, identity with each component where the other sees nothing, fork2-only mode == fork2, decoding / substitution,
and the observation-only contract (AST)."""
import ast
import importlib.util
import pathlib
import sys
import unittest
from types import SimpleNamespace as NS

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
HAVE_NP = importlib.util.find_spec('numpy') is not None
SRC = (HERE / 'tti_fork_comb.py').read_text()


def proj(sid, x, y, vx=0.0, vy=0.0, ax=6.0, ay=6.0, ang=0.0, cat=1):
    return NS(spawn_id=sid, position=NS(x=x, y=y), velocity=NS(x=vx, y=vy), collision_size=NS(x=ax, y=ay),
              angle=ang, category=cat, flags=0, previous_position=NS(x=x, y=y))


def laser(first, n, active=0, age=10, death=200, sid=900):
    return NS(collision_active=active, first_point=first, point_count=n, spawn_id=sid, age_frames=age,
              death_time=float(death))


def pt(x, y, hw=1.0):
    return NS(position=NS(x=x, y=y), half_width=hw)


def snap(px, py, projs=(), lasers=(), points=(), frame=100):
    st = NS(logical_frame=frame, player=NS(position=NS(x=px, y=py), velocity=NS(x=0.0, y=0.0)))
    return st, {'projectiles': list(projs), 'lasers': list(lasers), 'laser_points': list(points), 'items': []}


class NoOracle(unittest.TestCase):
    def test_imports(self):
        mods = set()
        for n in ast.walk(ast.parse(SRC)):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module)
        self.assertEqual(mods, {'__future__', 'numpy', 'tti_fork2', 'tti_fork_tele'})

    def test_no_environment_access(self):
        tree = ast.parse(SRC)
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        for bad in ('env', 'get_state', 'set_state', 'restore', 'step', 'reset', 'oracle_lookahead', 'continuation',
                    'clone', 'rng', 'random', 'subprocess', 'push'):
            self.assertNotIn(bad, names, bad)

    def test_members_fixed(self):
        self.assertIn("FORK2 = ('fd2', 0.0)", SRC)
        self.assertIn('TELE_R = 6.0', SRC)


@unittest.skipUnless(HAVE_NP, 'needs numpy')
class Comb(unittest.TestCase):
    def setUp(self):
        import tti_fork2 as f2
        import tti_fork_comb as fc
        import tti_fork_tele as ft
        self.f2, self.ft, self.fc = f2, ft, fc

    def test_combine_rule(self):
        c = self.fc.combine([0, 5, 0, 7, 3], [0, 0, 4, 2, 3])
        self.assertEqual(c.tolist(), [0, 5, 4, 2, 3])
        with self.assertRaises(ValueError):
            self.fc.combine([1, 2], [1])

    def _hist(self, snaps):
        h = self.f2.ProjectileHistory()
        for s in snaps:
            h.push(s)
        return h

    def test_union_against_components(self):
        import random
        rng = random.Random(121)
        pts = [pt(0.0, 300.0), pt(480.0, 300.0), pt(100.0, 200.0), pt(260.0, 210.0)]
        for k in range(25):
            base = [(i, rng.uniform(0, 480), rng.uniform(0, 560), rng.uniform(-3, 3), rng.uniform(-3, 3))
                    for i in range(rng.randint(0, 40))]
            seq = []
            for fr in (98, 99, 100):
                d = fr - 100
                seq.append(snap(240.0, 420.0, [proj(i, x + vx * d * 1.1, y + vy * d * 0.9, vx, vy)
                                               for i, x, y, vx, vy in base],
                                [laser(0, 2, active=0), laser(2, 2, active=1)] if k % 2 else [],
                                pts if k % 2 else [], frame=fr))
            h = self._hist(seq)
            s = seq[-1]
            c, info = self.fc.first_hit(s, h)
            a, _ = self.f2.first_hit(s, h, 'fd2', 0.0)
            b, _ = self.ft.first_hit(s, 6.0)
            self.assertEqual(c.tolist(), self.fc.combine(a, b).tolist())
            self.assertEqual(info['first_fork2'], [int(v) for v in a])
            self.assertEqual(info['first_tele'], [int(v) for v in b])
            for x, y, z in zip(c, a, b):     # never later than either component, never a hit where neither has one
                if y > 0:
                    self.assertTrue(0 < x <= y)
                if z > 0:
                    self.assertTrue(0 < x <= z)
                if y == 0 and z == 0:
                    self.assertEqual(int(x), 0)
            f, _ = self.fc.first_hit(s, h, tele=False)
            self.assertEqual(f.tolist(), [int(v) for v in a])

    def test_telegraph_only_adds_to_fork2(self):
        pts = [pt(0.0, 300.0), pt(480.0, 300.0)]
        s = snap(240.0, 305.0, lasers=[laser(0, 2)], points=pts)
        h = self._hist([s])
        c, info = self.fc.first_hit(s, h, actions=[0])
        self.assertEqual(int(c[0]), 1)              # within 6 px of the telegraph, staying
        self.assertEqual(info['first_fork2'], [0])  # fork2 ignores inactive lasers
        self.assertEqual(info['tele_changed'], 1)
        self.assertEqual(info['n_tele_segments'], 1)

    def test_substitute_and_decode(self):
        x = [0.0] * 600
        y = self.fc.substitute_tti(x, [0] * 17 + [5])
        self.assertEqual(self.fc.decode([0] * 17 + [5])[-1], 5)
        self.assertEqual(len(y), 600)
        self.assertEqual(y[:552], x[:552])


if __name__ == '__main__':
    unittest.main()
