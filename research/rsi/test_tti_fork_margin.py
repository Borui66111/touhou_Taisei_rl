"""Tests for research/rsi/tti_fork_margin.py (M127 graze margin on FD-linear projectiles in the combined fork):
identity with tti_fork_comb at margin 0, equality with a global fork2 margin when every projectile is FD-linear, no
margin for projectiles without history / nonlinear ones, a graze turned into a predicted hit, monotonicity, and the
observation-only contract (AST)."""
import ast
import importlib.util
import pathlib
import random
import sys
import unittest
from types import SimpleNamespace as NS

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
HAVE_NP = importlib.util.find_spec('numpy') is not None
SRC = (HERE / 'tti_fork_margin.py').read_text()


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
        self.assertEqual(mods, {'__future__', 'math', 'numpy', 'native_rl', 'tti_fork2', 'tti_fork_comb',
                                'tti_fork_tele'})

    def test_no_environment_access(self):
        tree = ast.parse(SRC)
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        for bad in ('env', 'get_state', 'set_state', 'restore', 'step', 'reset', 'oracle_lookahead', 'continuation',
                    'clone', 'rng', 'random', 'subprocess', 'push'):
            self.assertNotIn(bad, names, bad)

    def test_members_fixed(self):
        self.assertIn('MARGINS = (0.5, 1.0, 1.5)', SRC)
        self.assertIn('A_TOL = 2.0 / 55.0', SRC)


@unittest.skipUnless(HAVE_NP, 'needs numpy')
class Margin(unittest.TestCase):
    def setUp(self):
        import tti_fork2 as f2
        import tti_fork_comb as fc
        import tti_fork_margin as fm
        import tti_fork_tele as ft
        self.f2, self.ft, self.fc, self.fm = f2, ft, fc, fm

    def _hist(self, snaps):
        h = self.f2.ProjectileHistory()
        for s in snaps:
            h.push(s)
        return h

    def _random_seq(self, rng, k, accel=False, n_frames=3):
        pts = [pt(0.0, 300.0), pt(480.0, 300.0), pt(100.0, 200.0), pt(260.0, 210.0)]
        base = [(i, rng.uniform(0, 480), rng.uniform(0, 560), rng.uniform(-3, 3), rng.uniform(-3, 3),
                 rng.uniform(4, 14), rng.uniform(4, 14), rng.uniform(-3, 3)) for i in range(rng.randint(0, 40))]
        seq = []
        for fr in range(101 - n_frames, 101):
            d = fr - 100
            q = 0.4 * d * d if accel else 0.0
            seq.append(snap(240.0, 420.0, [proj(i, x + vx * d + q, y + vy * d, vx, vy, ax, ay, an)
                                           for i, x, y, vx, vy, ax, ay, an in base],
                            [laser(0, 2, active=0), laser(2, 2, active=1)] if k % 2 else [],
                            pts if k % 2 else [], frame=fr))
        return seq

    def test_identity_with_comb_at_margin_0(self):
        rng = random.Random(127)
        for k in range(30):
            seq = self._random_seq(rng, k, accel=bool(k % 3 == 0), n_frames=1 + k % 3)
            h, s = self._hist(seq), seq[-1]
            for tele in (True, False):
                c, ic = self.fc.first_hit(s, h, tele=tele)
                m, im = self.fm.first_hit(s, h, 0.0, tele=tele)
                self.assertEqual(m.tolist(), c.tolist())
                self.assertEqual(im['first_fork2'], ic['first_fork2'])
                self.assertEqual(im['margin_changed'], 0)
                if tele:
                    self.assertEqual(im['first_tele'], ic['first_tele'])
                    self.assertEqual(im['tele_changed'], ic['tele_changed'])
            a, _ = self.fm.fork2_first_hit(s, h, 0.0)
            b, _ = self.f2.first_hit(s, h, 'fd2', 0.0)
            self.assertEqual(a.tolist(), b.tolist())

    def test_all_linear_equals_global_fork2_margin(self):
        rng = random.Random(1271)
        for k in range(20):
            seq = self._random_seq(rng, k, accel=False, n_frames=3)
            h, s = self._hist(seq), seq[-1]
            for m in self.fm.MARGINS:
                a, info = self.fm.fork2_first_hit(s, h, m)
                b, _ = self.f2.first_hit(s, h, 'fd2', m)
                self.assertEqual(a.tolist(), b.tolist())
                self.assertEqual(info['n_linear'], info['n_proj'])
                full, fi = self.fm.first_hit(s, h, m)
                t, _ = self.ft.first_hit(s, 6.0)
                self.assertEqual(full.tolist(), self.fc.combine(b, t).tolist())

    def test_no_history_no_margin(self):
        rng = random.Random(1272)
        for k in range(10):
            seq = self._random_seq(rng, k, n_frames=1)
            h, s = self._hist(seq), seq[-1]
            c, _ = self.fc.first_hit(s, h)
            for m in self.fm.MARGINS:
                self.assertEqual(self.fm.first_hit(s, h, m)[0].tolist(), c.tolist())

    def test_linear_mask(self):
        h = self._hist([snap(0, 0, [proj(1, 10, 10), proj(2, 10, 10)], frame=98),
                        snap(0, 0, [proj(1, 12, 10), proj(2, 12, 10), proj(3, 50, 50)], frame=99),
                        snap(0, 0, [proj(1, 14, 10), proj(2, 15, 10), proj(3, 51, 50), proj(4, 80, 80)], frame=100)])
        rows = self.f2.projectile_rows(snap(0, 0, [proj(1, 14, 10), proj(2, 15, 10), proj(3, 51, 50),
                                                   proj(4, 80, 80)], frame=100))
        self.assertEqual(self.fm.fd_linear(rows, h, 100).tolist(), [True, False, True, False])
        # |a| exactly at the tolerance counts as linear
        tol = 2.0 / 55.0
        h2 = self._hist([snap(0, 0, [proj(9, 0.0, 0.0)], frame=98), snap(0, 0, [proj(9, 0.0, 0.0)], frame=99),
                         snap(0, 0, [proj(9, tol, 0.0)], frame=100)])
        self.assertTrue(bool(self.fm.fd_linear([(9, tol, 0.0)], h2, 100)[0]))
        self.assertFalse(bool(self.fm.fd_linear([(9, 1.01 * tol, 0.0)], h2, 100)[0]))
        with self.assertRaises(RuntimeError):
            self.fm.fd_linear(rows, h, 101)

    def _graze(self, accel):
        # projectile semi-axis 3 (size 6) moving down at x = player x + 3.3: centre passes 3.3 px from the player
        seq = []
        for fr in (98, 99, 100):
            d = fr - 100
            y = 380.0 + 2.0 * d + (0.5 * d * d if accel else 0.0)
            seq.append(snap(240.0, 420.0, [proj(7, 243.3, y, 0.0, 2.0, 6.0, 6.0)], frame=fr))
        return self._hist(seq), seq[-1]

    def test_graze_becomes_hit(self):
        h, s = self._graze(False)
        stay = [0]
        c, _ = self.fc.first_hit(s, h, actions=stay)
        self.assertEqual(int(c[0]), 0)
        self.assertEqual(int(self.fm.first_hit(s, h, 0.5, actions=stay)[0][0]), 20)   # 380 + 2 t = 420 at t = 20
        self.assertEqual(int(self.fm.first_hit(s, h, 0.5, actions=stay)[1]['margin_changed']), 1)

    def test_nonlinear_gets_no_margin(self):
        h, s = self._graze(True)
        stay = [0]
        c, _ = self.fc.first_hit(s, h, actions=stay)
        for m in self.fm.MARGINS:
            self.assertEqual(self.fm.first_hit(s, h, m, actions=stay)[0].tolist(), c.tolist())

    def test_monotone(self):
        rng = random.Random(1273)
        for k in range(15):
            seq = self._random_seq(rng, k, accel=bool(k % 2), n_frames=3)
            h, s = self._hist(seq), seq[-1]
            c, _ = self.fc.first_hit(s, h)
            prev = c
            for m in self.fm.MARGINS:
                x, _ = self.fm.first_hit(s, h, m)
                for p, q in zip(prev, x):
                    if p > 0:
                        self.assertTrue(0 < q <= p)
                prev = x

    def test_negative_margin_refused(self):
        h, s = self._graze(False)
        with self.assertRaises(ValueError):
            self.fm.fork2_first_hit(s, h, -0.5)


if __name__ == '__main__':
    unittest.main()
