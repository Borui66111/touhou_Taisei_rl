"""Tests for research/rsi/tti_fork2.py (M119 kinematic fork v2): v1 identity with obs_tskill3, FD1 / FD2 exactness on
linear / quadratic motion, fallback to v1, margin, history discipline and the no-oracle (observation-only) contract."""
import ast
import importlib.util
import math
import pathlib
import sys
import unittest
from types import SimpleNamespace as NS

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
HAVE_NP = importlib.util.find_spec('numpy') is not None
SRC = (HERE / 'tti_fork2.py').read_text()


def proj(sid, x, y, vx=0.0, vy=0.0, ax=6.0, ay=6.0, ang=0.0, cat=1):
    return NS(spawn_id=sid, position=NS(x=x, y=y), velocity=NS(x=vx, y=vy), collision_size=NS(x=ax, y=ay),
              angle=ang, category=cat, flags=0, previous_position=NS(x=x, y=y))


def snap(frame, px, py, projs, lasers=(), points=()):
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
        self.assertEqual(mods, {'__future__', 'math', 'numpy', 'native_rl'})
        self.assertIn('from native_rl import obs_tskill3 as t3', SRC)

    def test_no_environment_access(self):
        tree = ast.parse(SRC)
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        for bad in ('env', 'get_state', 'set_state', 'restore', 'step', 'reset', 'oracle_lookahead', 'continuation',
                    'clone', 'fork', 'rng', 'random', 'prev', 'subprocess'):
            self.assertNotIn(bad, names, bad)

    @unittest.skipUnless(HAVE_NP, 'needs numpy')
    def test_history_order_and_window(self):
        import tti_fork2 as f2
        h = f2.ProjectileHistory()
        for fr in (10, 11, 12, 13):
            h.push(snap(fr, 0, 0, [proj(1, fr, 0)]))
        self.assertEqual([e[0] for e in h.entries], [11, 12, 13])
        h.push(snap(13, 0, 0, [proj(1, 99, 0)]))          # frame did not advance: replaces frame 13's entry
        self.assertEqual([e[0] for e in h.entries], [11, 12, 13])
        self.assertEqual(h.at(13), {1: (99, 0)})
        with self.assertRaises(ValueError):
            h.push(snap(5, 0, 0, []))
        # the fork must refuse a history that does not end at the current snapshot (no look-ahead, no stale state)
        with self.assertRaises(RuntimeError):
            f2.first_hit(snap(14, 0, 0, [proj(1, 14, 0)]), h, 'fd1')


@unittest.skipUnless(HAVE_NP, 'needs numpy')
class Fork(unittest.TestCase):
    def setUp(self):
        import tti_fork2 as f2
        from native_rl import obs_tskill3 as t3
        self.f2, self.t3 = f2, t3

    def _v1_ref(self, s):
        blk = self.t3.tskill3_block(s)
        return blk[6:24]

    def test_v1_identity_with_obs_tskill3(self):
        import random
        rng = random.Random(119)
        las = NS(collision_active=1, first_point=0, point_count=2, spawn_id=900)
        pts = [NS(position=NS(x=100.0, y=200.0), half_width=5.0), NS(position=NS(x=260.0, y=210.0), half_width=7.0)]
        for k in range(30):
            ps = [proj(i, rng.uniform(0, 480), rng.uniform(0, 560), rng.uniform(-4, 4), rng.uniform(-4, 4),
                       rng.uniform(2, 20), rng.uniform(2, 20), rng.uniform(-3, 3), cat=rng.choice((1, 1, 1, 2)))
                  for i in range(rng.randint(0, 60))]
            s = snap(100 + k, rng.uniform(40, 440), rng.uniform(300, 540), ps,
                     lasers=[las] if k % 2 else [], points=pts if k % 2 else [])
            h = self.f2.ProjectileHistory()
            h.push(s)
            first, _ = self.f2.first_hit(s, h, 'v1')
            self.assertEqual(self.t3.encode_tti(list(first)), self._v1_ref(s))
            # fd modes with an empty past = v1 (every projectile falls back)
            for m in ('fd1', 'fd2'):
                self.assertEqual(list(self.f2.first_hit(s, h, m)[0]), list(first))

    def test_fd1_linear_exact_and_fallback(self):
        f2 = self.f2
        # bullet with exported velocity 0 (task-moved) actually moving +3 px / frame in x towards the player
        h = f2.ProjectileHistory()
        h.push(snap(50, 240.0, 400.0, [proj(7, 194.0, 400.0)]))
        s = snap(51, 240.0, 400.0, [proj(7, 197.0, 400.0)])
        h.push(s)
        f_v1, _ = f2.first_hit(s, h, 'v1', actions=[0])
        f_fd1, info = f2.first_hit(s, h, 'fd1', actions=[0])
        self.assertEqual(int(f_v1[0]), 0)
        # contact iff |dx| <= 3 (axes 6): 197 + 3 t >= 237 -> t = 14
        self.assertEqual(int(f_fd1[0]), 14)
        self.assertEqual(info['n_fd1'], 1)
        # a new bullet (not seen at f-1) keeps v1
        s2 = snap(52, 240.0, 400.0, [proj(8, 197.0, 400.0)])
        h.push(s2)
        self.assertEqual(int(f2.first_hit(s2, h, 'fd1', actions=[0])[0][0]), 0)

    def test_fd2_quadratic_exact(self):
        f2 = self.f2
        # x(n) = 100 + 1 n + 0.5 n (n + 1) (velocity 1 + n): positions at n = -2, -1, 0
        x = lambda n: 100.0 + n + 0.5 * n * (n + 1)       # noqa: E731
        h = f2.ProjectileHistory()
        for fr, n in ((20, -2), (21, -1), (22, 0)):
            s = snap(fr, 300.0, 400.0, [proj(3, x(n), 400.0)])
            h.push(s)
        rows = f2.projectile_rows(s)
        bpos, n1, n2 = f2.trajectories(rows, h, 'fd2', 22, horizon=20)
        self.assertEqual((n1, n2), (0, 1))
        for t in range(1, 21):
            self.assertAlmostEqual(float(bpos[t - 1, 0, 0]), x(t), places=9)
        bpos1, n1, n2 = f2.trajectories(rows, h, 'fd1', 22, horizon=5)
        self.assertEqual((n1, n2), (1, 0))
        self.assertAlmostEqual(float(bpos1[4, 0, 0]), x(0) + 5 * (x(0) - x(-1)))

    def test_margin_and_decode_and_substitute(self):
        f2 = self.f2
        h = f2.ProjectileHistory()
        s = snap(5, 240.0, 400.0, [proj(1, 240.0 + 3.5, 380.0, 0.0, 1.0)])     # passes 3.5 px to the side
        h.push(s)
        self.assertEqual(int(f2.first_hit(s, h, 'v1', actions=[0])[0][0]), 0)
        self.assertEqual(int(f2.first_hit(s, h, 'v1', margin=1.0, actions=[0])[0][0]), 19)   # semi-axis 4: |dy| <= 1.94 -> t = 19
        self.assertEqual(f2.decode([0, 1, 59, 60]), [None, 1, 59, None])
        x = [0.5] * 612
        y = f2.substitute_tti(x, [0] * 17 + [30])
        self.assertEqual(y[:552], x[:552])
        self.assertEqual(y[552:569], [0.0] * 17)
        self.assertAlmostEqual(y[569], 0.5)
        self.assertEqual(y[570:], x[570:])
        import tti_shield
        self.assertEqual(tti_shield.predicted_first_hit(y)[17], 30)


if __name__ == '__main__':
    unittest.main()
