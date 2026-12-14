"""Tests for research/rsi/tti_fork_lasermo.py (M129 laser-motion hazards in the combined fork): identity with
tti_fork_comb when no laser moves, a sweeping laser predicted before it is reached, FD1 / FD2 / margin behaviour,
spawn_id + point-count matching, history frame discipline and the observation-only contract (AST)."""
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
SRC = (HERE / 'tti_fork_lasermo.py').read_text()


def proj(sid, x, y, vx=0.0, vy=0.0, ax=6.0, ay=6.0, ang=0.0, cat=1):
    return NS(spawn_id=sid, position=NS(x=x, y=y), velocity=NS(x=vx, y=vy), collision_size=NS(x=ax, y=ay),
              angle=ang, category=cat, flags=0, previous_position=NS(x=x, y=y))


def laser(first, n, active=1, sid=900, age=50, death=400):
    return NS(collision_active=active, first_point=first, point_count=n, spawn_id=sid, age_frames=age,
              death_time=float(death))


def pt(x, y, hw=4.0):
    return NS(position=NS(x=x, y=y), half_width=hw)


def snap(px, py, projs=(), lasers=(), points=(), frame=100):
    st = NS(logical_frame=frame, player=NS(position=NS(x=px, y=py), velocity=NS(x=0.0, y=0.0)))
    return st, {'projectiles': list(projs), 'lasers': list(lasers), 'laser_points': list(points), 'items': []}


def vbeam(x, frame, sid=900, y0=100.0, y1=500.0, active=1, hw=4.0):
    """A vertical laser at x (2 points)."""
    return snap(240.0, 450.0, lasers=[laser(0, 2, active=active, sid=sid)], points=[pt(x, y0, hw), pt(x, y1, hw)],
                frame=frame)


class NoOracle(unittest.TestCase):
    def test_imports(self):
        mods = set()
        for n in ast.walk(ast.parse(SRC)):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module)
        self.assertEqual(mods, {'__future__', 'numpy', 'native_rl', 'tti_fork2', 'tti_fork_comb'})

    def test_no_environment_access(self):
        tree = ast.parse(SRC)
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        for bad in ('env', 'get_state', 'set_state', 'restore', 'step', 'reset', 'oracle_lookahead', 'continuation',
                    'clone', 'rng', 'random', 'subprocess'):
            self.assertNotIn(bad, names, bad)

    def test_members_fixed(self):
        self.assertIn("MODES = ('fd1', 'fd2')", SRC)
        self.assertIn('MARGINS = (0.0, 1.0)', SRC)


@unittest.skipUnless(HAVE_NP, 'needs numpy')
class LaserMotion(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import tti_fork2 as f2
        import tti_fork_comb as fc
        import tti_fork_lasermo as lm
        self.np, self.f2, self.fc, self.lm = np, f2, fc, lm

    def hists(self, snaps):
        ph, lh = self.f2.ProjectileHistory(), self.lm.LaserHistory()
        for s in snaps:
            ph.push(s)
            lh.push(s)
        return ph, lh

    def test_identity_when_static(self):
        rng = random.Random(5)
        for _ in range(20):
            projs = [proj(i, rng.uniform(0, 480), rng.uniform(0, 560), rng.uniform(-3, 3), rng.uniform(-3, 3))
                     for i in range(15)]
            xs = rng.uniform(0, 480)
            seq = [snap(240.0, 450.0, projs, [laser(0, 3)], [pt(xs, 100), pt(xs + 30, 300), pt(xs, 500)],
                        frame=100 + f) for f in range(3)]
            ph, lh = self.hists(seq)
            for mode, m in self.lm.MEMBERS:
                c, info = self.lm.first_hit(seq[-1], ph, lh, mode, m)
                c0, _ = self.fc.first_hit(seq[-1], ph)
                self.assertEqual(list(c), list(c0))
                self.assertEqual(info['n_moving'], 0)
                self.assertEqual(info['lasermo_changed'], 0)

    def test_sweeping_laser_predicted(self):
        seq = [vbeam(100.0 + 4.0 * f, 100 + f) for f in range(3)]     # moves +4 px / frame toward the player at 240
        ph, lh = self.hists(seq)
        c0, _ = self.fc.first_hit(seq[-1], ph)
        self.assertEqual(int(c0[0]), 0)                                # comb: static laser at x 108, never reached
        c, info = self.lm.first_hit(seq[-1], ph, lh, 'fd1', 0.0)
        self.assertEqual(info['n_moving'], 1)
        # x(t) = 108 + 4 t, reaches 240 - 4 (radius) at t = 32
        self.assertEqual(int(c[0]), 32)
        c1, _ = self.lm.first_hit(seq[-1], ph, lh, 'fd1', 1.0)
        self.assertEqual(int(c1[0]), 32)                               # 108 + 4 t >= 235 -> t = 32 (31.75)

    def test_fd2_accelerating(self):
        xs = [100.0, 102.0, 106.0]                                     # v = 4, a = 2; half-width 20
        seq = [vbeam(x, 100 + f, hw=20.0) for f, x in enumerate(xs)]
        ph, lh = self.hists(seq)
        f1 = int(self.lm.first_hit(seq[-1], ph, lh, 'fd1', 0.0)[0][0])
        f2_ = int(self.lm.first_hit(seq[-1], ph, lh, 'fd2', 0.0)[0][0])
        self.assertEqual(f1, 29)                                       # 106 + 4 t >= 220 -> t = 28.5 -> 29
        self.assertEqual(f2_, 9)                                       # 106 + 4 t + t (t + 1) >= 220 -> t = 8.5 -> 9
        # per-frame sampling (as every fork): with half-width 4 the accelerating beam jumps over the player
        seq = [vbeam(x, 100 + f) for f, x in enumerate(xs)]
        ph, lh = self.hists(seq)
        self.assertEqual(int(self.lm.first_hit(seq[-1], ph, lh, 'fd2', 0.0)[0][0]), 0)

    def test_matching_rules(self):
        a = vbeam(100.0, 100, sid=1)
        b = vbeam(104.0, 101, sid=2)                                   # different spawn_id: no motion
        ph, lh = self.hists([a, b])
        self.assertEqual(self.lm.first_hit(b, ph, lh, 'fd1', 0.0)[1]['n_matched'], 0)
        c = snap(240.0, 450.0, lasers=[laser(0, 3, sid=1)], points=[pt(104, 100), pt(104, 500), pt(104, 700)],
                 frame=101)                                            # point count grew: common prefix of 2 matched
        ph, lh = self.hists([a, c])
        _, info = self.lm.first_hit(c, ph, lh, 'fd1', 0.0)
        self.assertEqual((info['n_matched'], info['n_moving'], info['n_segments']), (1, 1, 1))
        one = snap(240.0, 450.0, lasers=[laser(0, 1, sid=1)], points=[pt(104, 100)], frame=101)
        ph, lh = self.hists([a, one])                                  # fewer than 2 common points: none
        self.assertEqual(self.lm.first_hit(one, ph, lh, 'fd1', 0.0)[1]['n_matched'], 0)
        d = vbeam(104.0, 101, sid=1, active=0)                         # not collision-active: ignored
        ph, lh = self.hists([a, d])
        self.assertEqual(self.lm.first_hit(d, ph, lh, 'fd1', 0.0)[1]['n_lasers'], 0)

    def test_history_discipline(self):
        lh = self.lm.LaserHistory()
        lh.push(vbeam(100.0, 100))
        lh.push(vbeam(101.0, 101))
        lh.push(vbeam(102.0, 101))                                     # same frame: replaces
        self.assertEqual(lh.latest_frame(), 101)
        self.assertEqual(float(lh.at(101)[900][0, 0]), 102.0)
        with self.assertRaises(ValueError):
            lh.push(vbeam(100.0, 99))
        ph = self.f2.ProjectileHistory()
        ph.push(vbeam(100.0, 101))
        with self.assertRaises(RuntimeError):                          # history must end at the current frame
            self.lm.first_hit(vbeam(100.0, 102), ph, lh, 'fd1', 0.0)

    def test_actions_subset_and_shapes(self):
        seq = [vbeam(100.0 + 4.0 * f, 100 + f) for f in range(3)]
        ph, lh = self.hists(seq)
        c, _ = self.lm.first_hit(seq[-1], ph, lh, 'fd2', 1.0)
        cs, _ = self.lm.first_hit(seq[-1], ph, lh, 'fd2', 1.0, actions=[0, 5, 17])
        self.assertEqual(len(c), 18)
        self.assertEqual([int(c[i]) for i in (0, 5, 17)], [int(x) for x in cs])
        self.assertEqual(len(self.lm.decode(c)), 18)


if __name__ == '__main__':
    unittest.main()
