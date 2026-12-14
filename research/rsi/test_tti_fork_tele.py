"""Tests for research/rsi/tti_fork_tele.py (M120 telegraph fork): v1 identity with obs_tskill3, telegraph selection
(inactive, not discharging, remaining life), capsule radius, motion-line crossing, the v1 + telegraph minimum, decoding /
substitution and the no-oracle (observation-only) contract."""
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
SRC = (HERE / 'tti_fork_tele.py').read_text()


def proj(sid, x, y, vx=0.0, vy=0.0, ax=6.0, ay=6.0, ang=0.0, cat=1):
    return NS(spawn_id=sid, position=NS(x=x, y=y), velocity=NS(x=vx, y=vy), collision_size=NS(x=ax, y=ay),
              angle=ang, category=cat, flags=0, previous_position=NS(x=x, y=y))


def laser(first, n, active=0, age=10, death=200, sid=900):
    return NS(collision_active=active, first_point=first, point_count=n, spawn_id=sid, age_frames=age,
              death_time=float(death))


def pt(x, y, hw=1.0):
    return NS(position=NS(x=x, y=y), half_width=hw)


def snap(px, py, projs=(), lasers=(), points=()):
    st = NS(logical_frame=100, player=NS(position=NS(x=px, y=py), velocity=NS(x=0.0, y=0.0)))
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
                    'clone', 'fork', 'rng', 'random', 'prev_snapshot', 'subprocess', 'tti_fork2', 'history'):
            self.assertNotIn(bad, names, bad)

    def test_reads_only_exported_laser_fields(self):
        tree = ast.parse(SRC)
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name) and n.value.id == 'las'}
        self.assertEqual(used, {'collision_active', 'age_frames', 'death_time', 'point_count', 'first_point'})


@unittest.skipUnless(HAVE_NP, 'needs numpy')
class Fork(unittest.TestCase):
    def setUp(self):
        import tti_fork_tele as ft
        from native_rl import obs_tskill3 as t3
        self.ft, self.t3 = ft, t3

    def test_family(self):
        self.assertEqual([self.ft.mname(r) for r in self.ft.RADII], ['tele_r2', 'tele_r4', 'tele_r6'])
        self.assertEqual(self.ft.mname(None), 'v1')
        self.assertEqual((self.ft.DISCHARGE_START, self.ft.DISCHARGE_OFF), (20.0, 12.0))

    def test_v1_identity_with_obs_tskill3(self):
        import random
        rng = random.Random(120)
        for k in range(30):
            ps = [proj(i, rng.uniform(0, 480), rng.uniform(0, 560), rng.uniform(-4, 4), rng.uniform(-4, 4),
                       rng.uniform(2, 20), rng.uniform(2, 20), rng.uniform(-3, 3), cat=rng.choice((1, 1, 1, 2)))
                  for i in range(rng.randint(0, 60))]
            pts = [pt(100.0, 200.0, 5.0), pt(260.0, 210.0, 7.0), pt(300.0, 100.0, 1.0), pt(320.0, 500.0, 1.0)]
            las = [laser(0, 2, active=1), laser(2, 2, active=0)] if k % 2 else []
            s = snap(rng.uniform(40, 440), rng.uniform(300, 540), ps, las, pts if k % 2 else [])
            first, info = self.ft.first_hit(s, None)
            self.assertEqual(self.t3.encode_tti(list(first)), self.t3.tskill3_block(s)[6:24])
            self.assertEqual(info['n_tele_segments'], 0)
            # members never predict LATER than v1 (v1 hazards are kept; telegraphs only add)
            for r in self.ft.RADII:
                f2, _ = self.ft.first_hit(s, r)
                for a, b in zip(first, f2):
                    self.assertTrue(int(b) == int(a) or (int(b) > 0 and (int(a) == 0 or int(b) < int(a))))

    def test_telegraph_selection(self):
        ft = self.ft
        pts = [pt(0.0, 300.0), pt(480.0, 300.0)]
        sel = lambda las: ft.telegraph_segments({'lasers': [las], 'laser_points': pts})   # noqa: E731
        self.assertEqual(len(sel(laser(0, 2, active=0, age=10, death=200))), 1)
        self.assertEqual(sel(laser(0, 2, active=1)), [])                      # active: v1's business
        self.assertEqual(sel(laser(0, 2, active=0, age=180, death=200)), [])  # discharging (age >= death - 20)
        self.assertEqual(sel(laser(0, 2, active=0, age=5, death=0)), [])      # cleared (deathtime 0)
        self.assertEqual(sel(laser(0, 1, active=0)), [])                      # < 2 points
        # life: hazard while age + t < death - 12 -> age 10, death 40: t < 18 -> t <= 17
        self.assertEqual(sel(laser(0, 2, active=0, age=10, death=40))[0][4], 17)
        self.assertEqual(sel(laser(0, 2, active=0, age=10, death=40.5))[0][4], 18)

    def test_capsule_crossing_and_window(self):
        ft = self.ft
        pts = [pt(0.0, 300.0), pt(480.0, 300.0)]                 # horizontal telegraph at y = 300
        # player 10 px below, holding 'up' (action 1, 5.625 px / frame): crosses between t = 1 and t = 2
        s = snap(240.0, 310.0, lasers=[laser(0, 2)], points=pts)
        f, info = ft.first_hit(s, 2.0, actions=[1, 2, 0])
        self.assertEqual(int(f[0]), 2)                           # y(1) = 304.4 (> 2 px), y(2) = 298.75 (crossed)
        self.assertEqual(int(f[1]), 0)                           # moving away (down): never
        self.assertEqual(int(f[2]), 0)                           # staying 10 px away with R = 2: never
        self.assertEqual(int(ft.first_hit(s, 6.0, actions=[0])[0][0]), 0)
        s6 = snap(240.0, 305.0, lasers=[laser(0, 2)], points=pts)
        self.assertEqual(int(ft.first_hit(s6, 6.0, actions=[0])[0][0]), 1)    # within 6 px, staying
        self.assertEqual(int(ft.first_hit(s6, 4.0, actions=[0])[0][0]), 0)
        self.assertEqual(int(ft.first_hit(s6, None, actions=[0])[0][0]), 0)   # v1 ignores the inactive laser
        self.assertEqual(info['n_tele_lasers'], 1)
        # the laser's remaining life ends before the crossing: no hazard
        sl = snap(240.0, 310.0, lasers=[laser(0, 2, age=10, death=23.5)], points=pts)   # life: t < 1.5 -> t = 1
        self.assertEqual(int(ft.first_hit(sl, 2.0, actions=[1])[0][0]), 0)

    def test_min_with_v1(self):
        ft = self.ft
        pts = [pt(0.0, 300.0), pt(480.0, 300.0)]
        # bullet straight above hits the staying player at t = 5; telegraph 30 px above hit by 'up' at t = 6
        s = snap(240.0, 330.0, [proj(1, 240.0, 290.0, 0.0, 5.0)], [laser(0, 2)], pts)
        v1, _ = ft.first_hit(s, None, actions=[0, 1, 2])
        tl, info = ft.first_hit(s, 2.0, actions=[0, 1, 2])
        # staying: bullet contact iff |dy| <= 3 -> 290 + 5 t >= 327 -> t = 8; telegraph 30 px away: v1 unchanged
        self.assertEqual((int(v1[0]), int(tl[0])), (8, 8))
        # up: y(t) = 330 - 5.625 t is within 2 px of y = 300 at t = 5 (301.875); the bullet meets it at t = 4
        self.assertEqual((int(v1[1]), int(tl[1])), (4, 4))
        # down: the bullet catches up later (or never); the telegraph is behind -> v1 unchanged
        self.assertEqual(int(tl[2]), int(v1[2]))
        s2 = snap(240.0, 330.0, [], [laser(0, 2)], pts)
        self.assertEqual(int(ft.first_hit(s2, 2.0, actions=[1])[0][0]), 5)      # telegraph alone: t = 5
        self.assertEqual(info['tele_only_hits'], 0)

    def test_decode_and_substitute(self):
        ft = self.ft
        self.assertEqual(ft.decode([0, 1, 59, 60]), [None, 1, 59, None])
        x = [0.5] * 612
        y = ft.substitute_tti(x, [0] * 17 + [30])
        self.assertEqual(y[:552], x[:552])
        self.assertEqual(y[552:569], [0.0] * 17)
        self.assertAlmostEqual(y[569], 0.5)
        self.assertEqual(y[570:], x[570:])
        import tti_shield
        self.assertEqual(tti_shield.predicted_first_hit(y)[17], 30)


if __name__ == '__main__':
    unittest.main()
