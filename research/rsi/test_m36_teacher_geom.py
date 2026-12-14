"""M36 tests: E2 bit-identity (frozen copy), true-geometry clearance, verdict rule, raw-bullet alignment,
evidence recompute. Pure stdlib except the geometry tests (numpy; skipped without it)."""
import json
import math
import pathlib
import random
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import risk_aware_teacher as rat  # noqa: E402
import m36_teacher_geom as m36  # noqa: E402

try:
    import numpy as np  # noqa: F401
    HAVE_NP = True
except ImportError:  # pure CI step
    HAVE_NP = False

EVID = HERE / 'evidence' / 'm36_teacher_geom_20261130'


# ---- frozen copy of the pre-M36 E2 scorer (risk_aware_teacher.py @ 88f0835), for the bit-identity fuzz
_D = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1))


def _frozen_bullet(b, vx, vy, horizon):
    if len(b) < 7 or not b[6]:
        return 0.0
    dx, dy = float(b[0]) * 480.0, float(b[1]) * 560.0
    rvx, rvy = float(b[2]) * 20.0 - vx, float(b[3]) * 20.0 - vy
    r2 = rvx * rvx + rvy * rvy
    t = max(0.0, min(float(horizon), -(dx * rvx + dy * rvy) / r2)) if r2 > 1e-10 else 0.0
    sep = math.hypot(dx + rvx * t, dy + rvy * t)
    eff = 6.0 + 30.0 * max(abs(float(b[4])), abs(float(b[5])))
    clearance = max(0.0, sep - eff)
    return 110.0 * math.exp(-clearance / 14.0) / (1.0 + t / 18.0)


def _frozen_wall(px, py, nx, ny, vx, vy):
    m = 36.0
    prox = (max(0.0, 16.0 + m - nx) ** 2 + max(0.0, nx - (464.0 - m)) ** 2 + max(0.0, 16.0 + m - ny) ** 2
            + max(0.0, ny - (544.0 - m)) ** 2)
    pen = 35.0 * prox / (m * m)
    if px < 28.0 and vx < 0:
        pen += 65.0
    if px > 452.0 and vx > 0:
        pen += 65.0
    if py < 28.0 and vy < 0:
        pen += 65.0
    if py > 532.0 and vy > 0:
        pen += 65.0
    return pen


def _frozen_scores(obs, horizon=18):
    p = obs["player"]
    px, py = float(p[0]) * 480.0, float(p[1]) * 560.0
    boss = obs["boss"]
    tx = max(16.0, min(464.0, px + float(boss[1]) * 480.0)) if boss[0] else 240.0
    out = []
    for a in range(18):
        dx, dy = _D[a % 9]
        n = math.hypot(dx, dy) or 1.0
        sp = 2.5 if a >= 9 else 5.5
        vx, vy = sp * dx / n, sp * dy / n
        nx, ny = px + vx * horizon, py + vy * horizon
        w = _frozen_wall(px, py, nx, ny, vx, vy)
        pc = .022 * abs(max(16.0, min(464.0, nx)) - tx) + .016 * abs(max(16.0, min(544.0, ny)) - 480.0)
        risk = sum(_frozen_bullet(b, vx, vy, horizon) for b in obs["bullets"])
        for z in obs["lasers"]:
            if len(z) < 4 or not z[3]:
                continue
            lx, ly = float(z[0]) * 480.0, float(z[1]) * 560.0
            t = min(horizon, 8)
            sep = math.hypot(lx - vx * t, ly - vy * t)
            risk += 60.0 * math.exp(-max(0.0, sep - 30.0 * abs(float(z[2])) - 6.0) / 16.0)
        out.append(-risk - w - pc - .04 * (abs(dx) + abs(dy)))
    return out


def rand_obs(rng, circle=False):
    bullets, raw = [], []
    n = rng.randint(0, 64)
    for k in range(64):
        if k < n:
            sx = rng.choice([6.0, 12.0, 12.6, 18.0, 8.4])
            sy = rng.choice([sx, 12.0, 8.4])
            bullets.append([rng.uniform(-.4, .4), rng.uniform(-.4, .4), rng.uniform(-.3, .3), rng.uniform(-.3, .3),
                            sx / 30, sy / 30, 1.0])
            r = 6.0 + 30.0 * max(abs(sx / 30), abs(sy / 30))
            raw.append((rng.uniform(-4, 4), 2 * r, 2 * r) if circle else (rng.uniform(-4, 4), sx, sy))
        else:
            bullets.append([0.0] * 7)
    lasers = [[rng.uniform(-.2, .2), rng.uniform(-.2, .2), rng.uniform(0, .2), 1.0] if rng.random() < .1 else [0.0] * 4
              for _ in range(8)]
    obs = {'player': [rng.uniform(0, 1), rng.uniform(0, 1), 0, 0, 0, 3, 0, 0],
           'boss': [rng.random() < .5, rng.uniform(-.5, .5), 0, 1, 0, 0], 'bullets': bullets, 'lasers': lasers}
    return obs, raw


class E2Unchanged(unittest.TestCase):
    def test_e2_bit_identical_fuzz(self):
        rng = random.Random(36)
        for _ in range(1500):
            obs, _ = rand_obs(rng)
            self.assertEqual(rat.risk_aware_scores(obs), _frozen_scores(obs))
            self.assertEqual(rat.risk_aware_action(obs), rat.first_max(_frozen_scores(obs)))


@unittest.skipUnless(HAVE_NP, 'numpy required')
class Geometry(unittest.TestCase):
    def test_distance_vs_brute_force_and_inside(self):
        import numpy as np
        rng = random.Random(1)
        th = np.linspace(0, 2 * np.pi, 100001)
        for _ in range(150):
            a, b = rng.uniform(0.3, 10), rng.uniform(0.3, 10)
            u, v = rng.uniform(-25, 25), rng.uniform(-25, 25)
            d = float(rat.ellipse_distance(u, v, a, b))
            if (u / a) ** 2 + (v / b) ** 2 <= 1.0:
                self.assertEqual(d, 0.0)
            else:
                bf = float(np.min(np.hypot(a * np.cos(th) - u, b * np.sin(th) - v)))
                self.assertAlmostEqual(d, bf, delta=1e-3)

    def test_degenerate_axes(self):
        self.assertAlmostEqual(float(rat.ellipse_distance(10.0, 0.0, 4.0, 0.0)), 6.0)
        self.assertAlmostEqual(float(rat.ellipse_distance(0.0, 5.0, 4.0, 0.0)), 5.0)
        self.assertAlmostEqual(float(rat.ellipse_distance(3.0, 4.0, 0.0, 0.0)), 5.0)
        self.assertAlmostEqual(float(rat.ellipse_distance(10.0, 0.0, 2.0, 2.0)), 8.0)

    def test_taisei_point_in_ellipse_convention(self):
        """d == 0 iff Taisei's point_in_ellipse (axes = full collision_size, angle + pi/2)."""
        rng = random.Random(2)
        for _ in range(3000):
            sx, sy, ang = rng.uniform(2, 20), rng.uniform(2, 20), rng.uniform(-4, 4)
            qx, qy = rng.uniform(-15, 15), rng.uniform(-15, 15)
            th = ang + math.pi / 2
            dot = qx * math.cos(th) + qy * math.sin(th)
            cross = qx * math.sin(th) - qy * math.cos(th)
            inside = (dot / sx) ** 2 + (cross / sy) ** 2 <= 0.25
            d = float(rat.ellipse_distance(dot, cross, 0.5 * sx, 0.5 * sy))
            if abs((dot / sx) ** 2 + (cross / sy) ** 2 - 0.25) > 1e-9:
                self.assertEqual(d == 0.0, inside)

    def test_circle_equivalence_with_e2(self):
        """With a circle of E2's effective radius and margin 0 the geometry scorer equals E2 (only the
        clearance term is changed)."""
        rng = random.Random(3)
        for _ in range(300):
            obs, raw = rand_obs(rng, circle=True)
            e2 = rat.risk_aware_scores(obs)
            g = rat.risk_aware_scores_geom(obs, raw, 0.0)
            for x, y in zip(e2, g):
                self.assertAlmostEqual(x, y, delta=1e-8)

    def test_margin_monotone_and_alignment_error(self):
        rng = random.Random(4)
        for _ in range(100):
            obs, raw = rand_obs(rng)
            s0, s3, s6 = (rat.risk_aware_scores_geom(obs, raw, m) for m in (0.0, 3.0, 6.0))
            for a, b, c in zip(s0, s3, s6):
                self.assertGreaterEqual(a + 1e-9, b)
                self.assertGreaterEqual(b + 1e-9, c)
        obs, raw = rand_obs(random.Random(5))
        if raw:
            with self.assertRaises(ValueError):
                rat.risk_aware_scores_geom(obs, raw[:-1], 3.0)

    def test_raw_enemy_bullets_alignment(self):
        from native_rl.taisei_ffi import PROJECTILE_ENEMY

        def V(x, y):
            return types.SimpleNamespace(x=x, y=y)
        rng = random.Random(6)
        projs = []
        for k in range(80):
            projs.append(types.SimpleNamespace(category=PROJECTILE_ENEMY if k % 7 else PROJECTILE_ENEMY + 1,
                                               position=V(rng.uniform(0, 480), rng.uniform(0, 560)),
                                               velocity=V(rng.uniform(-3, 3), rng.uniform(-3, 3)),
                                               collision_size=V(6.0, 12.0), angle=rng.uniform(-3, 3)))
        player = types.SimpleNamespace(position=V(240.0, 480.0), velocity=V(0.0, 0.0))
        st = types.SimpleNamespace(player=player)
        threats = []
        for z in projs:
            if z.category != PROJECTILE_ENEMY:
                continue
            dx, dy = z.position.x - 240.0, z.position.y - 480.0
            vx, vy = z.velocity.x, z.velocity.y
            v2 = vx * vx + vy * vy
            t = min(30.0, max(0.0, -(dx * vx + dy * vy) / v2)) if v2 > 1e-9 else 0.0
            threats.append((math.hypot(dx + vx * t, dy + vy * t), math.hypot(dx, dy), z))
        threats.sort(key=lambda x: (x[0], x[1]))
        bullets = [[(z.position.x - 240.0) / 480, (z.position.y - 480.0) / 560, z.velocity.x / 20, z.velocity.y / 20,
                    .2, .4, 1.0] for _, __, z in threats[:64]]
        env = types.SimpleNamespace(prev=(st, {'projectiles': projs}), cfg=types.SimpleNamespace(max_projectiles=64))
        raw = m36.raw_enemy_bullets(env, {'bullets': bullets})
        self.assertEqual(len(raw), 64)
        self.assertEqual(raw[0][0], float(threats[0][2].angle))
        bullets[3][0] += 1e-12
        with self.assertRaises(RuntimeError):
            m36.raw_enemy_bullets(env, {'bullets': bullets})


class VerdictRule(unittest.TestCase):
    def _m(self, pre, uni, k0):
        return {'pre_hit': {'label_oracle_fatal_rate': pre, 'k0_hit_rate': k0},
                'uniform': {'label_oracle_fatal_rate': uni}}

    def _sets(self, e2, m3):
        return {'e2': self._m(*e2), 'm3': self._m(*m3)}

    def test_supported(self):
        a = self._sets((0.34, 0.02, 0.37), (0.20, 0.03, 0.30))
        b = self._sets((0.30, 0.01, 0.40), (0.22, 0.03, 0.40))
        self.assertEqual(m36.h36_verdict(a, b, True), 'SUPPORTED')
        self.assertEqual(m36.h36_verdict(a, b, False), 'INDETERMINATE')

    def test_falsified_and_indeterminate(self):
        a = self._sets((0.34, 0.02, 0.37), (0.20, 0.03, 0.30))
        self.assertEqual(m36.h36_verdict(a, self._sets((0.30, 0.01, 0.4), (0.30, 0.01, 0.3)), True), 'FALSIFIED')
        self.assertEqual(m36.h36_verdict(a, self._sets((0.30, 0.01, 0.4), (0.25, 0.01, 0.3)), True), 'INDETERMINATE')
        # uniform slack violated on set A -> not SUPPORTED, set B lower -> INDETERMINATE
        a2 = self._sets((0.34, 0.02, 0.37), (0.20, 0.05, 0.30))
        self.assertEqual(m36.h36_verdict(a2, self._sets((0.30, 0.01, 0.4), (0.20, 0.01, 0.3)), True), 'INDETERMINATE')
        # K0 worse on set B -> not SUPPORTED
        self.assertEqual(m36.h36_verdict(a, self._sets((0.30, 0.01, 0.4), (0.20, 0.01, 0.41)), True), 'INDETERMINATE')

    def test_variant_metrics(self):
        st = [{'stratum': 'pre_hit', 'safe': [1, 2], 'labels': {'e2': 0, 'm3': 1}, 'k0_hit': {'e2': True, 'm3': False},
               'oracle_label': 1},
              {'stratum': 'pre_hit', 'safe': [], 'labels': {'e2': 0, 'm3': 0}, 'k0_hit': {'e2': True, 'm3': True},
               'oracle_label': 0},
              {'stratum': 'uniform', 'safe': [0], 'labels': {'e2': 0, 'm3': 9}, 'k0_hit': {'e2': False, 'm3': False},
               'oracle_label': 0}]
        e2, m3 = m36.variant_metrics(st, 'e2'), m36.variant_metrics(st, 'm3')
        self.assertEqual(e2['pre_hit']['label_oracle_fatal_rate'], 1.0)
        self.assertEqual(m3['pre_hit']['label_oracle_fatal_rate'], 0.0)
        self.assertEqual(m3['uniform']['label_oracle_fatal_rate'], 1.0)
        self.assertEqual(e2['pre_hit']['k0_hit_rate'], 1.0)
        self.assertEqual(m3['pre_hit']['k0_hit_rate'], 0.5)
        self.assertEqual(m3['all']['label_change_vs_e2'], 2)
        self.assertEqual(m3['all']['label_stay_share'], 2 / 3)

    def test_seed_guards_and_budget(self):
        with self.assertRaises(SystemExit):
            m36.check_seed(43000, m36.SEEDS_B)
        with self.assertRaises(SystemExit):
            m36.check_seed(42152, m36.SEEDS_B)
        with self.assertRaises(SystemExit):
            m36.check_seed(47000, m36.SEEDS_B)
        m36.check_seed(42152, m36.DEV_SEEDS)
        m36.check_seed(47004, m36.SEEDS_B)
        self.assertFalse(set(m36.SEEDS_B) & set(m36.SEEDS_A))
        self.assertLessEqual(sum(m36.worst_case(18662, fid_prefix=70000).values()), m36.HARD_STOP)


@unittest.skipUnless((EVID / 'result.json').exists(), 'M36 evidence not committed yet')
class Recompute(unittest.TestCase):
    def test_recompute_identical(self):
        self.assertEqual(m36.main(['recompute', '--out-dir', str(EVID)]), 0)
        r = json.loads((EVID / 'result.json').read_text())
        self.assertIn(r['h36']['verdict'], ('SUPPORTED', 'FALSIFIED', 'INDETERMINATE'))


if __name__ == '__main__':
    unittest.main()
