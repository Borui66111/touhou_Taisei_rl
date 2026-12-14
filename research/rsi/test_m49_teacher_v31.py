"""M49 tests: v3-m3 path bit-identical to a frozen pre-M49 copy (fuzz), fd_nomove semantics (NOMOVE only,
moving non-NOMOVE bullets keep the exported velocity), job plan / seeds / budget, H49 verdict rule (brief
literals), pure mechanism helpers, preregistration-time pipeline-check evidence. Pure stdlib except the
scorer tests (numpy; skipped without it)."""
import hashlib
import json
import math
import pathlib
import random
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import risk_aware_teacher as rat  # noqa: E402
import m49_teacher_v31 as m49  # noqa: E402

try:
    import numpy as np  # noqa: F401
    HAVE_NP = True
except ImportError:  # pure CI step
    HAVE_NP = False

EVID = HERE / 'evidence' / 'm49_teacher_v31_20261201'
NOMOVE = 1 << 8
EXACT_FD = (1.25, -1.25, 2.5, -2.5, 5.0, -5.0, 0.625, -0.625, 0.0, 10.0)   # fd / 20 * 20 == fd exactly


# ---- frozen copy of risk_aware_scores_geom before M49 (risk_aware_teacher.py @ 0f003b6), for the fuzz
def _frozen_geom(obs, raw_bullets, margin, horizon=18):
    """M36 teacher-v3 candidate: E2 scoring (risk_aware_scores) with ONLY the per-bullet clearance changed.

    raw_bullets: one (angle_rad, collision_size_x_px, collision_size_y_px) per *active* obs bullet slot, in
    obs['bullets'] order (from the raw FFI snapshot; see m36_teacher_geom.raw_enemy_bullets). The clearance
    of a bullet is the distance from the player point to the bullet's collision ellipse at E2's closest-
    approach time t (Taisei 5668c41b src/projectile.c calc_projectile_collision: Ellipse axes =
    collision_size as full lengths, i.e. semi-axes 0.5 * collision_size, rotated by angle + pi/2;
    src/util/geometry.c point_in_ellipse), minus `margin` px, clamped at 0 as in E2. t, the risk formula
    (110 * exp(-clearance / 14) / (1 + t / 18)), walls, position, lasers, motion cost and speeds
    (5.5 / 2.5 px) are E2's, unchanged."""
    import numpy as np
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= 60:
        raise ValueError("Horizon must be an integer in 1..60")
    active = [b for b in obs["bullets"] if len(b) >= 7 and b[6]]
    if len(active) != len(raw_bullets):
        raise ValueError(f"raw_bullets ({len(raw_bullets)}) must align with the active obs bullets ({len(active)})")
    p = obs["player"]
    px, py = float(p[0]) * rat.WIDTH, float(p[1]) * rat.HEIGHT
    boss = obs["boss"]
    target_x = max(rat.LEFT, min(rat.RIGHT, px + float(boss[1]) * rat.WIDTH)) if boss[0] else rat.WIDTH / 2.0
    target_y = 480.0
    n = len(active)
    if n:
        bdx = np.array([float(b[0]) * rat.WIDTH for b in active])
        bdy = np.array([float(b[1]) * rat.HEIGHT for b in active])
        bvx = np.array([float(b[2]) * 20.0 for b in active])
        bvy = np.array([float(b[3]) * 20.0 for b in active])
        th = np.array([float(r[0]) for r in raw_bullets]) + math.pi / 2.0
        ca, sa = np.cos(th), np.sin(th)
        semi_a = 0.5 * np.abs(np.array([float(r[1]) for r in raw_bullets]))
        semi_b = 0.5 * np.abs(np.array([float(r[2]) for r in raw_bullets]))
    moves = []
    for action in range(18):
        dx, dy = rat.DIRECTIONS[action % 9]
        norm = math.hypot(dx, dy) or 1.0
        speed = 2.5 if action >= 9 else 5.5
        moves.append((dx, dy, speed * dx / norm, speed * dy / norm))
    risks = [0.0] * 18
    if n:
        vx = np.array([m[2] for m in moves])[:, None]
        vy = np.array([m[3] for m in moves])[:, None]
        rvx = bvx[None, :] - vx
        rvy = bvy[None, :] - vy
        rs2 = rvx * rvx + rvy * rvy
        with np.errstate(divide='ignore', invalid='ignore'):
            tt = np.where(rs2 > 1e-10, np.clip(-(bdx[None, :] * rvx + bdy[None, :] * rvy) / np.where(rs2 > 1e-10, rs2, 1.0),
                                               0.0, float(horizon)), 0.0)
        qx, qy = bdx[None, :] + rvx * tt, bdy[None, :] + rvy * tt      # bullet centre relative to the player at t
        uu = qx * ca[None, :] + qy * sa[None, :]                         # cdot(q, dir)
        vv = qx * sa[None, :] - qy * ca[None, :]                         # ccross(q, dir) (sign irrelevant)
        dist = rat.ellipse_distance(uu, vv, np.broadcast_to(semi_a, uu.shape), np.broadcast_to(semi_b, uu.shape))
        clearance = np.maximum(0.0, dist - float(margin))
        r = 110.0 * np.exp(-clearance / 14.0) / (1.0 + tt / 18.0)
        risks = [float(x) for x in r.sum(axis=1)]
    scores = []
    for action in range(18):
        dx, dy, vx_, vy_ = moves[action]
        nx, ny = px + vx_ * horizon, py + vy_ * horizon
        wall_cost = rat._wall_penalty(px, py, nx, ny, vx_, vy_)
        position_cost = .022 * abs(max(rat.LEFT, min(rat.RIGHT, nx)) - target_x) + .016 * abs(
            max(rat.TOP, min(rat.BOTTOM, ny)) - target_y)
        risk = risks[action]
        for z in obs["lasers"]:
            if len(z) < 4 or not z[3]:
                continue
            lx, ly = float(z[0]) * rat.WIDTH, float(z[1]) * rat.HEIGHT
            t = min(horizon, 8)
            sep = math.hypot(lx - vx_ * t, ly - vy_ * t)
            clearance = max(0.0, sep - 30.0 * abs(float(z[2])) - 6.0)
            risk += 60.0 * math.exp(-clearance / 16.0)
        motion_cost = .04 * (abs(dx) + abs(dy))
        scores.append(-risk - wall_cost - position_cost - motion_cost)
    return scores




def rand_state(rng, n_max=40):
    """Random obs + raw (angle, cs_x, cs_y) + per-bullet (flags, fd_x, fd_y)."""
    bullets, raw, extra = [], [], []
    n = rng.randint(0, n_max)
    for k in range(64):
        if k < n:
            sx, sy = rng.choice([(6, 12), (7, 7), (9, 12), (12.6, 12.6), (rng.uniform(1, 30), rng.uniform(1, 30))])
            bullets.append([rng.uniform(-.3, .3), rng.uniform(-.3, .3), rng.choice(EXACT_FD) / 20.0,
                            rng.choice(EXACT_FD) / 20.0, sx / 30, sy / 30, 1.0])
            raw.append((rng.uniform(-4, 4), float(sx), float(sy)))
            flags = rng.choice([0, 16, 16640, 0xC100, NOMOVE, 0x4000])
            extra.append((flags, rng.choice(EXACT_FD), rng.choice(EXACT_FD)))
        else:
            bullets.append([0.0] * 7)
    lasers = [[rng.uniform(-.2, .2), rng.uniform(-.2, .2), rng.uniform(0, .2), 1.0] if rng.random() < .1 else [0.0] * 4
              for _ in range(8)]
    obs = {'player': [rng.uniform(0, 1), rng.uniform(0, 1), 0, 0, 0, 3, 0, 0],
           'boss': [rng.random() < .5, rng.uniform(-.5, .5), 0, 1, 0, 0], 'bullets': bullets, 'lasers': lasers}
    return obs, raw, extra


def raw6(raw, extra):
    return [r + e for r, e in zip(raw, extra)]


def substituted(obs, extra):
    """obs with each NOMOVE bullet's velocity slots set to fd / 20 (exact for EXACT_FD)."""
    o = json.loads(json.dumps(obs))
    act = [b for b in o['bullets'] if b[6]]
    for b, (fl, fx, fy) in zip(act, extra):
        if fl & NOMOVE:
            b[2], b[3] = fx / 20.0, fy / 20.0
    return o


@unittest.skipUnless(HAVE_NP, 'numpy required')
class Scorer(unittest.TestCase):
    def test_default_path_bit_identical_fuzz(self):
        rng = random.Random(49)
        for _ in range(800):
            obs, raw, _ = rand_state(rng)
            m = rng.choice([0.0, 3.0, 6.0])
            self.assertEqual(rat.risk_aware_scores_geom(obs, raw, m), _frozen_geom(obs, raw, m))
            self.assertEqual(rat.risk_aware_scores_geom(obs, raw, m, velocity_mode='exported'), _frozen_geom(obs, raw, m))

    def test_fd_nomove_equals_frozen_with_substituted_velocity(self):
        rng = random.Random(4949)
        n_changed = 0
        for _ in range(800):
            obs, raw, extra = rand_state(rng)
            got = rat.risk_aware_scores_geom(obs, raw6(raw, extra), 3.0, velocity_mode='fd_nomove')
            self.assertEqual(got, _frozen_geom(substituted(obs, extra), raw, 3.0))
            n_changed += got != _frozen_geom(obs, raw, 3.0)
        self.assertGreater(n_changed, 100)   # the override is exercised

    def test_no_nomove_bullet_means_identical(self):
        rng = random.Random(7)
        for _ in range(400):
            obs, raw, extra = rand_state(rng)
            extra = [(fl & ~NOMOVE, fx, fy) for fl, fx, fy in extra]
            self.assertEqual(rat.risk_aware_scores_geom(obs, raw6(raw, extra), 3.0, velocity_mode='fd_nomove'),
                             _frozen_geom(obs, raw, 3.0))

    def test_moving_non_nomove_bullet_keeps_exported_velocity(self):
        """Auditor run-5 note: a non-NOMOVE bullet with a moving exported velocity and an fd that differs
        (previous_position == position at snapshot time -> fd = 0) keeps its exported velocity."""
        obs = {'player': [0.5, 0.8, 0, 0, 0, 3, 0, 0], 'boss': [0, 0, 0, 0, 0, 0], 'lasers': [[0.0] * 4] * 8,
               'bullets': [[0.0, -0.1, 0.0, 2.5 / 20, 7 / 30, 7 / 30, 1.0]] + [[0.0] * 7] * 63}
        raw = [(0.0, 7.0, 7.0)]
        base = _frozen_geom(obs, raw, 3.0)
        for flags in (0, 16, 0x4000, 0x8000 | 16):
            self.assertEqual(rat.risk_aware_scores_geom(obs, [(0.0, 7.0, 7.0, flags, 0.0, 0.0)], 3.0,
                                                        velocity_mode='fd_nomove'), base)
        # the same bullet flagged NOMOVE with fd = 0 is scored as stationary (differs from the moving one)
        still = rat.risk_aware_scores_geom(obs, [(0.0, 7.0, 7.0, 16640, 0.0, 0.0)], 3.0, velocity_mode='fd_nomove')
        self.assertNotEqual(still, base)
        obs0 = json.loads(json.dumps(obs))
        obs0['bullets'][0][3] = 0.0
        self.assertEqual(still, _frozen_geom(obs0, raw, 3.0))

    def test_nomove_without_previous_position_keeps_exported(self):
        obs, raw, extra = rand_state(random.Random(3), n_max=20)
        extra = [(fl | NOMOVE, None, None) for fl, _, _ in extra]
        self.assertEqual(rat.risk_aware_scores_geom(obs, raw6(raw, extra), 3.0, velocity_mode='fd_nomove'),
                         _frozen_geom(obs, raw, 3.0))

    def test_bad_mode_and_bad_entries_raise(self):
        obs, raw, extra = rand_state(random.Random(5), n_max=5)
        while not raw:
            obs, raw, extra = rand_state(random.Random(len(raw) + 11), n_max=5)
        with self.assertRaises(ValueError):
            rat.risk_aware_scores_geom(obs, raw, 3.0, velocity_mode='fd_all')
        with self.assertRaises(ValueError):
            rat.risk_aware_scores_geom(obs, raw, 3.0, velocity_mode='fd_nomove')


class Plan(unittest.TestCase):
    def test_jobs_order_budget_and_seeds(self):
        jobs = m49.plan_jobs()
        self.assertEqual(len(jobs), 2 * 8 + 2 * 4 + 8 + 8)
        self.assertEqual(jobs[0], ('p1', 's3', 'm3', 47900, 10_000))
        self.assertEqual(jobs[1], ('p1', 's3', 'v31', 47900, 10_000))
        self.assertEqual([j[0] for j in jobs], ['p1'] * 24 + ['p2'] * 16)
        self.assertEqual(m49.worst_case(), 560_650)
        self.assertLessEqual(m49.worst_case(), m49.HARD_STOP)
        dev = set(range(42152, 42168))
        for ph, part, v, s, cap in jobs:
            self.assertNotIn(s, m49.SEALED)
            self.assertEqual(cap, 10_000 if part == 's3' else 20_000)
            if ph == 'p1':
                self.assertNotIn(s, dev)
                self.assertTrue(47000 <= s <= 47999)
            else:
                self.assertIn(s, dev)
                self.assertEqual(v, 'v31')
        self.assertEqual({s for ph, pt, v, s, c in jobs if ph == 'p2' and pt == 's3'}, set(range(42152, 42160)))
        self.assertEqual({s for ph, pt, v, s, c in jobs if ph == 'p2' and pt == 's1'}, set(range(42160, 42168)))

    def test_check_seed(self):
        for bad in (('p1', 's3', 'm3', 42152), ('p2', 's3', 'm3', 42152), ('p2', 's1', 'v31', 42152),
                    ('p1', 's3', 'v31', 43000), ('pipe', 's3', 'v31', 42152), ('smoke', 's3', 'v31', 47900),
                    ('p1', 's1', 'e2', 47920)):
            with self.assertRaises(SystemExit):
                m49.check_seed(*bad)
        for good in (('p1', 's3', 'v31', 47907), ('p1', 's1', 'm3', 47923), ('p2', 's3', 'v31', 42159),
                     ('p2', 's1', 'v31', 42167), ('pipe', 's3', 'm3', 42152), ('smoke', 's1', 'v31', 47950)):
            m49.check_seed(*good)


def _seed(alive, hit, cleared=False, bombs=0):
    return {'alive_frames': alive, 'first_hit_decision': hit, 'cleared': cleared, 'bombs_used': bombs}


class Verdict(unittest.TestCase):
    def test_supported(self):
        s3 = [_seed(4600, 900)] * 6 + [_seed(4600, 635)] * 2
        s1 = [_seed(12000, None, True)] * 7 + [_seed(12000, 500)]
        self.assertEqual(m49.verdict_h49(s3, s1, True)[0], 'SUPPORTED')
        self.assertEqual(m49.verdict_h49([_seed(4562.7, None)] * 8, [_seed(11936, None, True)] * 8, True)[0],
                         'SUPPORTED')

    def test_falsified_each_clause(self):
        good3, good1 = [_seed(5000, 900)] * 8, [_seed(12500, None, True)] * 8
        self.assertEqual(m49.verdict_h49([_seed(2794.5, 900)] * 8, good1, True)[0], 'FALSIFIED')
        self.assertEqual(m49.verdict_h49([_seed(5000, 635)] * 6 + [_seed(5000, 900)] * 2, good1, True)[0],
                         'FALSIFIED')
        self.assertEqual(m49.verdict_h49(good3, [_seed(11307.9, None, True)] * 8, True)[0], 'FALSIFIED')

    def test_indeterminate(self):
        good1 = [_seed(12500, None, True)] * 8
        self.assertEqual(m49.verdict_h49([_seed(3000, 900)] * 8, good1, True)[0], 'INDETERMINATE')
        self.assertEqual(m49.verdict_h49([_seed(5000, 900)] * 8, [_seed(12500, None, True)] * 6 +
                                         [_seed(12500, 10)] * 2, True)[0], 'INDETERMINATE')        # clears 6/8
        self.assertEqual(m49.verdict_h49([_seed(5000, 900)] * 8, good1[:7] + [_seed(12500, None, True, 1)],
                                         True)[0], 'INDETERMINATE')                                 # a Bomb
        self.assertEqual(m49.verdict_h49([_seed(5000, 900)] * 5 + [_seed(5000, 600)] * 3, good1, True)[0],
                         'INDETERMINATE')                                                          # 5/8 later
        self.assertEqual(m49.verdict_h49(None, None, False)[0], 'INDETERMINATE')

    def test_brief_literals(self):
        self.assertEqual((m49.SUP_S3_MEAN, m49.SUP_S1_MEAN, m49.FAL_S3_MEAN), (4562.7, 11936.0, 2794.6))
        self.assertAlmostEqual(m49.FAL_S1_MEAN, 11307.96, places=6)
        self.assertTrue(m49.hit_after(None) and m49.hit_after(636) and not m49.hit_after(635))


class Helpers(unittest.TestCase):
    def test_v_eff(self):
        self.assertEqual(m49.v_eff(16640, (10.0, 5.0), (7.0, 4.0), (0.0, 0.0)), (3.0, 1.0))
        self.assertEqual(m49.v_eff(0x4000, (10.0, 5.0), (10.0, 5.0), (2.0, -1.0)), (2.0, -1.0))
        self.assertEqual(m49.v_eff(NOMOVE, (10.0, 5.0), None, (2.0, -1.0)), (2.0, -1.0))

    def test_resid_max(self):
        straight = [((float(k), 2.0 * k), (1.0, 2.0)) for k in range(16)]
        self.assertEqual(m49.resid_max(straight), 0.0)
        frozen = [((float(k), 0.0), (0.0, 0.0)) for k in range(16)]
        self.assertEqual(m49.resid_max(frozen), 14.0)
        self.assertIsNone(m49.resid_max(frozen[:1]))
        self.assertEqual(m49.resid_max(frozen[-3:]), 2.0)

    def test_first_events(self):
        rows = [{'action_index': i, 'pre': {'alive': i < 5 or i > 7, 'deaths': 0 if i < 9 else 1},
                 'post': {'alive': not (4 <= i <= 6), 'deaths': 0 if i < 8 else 1}} for i in range(12)]
        self.assertEqual(m49.first_events(rows), (4, 8))


class PrecheckEvidence(unittest.TestCase):
    def test_pipecheck_reproduced_and_manifest(self):
        pc = json.loads((EVID / 'pipecheck' / 'pipecheck.json').read_text())
        self.assertTrue(pc['reproduced'])
        self.assertTrue(pc['check']['identical_to_m37'])
        self.assertEqual((pc['check']['n_rows'], pc['check']['first_hit_decision']), (648, 635))
        hit = json.loads((EVID / 'pipecheck' / 's3_m3_42152.hit.json').read_text())
        self.assertEqual((hit['spawn_id'], hit['flags'], hit['cause_class']), (11105, 16640, 'nomove'))   # = M45
        man = (EVID / 'SHA256SUMS.prereg').read_text().split('\n')
        n = 0
        for line in man:
            if not line.strip():
                continue
            digest, name = line.split(None, 1)
            self.assertEqual(hashlib.sha256((EVID / name.strip()).read_bytes()).hexdigest(), digest, name)
            n += 1
        self.assertGreaterEqual(n, 7)


if __name__ == '__main__':
    unittest.main()
