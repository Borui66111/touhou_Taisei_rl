"""Tests for TSKILL3 v1.1 (my_test/native_rl/obs_tskill3.py, schema tskill3_v1.1) and
research/rsi/m50_tskill3_v11_validate.py (M50). Needs numpy; no native library, no torch."""
import calendar
import math
import pathlib
import random
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
try:
    import numpy as np
    from native_rl import obs_tskill3 as T
    import m50_tskill3_v11_validate as m50
except ImportError:  # pure CI step without numpy
    np = None

NS = types.SimpleNamespace


def V(x, y):
    return NS(x=float(x), y=float(y))


# ------------------------------------------------------------------ frozen copy of the v1 code (tskill3_v1 @ 0f02f0f)
def _v1_bullet_arrays(projectiles):
    rows = [(z.position.x, z.position.y, z.velocity.x, z.velocity.y, z.collision_size.x, z.collision_size.y, z.angle)
            for z in projectiles if z.category == 1]
    a = np.asarray(rows, dtype=np.float64).reshape(-1, 7)
    return {'pos': a[:, 0:2], 'vel': a[:, 2:4], 'axes': a[:, 4:6], 'angle': a[:, 6]}


def _v1_laser_segments(arrays):
    out = []
    pts = arrays['laser_points']
    for las in arrays['lasers']:
        if not las.collision_active:
            continue
        seg = pts[las.first_point:las.first_point + las.point_count]
        for p, q in zip(seg[:-1], seg[1:]):
            out.append((p.position.x, p.position.y, q.position.x, q.position.y, max(p.half_width, q.half_width)))
    return out


def _v1_block(snapshot):
    st, arrays = snapshot
    p = st.player
    px, py = p.position.x, p.position.y
    b = _v1_bullet_arrays(arrays['projectiles'])
    first = T.first_hit_frames(T.player_paths(px, py), b, geometry='true', lasers=_v1_laser_segments(arrays))
    walls = [(px - 16.0) / 448.0, (464.0 - px) / 448.0, (py - 16.0) / 528.0, (544.0 - py) / 528.0]
    vel = [p.velocity.x / 5.625, p.velocity.y / 5.625]
    if len(b['pos']):
        d2 = ((b['pos'] - np.array([px, py])) ** 2).sum(axis=1)
        n64, n128 = int((d2 <= 64 * 64).sum()), int((d2 <= 128 * 128).sum())
    else:
        n64 = n128 = 0
    return walls + vel + T.encode_tti(first) + T.item_block(arrays['items'], px, py) + [min(n64, 64) / 64, min(n128, 64) / 64]


def proj(x, y, vx=0.0, vy=0.0, flags=0, prev=None, size=(8.0, 8.0), angle=0.0, cat=1):
    px, py = prev if prev is not None else (x, y)
    return NS(category=cat, position=V(x, y), previous_position=V(px, py), velocity=V(vx, vy),
              collision_size=V(*size), angle=float(angle), flags=flags, spawn_id=1)


def snapshot(player, projectiles=(), lasers=(), items=()):
    pts, ls = [], []
    for active, poly in lasers:
        ls.append(NS(collision_active=active, first_point=len(pts), point_count=len(poly)))
        pts += [NS(position=V(x, y), half_width=float(hw)) for x, y, hw in poly]
    st = NS(player=NS(position=V(*player), velocity=V(0, 0)))
    return st, {'projectiles': list(projectiles), 'lasers': ls, 'laser_points': pts,
                'items': [NS(position=V(x, y), item_type=t) for x, y, t in items]}


def random_snapshot(rng, nomove_moving=True, with_lasers=True):
    pl = (rng.uniform(20, 460), rng.uniform(20, 540))
    ps = []
    for _ in range(rng.randint(0, 60)):
        x, y = pl[0] + rng.uniform(-150, 150), pl[1] + rng.uniform(-150, 150)
        nm = rng.random() < 0.4
        flags = (T.PFLAG_NOMOVE | (0x4000 if rng.random() < 0.5 else 0)) if nm else rng.choice([0, 0x10, 0x4000])
        if nm:
            prev = (x - rng.uniform(-4, 4), y - rng.uniform(-4, 4)) if nomove_moving else (x, y)
            vx = vy = 0.0
        else:
            prev = (x, y)
            vx, vy = rng.uniform(-5, 5), rng.uniform(-5, 5)
        ps.append(proj(x, y, vx, vy, flags, prev, (rng.choice([6, 7, 8, 12]), rng.choice([6, 7, 12])),
                       rng.uniform(-3.2, 3.2), cat=1 if rng.random() < 0.9 else 2))
    ls = []
    if with_lasers:
        for _ in range(rng.randint(0, 3)):
            poly = [(pl[0] + rng.uniform(-120, 120), pl[1] + rng.uniform(-120, 120), rng.uniform(1, 14)) for _ in range(rng.randint(2, 5))]
            ls.append((rng.random() < 0.8, poly))
    its = [(rng.uniform(0, 480), rng.uniform(0, 560), rng.randint(1, 7)) for _ in range(rng.randint(0, 12))]
    return snapshot(pl, ps, ls, its)


@unittest.skipIf(np is None, 'numpy not available')
class SchemaV11(unittest.TestCase):
    def test_v1_default_bit_identical_to_frozen_copy(self):
        rng = random.Random(50)
        for _ in range(300):
            s = random_snapshot(rng)
            self.assertEqual(T.tskill3_block(s), _v1_block(s))
            self.assertEqual(T.tskill3_block(s, schema=T.SCHEMA), _v1_block(s))
            self.assertEqual(T.laser_segments(s[1]), _v1_laser_segments(s[1]))
            a, b = T.bullet_arrays(s[1]['projectiles']), _v1_bullet_arrays(s[1]['projectiles'])
            for k in a:
                self.assertEqual(a[k].tobytes(), b[k].tobytes())

    def test_v11_equals_v1_without_moving_nomove_or_lasers(self):
        rng = random.Random(51)
        for _ in range(200):
            s = random_snapshot(rng, nomove_moving=False, with_lasers=False)
            self.assertEqual(T.tskill3_block(s, schema=T.SCHEMA_V11), T.tskill3_block(s))

    def test_only_tti_block_differs(self):
        rng = random.Random(52)
        diff = 0
        for _ in range(200):
            s = random_snapshot(rng)
            a, b = T.tskill3_block(s), T.tskill3_block(s, schema=T.SCHEMA_V11)
            self.assertEqual(len(a), 66)
            self.assertEqual(a[:6], b[:6])
            self.assertEqual(a[24:], b[24:])
            diff += a[6:24] != b[6:24]
        self.assertGreater(diff, 0)

    def test_nomove_rule_only_on_flagged_bullets(self):
        ps = [proj(100, 100, 0, 0, T.PFLAG_NOMOVE | 0x4000, prev=(97, 98)),   # task-moved NOMOVE: v = (3, 2)
              proj(200, 200, 4.0, -1.0, 0x4000, prev=(200, 200)),               # moving, not NOMOVE: keeps (4, -1)
              proj(300, 300, 1.5, 1.5, 0x10, prev=(290, 290)),                  # not NOMOVE: prev ignored
              proj(50, 50, 9, 9, T.PFLAG_NOMOVE, prev=(50, 50), cat=2)]        # not an enemy bullet: dropped
        b = T.bullet_arrays(ps, velocity_mode='fd_nomove')
        self.assertEqual(b['vel'].tolist(), [[3.0, 2.0], [4.0, -1.0], [1.5, 1.5]])
        self.assertEqual(T.bullet_arrays(ps)['vel'].tolist(), [[0.0, 0.0], [4.0, -1.0], [1.5, 1.5]])
        with self.assertRaises(ValueError):
            T.bullet_arrays(ps, velocity_mode='fd_all')

    def test_nomove_bullet_walking_into_player(self):
        # stays at (240, 300); NOMOVE bullet at (240, 270) moving +3 px/frame (exported 0): v1 blind, v1.1 sees it
        s = snapshot((240, 300), [proj(240, 270, 0, 0, T.PFLAG_NOMOVE | 0x4000, prev=(240, 267), size=(7, 7))])
        t1 = T.tskill3_block(s)[6]
        t11 = T.tskill3_block(s, schema=T.SCHEMA_V11)[6]
        self.assertEqual(t1, 0.0)
        self.assertAlmostEqual(t11, 1 - 9 / 60)          # 270 + 3t >= 296.5 -> t = 9

    def test_laser_collision_radius(self):
        self.assertEqual(T.collision_radius(10.0, 'collision'), 6.0)
        self.assertEqual(T.collision_radius(5.0, 'collision'), 2.0)
        self.assertEqual(T.collision_radius(3.0, 'collision'), 2.0)
        self.assertEqual(T.collision_radius(3.0, 'visual'), 3.0)
        with self.assertRaises(ValueError):
            T.collision_radius(3.0, 'x')
        # horizontal laser 7 px above a staying player: hw 10 -> v1 hit at t=1, v1.1 (radius 6) no hit
        s = snapshot((240, 300), lasers=[(True, [(100, 293, 10), (400, 293, 10)])])
        self.assertEqual(T.tskill3_block(s)[6], 1 - 1 / 60)
        self.assertEqual(T.tskill3_block(s, schema=T.SCHEMA_V11)[6], 0.0)
        segs = T.laser_segments(s[1], laser_radius='collision')
        self.assertEqual(segs, [(100.0, 293.0, 400.0, 293.0, 6.0)])
        # inactive lasers are ignored by both schemas
        s = snapshot((240, 300), lasers=[(False, [(100, 300, 10), (400, 300, 10)])])
        self.assertEqual(T.tskill3_block(s, schema=T.SCHEMA_V11)[6], 0.0)

    def test_schema_options_and_attribution(self):
        self.assertEqual(T.schema_options(), ('exported', 'visual'))
        self.assertEqual(T.schema_options(T.SCHEMA_V11), ('fd_nomove', 'collision'))
        self.assertEqual(T.schema_options(T.SCHEMA, velocity_mode='fd_nomove'), ('fd_nomove', 'visual'))
        with self.assertRaises(ValueError):
            T.schema_options('tskill3_v2')
        self.assertEqual(m50.PRED_OPTS['v11'][1:], T.schema_options(T.SCHEMA_V11))
        self.assertEqual(m50.PRED_OPTS['v1'][1:], T.schema_options(T.SCHEMA))
        rng = random.Random(53)
        for _ in range(50):
            s = random_snapshot(rng)
            self.assertEqual(T.tskill3_block(s, schema=T.SCHEMA_V11),
                             T.tskill3_block(s, velocity_mode='fd_nomove', laser_radius='collision'))


@unittest.skipIf(np is None, 'numpy not available')
class Driver(unittest.TestCase):
    def _ro(self, spec):
        return [{'i': i, 'alive': a, 'invulnerable': inv, 'nomove_near': n, 'laser_near': l, 'move': 0}
                for i, (a, inv, n, l) in enumerate(spec)]

    def test_select_states_rules(self):
        spec = [(True, False, 0, False)] * 70 + [(True, False, 2, False)] * 30 + [(True, False, 1, True)] * 5 + \
            [(True, False, 0, True)] * 3 + [(False, False, 4, True)] * 10 + [(True, True, 3, True)] * 10
        sel = m50.select_states({47930: self._ro(spec), 47931: self._ro(spec)})
        self.assertEqual(sel['pool'], {'L': 16, 'O': 70, 'U': 140, 'L_and_O': 10, 'vulnerable': 216})
        self.assertEqual(sel['n'], {'L': 16, 'O': 60, 'U': 50})     # O excludes the 10 L picks that are also O
        keys = [(d['seed'], d['i']) for d in sel['states']]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(sel, m50.select_states({47931: self._ro(spec), 47930: self._ro(spec)}))
        for d in sel['states']:
            r = spec[d['i']]
            self.assertTrue(r[0] and not r[1])
            if d['stratum'] == 'L':
                self.assertTrue(r[3])
            elif d['stratum'] == 'O':
                self.assertGreater(r[2], 0)
            else:
                self.assertTrue(r[2] == 0 and not r[3])

    def _conf(self, o11, o1, l11, l1):
        c = lambda a: {'pairs': 10, 'agreement': a}  # noqa: E731
        return {'O': {'v11': c(o11), 'v1': c(o1)}, 'L': {'v11': c(l11), 'v1': c(l1)}}

    def test_verdict(self):
        self.assertEqual(m50.verdict(self._conf(0.97, 0.90, 0.96, 0.96), True, True)[0], 'SUPPORTED')
        self.assertEqual(m50.verdict(self._conf(0.97, 0.95, 0.96, 0.96), True, True)[0], 'INDETERMINATE')  # +0.02 < 0.03
        self.assertEqual(m50.verdict(self._conf(0.90, 0.90, 0.99, 0.90), True, True)[0], 'FALSIFIED')      # O not better
        self.assertEqual(m50.verdict(self._conf(0.99, 0.90, 0.89, 0.80), True, True)[0], 'FALSIFIED')      # L < 0.90
        self.assertEqual(m50.verdict(self._conf(0.99, 0.90, 0.99, 0.90), False, True)[0], 'FALSIFIED')     # regression
        self.assertEqual(m50.verdict(self._conf(0.99, 0.90, 0.94, 0.90), True, True)[0], 'INDETERMINATE')
        self.assertEqual(m50.verdict(self._conf(0.99, 0.90, 0.99, 0.90), True, False)[0], 'INDETERMINATE')  # invalid
        no_l = self._conf(0.99, 0.90, 0, 0)
        no_l['L'] = {'v11': {'pairs': 0, 'agreement': None}, 'v1': {'pairs': 0, 'agreement': None}}
        v, chk = m50.verdict(no_l, True, True)
        self.assertEqual(v, 'INDETERMINATE')
        self.assertIsNone(chk['supported_checks']['L_v11_ge_0.95'])

    def _conf5(self, o11, o1, ovel, l11, l1, nl=10):
        c = lambda a, n=10: {'pairs': n, 'agreement': a if n else None}  # noqa: E731
        return {'O': {'v11': c(o11), 'v1': c(o1), 'v1_vel': c(ovel)}, 'L': {'v11': c(l11, nl), 'v1': c(l1, nl)}}

    def test_component_verdicts_amendment(self):
        cv = m50.component_verdicts
        # H50v
        r = cv(self._conf5(0.97, 0.90, 0.96, 0.99, 0.99), True, True, 40)
        self.assertEqual((r['H50v']['verdict'], r['H50l']['verdict']), ('SUPPORTED', 'SUPPORTED'))
        self.assertIn('tskill3_v1.1', r['adoption'])
        self.assertEqual(r['H50v']['O_agreement']['v1_vel'], 0.96)
        self.assertEqual(cv(self._conf5(0.97, 0.95, 0.9, 0, 0), True, True, 0)['H50v']['verdict'], 'INDETERMINATE')
        self.assertEqual(cv(self._conf5(0.94, 0.80, 0.9, 0, 0), True, True, 0)['H50v']['verdict'], 'INDETERMINATE')
        self.assertEqual(cv(self._conf5(0.90, 0.90, 0.9, 0, 0), True, True, 0)['H50v']['verdict'], 'FALSIFIED')
        self.assertEqual(cv(self._conf5(0.99, 0.90, 0.9, 0, 0), False, True, 0)['H50v']['verdict'], 'FALSIFIED')
        self.assertEqual(cv(self._conf5(0.99, 0.90, 0.9, 0, 0), True, False, 0)['H50v']['verdict'], 'INDETERMINATE')
        # H50l: untested below 30 states regardless of agreement; empty L -> UNTESTED
        r = cv(self._conf5(0.99, 0.90, 0.99, 0.0, 0.0, nl=0), True, True, 0)
        self.assertEqual((r['H50v']['verdict'], r['H50l']['verdict']), ('SUPPORTED', 'UNTESTED'))
        self.assertIn('v1 + velocity', r['adoption'])
        self.assertNotIn('tskill3_v1.1 (', r['adoption'])
        self.assertEqual(cv(self._conf5(0.99, 0.9, 0.9, 0.5, 0.5), True, True, 29)['H50l']['verdict'], 'UNTESTED')
        self.assertEqual(cv(self._conf5(0.99, 0.9, 0.9, 0.89, 0.5), True, True, 30)['H50l']['verdict'], 'FALSIFIED')
        self.assertEqual(cv(self._conf5(0.99, 0.9, 0.9, 0.94, 0.5), True, True, 30)['H50l']['verdict'], 'INDETERMINATE')
        self.assertEqual(cv(self._conf5(0.99, 0.9, 0.9, 0.96, 0.97), True, True, 30)['H50l']['verdict'], 'INDETERMINATE')
        self.assertEqual(cv(self._conf5(0.99, 0.9, 0.9, 0.96, 0.96), True, True, 30)['H50l']['verdict'], 'SUPPORTED')
        self.assertEqual(cv(self._conf5(0.99, 0.9, 0.9, 0.96, 0.96), True, False, 30)['H50l']['verdict'], 'INDETERMINATE')
        r = cv(self._conf5(0.90, 0.9, 0.9, 0.96, 0.96), True, True, 30)
        self.assertEqual((r['H50v']['verdict'], r['H50l']['verdict']), ('FALSIFIED', 'SUPPORTED'))
        self.assertIn('laser collision radius only', r['adoption'])
        self.assertEqual(cv(self._conf5(0.90, 0.9, 0.9, 0, 0, nl=0), True, True, 0)['adoption'], 'nothing adopted')
        # the overall T-157 verdict is unchanged by the amendment
        self.assertEqual(m50.verdict(self._conf(0.99, 0.90, 0.0, 0.0) | {'L': {'v11': {'pairs': 0, 'agreement': None},
                                                                              'v1': {'pairs': 0, 'agreement': None}}},
                                     True, True)[0], 'INDETERMINATE')
        self.assertEqual(m50.AMEND_EVENT, 'T-20261128-159')
        self.assertEqual(m50.PLAN_EVENT, 'T-20261128-157')
        self.assertEqual(m50.H50L_MIN_N, 30)

    def test_cause_and_misses(self):
        self.assertEqual(m50.classify_cause({'laser_margin': 1.0, 'bullet_term': 0.1, 'bullet_nomove': True}), 'laser')
        self.assertEqual(m50.classify_cause({'laser_margin': None, 'bullet_term': 0.3, 'bullet_nomove': True}), 'nomove_bullet')
        self.assertEqual(m50.classify_cause({'laser_margin': 9.0, 'bullet_term': 0.3, 'bullet_nomove': False}), 'bullet')
        self.assertEqual(m50.classify_cause({'laser_margin': None, 'bullet_term': 4.0, 'bullet_nomove': False,
                                             'enemy_margin': 0.5}), 'enemy_body')
        self.assertEqual(m50.classify_cause({'laser_margin': None, 'bullet_term': None, 'enemy_margin': None}), 'other')
        z = [0] * 18
        row = {'stratum': 'O', 'true_t': [5] + [0] * 17, 'pred': {'v11': [0, 7] + [0] * 16},
               'pred_parts': {'lasers': z, 'nomove': [0, 7] + [0] * 16, 'other_bullets': z},
               'truth': {str(k): {'cause': ({'laser_margin': None, 'bullet_term': 0.2, 'bullet_nomove': True} if k == 0 else None)}
                         for k in range(18)}}
        t = m50.miss_table([row])
        self.assertEqual(t['O']['fn_by_cause'], {'nomove_bullet': 1})
        self.assertEqual(t['O']['fp_by_source'], {'nomove_bullet': 1})
        self.assertEqual(t['L']['fn_by_cause'], {})

    def test_seg_dist_and_effective_sample(self):
        self.assertAlmostEqual(m50.seg_dist(0, 5, -10, 0, 10, 0), 5.0)
        self.assertAlmostEqual(m50.seg_dist(13, 4, -10, 0, 10, 0), 5.0)
        self.assertAlmostEqual(m50.seg_dist(3, 4, 0, 0, 0, 0), 5.0)
        ro = {1: [{'move': m} for m in (0, 1, 2)], 2: [{'move': m} for m in (0, 1, 3)], 3: [{'move': m} for m in (0, 1, 2)]}
        es = m50.effective_sample(ro)
        self.assertEqual(es['distinct_trajectories'], 2)
        self.assertEqual(es['pairwise_first_divergent_decision'], {'1-2': 2, '1-3': 3, '2-3': 2})

    def test_seeds_and_launch_guard(self):
        self.assertFalse(set(m50.SEEDS) & m50.DEV_SEALED)
        self.assertEqual(m50.SEEDS, (47930, 47931, 47932, 47933))
        self.assertNotIn(m50.SMOKE_SEED, m50.SEEDS)
        self.assertNotIn(m50.SMOKE_REG_SEED, (m50.REG_SEED,))
        with self.assertRaises(SystemExit):
            m50._check_seed(42152)
        with self.assertRaises(SystemExit):
            m50._check_seed(43000)
        m50._check_seed(47931)
        m50._check_seed(42152, pipecheck=True)
        src = (HERE / 'm50_tskill3_v11_validate.py').read_text()
        self.assertIn('time.time() < %d' % calendar.timegm((2026, 11, 30, 16, 0, 0)), src)
        self.assertEqual((m50.N_L, m50.N_O, m50.N_U, m50.NOMOVE_SEL_PX, m50.LASER_SEL_PX, m50.MAX_FRAMES, m50.HORIZON),
                         (100, 100, 50, 128.0, 96.0, 4000, 60))


RUN_DIR = ROOT / 'research/rsi/evidence/m50_tskill3_v11_20261201/run'


@unittest.skipIf(np is None, 'numpy not available')
@unittest.skipUnless((RUN_DIR / 'result.json').exists(), 'M50 run evidence not committed yet')
class M50EvidenceRecompute(unittest.TestCase):
    def test_recompute_identical(self):
        import hashlib
        import json
        res = m50.finalize(RUN_DIR, write=False)
        self.assertEqual(json.loads(json.dumps(res)), json.loads((RUN_DIR / 'result.json').read_text()))
        for line in (RUN_DIR / 'SHA256SUMS').read_text().splitlines():
            digest, name = line.split('  ', 1)
            self.assertEqual(hashlib.sha256((RUN_DIR / name).read_bytes()).hexdigest(), digest, name)
        self.assertEqual(res['verdict'], 'FALSIFIED')
        self.assertEqual(res['component_verdicts']['H50v']['verdict'], 'INDETERMINATE')
        self.assertEqual(res['component_verdicts']['H50l']['verdict'], 'FALSIFIED')


if __name__ == '__main__':
    unittest.main()
