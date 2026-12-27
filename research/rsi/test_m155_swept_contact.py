"""Tests for M155 (tti_fork_swept.py, m155_contact_check.py, m155_swept_contact.py): the swept contact against a line-by-line port of the engine's
geometry.c, the observation-only contract (AST), bodies, the killer rules, the layer and its record, criteria from brief 2026-12-16-g lane A 1, queue /
shards / stops, gates. No native library. The numeric parts need numpy (skipped in the job that has none)."""
import argparse
import ast
import hashlib
import importlib.util
import math
import pathlib
import random
import sys
import unittest
from fractions import Fraction
from types import SimpleNamespace as NS

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m155_swept_contact as m  # noqa: E402

HAVE_NP = importlib.util.find_spec('numpy') is not None
if HAVE_NP:
    import numpy as np
    import m155_contact_check as cc
    import tti_fork2 as f2
    import tti_fork_comb as fc
    import tti_fork_swept as fs
    from native_rl import obs_tskill3 as t3
SRC = (HERE / 'tti_fork_swept.py').read_text()

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M155 preregistration (lane A)'}
PRE150 = {'event_id': 'T-0', 'kind': 'experiment_plan', 'intervention': 'M150 preregistration (lane B)'}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'status': 'succeeded', 'intervention': 'M155 CP1 (lane A)',
       'metrics': {'task': 'M155', 'checkpoint': 'CP1', 'cp1_unambiguous': True, 'chosen_arm': 'swept'}}
R5, S5, B5 = (m.cand(48500, w) for w in m.WHO)
R6, S6, B6 = (m.cand(48600, w) for w in m.WHO)


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


def data(rows, arms):
    """arms = {arm: (D, ratio)}; D sits on S3L."""
    v = {g: {m.REF: [10_000] * 48, **{w: [int(10_000 * Fraction(str(r)))] * 48 for w, (_, r) in arms.items()}} for g in rows}
    c = {g: {m.REF: 20, **{w: 20 + (d if g == 's3l' else 0) for w, (d, _) in arms.items()}} for g in rows}
    return v, c


def proj(sid, x, y, vx=0.0, vy=0.0, ax=6.0, ay=6.0, ang=0.0, flags=0, prev=None, cat=1):
    px, py = prev or (x, y)
    return NS(spawn_id=sid, position=NS(x=x, y=y), velocity=NS(x=vx, y=vy), collision_size=NS(x=ax, y=ay), angle=ang, category=cat, flags=flags,
              previous_position=NS(x=px, y=py), age_frames=5)


def enemy(sid, x, y, vx=0.0, vy=0.0, r=7.0, harmful=1):
    return NS(spawn_id=sid, position=NS(x=x, y=y), velocity=NS(x=vx, y=vy), hurt_radius=r, harmful=harmful)


def boss(active=0, x=0.0, y=0.0, vx=0.0, vy=0.0, ty=1, inv=0, start=0, end=0):
    return NS(active=active, position=NS(x=x, y=y), velocity=NS(x=vx, y=vy), phase_type=ty, invulnerable=inv, phase_start_frame=start,
              phase_end_frame=end)


def snap(px, py, projs=(), enemies=(), b=None, frame=100, v=(0.0, 0.0), lasers=(), points=()):
    st = NS(logical_frame=frame, player=NS(position=NS(x=px, y=py), velocity=NS(x=v[0], y=v[1])), boss=b or boss())
    return st, {'projectiles': list(projs), 'enemies': list(enemies), 'lasers': list(lasers), 'laser_points': list(points), 'items': []}


# ------------------------------------------------------------------ geometry.c, ported line by line
def c_lineseg_ellipse(a, b, axes, angle):
    """lineseg_ellipse_intersect with e.origin = 0; bounding boxes included."""
    def rects(ra, rb, r):
        lo, hi = (min(ra[0], rb[0]), min(ra[1], rb[1])), (max(ra[0], rb[0]), max(ra[1], rb[1]))
        return not (hi[0] < -r or lo[0] > r or hi[1] < -r or lo[1] > r)

    def circle(sa, sb, rad):
        mx, my = sb[0] - sa[0], sb[1] - sa[1]
        lm2 = mx * mx + my * my
        f = 0.0 if lm2 == 0 else min(max(-(sa[0] * mx + sa[1] * my) / lm2, 0.0), 1.0)
        x, y = sa[0] + f * mx, sa[1] + f * my
        return x * x + y * y <= rad * rad
    if not rects(a, b, max(axes) * 0.5):
        return False
    if axes[0] == axes[1]:
        return circle(a, b, axes[0] * 0.5)
    ratio, c, s = axes[0] / axes[1], math.cos(-angle), math.sin(-angle)
    a, b = ((p[0] * c - p[1] * s, (p[0] * s + p[1] * c) * ratio) for p in (a, b))
    return circle(a, b, axes[0] * 0.5)


class NoOracle(unittest.TestCase):
    def test_imports(self):
        mods = set()
        for n in ast.walk(ast.parse(SRC)):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module)
        self.assertEqual(mods, {'__future__', 'math', 'numpy', 'tti_fork2', 'tti_fork_comb', 'native_rl'})

    def test_no_environment_access(self):
        tree = ast.parse(SRC)
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        for bad in ('env', 'get_state', 'set_state', 'restore', 'reset', 'oracle_lookahead', 'continuation', 'clone', 'rng', 'random', 'subprocess',
                    'm155_contact_check', 'TaiseiEnv'):
            self.assertNotIn(bad, names, bad)


@unittest.skipUnless(HAVE_NP, 'needs numpy')
class Swept(unittest.TestCase):
    def one(self, p0, p1, b0, b1, axes=(6.0, 6.0), ang=0.0):
        return bool(fs.swept_hits(np.array([[p1]], float), p0, np.array([b0], float), np.array([[b1]], float), np.array([axes], float),
                                  np.array([ang], float))[0, 0])

    def end(self, p1, b1, axes=(6.0, 6.0), ang=0.0):
        return bool(f2._bullet_hits(np.array([[p1]], float), np.array([[b1]], float), np.array([axes], float), np.array([ang], float))[0, 0])

    def test_jump_over_the_player(self):
        self.assertFalse(self.end((100, 100), (100, 110)))
        self.assertTrue(self.one((100, 100), (100, 100), (100, 90), (100, 110)))
        self.assertTrue(self.one((90, 100), (110, 100), (100, 100), (100, 100)))            # the player jumps over a resting bullet
        self.assertFalse(self.one((100, 100), (120, 100), (110, 90), (130, 110)))            # crossing paths, but 7 px apart at the closest moment

    def test_tangent(self):
        self.assertTrue(self.one((103, 100), (103, 100), (100, 90), (100, 110)))            # distance 3 = the radius: <= counts
        self.assertFalse(self.one((103.0001, 100), (103.0001, 100), (100, 90), (100, 110)))

    def test_zero_relative_motion_is_the_end_point_test(self):
        rnd = random.Random(1)
        for _ in range(500):
            p, b, ax, ang = [rnd.uniform(0, 12) for _ in range(2)], [6.0, 6.0], (rnd.uniform(2, 12), rnd.uniform(2, 12)), rnd.uniform(-4, 4)
            d = (rnd.uniform(-9, 9), rnd.uniform(-9, 9))
            self.assertEqual(self.one((p[0] - d[0], p[1] - d[1]), p, (b[0] - d[0], b[1] - d[1]), b, ax, ang), self.end(p, b, ax, ang))

    def test_equals_the_engine(self):
        rnd, n = random.Random(2), [0, 0]
        for _ in range(4000):
            p0, p1 = ([100 + rnd.uniform(-6, 6), 100 + rnd.uniform(-6, 6)] for _ in range(2))
            b0, b1 = ([100 + rnd.uniform(-25, 25), 100 + rnd.uniform(-25, 25)] for _ in range(2))
            ax = (rnd.uniform(1, 20),) * 2 if rnd.random() < 0.3 else (rnd.uniform(1, 20), rnd.uniform(1, 20))
            ang = rnd.uniform(-7, 7)
            want = c_lineseg_ellipse((p0[0] - b0[0], p0[1] - b0[1]), (p1[0] - b1[0], p1[1] - b1[1]), ax, ang + math.pi / 2)
            self.assertEqual(self.one(p0, p1, b0, b1, ax, ang), want)
            n[int(want)] += 1
        self.assertGreater(min(n), 500)

    def test_sparse_evaluation_is_exact(self):
        """Against the dense evaluation of every (action, frame, projectile), bit for bit: slow and fast bullets, wrap-around jumps, large and zero axes."""
        rng, hits = np.random.default_rng(3), 0
        for k in range(60):
            p0 = (rng.uniform(16, 464), rng.uniform(16, 544))
            paths = t3.player_paths(*p0)[[int(a) for a in rng.permutation(18)[:1 + k % 18]]]
            n = int(rng.integers(1, 120))
            pos0, vel = rng.uniform(-40, 600, (n, 2)), rng.uniform(-1, 1, (n, 2)) * rng.choice([0.0, 2.0, 15.0, 60.0, 558.0], (n, 1))
            axes, ang = rng.uniform(1, 60, (n, 2)), rng.uniform(-7, 7, n)
            axes[rng.random(n) < 0.05] = 0.0
            bpos = pos0[None] + vel[None] * np.arange(1, 61)[:, None, None]
            full, ok = np.concatenate((np.broadcast_to(np.array(p0), (len(paths), 1, 2)), paths), axis=1), (axes > 0).all(axis=1)
            u, w = fs.to_ellipse(full[:, :, None, :] - np.concatenate((pos0[None], bpos))[:, ok][None], axes[ok], ang[ok])
            want = fs.segment_touches(u[:, :-1], w[:, :-1], u[:, 1:], w[:, 1:]).any(axis=2)
            got = fs.swept_hits(paths, p0, pos0, bpos, axes, ang)
            self.assertTrue((got == want).all())
            self.assertTrue((got | ~f2._bullet_hits(paths, bpos, axes, ang)).all())         # contains every end-point contact
            hits += int(want.sum())
        self.assertGreater(hits, 1000)

    def test_forks(self):
        """A 20 px/frame bullet falling past a resting player: the old fork is blind, the swept fork names the frame; nothing moves later; the masks used by
        the contact check reproduce the pinned fork on the held paths."""
        h = f2.ProjectileHistory()
        for f, y in ((98, 10.0), (99, 30.0)):
            h.push(snap(240, 500, [proj(1, 240, y, 0, 20)], frame=f))
        s = snap(240, 500, [proj(1, 240, 50.0, 0, 20), proj(2, 300, 480, -1, 0.5, 8, 14, 0.4)], frame=100)
        h.push(s)
        old = fc.first_hit(s, h)[0]
        first, info = fs.first_hit(s, h)
        self.assertEqual((int(old[0]), int(first[0])), (0, 23))                             # 50 + 20 t passes 500 between t = 22 (490) and 23 (510)
        self.assertEqual(info['first_old'], [int(v) for v in old])
        self.assertTrue(all(b == 0 or 0 < a <= b for a, b in zip(first, old)))
        mk = cc.fork_masks(s, h, self.bodies(s), t3.player_paths(240, 500))
        self.assertEqual(list(fs.first_of(mk['old'])), list(old))
        self.assertEqual(list(fs.first_of(mk['swept'])), list(first))

    def bodies(self, *snaps):
        b = fs.BodyHistory()
        for s in snaps:
            b.push(s)
        return b

    def test_bodies(self):
        def first(s, b):
            return int(fs.first_hit(s, self.hist(s), b, actions=[0])[0][0])
        e0, e1 = (snap(100, 300, enemies=[enemy(7, 100, y, 0, 9.0)], frame=f) for f, y in ((99, 240.0), (100, 244.0)))
        self.assertEqual(first(e1, self.bodies(e0, e1)), 13)                                # observed 4 px/frame: 244 + 4 * 13 = 296 < 7 px away (strict: 49.. at 12 = 8)
        self.assertEqual(first(e1, self.bodies(e1)), 6)                                     # unseen one frame earlier: exported velocity 9
        self.assertEqual(first(e1, None), 0)                                                # the SWEPT arm has no bodies
        for bad in (enemy(7, 100, 300, harmful=0), enemy(7, 100, 300, r=0.0)):
            s = snap(100, 300, enemies=[bad])
            self.assertEqual(first(s, self.bodies(s)), 0)
        s = snap(100, 300, enemies=[enemy(7, 107, 300)])
        self.assertEqual(first(s, self.bodies(s)), 0)                                       # |d| < R is strict
        for kw, want in (({}, 1), ({'ty': 2}, 0), ({'ty': 0}, 0), ({'inv': 1}, 0), ({'inv': 1, 'ty': 4}, 1), ({'end': 90}, 0), ({'start': 110}, 10)):
            s = snap(100, 300, b=boss(1, 100, 310, **kw))
            self.assertEqual(first(s, self.bodies(s)), want, kw)

    def hist(self, s):
        h = f2.ProjectileHistory()
        h.push(s)
        return h

    def test_body_history_is_in_order(self):
        b = self.bodies(snap(0, 0, frame=5))
        with self.assertRaises(ValueError):
            b.push(snap(0, 0, frame=4))
        with self.assertRaises(RuntimeError):
            b.previous(6)
        b.push(snap(0, 0, enemies=[enemy(1, 2, 3)], frame=7))
        self.assertEqual(b.previous(7), {})                                                 # frame 6 was not seen


@unittest.skipUnless(HAVE_NP, 'needs numpy')
class ContactCheck(unittest.TestCase):
    def test_projectile_kinds(self):
        before = snap(100, 100, [proj(1, 100, 90, 0, 20), proj(2, 100, 98, 0, 1), proj(3, 200, 200), proj(4, 100, 99, flags=1 << 12)])
        after = snap(100, 100, [])
        c, n, _ = cc.projectile_contacts(before, after)
        self.assertEqual(([(x['id'], x['kind'], x['gone']) for x in c], n), ([(1, 'SWEPT', True), (2, 'END', True)], 3))
        self.assertEqual(cc.killer(c, [], []), 'projectile_end')
        self.assertEqual(cc.killer(c[:1], [], [1]), 'projectile_swept_only')
        self.assertEqual([cc.killer(c, [1], []), cc.killer([], [], [1]), cc.killer([], [], [])], ['body', 'laser', 'unknown'])

    def test_a_script_that_moves_a_bullet_after_the_test(self):
        """Stage 6 scripts wrap a bullet around and overwrite prevpos after the test: the tested position is position + velocity before the step."""
        before = snap(100, 100, [proj(1, 5, 100, -6, 0)])
        after = snap(100, 100, [proj(1, 479, 100, -6, 0, prev=(479.0, 100.0))])             # read literally, it swept across the whole field
        c, n, err = cc.projectile_contacts(before, after)
        self.assertEqual((c, n), ([], 1))
        self.assertAlmostEqual(err, 480.0)
        c, _, _ = cc.projectile_contacts(snap(100, 100, [proj(1, 100, 90, 0, 20)]), snap(100, 100, [proj(1, 300, 300, 0, 20, prev=(300.0, 300.0))]))
        self.assertEqual([x['kind'] for x in c], ['SWEPT'])

    def test_capsule(self):
        self.assertAlmostEqual(cc.capsule_dist((5, 3), (0, 0), (10, 0), 2, 2), 1.0)
        self.assertAlmostEqual(cc.capsule_dist((-5, 0), (0, 0), (10, 0), 2, 3), 3.0)
        self.assertAlmostEqual(cc.capsule_dist((14, 0), (0, 0), (10, 0), 3, 2), 2.0)        # order of the ends does not matter
        self.assertTrue(cc.segments_cross((0, 0), (10, 10), (0, 10), (10, 0)))
        self.assertFalse(cc.segments_cross((0, 0), (1, 1), (0, 10), (10, 0)))

    def test_gate(self):
        def ep(kinds, false):
            return {'pass': True, 'max_position_error_px': 0.0, 'counts': {k: 1000 if k == 'alive' else 0 for k in (
                'alive', 'alarm_old', 'alarm_swept', 'alarm_body', 'new_swept', 'new_body', 'end_false')} | {'swept_false': false},
                'hits': [{'killer': k, 'forks': {'1': {a: [True, True] for a in ('old', 'swept', 'body')}}} for k in kinds]}
        p, u = 'projectile_swept_only', 'unknown'
        for kinds, false, want in (([p] * 10, 1, True), ([p] * 10, 2, False), ([p] * 9 + [u], 0, True), ([p] * 8 + [u] * 2, 0, False)):
            self.assertEqual(cc.summarize({'s3l': [ep(kinds, false)]})['gate']['pass'], want)


class Binding(unittest.TestCase):
    def test_bind(self):
        m.check_pins()
        m.e9.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR), ('M155', m.ME, m.OUT_DIR))
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)
        self.assertEqual({g: m.SD[g] for g in m.CP1_ROWS}, {g: m.m150.STAGES[g][:3] for g in m.CP1_ROWS})
        self.assertEqual(m.m112.STAGES['s5h'][:3], (5, 3, 30_000))
        self.assertTrue(all(set(m.CP1_SEEDS[g]) <= set(m.m150.cp_seeds(g, m.REF_SRC[g][0])) for g in m.CP1_ROWS))

    def test_one_model_in_all_arms(self):
        for p in m.PARENTS:
            for w in m.WHO:
                self.assertEqual(m.committed_model_sha(m.cand(p, w)), m.m145.SHORT_SHA[p])
                self.assertEqual(m.who_of_arm(m.cand(p, w)), w)
            self.assertEqual(hashlib.sha256(pathlib.Path(m.model_path(m.cand(p, m.REF))).read_bytes()).hexdigest(), m.m145.SHORT_SHA[p])


class Layer(unittest.TestCase):
    def test_output_changed(self):
        f = m.output_changed
        safe, dodge = [3, 3, 0, None, None, 0], [3, 7, 1, 12, 40, 0]
        fb, fb_late = [3, 5, 1, 4, 8, 1], [3, 5, 1, 4, 20, 1]
        self.assertIsNone(f(safe, safe, 3, False))
        self.assertIsNone(f([3, 3, 0, 40, None, 0], safe, 3, False))                        # other frames, same outputs
        self.assertEqual(f(dodge, safe, 3, False), [3, 7, 0, 0])
        self.assertEqual(f(fb, fb_late, 2, False), [5, 5, 0, 1])                            # same move, the rule now asks for a Bomb
        self.assertIsNone(f(fb, fb_late, 0, False))
        self.assertIsNone(f(fb, fb_late, 2, True))

    def rec(self):
        return {'arm': m.SWEPT, 'decisions': 4, 'observations': 5, 'changed': [[2, 1, 6, 0, 0]], 'row_differs': 1, 'earlier_frames': 5, 'decisions_with_body': 0,
                'killers': [[3, 'laser']]}

    def test_record(self):
        rows = [[0, 0, 0], [0, 0, 0], [1, 6, 1], [0, 0, 0]]
        self.assertEqual(m.check_contact(self.rec(), m.SWEPT, rows, [3]), [])
        for r, who, h in ((self.rec(), m.BODY, [3]), (self.rec(), m.SWEPT, []), ({**self.rec(), 'changed': [[1, 1, 6, 0, 0]]}, m.SWEPT, [3]),
                          ({**self.rec(), 'decisions': 5}, m.SWEPT, [3]), ({**self.rec(), 'arm': m.REF}, m.REF, [3])):
            self.assertTrue(m.check_contact(r, who, rows, h))
        self.assertEqual(m.check_contact({**self.rec(), 'arm': m.REF, 'changed': [], 'row_differs': 0, 'earlier_frames': 0}, m.REF, rows, [3]), [])

    def test_prefix(self):
        """Equal up to the first changed decision; the predicted frames of the guard rows may differ before it."""
        tr = {'a': [[0, 0, 0, 1, 1, 0], [6, 1, 1, 1, 1, 0], [9, 9, 0, 1, 1, 0]], 'r': [[0, 0, 0, 1, 1, 0], [1, 1, 0, 1, 1, 0], [2, 2, 0, 1, 1, 0]]}
        sh = {'a': [[0, 0, 0, 50, None, 0], [1, 6, 1, 3, None, 0], [9, 9, 0, None, None, 0]], 'r': [[0, 0, 0, None, None, 0], [1, 1, 0, None, None, 0], [2, 2, 0, None, None, 0]]}

        def ep(k, changed):
            return {'prefix': k, 'ep': {f: 1 for f in m.SAME_FIELDS}, 'contact': {'changed': changed}, 'bomb': {'bombs': [], 'life_losses': []},
                    'learned': {'learned_nonzero': []}, 'db': {'requests': [], 'window': []}}
        old = m.m150._rows
        m.m150._rows = lambda x, s: (tr if s == 'trace' else sh)[x['prefix']]
        try:
            a, r = ep('a', [[1, 1, 6, 0, 0]]), ep('r', [])
            self.assertTrue(m.prefix_equal(a, r))
            self.assertFalse(m.prefix_equal({**a, 'contact': {'changed': [[2, 2, 9, 0, 0]]}}, r))        # differs at 1, before the claimed change
            self.assertFalse(m.prefix_equal({**a, 'contact': {'changed': []}}, r))
            self.assertFalse(m.prefix_equal({**a, 'contact': {'changed': [[1, 4, 6, 0, 0]]}}, r))        # the old fork's move is not what REF played
            self.assertTrue(m.prefix_equal(ep('r', []), r))
        finally:
            m.m150._rows = old


class Criteria(unittest.TestCase):
    def test_cp1(self):
        def f(h, d, gen=True, integ=True):
            r = m.cp1_rule(*data(m.CP1_ROWS, {m.SWEPT: h, m.BODY: d}), gen, integ)
            return r['verdict'], r['chosen_arm']
        self.assertEqual(f((16, 1.04), (3, 1.2)), ('PASS', m.SWEPT))
        self.assertEqual(f((16, 1.0399), (3, 1.2)), ('BORDERLINE', m.SWEPT))
        self.assertEqual(f((15, 1.5), (5, 1.5)), ('BORDERLINE', m.SWEPT))
        self.assertEqual(f((16, 1.05), (17, 1.04)), ('PASS', m.BODY))
        self.assertEqual(f((16, 1.05), (16, 1.06)), ('PASS', m.BODY))
        self.assertEqual(f((16, 1.05), (16, 1.05)), ('PASS', m.SWEPT))
        self.assertEqual(f((0, 1.5), (-3, 1.5))[0], 'FALSIFIED')
        self.assertEqual(f((1, 0.9), (-3, 0.9))[0], 'BORDERLINE')
        self.assertEqual({f((20, 1.5), (0, 1.0), *x)[0] for x in ((False,), (True, False))}, {'INTEGRITY_STOP'})

    def test_cp2(self):
        def f(d, r, gen=True, rep=True, integ=True):
            return m.cp2_rule(*data(m.CP2_ROWS, {m.SWEPT: (d, r)}), m.SWEPT, gen, rep, integ)['verdict']
        self.assertEqual([f(20, 1.04), f(19, 1.5), f(40, 1.0399), f(1, 1.0), f(0, 1.5), f(40, 0.9999)],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED'])
        self.assertEqual({f(20, 1.04, *x) for x in ((False,), (True, False), (True, True, False))}, {'INDETERMINATE'})

    def test_row_claims(self):
        def f(d, r):
            return m.cp2_rule(*data(m.CP2_ROWS, {m.BODY: (d, r)}), m.BODY, True, True, True)['row_claims']['s3l']
        self.assertEqual([f(5, 1.03), f(4, 1.03), f(5, 1.0299)], ['ARM_HOLDS', 'NOT_SHOWN', 'NOT_SHOWN'])


class Queue(unittest.TestCase):
    def test_episodes(self):
        a, b = m.run_specs('cp1'), m.run_specs('cp2', m.BODY)
        self.assertEqual((len(a), len(b)), (384, 480))
        for s in (a, b):
            self.assertEqual(len({(x[0], x[1], x[4]) for x in s}), len(s))
        self.assertEqual({m.who_of_arm(x[1]) for x in a}, {m.SWEPT, m.BODY})
        self.assertEqual({m.who_of_arm(x[1]) for x in b}, {m.REF, m.BODY})
        self.assertEqual({x[0] for x in b}, {'s3l', 's4l', 's5n', 's6e', 's5h'})
        with self.assertRaises(ValueError):
            m.run_specs('cp2')

    def test_shards_are_mixed(self):
        for cp, ch in (('cp1', None), ('cp2', m.SWEPT)):
            for i in range(m.SHARDS[cp]):
                s = m.fec.shard_of(m.run_specs(cp, ch), i, m.SHARDS[cp])
                self.assertEqual(len(s), 32)
                self.assertEqual(({x[0] for x in s}, len({m.lineage_of(x[1]) for x in s}), len({m.who_of_arm(x[1]) for x in s})), (set(m.cp_rows(cp)), 3, 2))

    def test_stops(self):
        r = m.shard_stops('cp1', m.CHECKS_LIMIT)
        self.assertTrue(r['ok'])
        self.assertEqual(r['stops'], {i: m.shard_worst('cp1', i) for i in range(12)})
        r = m.shard_stops('cp2', 8_900_000, m.SWEPT)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 20_000_000)


class Gates(unittest.TestCase):
    def test_seeds(self):
        ok = m.seed_allowed
        for c in (S5, B5):
            self.assertTrue(ok(ns(c, 3, 4, 180215), [PRE]))
            self.assertTrue(ok(ns(c, 6, 1, 185200), [PRE]))
            self.assertFalse(ok(ns(c, 3, 4, 180215), [PRE150]))
        self.assertFalse(ok(ns(R5, 3, 4, 180215), [PRE, CP1]))                     # REF is committed
        self.assertFalse(ok(ns(S5, 3, 4, 180216), [PRE, CP1]))
        self.assertFalse(ok(ns(S5, 3, 4, 178500), [PRE]))                          # CP2 seed before CP1 passed
        self.assertTrue(ok(ns(S5, 3, 4, 178500), [PRE, CP1]))
        self.assertTrue(ok(ns(R5, 5, 3, 178615), [PRE, CP1]))
        self.assertFalse(ok(ns(B5, 3, 4, 178500), [PRE, CP1]))                     # not the chosen arm
        self.assertFalse(ok(ns(S5, 4, 4, 178500), [PRE, CP1]))                     # another row's seed
        self.assertFalse(ok(ns(S5, 3, 4, 43064), [PRE, CP1]))
        self.assertFalse(ok(ns(S5, 3, 4, 42152, dev=True), [PRE, CP1]))
        self.assertTrue(ok(ns(R6, 3, 4, 180201, identity=True), []))
        self.assertFalse(ok(ns(S6, 3, 4, 180201, identity=True), []))
        self.assertTrue(ok(ns(S6, 3, 4, 175940, check=True), []))
        self.assertFalse(ok(ns(B6, 3, 4, 175940, check=True), []))
        self.assertTrue(ok(ns(B6, 6, 1, 175941, check=True), []))

    def test_cp2_arm(self):
        bad = {**CP1, 'status': 'review_required', 'metrics': {**CP1['metrics'], 'cp1_unambiguous': False}}
        amend = {'event_id': 'T-3', 'kind': 'experiment_plan', 'intervention': 'M155 Amendment A', 'parent_ids': ['T-2']}
        self.assertEqual([m.cp2_arm(x) for x in ([PRE], [PRE, CP1], [PRE, bad], [PRE, bad, amend])], [None, 'swept', None, 'swept'])

    def test_blocks(self):
        new = [x for g in m.CP2_ROWS for x in m.CP2_SEEDS[g]] + [x for _, x in m.PIPE.values()]
        self.assertEqual(len(new), len(set(new)))
        self.assertTrue(all(any(lo <= x <= hi for lo, hi in m.SCAN_BLOCKS) for x in new))
        self.assertFalse(any(lo <= x <= hi for x in new for lo, hi in m.USED))
        self.assertFalse(any(x in m.m144.SEALED for g in m.ROWS for x in m.STAGES[g][3]))


if __name__ == '__main__':
    unittest.main()
