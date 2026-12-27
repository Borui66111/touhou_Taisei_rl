"""Tests for M160 (tti_fork_moving_laser.py, m160_laser_check.py, m160_moving_lasers.py): the corrected laser motion against exact curves sampled the way the
engine samples them, the observation-only contract (AST), the gate and the choice, the layer's record, criteria from brief 2026-12-17-b lane A 1, queue /
shards / stops, gates. No native library. The numeric parts need numpy (skipped in the job that has none)."""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
import pathlib
import sys
import unittest
from fractions import Fraction
from types import SimpleNamespace as NS

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m160_moving_lasers as m  # noqa: E402

HAVE_NP = importlib.util.find_spec('numpy') is not None
if HAVE_NP:
    import numpy as np
    import m160_laser_check as lc
    import tti_fork2 as f2
    import tti_fork_moving_laser as fm
    import tti_fork_swept as fs
    from native_rl import obs_tskill3 as t3
SRC = (HERE / 'tti_fork_moving_laser.py').read_text()
PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M160 preregistration (lane A)'}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'status': 'succeeded', 'intervention': 'M160 CP1 (lane A)',
       'metrics': {'task': 'M160', 'checkpoint': 'CP1', 'cp1_unambiguous': True}}
A6, O6 = m.cand(48600, m.ARM), m.cand(48600, m.OFF)


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


def laser(curve, age, span, death=200.0, speed=1.0, width=10.0, shift=0.0, active=1, sid=7, first=0):
    """The snapshot arrays of one laser after the frame in which it was sampled at age - 1 (src/lasers/laser.c, every sample kept)."""
    t = (age - 1) * speed - span + shift
    c = span
    if t + span > death + shift:
        c += death + shift - (t + span)
    if t < 0:
        c, t = c + t, 0.0
    ns_ = math.ceil((c + 0.5) / 0.5)
    step, us, u = (c + 0.5) / ns_, [], t
    for _ in range(ns_):
        us.append(u)
        u = min(u + step, t + span)
    lab = us[:-1] + [t + span]
    hw = fm.game_half_width(width, span, np.asarray(lab) - t)
    pts = [NS(position=NS(x=curve(u)[0], y=curve(u)[1]), half_width=float(h), time=t - q, flags=1 if i == 0 else 2) for i, (u, q, h) in enumerate(zip(us, lab, hw))]
    return NS(spawn_id=sid, age_frames=age, speed=speed, timespan=span, death_time=death, time_shift=shift, width=width, collision_active=active, clear_flags=0,
              first_point=first, point_count=len(pts)), pts


def snap(frame, lasers, px=0.0, py=0.0):
    arr, pts = [], []
    for z, p in lasers:
        z.first_point = len(pts)
        arr.append(z)
        pts += p
    st = NS(logical_frame=frame, player=NS(position=NS(x=px, y=py), velocity=NS(x=0.0, y=0.0)), boss=NS(active=0, phase_type=0, invulnerable=0, phase_end_frame=0))
    return st, {'lasers': arr, 'laser_points': pts, 'projectiles': [], 'enemies': [], 'items': []}


def hist(*snaps):
    h = fm.LaserHistory()
    for s in snaps:
        h.push(s)
    return h


class NoOracle(unittest.TestCase):
    def test_imports(self):
        mods = set()
        for n in ast.walk(ast.parse(SRC)):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module)
        self.assertEqual(mods, {'__future__', 'math', 'numpy', 'tti_fork2', 'tti_fork_comb', 'tti_fork_lasermo', 'tti_fork_swept', 'native_rl'})

    def test_no_environment_access(self):
        tree = ast.parse(SRC)
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        for bad in ('env', 'get_state', 'set_state', 'restore', 'reset', 'oracle_lookahead', 'continuation', 'clone', 'rng', 'random', 'subprocess',
                    'm160_laser_check', 'TaiseiEnv'):
            self.assertNotIn(bad, names, bad)


@unittest.skipUnless(HAVE_NP, 'needs numpy')
class Motion(unittest.TestCase):
    def predicted(self, make, age, k, member='ltc'):
        """End points (joined pieces) predicted for k frames after the snapshot of age `age`."""
        s0, s1 = snap(99, [make(age - 1)]), snap(100, [make(age)])
        segs, n = fm.corrected_segments(s1, hist(s0, s1), member)
        on = segs[5][:, k - 1]
        return np.concatenate(((segs[0] + segs[1] * k)[on], (segs[2] + segs[3] * k)[on])), n

    def head_error(self, curve, age, k, span=60.0, death=200.0):
        got, n = self.predicted(lambda a: laser(curve, a, span, death), age, k)
        self.assertEqual(n['n_growing'], 1)
        want = np.asarray(curve(age - 1 + k))
        return float(np.abs(got - want).sum(axis=1).min())

    def test_head_of_a_line_an_accelerated_line_and_an_arc(self):
        line = lambda u: (100 + 3 * u, 50 + 4 * u)  # noqa: E731
        acc = lambda u: (100 + 1 * u + 0.02 * u * u, 50 + 2 * u + 0.04 * u * u)  # noqa: E731
        arc = lambda u: (200 + 60 * math.cos(0.2 * u), 200 + 60 * math.sin(0.2 * u))  # noqa: E731
        for curve, tol in ((line, 1e-6), (acc, 1e-6), (arc, 0.05)):
            for age in (20, 100):                                              # growing (head < span) and sliding
                for k in (1, 5, 15):
                    self.assertLess(self.head_error(curve, age, k), tol)

    def test_head_stops_at_the_death_time(self):
        line = lambda u: (3.0 * u, 0.0)  # noqa: E731
        s0, s1 = (snap(f, [laser(line, a, 30.0, 40.0)]) for f, a in ((99, 37), (100, 38)))
        segs, _ = fm.corrected_segments(s1, hist(s0, s1), 'ltc')
        self.assertAlmostEqual(float(segs[2][:, 0].max()), 120.0)              # death_time 40: the head goes from 37 to 40 and no further
        s0, s1 = (snap(f, [laser(line, a, 30.0, 40.0)]) for f, a in ((99, 45), (100, 46)))
        self.assertIsNone(fm.corrected_segments(s1, hist(s0, s1), 'ltc')[0])

    def test_pieces_go_when_the_tail_has_passed(self):
        line = lambda u: (3.0 * u, 0.0)  # noqa: E731
        s0, s1 = (snap(f, [laser(line, a, 10.0)]) for f, a in ((99, 50), (100, 51)))
        segs, _ = fm.corrected_segments(s1, hist(s0, s1), 'ltc')
        self.assertTrue(segs[5][0, 0] and segs[5][0, 9] and not segs[5][0, 10] and not segs[5][4, 3] and segs[5][4, 4])

    def test_a_laser_at_rest_adds_nothing_and_a_sweeping_one_moves(self):
        rest = lambda a: laser(lambda u: (100 + 50 * u, 300.0), 80, 4.0, 130.0, 0.0, 15.0, 4.0)  # noqa: E731
        s0, s1 = snap(99, [rest(0)]), snap(100, [rest(1)])
        self.assertIsNone(fm.corrected_segments(s1, hist(s0, s1), 'ltc')[0])
        s0, s1 = (snap(f, [laser(lambda u, y=y: (100 + 50 * u, y), 80, 4.0, 130.0, 0.0, 15.0, 4.0)], 200.0, 320.0) for f, y in ((99, 298.0), (100, 300.0)))
        paths = np.repeat(np.array([[[200.0, 320.0]]]), 60, axis=1)
        hit, _ = fm.moving_hits(paths, s1, hist(s0, s1), 'ltc')
        self.assertEqual(int(fs.first_of(hit)[0]), 9)                          # 300 + 2 * 9 = 318: within the 2 px collision radius of 320
        self.assertLess(int(fs.first_of(fm.moving_hits(paths, s1, hist(s0, s1), 'ltv')[0])[0]), 9)      # the drawn beam is wider
        self.assertIsNone(fm.corrected_segments(s1, hist(s1), 'ltc')[0])        # one frame of history: no motion known

    def test_arc_whose_radius_grows(self):
        def make(a):
            r = 30.0 + 2.0 * (a - 1)
            return laser(lambda u: (200 + r * math.cos(0.3 * u), 200 + r * math.sin(0.3 * u)), a, 12.0, 60.0)
        for k in (1, 3, 5):
            got, _ = self.predicted(make, 20, k)
            r, u = 30.0 + 2.0 * (19 + k), 19 + k
            want = np.array([200 + r * math.cos(0.3 * u), 200 + r * math.sin(0.3 * u)])
            self.assertLess(np.hypot(*(got - want).T).min(), 0.35 * k)

    def test_the_index_model_is_blind_where_the_laser_has_not_been(self):
        line = lambda u: (100.0, 5.0 * u)  # noqa: E731
        s0, s1 = (snap(f, [laser(line, a, 60.0)], 100.0, 160.0) for f, a in ((99, 30), (100, 31)))       # head at 150, player 10 px in front of it
        h, paths = hist(s0, s1), np.repeat(np.array([[[100.0, 160.0]]]), 60, axis=1)
        self.assertEqual(int(fs.first_of(fm.moving_hits(paths, s1, h, 'ltc')[0])[0]), 2)

    def test_radius(self):
        self.assertEqual([float(v) for v in fm.collision_radius([1.0, 6.0, 9.0])], [2.0, 2.0, 5.0])
        self.assertAlmostEqual(float(fm.game_half_width(10.0, 4.0, np.array([2.0]))[0]), 3.75)

    def test_sparse_evaluation_is_exact(self):
        rng, hits = np.random.default_rng(1), 0
        for _ in range(40):
            p0, n = rng.uniform(60, 420, 2), int(rng.integers(1, 80))
            paths = t3.player_paths(*p0)
            a0, b0 = rng.uniform(0, 480, (n, 2)), rng.uniform(0, 480, (n, 2))
            va, vb, r, on = rng.normal(0, 2, (n, 2)), rng.normal(0, 2, (n, 2)), rng.uniform(1, 9, (n, 60)), rng.random((n, 60)) < 0.8
            t = np.arange(1, 61)
            hz = {'ax': a0[:, :1] + va[:, :1] * t, 'ay': a0[:, 1:] + va[:, 1:] * t, 'bx': b0[:, :1] + vb[:, :1] * t, 'by': b0[:, 1:] + vb[:, 1:] * t}
            want = np.zeros((18, 60), dtype=bool)
            for i in range(n):
                for f in range(60):
                    if on[i, f]:
                        one = {k: v[i:i + 1, f:f + 1] for k, v in hz.items()}
                        want[:, f] |= t3.hazard_hit_mask(paths[:, f:f + 1], {**one, 'r': r[i, f:f + 1], 'present': np.ones((1, 1), bool)})[:, 0]
            got = fm.segment_hits(paths, (a0, va, b0, vb, r, on))
            self.assertTrue((got == want).all())
            hits += int(want.sum())
        self.assertGreater(hits, 1000)

    def test_first_hit_never_moves_later(self):
        line = lambda u: (100.0, 5.0 * u)  # noqa: E731
        s0, s1 = (snap(f, [laser(line, a, 60.0)], 100.0, 200.0) for f, a in ((99, 30), (100, 31)))
        ph, b = f2.ProjectileHistory(), fs.BodyHistory()
        for s in (s0, s1):
            ph.push(s)
            b.push(s)
        first, info = fm.first_hit(s1, ph, b, hist(s0, s1), 'ltc')
        self.assertTrue(all(q == 0 or 0 < p <= q for p, q in zip(first, info['first_bodyarm'])))
        self.assertTrue(any(p != q for p, q in zip(first, info['first_bodyarm'])))
        with self.assertRaises(RuntimeError):
            fm.first_hit(s1, ph, b, hist(s0), 'ltc')
        with self.assertRaises(ValueError):
            fm.first_hit(s1, ph, b, hist(s0, s1), 'nope')


@unittest.skipUnless(HAVE_NP, 'needs numpy')
class Gate(unittest.TestCase):
    def per(self, held1, path5, n=10):
        """{member: count} -> one episode of n laser hits."""
        return {'s5n': [{'alive': 1000, 'alarm': {w: 0 for w in ('body', *held1)}, 'new': {w: 0 for w in held1},
                         'hits': [{'d': {str(d): {'body': [False, False], **{w: [d == 1 and i < held1[w], d == 5 and i < path5[w]] for w in held1}} for d in (1, 5, 15)}}
                                  for i in range(n)]}]}

    def test_gate_and_choice(self):
        for held1, path5, ch in (((6, 6), (5, 5), 'ltc'), ((6, 6), (8, 5), 'ltv'), ((6, 6), (7, 5), 'ltc'), ((5, 6), (9, 5), 'ltc'), ((5, 5), (9, 9), None), ((9, 9), (4, 4), None)):
            w = ('ltv', 'ltc')
            g = lc.summarize(self.per(dict(zip(w, held1)), dict(zip(w, path5))), w)['gate']
            self.assertEqual((g['chosen'], g['pass']), (ch, ch is not None), (held1, path5))

    def test_committed_gate(self):
        d = m.OUT_DIR / 'checks'
        if not (d / 'members.json').exists():
            self.skipTest('no step-0 files')
        for f, w, ok in (('members_attempt1.json', fm.INDEX_MEMBERS, False), ('members.json', fm.MEMBERS, True)):
            j = json.loads((d / f).read_text())
            g = lc.summarize(j['per_episode'], w)
            self.assertEqual(g, j['summary'])
            self.assertEqual(g['gate']['pass'], ok)
        self.assertEqual(g['gate']['chosen'], m.MEMBER)


class Binding(unittest.TestCase):
    def test_bind(self):
        m.check_pins()
        m.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR), ('M160', m.ME, m.OUT_DIR))
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)
        self.assertEqual(m.SD, m.m155.SD)
        for cp in ('cp1', 'cp2'):
            for g in m.CP_ROWS[cp]:
                self.assertTrue(set(m.cp_seeds(g, cp)) <= set(m.m155.cp_seeds(g, cp)))

    def test_one_model(self):
        for p in m.PARENTS:
            self.assertEqual(m.committed_model_sha(m.cand(p, m.ARM)), m.m145.SHORT_SHA[p])
            self.assertEqual(hashlib.sha256(pathlib.Path(m.model_path(m.cand(p, m.ARM))).read_bytes()).hexdigest(), m.m145.SHORT_SHA[p])


class Record(unittest.TestCase):
    def test_moving_record(self):
        con = {'observations': 5, 'earlier_frames': 3, 'changed': [[1, 0, 2, 0, 0]], 'row_differs': 1}
        mv = {'member': 'ltc', 'observations': 5, 'earlier_frames': 3, 'with_moving_laser': 2}
        self.assertEqual(m.check_moving(mv, 'ltc', con), [])
        self.assertTrue(m.check_moving({**mv, 'observations': 4}, 'ltc', con))
        self.assertTrue(m.check_moving({**mv, 'member': None}, 'ltc', con))
        off = {'member': None, 'observations': 5, 'earlier_frames': 0, 'with_moving_laser': 0}
        self.assertEqual(m.check_moving(off, None, {'observations': 5, 'earlier_frames': 0, 'changed': [], 'row_differs': 0}), [])
        self.assertTrue(m.check_moving(off, None, {'observations': 5, 'earlier_frames': 0, 'changed': [[1, 0, 2, 0, 0]], 'row_differs': 1}))


def data(cp, d, r, guard=0):
    prim = m.CP_PRIMARY[cp]
    v = {g: {m.REF: [10_000] * 48, m.ARM: [int(10_000 * Fraction(str(r)))] * 48} for g in m.CP_ROWS[cp]}
    c = {g: {m.REF: 20, m.ARM: 20} for g in m.CP_ROWS[cp]}
    c[prim[0]][m.ARM] += d
    if cp == 'cp1':
        c['s3l'][m.ARM] += guard
    return v, c


class Criteria(unittest.TestCase):
    def test_cp1(self):
        def f(d, r, g=0, gen=True, integ=True):
            return m.cp1_rule(*data('cp1', d, r, g), gen, integ)['verdict']
        self.assertEqual([f(8, 1.03), f(7, 1.2), f(8, 1.0299), f(8, 1.03, -3), f(8, 1.03, -4)], ['PASS', 'BORDERLINE', 'BORDERLINE', 'PASS', 'BORDERLINE'])
        self.assertEqual([f(0, 1.2), f(9, 0.999), f(1, 1.0)], ['FALSIFIED', 'FALSIFIED', 'BORDERLINE'])
        self.assertEqual([f(20, 1.2, 0, False), f(20, 1.2, 0, True, False)], ['INTEGRITY_STOP'] * 2)

    def test_cp2(self):
        def f(d, r, *k):
            return m.cp2_rule(*data('cp2', d, r), *(k or (True, True, True)))['verdict']
        self.assertEqual([f(12, 1.03), f(11, 1.1), f(12, 1.02), f(0, 1.1), f(5, 0.99)], ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED'])
        for k in ((False, True, True), (True, False, True), (True, True, False)):
            self.assertEqual(f(12, 1.03, *k), 'INDETERMINATE')


class Queue(unittest.TestCase):
    def test_specs(self):
        for cp, n in (('cp1', 144), ('cp2', 144)):
            s = m.run_specs(cp)
            self.assertEqual((len(s), len(set(s))), (n, n))
            self.assertTrue(all(m.who_of_arm(x[1]) == m.ARM for x in s))
            parts = [m.fec.shard_of(s, i, m.SHARDS[cp]) for i in range(m.SHARDS[cp])]
            self.assertEqual(sorted(x for p in parts for x in p), sorted(s))
        self.assertEqual(sum(m.shard_worst('cp1', i) for i in range(6)), 96 * 30_015 + 48 * 20_015)

    def test_stops(self):
        r = m.shard_stops('cp1', 730_000)
        self.assertTrue(r['ok'] and all(r['stops'][i] == m.shard_worst('cp1', i) for i in range(6)))
        self.assertLessEqual(m.shard_stops('cp2', 730_000 + 3_841_000)['total_if_all_stop'], m.TOTAL_HARD_STOP)
        self.assertFalse(m.shard_stops('cp2', 9_600_000)['ok'])


class Gates(unittest.TestCase):
    def test_seeds(self):
        f = m.seed_allowed
        self.assertTrue(f(ns(O6, 5, 2, 185111, identity=True), []))
        self.assertFalse(f(ns(O6, 5, 2, 185110, identity=True), []) or f(ns(A6, 5, 2, 185111, identity=True), []))
        self.assertTrue(f(ns(A6, 5, 2, 175982, check=True), []) and f(ns(A6, 6, 1, 175983, check=True), []))
        self.assertFalse(f(ns(A6, 5, 2, 175983, check=True), []) or f(ns(A6, 5, 2, 185100), []) or f(ns(O6, 5, 2, 185100), [PRE]))
        self.assertTrue(f(ns(A6, 5, 2, 185100), [PRE]) and f(ns(A6, 3, 4, 180207), [PRE]))
        self.assertFalse(f(ns(A6, 3, 4, 180208), [PRE]) or f(ns(A6, 5, 2, 178540), [PRE]) or f(ns(A6, 5, 2, 43000), [PRE, CP1]) or f(ns(A6, 5, 2, 42152, dev=True), [PRE, CP1]))
        self.assertTrue(f(ns(A6, 5, 2, 178540), [PRE, CP1]) and f(ns(A6, 5, 3, 178600), [PRE, CP1]))

    def test_cp2_open(self):
        self.assertTrue(m.cp2_open([PRE, CP1]))
        for bad in ({**CP1, 'status': 'failed'}, {**CP1, 'metrics': {**CP1['metrics'], 'cp1_unambiguous': False}}):
            self.assertFalse(m.cp2_open([PRE, bad]))
        self.assertFalse(m.cp2_open([PRE]))

    def test_ref_of_cp2_waits_for_m155(self):
        ev = {'event_id': 'T-9', 'kind': 'measurement', 'intervention': 'M155 result', 'metrics': {'task': 'M155', 'verdict': 'SUPPORTED'}}
        self.assertIsNone(m.m155_final([{**ev, 'metrics': {**ev['metrics'], 'checkpoint': 'CP1'}}]))
        self.assertEqual(m.m155_final([ev]), 'T-9')


if __name__ == '__main__':
    unittest.main()
