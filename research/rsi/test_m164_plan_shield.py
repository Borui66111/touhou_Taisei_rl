"""Tests for M164 (plan_shield.py, m164_plan_check.py, m164_plan_shield.py): the fast plan search against the full evaluation of every path with M155's own masks
(m155_contact_check.fork_masks) on random scenes, the tie rule, the observation-only contract (AST), the layer's record, the mechanism gate, criteria from
brief 2026-12-17-d lane B 1, queue / shards / stops, gates. No native library. The numeric parts need numpy (skipped in the job that has none)."""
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
import m164_plan_shield as m  # noqa: E402

HAVE_NP = importlib.util.find_spec('numpy') is not None
if HAVE_NP:
    import numpy as np
    import m155_contact_check as cc
    import m164_plan_check as pc
    import plan_shield as ps
    import tti_fork2 as f2
    import tti_fork_swept as fs
    from native_rl import obs_tskill3 as t3
SRC = (HERE / 'plan_shield.py').read_text()
PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M164 preregistration (lane B)'}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'status': 'succeeded', 'intervention': 'M164 CP1 (lane B)',
       'metrics': {'task': 'M164', 'checkpoint': 'CP1', 'cp1_unambiguous': True}}
A6, O6 = m.cand(48600, m.ARM), m.cand(48600, m.OFF)
INF = -math.inf


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


def xy(x, y):
    return NS(x=float(x), y=float(y))


def proj(sid, x, y, vx=0.0, vy=0.0, ax=6.0, ay=6.0, ang=0.0):
    return NS(spawn_id=sid, position=xy(x, y), velocity=xy(vx, vy), collision_size=xy(ax, ay), angle=ang, category=1, flags=0, previous_position=xy(x, y), age_frames=5)


def snap(px, py, projs=(), enemies=(), lasers=(), points=(), frame=100):
    b = NS(active=0, position=xy(0, 0), velocity=xy(0, 0), phase_type=0, invulnerable=0, phase_start_frame=0, phase_end_frame=0)
    return NS(logical_frame=frame, player=NS(position=xy(px, py), velocity=xy(0, 0)), boss=b), \
        {'projectiles': list(projs), 'enemies': list(enemies), 'lasers': list(lasers), 'laser_points': list(points), 'items': []}


def scene(rng, n, n_laser=4, n_enemy=2, outside=False):
    """Three consecutive snapshots of moving bullets, enemies, active lasers and telegraphs around a player -> (last snapshot, histories)."""
    p = rng.uniform((20, 60), (460, 540)) if not outside else np.array([rng.uniform(20, 460), rng.uniform(560, 600)])
    pos, vel, acc = p + rng.uniform(-260, 260, (n, 2)), rng.normal(0, 3, (n, 2)), rng.normal(0, 0.05, (n, 2))
    ax, ang = rng.uniform(2, 22, (n, 2)), rng.uniform(-4, 4, n)
    epos, evel = p + rng.uniform(-200, 200, (n_enemy, 2)), rng.normal(0, 2, (n_enemy, 2))
    lasers, pts = [], []
    for i in range(n_laser):
        q = p + rng.uniform(-200, 200, 2)
        k = int(rng.integers(2, 12))
        lasers.append(NS(spawn_id=900 + i, collision_active=int(i % 2), age_frames=10, death_time=float(rng.integers(35, 120)), point_count=k, first_point=len(pts), width=10.0))
        for _ in range(k):
            pts.append(NS(position=xy(*q), half_width=float(rng.uniform(1, 8)), time=0.0, flags=1))
            q = q + rng.normal(0, 20, 2)
    h, b = f2.ProjectileHistory(), fs.BodyHistory()
    for f in range(3):
        s = snap(*p, [proj(i, *(pos[i] + vel[i] * f + acc[i] * f * f), *vel[i], *ax[i], ang[i]) for i in range(n)],
                 [NS(spawn_id=500 + i, position=xy(*(epos[i] + evel[i] * f)), velocity=xy(0, 0), hurt_radius=12.0, harmful=1) for i in range(n_enemy)], lasers, pts, 100 + f)
        h.push(s)
        b.push(s)
    return s, h, b


class NoOracle(unittest.TestCase):
    def test_imports(self):
        mods = set()
        for n in ast.walk(ast.parse(SRC)):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module)
        self.assertEqual(mods, {'__future__', 'math', 'numpy', 'tti_fork2', 'tti_fork_comb', 'tti_fork_swept', 'tti_fork_tele', 'native_rl'})

    def test_no_environment_access(self):
        tree = ast.parse(SRC)
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        for bad in ('env', 'get_state', 'set_state', 'restore', 'reset', 'oracle_lookahead', 'continuation', 'clone', 'rng', 'random', 'subprocess',
                    'm155_contact_check', 'm164_plan_check', 'TaiseiEnv'):
            self.assertNotIn(bad, names, bad)


@unittest.skipUnless(HAVE_NP, 'needs numpy')
class Search(unittest.TestCase):
    def brute(self, s, h, b, paths):
        return fs.first_of(np.concatenate([cc.fork_masks(s, h, b, q)['body'] for q in np.array_split(paths, max(1, len(paths) // 200))]))

    def test_held_paths_are_player_paths(self):
        for p in ((240.0, 400.0), (17.0, 543.0), (463.0, 20.0), (240.0, 590.0)):
            a = np.arange(18)
            self.assertTrue((ps.plan_paths(p, a, np.full(18, 60), a) == t3.player_paths(*p)).all())
            self.assertTrue((ps.plan_paths(p, a[:1], np.array([20]), a[:1]) == t3.player_paths(*p)[:1]).all())

    def test_plan_path_turns_after_k_frames(self):
        q = ps.plan_paths((100.0, 300.0), [4], [3], [2])[0]                     # right for three frames, then down
        v = ps.VEL[4][0]
        self.assertTrue(np.allclose(q[:5], [[100 + v, 300], [100 + 2 * v, 300], [100 + 3 * v, 300], [100 + 3 * v, 300 + v], [100 + 3 * v, 300 + 2 * v]]))
        wall = ps.plan_paths((460.0, 300.0), [4], [20], [3])[0]                 # against the wall, then left: starts from the wall
        self.assertTrue(np.allclose(wall[[19, 20], 0], [464.0, 464.0 - v]))

    def test_fast_search_equals_the_full_evaluation(self):
        rng, seen = np.random.default_rng(164), 0
        for i in range(36):
            s, h, b = scene(rng, int(rng.choice([0, 5, 40, 160])), int(rng.choice([0, 3, 8])), int(rng.choice([0, 2])), outside=i % 6 == 5)
            hz = ps.Hazards(s, h, b)
            held = fs.first_hit(s, h, b)[0]
            self.assertTrue((ps.held_frames(hz) == held).all())
            valid = sorted(rng.choice(18, int(rng.integers(1, 5)), replace=False))
            a1, k, a2 = ps.plan_list(valid)
            j = rng.choice(len(a1), 120, replace=False)
            want = self.brute(s, h, b, ps.plan_paths(hz.p0, a1[j], k[j], a2[j]))
            got = ps.first_frames(hz, held, a1, k, a2)
            self.assertTrue((ps.later(got[j]) == ps.later(want)).all(), i)
            rest = [np.array(v) for v in ((3, 5, 11), (19, 5, 1), (7, 7, 0))]
            self.assertTrue((ps.later(ps.first_frames(hz, held, *rest)) == ps.later(self.brute(s, h, b, ps.plan_paths(hz.p0, *rest)))).all())
            seen += len(set(want.tolist())) > 5
        self.assertGreater(seen, 12)

    def wall(self):
        """Bullets that kill every held action within 30 frames, with a way out that needs a turn."""
        rng = np.random.default_rng(5)
        for _ in range(400):
            s, h, b = scene(rng, 200, 0, 0)
            hz, held = ps.Hazards(s, h, b), fs.first_hit(s, h, b)[0]
            q = ps.choose(hz, held, [0.0] * 18)
            if (ps.later(held) <= 30).all() and q['kind'] == 'plan' and q['first'] is None:
                return s, h, b, hz, held, q
        self.fail('no such scene')

    def test_a_way_out_that_needs_a_turn(self):
        s, h, b, hz, held, q = self.wall()
        self.assertGreater(q['n_free'], 0)
        self.assertEqual(int(ps.later(self.brute(s, h, b, ps.plan_paths(hz.p0, *([v] for v in q['plan']))))[0]), 61)
        # following it frame by frame: the rest of the plan stays free in the model
        r = ps.rest_of(q['plan'])
        self.assertEqual(r, (q['plan'][0], q['plan'][1] - 1, q['plan'][2]))


@unittest.skipUnless(HAVE_NP, 'needs numpy')
class Ties(unittest.TestCase):
    """choose() with the plan frames replaced by a table."""

    def run_choose(self, held, plans, logits=None, rest=None, rest_first=0):
        orig = ps.first_frames

        def fake(hz, h, a1, k, a2):
            if len(a1) == 1:
                return np.array([rest_first])
            return np.array([plans.get((int(a), int(q), int(b)), 1) for a, q, b in zip(a1, k, a2)])
        ps.first_frames = fake
        try:
            return ps.choose(None, np.array(held), logits or [0.0] * 18, rest)
        finally:
            ps.first_frames = orig

    def test_order(self):
        held = [5] * 18
        held[7] = 9
        self.assertEqual(self.run_choose(held, {})['action'], 7)
        q = self.run_choose(held, {(2, 4, 3): 9})                               # tie: a held action before a plan
        self.assertEqual((q['kind'], q['action'], q['first']), ('held', 7, 9))
        q = self.run_choose(held, {(2, 4, 3): 10})
        self.assertEqual((q['kind'], q['action'], q['plan'], q['first'], q['n_free']), ('plan', 2, (2, 4, 3), 10, 0))
        q = self.run_choose(held, {(2, 4, 3): 10, (6, 1, 5): 0})
        self.assertEqual((q['plan'], q['first'], q['n_free']), ((6, 1, 5), None, 1))
        self.assertEqual(self.run_choose(held, {(2, 4, 3): 0, (6, 1, 5): 0, (2, 3, 9): 0})['plan'], (6, 1, 5))     # equal logits: smaller k first
        self.assertEqual(self.run_choose(held, {(6, 1, 5): 0, (2, 1, 9): 0, (2, 1, 8): 0})['plan'], (2, 1, 8))             # then the lower indices
        lg = [0.0] * 18
        lg[6] = 1.0
        self.assertEqual(self.run_choose(held, {(2, 1, 9): 0, (6, 20, 5): 0}, lg)['plan'], (6, 20, 5))                     # logit before k

    def test_masked_first_actions_are_no_candidates(self):
        lg, held = [0.0] * 18, [5] * 18
        lg[6], held[6] = INF, 29
        q = self.run_choose(held, {(6, 1, 5): 0, (2, 20, 6): 12}, lg)
        self.assertEqual((q['plan'], q['action']), ((2, 20, 6), 2))              # a2 may be any of the 18

    def test_the_followed_plan(self):
        held = [5] * 18
        held[7] = 9
        q = self.run_choose(held, {(2, 4, 3): 12}, rest=(1, 2, 4), rest_first=12)
        self.assertEqual((q['kind'], q['action'], q['plan']), ('rest', 1, (1, 2, 4)))
        self.assertEqual(self.run_choose(held, {(2, 4, 3): 13}, rest=(1, 2, 4), rest_first=12)['kind'], 'plan')
        q = self.run_choose(held, {}, rest=(1, 0, 7))                          # k used up: a2 held, its frame is the held one
        self.assertEqual((q['kind'], q['action'], q['first']), ('rest', 7, 9))
        lg = [0.0] * 18
        lg[1] = INF
        self.assertEqual(self.run_choose(held, {}, lg, rest=(1, 2, 4), rest_first=0)['kind'], 'held')                      # its next action is masked: dropped
        self.assertEqual([ps.rest_of((1, 2, 4)), ps.rest_of((1, 1, 4)), ps.rest_of((1, 0, 4))], [(1, 1, 4), (1, 0, 4), (1, 0, 4)])
        self.assertEqual([ps.next_action((1, 1, 4)), ps.next_action((1, 0, 4))], [1, 4])

    def test_decoding(self):
        self.assertEqual(ps.later(np.array([0, 1, 59, 60])).tolist(), [61, 1, 59, 61])
        self.assertEqual(f2.decode([0, 1, 59, 60]), [None, 1, 59, None])


@unittest.skipUnless(HAVE_NP, 'needs numpy')
class Gate(unittest.TestCase):
    def test_alarm_sets(self):
        sh = [[0, 0, 0, None, None, 0] for _ in range(100)]
        for i, t in ((3, 10), (4, 2), (20, 11), (34, 9), (35, 5), (70, 1)):
            sh[i] = [0, 1, 1, 5, t, 1]
        al = pc.alarms_of(sh)
        self.assertEqual((al, pc.onsets_of(al), m.onsets(al)), ([3, 4, 34, 35, 70], [3, 70], [3, 70]))      # 34 comes exactly 30 decisions after 4
        self.assertEqual(pc.pre_hit_of(al, [17, 84]), [3, 4, 70])
        self.assertEqual(pc.pre_hit_of(al, [18, 85]), [4])

    def test_gate(self):
        def ep(n, k):
            return {'row': 's5n', 'rows': [{'i': i, 'onset': True, 'pre_hit': i == 0, 'alive': 1, 'stock': i % 2, 'held': 5, 'valid': 18, 'n_free': int(i < k),
                                            'best_plan': None if i < k else 5, 'killer': 'laser' if i == 0 else None, 'to_hit': None} for i in range(n)]}
        self.assertTrue(pc.summarize([ep(10, 3)])['gate']['pass'])
        self.assertFalse(pc.summarize([ep(10, 2)])['gate']['pass'])
        self.assertFalse(pc.summarize([ep(0, 0)])['gate']['pass'])
        s = pc.summarize([ep(10, 3)])
        self.assertEqual((s['onset']['stock']['0']['n'], s['onset']['all']['later_than_held'], s['pre_hit']['killer']['laser']['n']), (5, 3, 1))

    def test_committed_gate(self):
        d = m.OUT_DIR / 'checks'
        if not (d / 'plan_summary.json').exists():
            self.skipTest('no step-0 files')
        eps = pc.load(d / 'plan')
        self.assertEqual(json.loads(json.dumps(pc.summarize(eps))), json.loads((d / 'plan_summary.json').read_text())['summary'])
        self.assertTrue(len(eps) == 24 and all(e['pass'] for e in eps))


class Binding(unittest.TestCase):
    def test_bind(self):
        m.check_pins()
        m.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR), ('M164', m.ME, m.OUT_DIR))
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
    """rows = [policy move, played move, override, t_chosen, t_new, fallback]; calls = [i, held first, kind, a1, k, a2, first, n_free, stock, alive]."""

    def good(self):
        rows = [[0, 0, 0, None, None, 0], [0, 3, 1, 5, None, 0], [0, 3, 1, 4, 40, 0], [0, 8, 1, 3, 9, 1], [0, 0, 0, None, None, 0]]
        calls = [[1, 9, 1, 3, 2, 8, None, 4, 1, 1], [2, 8, 2, 3, 1, 8, 40, 0, 1, 1], [3, 9, 2, 3, 0, 8, 9, 0, 0, 1]]
        return {'enabled': True, 'decisions': 5, 'fallbacks': 3, 'held_mismatch': 0, 'calls': calls, 'search_s': 0.1}, \
            {'changed': [[1, 1, 3, 1, 0]], 'row_differs': 1}, rows

    def test_good_and_bad(self):
        r, c, rows = self.good()
        self.assertEqual(m.check_plan(r, True, c, rows), [])
        self.assertTrue(m.check_plan({**r, 'held_mismatch': 1}, True, c, rows))
        self.assertTrue(m.check_plan({**r, 'fallbacks': 4}, True, c, rows))
        self.assertTrue(m.check_plan(r, True, {**c, 'changed': [[4, 1, 0, 0, 0]]}, rows))
        self.assertTrue(m.check_plan(r, True, c, [*rows[:4], [0, 0, 0, 5, 5, 1]]))
        self.assertTrue(m.check_plan({**r, 'calls': [r['calls'][0], [2, 8, 2, 3, 2, 8, 40, 0, 1, 1], r['calls'][2]]}, True, c, rows))     # the rest must shrink
        self.assertTrue(m.check_plan({**r, 'calls': [[1, 9, 1, 4, 2, 8, None, 4, 1, 1], *r['calls'][1:]]}, True, c, rows))
        off = {'enabled': False, 'decisions': 5, 'fallbacks': 1, 'held_mismatch': 0, 'calls': [], 'search_s': 0.0}
        self.assertEqual(m.check_plan(off, False, {'changed': [], 'row_differs': 0}, rows), [])
        self.assertTrue(m.check_plan(off, False, {'changed': [[1, 1, 3, 1, 0]], 'row_differs': 1}, rows))

    def test_row_for_the_bomb_rule(self):
        f = lambda first: m.new_row(2, {'action': 5, 'first': first}, 7)  # noqa: E731
        self.assertEqual([f(None), f(31), f(30), f(10)], [[2, 5, 1, 7, None, 0], [2, 5, 1, 7, 31, 0], [2, 5, 1, 7, 30, 1], [2, 5, 1, 7, 10, 1]])
        self.assertEqual([m.tsb.bomb_rule(q[5], q[4], 1, False) for q in (f(None), f(31), f(30), f(11), f(10))], [False, False, False, False, True])
        self.assertEqual(m.new_row(5, {'action': 5, 'first': None}, 7), [5, 5, 0, 7, None, 0])

    def test_mechanism(self):
        r, _, rows = self.good()
        orig, m.m150._rows = m.m150._rows, lambda x, suf: rows
        try:
            q = m.plan_mechanism([{'plan': r, 'bomb': {'life_losses': [{'step': 3}]}}])
            self.assertEqual((q['alarms'], q['searches'], q['chosen'], q['free30_found'], q['later_than_held'], q['plans_started'], q['followed_to_the_turn'],
                              q['followed_to_the_turn_without_a_hit'], q['starts_hit_within_30'], q['alarms_at_stock_0']),
                             (1, 3, {'held': 0, 'plan': 1, 'rest': 2}, 1, 2, 1, 1, 0, 1, 1))
            self.assertEqual(m.plan_mechanism([{'plan': None, 'bomb': {'life_losses': []}}]), {'alarms': 1, 'alarm_onsets': 1})
        finally:
            m.m150._rows = orig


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
        self.assertTrue(f(ns(A6, 5, 2, 187520, check=True), []) and f(ns(A6, 6, 1, 187521, check=True), []))
        self.assertFalse(f(ns(A6, 5, 2, 187521, check=True), []) or f(ns(A6, 5, 2, 185100), []) or f(ns(O6, 5, 2, 185100), [PRE]))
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
