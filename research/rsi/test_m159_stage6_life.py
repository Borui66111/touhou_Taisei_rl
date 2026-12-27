"""Tests for research/rsi/aim_layer.py, m159_stage6_life.py and m159_boss_alignment.py (M159: AIM on Stage 6, 40k cap): the rule, its record check, criteria and gate
from brief 2026-12-17 lane B 3, queue / stops, seed gates, binding. Imports only; no native library."""
import argparse
import ast
import importlib.util
import math
import pathlib
import sys
import types
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
HAVE_NP = importlib.util.find_spec('numpy') is not None
if HAVE_NP:
    import aim_layer as al  # noqa: E402
import m159_boss_alignment as ba  # noqa: E402
import m159_stage6_life as m  # noqa: E402

PRE = {'event_id': 'T-5', 'kind': 'experiment_plan', 'intervention': 'M159 preregistration (lane B)'}
FREE, FLAT = [0] * 18, [0.0] * 18


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


def obs(x, y, alive=1, boss=0, items=()):
    return {'player': [x / 480, y / 560, 0, 0, 0, 2, 3, 0], 'skill_state': [alive, 0, 0, 3 / 8], 'boss': [boss, 0, 0, 0, 0, 0],
            'items': [[t, (ix - x) / 480, (iy - y) / 560, 0, 0, 0, 0] for t, ix, iy in items]}


def big(x=240.0, y=200.0, sid=7, dmg=1, hp=28000.0):
    return (sid, x, y, hp, 28000.0, dmg)


@unittest.skipUnless(HAVE_NP, 'obs_tskill3 needs numpy')
class Rule(unittest.TestCase):
    def step(self, o, a):
        return al.ll.next_xy(*al.ll.player_xy(o), a)

    def test_active_only_where_the_brief_says(self):
        o = obs(100, 500)
        self.assertEqual(al.target_enemy(o, [big()])[0], big())
        for o2, bigs, why in ((obs(100, 500, alive=0), [big()], 'not alive'), (o, [], 'no enemy'), (o, [big(dmg=0)], 'no enemy'),
                              (obs(100, 299), [big()], 'no enemy'), (obs(100, 500, boss=1), [big()], 'boss'),
                              (obs(100, 500, items=[(10, 240, 300)]), [big()], 'life item')):
            self.assertEqual(al.target_enemy(o2, bigs), (None, why))
        self.assertEqual(al.target_enemy(obs(100, 300), [big()])[0], big())                # exactly 100 px above
        self.assertEqual(al.target_enemy(obs(100, 500, items=[(1, 240, 300)]), [big()])[0], big())   # other items do not matter
        self.assertEqual(al.target_enemy(o, [big(300, sid=1), big(90, sid=2), big(110, sid=3)])[0][0], 2)

    def test_walks_under_it_and_stays(self):
        for x in (60.0, 420.0, 240.0):
            o = obs(x, 500)
            for _ in range(200):
                a, e = al.choose(o, 0, FREE, FLAT, [big()])
                o = obs(*self.step(o, a))
            px, py = al.ll.player_xy(o)
            self.assertLess(abs(px - 240), 3)
            self.assertLess(abs(py - 500), 3)

    def test_never_above_430(self):
        o = obs(240, 431)
        for a0 in range(18):
            a, _ = al.choose(o, 0, FREE, FLAT, [big()])
            self.assertGreaterEqual(self.step(o, a)[1], 430 - 1e-6)
        only_up = [-math.inf if self.step(obs(240, 430), a)[1] >= 430 - 1e-6 else 0.0 for a in range(18)]
        self.assertEqual(al.choose(obs(240, 430), 0, FREE, only_up, [big()]), (None, 'no candidate'))

    def test_shield_first(self):
        o, first = obs(100, 500), [0] * 18
        first[4] = 30
        self.assertEqual(al.choose(o, 4, first, FLAT, [big()]), (None, 'shield acts'))
        first[4] = 31
        self.assertIsNotNone(al.choose(o, 4, first, FLAT, [big()])[0])
        best = al.choose(o, 0, FREE, FLAT, [big()])[0]
        blocked = [1 if a == best else 0 for a in range(18)]
        self.assertNotEqual(al.choose(o, next(a for a in range(18) if a != best), blocked, FLAT, [big()])[0], best)

    def test_big_enemies(self):
        def e(hp, x, y, d=1, sid=1):
            return types.SimpleNamespace(spawn_id=sid, position=types.SimpleNamespace(x=x, y=y), hp=hp, max_hp=hp, damageable=d)
        snap = (None, {'enemies': [e(28000, 240, 200), e(19999, 240, 200), e(28000, 240, -5), e(20000, 0, 0, 0, 4)]})
        self.assertEqual([(q[0], q[5]) for q in al.big_enemies(snap)], [(1, 1), (4, 0)])

    def test_bomb(self):
        w, o = al.bomb_wanted, obs(240, 500)
        self.assertEqual(w(o, 2, [big()], {7: 10}, set(), 610), 7)
        for o2, stock, bigs, seen, done, i in ((o, 2, [big()], {7: 10}, set(), 609), (o, 1, [big()], {7: 10}, set(), 610), (o, 2, [big()], {7: 10}, {7}, 610),
                                               (obs(301, 500), 2, [big()], {7: 10}, set(), 610), (obs(240, 500, alive=0), 2, [big()], {7: 10}, set(), 610),
                                               (obs(240, 500, boss=1), 2, [big()], {7: 10}, set(), 610), (o, 2, [big(dmg=0)], {7: 10}, set(), 610)):
            self.assertIsNone(w(o2, stock, bigs, seen, done, i))

    def test_layer_is_pure(self):
        t = ast.parse((HERE / 'aim_layer.py').read_text())
        mods = {n.name for x in ast.walk(t) if isinstance(x, ast.Import) for n in x.names} | {x.module for x in ast.walk(t) if isinstance(x, ast.ImportFrom)}
        self.assertEqual(mods, {'__future__', 'math', 'life5_layer'})
        names = {x.attr for x in ast.walk(t) if isinstance(x, ast.Attribute)}
        self.assertFalse(names & {'stage_id', 'logical_frame', 'difficulty', 'age_frames'})


class Record(unittest.TestCase):
    ROWS = [[0, 0, 0, None, None, 0], [0, 3, 1, None, None, 0], [0, 0, 0, None, None, 0]]

    def rec(self, **kw):
        return {'arm': 'aim', 'decisions': 3, 'observations': 4, 'active': [[1, 2]], 'changed': [[1, 0, 3]], 'bombs': [], **kw}

    def test_check(self):
        c = m.check_aim
        self.assertEqual(c(self.rec(), 'aim', self.ROWS, [], []), [])
        self.assertTrue(c(self.rec(), 'ref', self.ROWS, [], []))
        self.assertTrue(c(self.rec(decisions=2), 'aim', self.ROWS, [], []))
        self.assertTrue(c(self.rec(changed=[[0, 0, 3]]), 'aim', self.ROWS, [], []))
        self.assertTrue(c(self.rec(changed=[[1, 0, 4]]), 'aim', self.ROWS, [], []))
        self.assertTrue(c(self.rec(), 'aim', self.ROWS, [], [2]))                           # LIFE5 steering at the same decision
        ref = self.rec(arm='ref', changed=[[2, 0, 3]])
        self.assertEqual(c(ref, 'ref', self.ROWS, [], []), [])                              # logged, not played
        b, ok = self.rec(arm='aimb', bombs=[[2, 7, 3]]), [{'step': 2, 'bombs_used_delta': 1}]
        self.assertEqual(c(b, 'aimb', self.ROWS, ok, []), [])
        self.assertTrue(c(b, 'aimb', self.ROWS, [], []))
        self.assertTrue(c({**b, 'arm': 'aim'}, 'aim', self.ROWS, ok, []))

    def test_track(self):
        log = {}
        m.track_enemy(log, 5, (7, 240.0, 200.0, 100.0, 100.0, 0), (240.0, 500.0))
        m.track_enemy(log, 6, (7, 240.0, 200.0, 90.0, 100.0, 1), (260.0, 500.0))
        m.track_enemy(log, 7, (7, 240.0, 200.0, 60.0, 100.0, 1), (400.0, 500.0))
        q = log[7]
        self.assertEqual((q['first'], q['last'], q['last_hp'], q['damageable_frames']), (5, 7, 60.0, 2))
        self.assertEqual((q['damage_by_dx'], q['frames_by_dx']), ({'15': 0.0, '30': 10.0, 'far': 30.0}, {'15': 0, '30': 1, 'far': 1}))
        self.assertEqual(m.runs([1, 2, 3, 7, 9, 10]), [[1, 3], [7, 7], [9, 10]])


class Criteria(unittest.TestCase):
    def rule(self, ref, arm, vr=100, va=103, **kw):
        c = {g: {'ref': a, 'aim': b} for g, a, b in zip(m.ROWS, ref, arm)}
        v = {g: {'ref': [vr] * 48, 'aim': [va] * 48} for g in m.ROWS}
        return m.final_rule(v, c, 'aim', *(kw.get(k, True) for k in ('gen', 'rep', 'integ')))

    def test_final(self):
        r = self.rule((20, 5, 1), (30, 8, 2))                                              # D = 14, R = 1.03
        self.assertEqual((r['D'], r['R'], r['verdict']), (14, F(103, 100), 'SUPPORTED'))
        self.assertEqual(self.rule((20, 5, 1), (30, 8, 1))['verdict'], 'INDETERMINATE')
        self.assertEqual(self.rule((20, 5, 1), (30, 8, 2), va=102)['verdict'], 'INDETERMINATE')
        self.assertEqual(self.rule((20, 5, 1), (22, 5, 1))['verdict'], 'FALSIFIED')           # D = +2
        self.assertEqual(self.rule((20, 5, 1), (23, 5, 1))['verdict'], 'INDETERMINATE')
        self.assertEqual(self.rule((20, 5, 1), (40, 8, 2), va=99)['verdict'], 'FALSIFIED')
        for k in ('gen', 'rep', 'integ'):
            self.assertEqual(self.rule((20, 5, 1), (30, 8, 2), **{k: False})['verdict'], 'INDETERMINATE')
        self.assertEqual({g: x['verdict'] for g, x in self.rule((0, 0, 0), (9, 5, 4))['first_capability'].items()}, {'s6n': 'SUPPORTED', 's6h': 'NOT_SHOWN'})

    def test_gate(self):
        def p(c, on=0, off=0):
            return {'collected': c, 'hits_on': on, 'hits_off': off}
        g = m.gate_rule([p(True)] * 22 + [p(False)] * 14)
        self.assertTrue(g['pass'])                                                          # 22 / 36 = 61 %
        self.assertFalse(m.gate_rule([p(True)] * 21 + [p(False)] * 15)['pass'])              # 58 %
        self.assertTrue(m.gate_rule([p(True, 1)] * 9 + [p(True)] * 27)['pass'])              # +0.25
        bad_hits = m.gate_rule([p(True, 1)] * 10 + [p(True)] * 26)
        self.assertFalse(bad_hits['pass'])
        low, n = m.gate_rule([p(False)] * 36), m.next_arm
        self.assertEqual([n({}), n({'aim': g}), n({'aim': low}), n({'aim': bad_hits}), n({'aim': low, 'aimb': g}), n({'aim': low, 'aimb': low})],
                         [('play', 'aim'), ('chosen', 'aim'), ('play', 'aimb'), ('stop', None), ('chosen', 'aimb'), ('stop', None)])
        self.assertEqual(n({'aim': m.gate_rule([p(False, 1)] * 36)}), ('stop', None))          # fails on both: AIMB is not opened

    def test_queue(self):
        s = m.run_specs('aim')
        self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s})), (288, 288))
        for i in range(12):
            q = m.fec.shard_of(s, i, 12)
            self.assertEqual((len(q), {x[0] for x in q}), (24, set(m.ROWS)))
            self.assertEqual(sum(m.who_of_arm(x[1]) == 'ref' for x in q), 12)
        r = m.shard_stops(1_500_000, 'aim')
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 12_000_000 and all(r['stops'][i] <= m.shard_worst(i, 'aim') for i in range(12)))
        with self.assertRaises(ValueError):
            m.run_specs('ref')

    def test_map(self):
        s = m.map_specs()
        self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s}), {m.who_of_arm(x[1]) for x in s}), (144, 144, {'ref'}))
        for i in range(6):
            q = m.fec.shard_of(s, i, 6)
            self.assertEqual((len(q), {x[0] for x in q}), (24, set(m.ROWS)))
        r = m.map_stops(1_500_000)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 10_000_000)
        c = m.map_claims({'s6e': 0, 's6n': 5, 's6h': 4}, True, {'s6n': True, 's6h': True})
        self.assertEqual({g: x['verdict'] for g, x in c.items()}, {'s6n': 'SUPPORTED', 's6h': 'NOT_SHOWN'})
        for gen, rep in ((False, True), (True, False)):
            self.assertEqual(m.map_claims({'s6n': 9, 's6h': 9}, gen, {'s6n': rep, 's6h': rep})['s6n']['verdict'], 'NOT_SHOWN')


class Gates(unittest.TestCase):
    def test_seeds(self):
        r, a, b = (m.cand(48600, w) for w in m.WHO)
        ok = m.seed_allowed
        self.assertTrue(ok(ns(a, 6, 1, 188000), [PRE], 'aim') and ok(ns(r, 6, 3, 188215), [PRE], 'aim'))
        self.assertTrue(ok(ns(r, 6, 1, 188000), [PRE], mapped=True))                          # the map: REF alone
        self.assertFalse(ok(ns(a, 6, 1, 188000), [PRE], mapped=True) or ok(ns(r, 6, 1, 188000), [PRE], mapped=False) or ok(ns(r, 6, 1, 188000), [], mapped=True))
        self.assertFalse(ok(ns(a, 6, 1, 188000), [], 'aim'))                                # no preregistration
        self.assertFalse(ok(ns(b, 6, 1, 188000), [PRE], 'aim'))                             # not the gated arm
        self.assertFalse(ok(ns(a, 6, 2, 188000), [PRE], 'aim'))                             # wrong row
        for s in (42152, 43000, 43099, 178486, 188300):
            self.assertFalse(ok(ns(a, 6, 1, s), [PRE], 'aim'))
        self.assertTrue(ok(ns(a, 6, 1, 188300, check=True), []) and ok(ns(r, 6, 2, 188313, check=True), []) and ok(ns(a, 6, 3, 187512, check=True), []))
        self.assertFalse(ok(ns(m.cand(48500, 'ref'), 6, 3, 187512, check=True), []) or ok(ns(a, 6, 1, 188000, check=True), []))
        self.assertTrue(ok(ns(r, 6, 1, 178486, identity=True), []))
        self.assertFalse(ok(ns(a, 6, 1, 178486, identity=True), []) or ok(ns(a, 6, 1, 188000, dev=True), [PRE], 'aim'))

    def test_bind(self):
        m.check_pins()
        m.bind()
        self.assertEqual((m.m112.TASK_ID, m.e9.TASK_ID, m.m112.ME), ('M159', 'M159', m.ME))
        self.assertEqual({g: m.m112.STAGES[g][:3] for g in m.ROWS}, {'s6e': (6, 1, 40_000), 's6n': (6, 2, 40_000), 's6h': (6, 3, 40_000)})
        for c in m.ALL_CANDS:
            self.assertEqual(m.committed_model_sha(c), m.m150.m145.SHORT_SHA[m.lineage_of(c)])
        self.assertIs(m.m112.apply('s6n').value20, m.cap40.value40)


class Alignment(unittest.TestCase):
    def test_tabulate(self):
        rows = [[10, 5, 1, 0], [100, 7, 1, 0], [20, 9, 1, 1], [20, 3, 0, 0], [40, 2, 1, 0]]
        t = ba.tabulate(rows, 0)
        self.assertEqual((t['inside'], t['outside'], t['bomb_frames'], t['bomb_damage']), ([1, 5.0], [2, 9.0], 1, 9.0))
        self.assertEqual([b[0] for b in t['bands']], [1, 0, 1, 1, 0])
        t = ba.tabulate(rows, 1)                                                            # the position one frame earlier
        self.assertEqual((t['inside'], t['outside']), ([2, 9.0], [0, 0.0]))
        s = ba.summary(ba.merge([ba.tabulate(rows, 0)] * 2))
        self.assertEqual((s['boss_frames'], s['share_inside_30px'], s['damage_per_frame_inside'], s['damage_per_frame_outside']), (6, 0.3333, 5.0, 4.5))


if __name__ == '__main__':
    unittest.main()
