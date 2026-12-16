"""Tests for M156 (life5_layer.py, m156_life5.py: take the free life on Stage 5): the rule, the observation-only contract (AST), the item log, the record
check, the mechanism gate and the criteria from brief 2026-12-16-g lane A 3, queue / shards / stops, gates. No native library."""
import argparse
import ast
import importlib.util
import math
import pathlib
import sys
import unittest
from fractions import Fraction
from types import SimpleNamespace as NS

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m156_life5 as m  # noqa: E402

HAVE_NP = importlib.util.find_spec('numpy') is not None
if HAVE_NP:
    import life5_layer as ll
PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M156 preregistration (lane A)'}
OTHER = {'event_id': 'T-0', 'kind': 'experiment_plan', 'intervention': 'M155 preregistration (lane A)'}
R6, A6 = (m.cand(48600, w) for w in m.WHO)


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


def obs(px, py, items, alive=1.0):
    return {'player': [px / 480, py / 560], 'skill_state': [alive], 'items': [[float(t), (x - px) / 480, (y - py) / 560, 0, 0, 0, 0] for t, x, y in items]}


class Contract(unittest.TestCase):
    def test_imports_and_names(self):
        tree = ast.parse((HERE / 'life5_layer.py').read_text())
        mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertEqual(mods, {'__future__', 'math', 'native_rl'})
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.assertFalse(names & {'env', 'get_state', 'prev', 'step', 'reset', 'logical_frame', 'stage_id', 'spawn_id'})
        consts = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float))}
        self.assertFalse(consts & {3936, 160, 170, 160.0, 170.0})                  # no hard-coded frame or place


@unittest.skipUnless(HAVE_NP, 'obs_tskill3 needs numpy')
class Rule(unittest.TestCase):
    """Actions: 0 stay, 1 up, 2 down, 3 left, 4 right, 5 up-left, 6 up-right, 7 down-left, 8 down-right; + 9 = focused."""
    FREE, LG = [0] * 18, [0.0] * 18

    def f(self, o, move=0, first=None, lg=None):
        return ll.choose(o, move, first or self.FREE, lg or self.LG)[0]

    def test_silent(self):
        o = obs(240, 480, [(10, 160, 170)])
        self.assertEqual(ll.choose(obs(240, 480, [(9, 160, 170), (8, 160, 170)]), 0, self.FREE, self.LG), (None, 'no item'))
        self.assertEqual(ll.choose(obs(240, 480, [(10, 160, -20)]), 0, self.FREE, self.LG), (None, 'no item'))
        self.assertEqual(ll.choose(obs(240, 480, [(10, 160, 170)], alive=0.0), 0, self.FREE, self.LG), (None, 'not alive'))
        self.assertEqual(ll.choose(o, 0, [30] + [0] * 17, self.LG), (None, 'shield acts'))
        self.assertEqual(ll.choose(o, 0, [31] + [30] * 17, [-math.inf] + [0.0] * 17), (None, 'no candidate'))

    def test_walks_under_it(self):
        self.assertEqual(self.f(obs(240, 430, [(10, 160, 170)])), 3)               # level at the floor line: straight left, never up
        self.assertEqual(self.f(obs(240, 500, [(10, 160, 170)])), 5)               # below the line: diagonally towards (160, 430)
        self.assertEqual(self.f(obs(240, 434, [(10, 160, 170)])), 3)               # next positions: left 74.5 px from (160, 430), up-left 76.0
        self.assertNotIn(self.f(obs(160, 432, [(10, 160, 170)])), (1, 5, 6))       # full speed up would end above the line
        self.assertEqual(self.f(obs(240, 430, [(10, 160, 520)])), 7)               # it has fallen below the line: follow it down
        self.assertEqual(self.f(obs(240, 300, [(10, 240, 200)])), 2)               # already above the line: go back down, never up
        self.assertIn(self.f(obs(160, 430, [(10, 160, 170)])), (0, 9))

    def test_only_safe_unmasked_actions(self):
        o = obs(240, 430, [(10, 160, 170)])
        first = list(self.FREE)
        first[3] = 12
        self.assertEqual(self.f(o, first=first), 7)                                # left is dangerous: down-left ends 76.1 px away, focused left 77.5
        first[7] = 12
        self.assertEqual(self.f(o, first=first), 12)
        lg = list(self.LG)
        lg[3] = lg[12] = -math.inf
        self.assertNotIn(self.f(o, lg=lg), (3, 12))
        first[3] = 31
        self.assertEqual(self.f(o, first=first), 3)                                # a hit after more than 30 frames does not count

    def test_ties_follow_the_policy(self):
        o, lg = obs(160, 430, [(10, 160, 170)]), list(self.LG)
        lg[9] = 1.0
        self.assertEqual((self.f(o), self.f(o, lg=lg)), (0, 9))


class ItemLog(unittest.TestCase):
    def test_track(self):
        def s(items, lives=2, alive=1):
            return NS(player=NS(alive=alive, lives=lives)), {'items': [NS(spawn_id=k, item_type=t, position=NS(x=x, y=y)) for k, t, x, y in items]}
        log = []
        seq = [s([]), s([(5, 10, 160.0, 170.0), (6, 1, 3.0, 3.0)]), s([(5, 10, 160.0, 171.0)]), s([], lives=3), s([(8, 10, 10.0, 20.0)], lives=3, alive=0), s([], lives=3)]
        for i in range(len(seq) - 1):
            m.track_life_items(log, i, seq[i], seq[i + 1])
        self.assertEqual(log, [[5, 0, 160.0, 170.0, 1, 2, 1], [8, 3, 10.0, 20.0, 0, 4, 0]])


class Record(unittest.TestCase):
    ROWS = [[0, 0, 0], [0, 3, 1], [2, 2, 0]]

    def rec(self, on=True):
        return {'enabled': on, 'decisions': 3, 'observations': 4, 'seek': [1], 'changed': [[1, 0, 3]]}

    def test_record(self):
        self.assertEqual(m.check_life5(self.rec(), m.ARM, self.ROWS), [])
        self.assertEqual(m.check_life5(self.rec(False), m.REF, [[0, 0, 0], [0, 0, 0], [2, 2, 0]]), [])
        self.assertTrue(m.check_life5(self.rec(False), m.REF, self.ROWS))          # rule off, yet the move was played
        self.assertTrue(m.check_life5(self.rec(), m.REF, self.ROWS))
        self.assertTrue(m.check_life5({**self.rec(), 'seek': []}, m.ARM, self.ROWS))
        self.assertTrue(m.check_life5({**self.rec(), 'changed': [[1, 0, 4]]}, m.ARM, self.ROWS))


class Criteria(unittest.TestCase):
    def f(self, d, r, gen=True, rep=True, integ=True):
        v = {g: {m.REF: [10_000] * 48, m.ARM: [int(10_000 * Fraction(str(r)))] * 48} for g in m.ROWS}
        c = {g: {m.REF: 10, m.ARM: 10 + (d if g == 's5n' else 0)} for g in m.ROWS}
        return m.final_rule(v, c, gen, rep, integ)['verdict']

    def test_final(self):
        self.assertEqual([self.f(14, 1.04), self.f(13, 1.5), self.f(30, 1.0399), self.f(3, 1.0), self.f(2, 1.5), self.f(30, 0.9999)],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED'])
        self.assertEqual({self.f(14, 1.04, *x) for x in ((False,), (True, False), (True, True, False))}, {'INDETERMINATE'})

    def test_gate(self):
        def g(n, k, extra, absent=0):
            ps = [{'appeared_alive': True, 'collected': i < k, 'hits_on': 1 if i < extra else 0, 'hits_off': 0} for i in range(n)]
            return m.gate_rule(ps + [{'appeared_alive': False, 'collected': False, 'hits_on': 0, 'hits_off': 0}] * absent)['pass']
        self.assertEqual([g(40, 24, 12, 8), g(40, 23, 0, 8), g(40, 40, 13, 8), g(0, 0, 0, 4)], [True, False, False, False])


class Queue(unittest.TestCase):
    def test_queue(self):
        a = m.run_specs()
        self.assertEqual((len(a), len({(x[0], x[1], x[4]) for x in a}), {m.who_of_arm(x[1]) for x in a}), (192, 192, {m.ARM}))
        for i in range(6):
            s = m.fec.shard_of(a, i, 6)
            self.assertEqual((len(s), len({m.lineage_of(x[1]) for x in s})), (32, 3))
        r = m.shard_stops(m.CHECKS_LIMIT)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 5_000_000)
        self.assertGreater(min(r['stops'].values()), 32 * 15_000 * 1.2)            # committed Stage 5 episodes average ~ 15,000 decisions

    def test_gate_queue(self):
        a = m.gate_specs()
        self.assertEqual((len(a), len({(x[1], x[4]) for x in a})), (96, 96))
        for i in range(4):
            s = m.fec.shard_of(a, i, 4)
            self.assertEqual((len(s), sum(x[-1] for x in s)), (24, 24 * 4415))

    def test_binding(self):
        m.check_pins()
        m.e9.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.OUT_DIR), ('M156', m.OUT_DIR))
        for p in m.PARENTS:
            self.assertEqual({m.committed_model_sha(m.cand(p, w)) for w in m.WHO}, {m.m145.SHORT_SHA[p]})


class Gates(unittest.TestCase):
    def test_seeds(self):
        ok = m.seed_allowed
        self.assertTrue(ok(ns(A6, 5, 2, 185100), [PRE]))
        self.assertTrue(ok(ns(A6, 5, 4, 186215), [PRE]))
        self.assertFalse(ok(ns(A6, 5, 2, 185100), [OTHER]))
        self.assertFalse(ok(ns(R6, 5, 2, 185100), [PRE]))                          # REF is committed
        self.assertFalse(ok(ns(A6, 5, 1, 185100), [PRE]))
        self.assertFalse(ok(ns(A6, 5, 2, 42152, dev=True), [PRE]))
        self.assertFalse(ok(ns(A6, 5, 2, 43064), [PRE]))
        self.assertTrue(ok(ns(R6, 5, 2, 185100, identity=True), []))
        self.assertFalse(ok(ns(A6, 5, 2, 185100, identity=True), []))
        for c in (A6, R6):
            self.assertTrue(ok(ns(c, 5, 3, 175320, check=True), []))
            self.assertFalse(ok(ns(c, 5, 3, 175300, check=True), []))

    def test_blocks(self):
        new = [x for v in m.PIPE_SEEDS.values() for x in v]
        self.assertEqual((len(new), len(set(new))), (16, 16))
        self.assertTrue(all(175300 <= x <= 175333 for x in new))
        self.assertFalse(any(lo <= x <= hi for x in new for lo, hi in m.USED))


if __name__ == '__main__':
    unittest.main()
