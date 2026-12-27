"""Tests for research/rsi/m152_hold_bombs.py (M152: hold back proactive Bombs in the death-bomb stack): pins and binding, the hold rule and its layer,
the record check, the view handed to the pinned reports, criteria from brief 2026-12-16-e lane A 1, queue / shards / stops, gates. Imports only; no
native library."""
import argparse
import hashlib
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m152_hold_bombs as m  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M152 preregistration (lane A)'}
PRE150 = {'event_id': 'T-0', 'kind': 'experiment_plan', 'intervention': 'M150 preregistration (lane B)'}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'status': 'succeeded', 'intervention': 'M152 CP1 (lane A)',
       'metrics': {'task': 'M152', 'checkpoint': 'CP1', 'cp1_unambiguous': True, 'chosen_arm': 'hold1'}}
R5, H5, D5 = (m.cand(48500, w) for w in m.WHO)
R6, H6, D6 = (m.cand(48600, w) for w in m.WHO)


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


def data(rows, arms):
    """arms = {arm: (D, ratio)}; D sits on S3L."""
    v = {g: {m.REF: [10_000] * 48, **{w: [int(10_000 * Fraction(str(r)))] * 48 for w, (_, r) in arms.items()}} for g in rows}
    c = {g: {m.REF: 20, **{w: 20 + (d if g == 's3l' else 0) for w, (d, _) in arms.items()}} for g in rows}
    return v, c


class Binding(unittest.TestCase):
    def test_bind(self):
        m.check_pins()
        m.e9.bind()                                         # what the child does again: stays on M152
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR), ('M152', m.ME, m.OUT_DIR))
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)
        self.assertIs(m.m112.model_path, m.model_path)
        self.assertEqual({g: m.m112.STAGES[g][:3] for g in m.ROWS}, {'s3l': (3, 4, 20_000), 's2l': (2, 4, 20_000), 's4l': (4, 4, 20_000),
                                                                     's5n': (5, 2, 30_000), 's6e': (6, 1, 30_000)})
        self.assertEqual({g: m.SD[g] for g in m.CP1_ROWS}, {g: m.m150.STAGES[g][:3] for g in m.CP1_ROWS})
        self.assertTrue(all(set(m.CP1_SEEDS[g]) <= set(m.m150.STAGES[g][3]) for g in m.CP1_ROWS))
        self.assertTrue(all(set(m.CP1_SEEDS[g]) <= set(m.m150.cp_seeds(g, m.REF_SRC[g][0])) for g in m.CP1_ROWS))

    def test_one_model_in_all_arms(self):
        for p in m.PARENTS:
            self.assertEqual({m.model_path(m.cand(p, w)) for w in m.WHO}, {m.m150.model_path(m.m150.cand(p, m.DB))})
            for w in m.WHO:
                self.assertEqual(m.committed_model_sha(m.cand(p, w)), m.m145.SHORT_SHA[p])
                self.assertEqual(m.who_of_arm(m.cand(p, w)), w)
            self.assertEqual(hashlib.sha256(pathlib.Path(m.model_path(m.cand(p, m.REF))).read_bytes()).hexdigest(), m.m145.SHORT_SHA[p])
        with self.assertRaises(ValueError):
            m.who_of_arm('m150_db_short143_of_48600')


class Rule(unittest.TestCase):
    def test_rule(self):
        r = m.hold_rule
        self.assertEqual([r(m.HOLD1, True, n) for n in (3, 2, 1, 0)], [False, False, True, False])
        self.assertEqual([r(m.DBONLY, True, n) for n in (3, 2, 1)], [True] * 3)
        self.assertEqual([r(m.REF, True, n) for n in (3, 2, 1)], [False] * 3)
        self.assertFalse(any(r(w, False, n) for w in m.WHO for n in (3, 2, 1)))       # not alive: never cancelled
        with self.assertRaises(ValueError):
            r('hold2', True, 1)

    def test_layer(self):
        """On top of M150's death-bomb layer: only requests of the rule / learned head made while alive are cancelled; the death-bomb survives."""
        def obs(alive, stock, ask):
            return {'skill_state': [alive, 0, 0, 0, 0, 0, 0, 0.0], 'player': [0, 0, 0, 0, 0, 2.0, stock, 0.0], 'ask': ask}
        script = [obs(1.0, 3.0, 'rule'), obs(1.0, 2.0, 'learned'), obs(1.0, 1.0, 'both'), obs(0.0, 1.0, 'db'), obs(1.0, 1.0, ''), obs(1.0, 1.0, 'learned'),
                  obs(0.0, 2.0, 'rule')]
        learned = {'learned': []}

        class InnerGuard:
            rows = []

        class Inner:                                        # stands for BombGuard + learned layer + death-bomb layer
            def __init__(self, state):
                self.state, self.inner = state, InnerGuard()

            def __call__(self, o, move):
                st = self.state
                assert not st.pending
                self.inner.rows.append([move, move, 0, 5, 7, 1])
                if o['ask'] in ('rule', 'both'):
                    st.requests.append([st.decisions, 1, 7])
                learned['learned'].append(1 if o['ask'] in ('learned', 'both') else 0)
                st.pending = bool(o['ask'])
                st.decisions += 1
                return move
        old = m.tsb.BombGuard, m.tsb.make_bomb_env
        want = {m.REF: [], m.HOLD1: [2, 5], m.DBONLY: [0, 1, 2, 5]}
        try:
            for who, can in want.items():
                m.tsb.BombGuard = Inner
                learned['learned'].clear()
                rec = m.install_hold('/nonexistent/x', who, learned)
                st = m.tsb.BombState()
                g, played = m.tsb.BombGuard(st), []
                for i, o in enumerate(script):
                    self.assertEqual(g(o, 7), 7)            # movement is never touched
                    if st.pending:
                        played.append(i)
                    st.pending = False
                self.assertEqual(rec['cancelled'], can)
                self.assertEqual(played, [i for i in (0, 1, 2, 3, 5, 6) if i not in can])
                self.assertEqual([q[:3] for q in rec['alive_requests']], [[0, 'rule', 3], [1, 'learned', 2], [2, 'both', 1], [5, 'learned', 1]])
                self.assertEqual((rec['decisions'], rec['alive_requests'][0][3:]), (7, [5, 7, 1]))
        finally:
            m.tsb.BombGuard, m.tsb.make_bomb_env = old

    def test_unknown_source_fails_closed(self):
        class Inner:
            def __init__(self, state):
                self.state, self.inner = state, argparse.Namespace(rows=[[0, 0, 0, None, None, 0]])

            def __call__(self, o, move):
                self.state.decisions += 1
                self.state.pending = True
                return move
        old = m.tsb.BombGuard, m.tsb.make_bomb_env
        try:
            m.tsb.BombGuard = Inner
            m.install_hold('/nonexistent/x', m.DBONLY, {'learned': [0]})
            with self.assertRaises(RuntimeError):
                m.tsb.BombGuard(m.tsb.BombState())({'skill_state': [1.0], 'player': [0, 0, 0, 0, 0, 0, 3.0]}, 0)
        finally:
            m.tsb.BombGuard, m.tsb.make_bomb_env = old


class Record(unittest.TestCase):
    def rec(self):
        return {'arm': m.HOLD1, 'decisions': 100, 'alive_requests': [[10, 'rule', 3, 1, 1, 1], [20, 'learned', 1, None, None, 0], [30, 'both', 1, 4, 4, 1]],
                'cancelled': [20, 30]}

    def b(self, step, alive):
        return {'step': step, 'alive': [alive, True]}

    def check(self, r=None, who=m.HOLD1, bombs=None):
        return m.check_hold(r or self.rec(), who, 100, [41], bombs or [self.b(10, True), self.b(41, False), self.b(50, False)], {10, 30, 50}, {20, 30})

    def test_ok(self):
        self.assertEqual(self.check(), [])

    def test_failures(self):
        self.assertTrue(self.check({**self.rec(), 'cancelled': [20]}))
        self.assertTrue(self.check(who=m.DBONLY))
        self.assertTrue(self.check(bombs=[self.b(10, True), self.b(20, True)]))              # cancelled but played
        self.assertTrue(self.check(bombs=[self.b(41, False)]))                               # not cancelled, not played
        self.assertTrue(self.check(bombs=[self.b(10, True), self.b(60, False)]))             # dead-state Bomb with no source
        self.assertTrue(self.check({**self.rec(), 'alive_requests': [[10, 'learned', 3, 1, 1, 1], *self.rec()['alive_requests'][1:]]}))

    def test_view(self):
        """The pinned reports get the episode without the cancelled requests; the original is not changed."""
        bombs = [{'step': 10, 'alive': [True, True], 'bombs_used_delta': 1}, {'step': 41, 'alive': [False, True], 'bombs_used_delta': 1}]
        x = {'who': m.DB, 'db': {'requests': [41]}, 'hold': self.rec(), 'bomb': {'bombs': bombs, 'requests': [[10, 3, 1], [30, 1, 4], [50, 2, 4]]},
             'learned': {'learned_bomb_decisions': [20, 30], 'learned_only_injected': [20], 'both': [30], 'learned_nonzero': [[20, 1]]}}
        y = m.executed_view(x)
        self.assertEqual(([q[0] for q in y['bomb']['requests']], y['learned']['learned_bomb_decisions'], y['learned']['both'],
                          y['learned']['learned_only_injected']), ([10, 50], [], [], []))
        self.assertEqual((len(x['bomb']['requests']), x['learned']['both']), (3, [30]))
        self.assertEqual({k: s['steps'] for k, s in m.m112.bomb_sources(m.m150.without_db(y)['bomb'], y['learned']).items()},
                         {'rule': 1, 'learned': 0, 'both': 0})
        self.assertIs(m.executed_view({**x, 'hold': None})['bomb'], x['bomb'])

    def test_bursts(self):
        self.assertEqual(m.bursts([5, 6, 7, 67, 200, 260, 321]), [(5, 67), (200, 260), (321, 321)])
        self.assertEqual(m.bursts([]), [])


class Criteria(unittest.TestCase):
    def test_cp1(self):
        def f(h, d, gen=True, integ=True):
            r = m.cp1_rule(*data(m.CP1_ROWS, {m.HOLD1: h, m.DBONLY: d}), gen, integ)
            return r['verdict'], r['chosen_arm']
        self.assertEqual(f((12, 1.01), (3, 1.2)), ('PASS', m.HOLD1))
        self.assertEqual(f((12, 1.0099), (3, 1.2)), ('BORDERLINE', m.HOLD1))       # the arm is chosen first; the other arm's R does not help
        self.assertEqual(f((11, 1.5), (5, 1.5)), ('BORDERLINE', m.HOLD1))
        self.assertEqual(f((12, 1.05), (13, 1.01)), ('PASS', m.DBONLY))
        self.assertEqual(f((12, 1.05), (12, 1.06)), ('PASS', m.DBONLY))            # tie -> higher R
        self.assertEqual(f((12, 1.05), (12, 1.05)), ('PASS', m.HOLD1))             # tie on both -> HOLD1
        self.assertEqual(f((0, 1.5), (-3, 1.5))[0], 'FALSIFIED')
        self.assertEqual(f((1, 0.9), (-3, 0.9))[0], 'BORDERLINE')
        self.assertEqual({f((20, 1.5), (0, 1.0), *x)[0] for x in ((False,), (True, False))}, {'INTEGRITY_STOP'})
        self.assertTrue(m.cp1_rule(*data(m.CP1_ROWS, {m.HOLD1: (12, 1.01), m.DBONLY: (0, 1)}), True, True)['self_continue'])

    def test_cp2(self):
        def f(d, r, gen=True, rep=True, integ=True):
            return m.cp2_rule(*data(m.CP2_ROWS, {m.HOLD1: (d, r)}), m.HOLD1, gen, rep, integ)['verdict']
        self.assertEqual([f(16, 1.02), f(15, 1.5), f(40, 1.0199), f(1, 1.0), f(0, 1.5), f(40, 0.9999)],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED'])
        self.assertEqual({f(16, 1.02, *x) for x in ((False,), (True, False), (True, True, False))}, {'INDETERMINATE'})

    def test_row_claims(self):
        def f(d, r):
            return m.cp2_rule(*data(m.CP2_ROWS, {m.DBONLY: (d, r)}), m.DBONLY, True, True, True)['row_claims']['s3l']
        self.assertEqual([f(5, 1.03), f(4, 1.03), f(5, 1.0299)], ['ARM_HOLDS', 'NOT_SHOWN', 'NOT_SHOWN'])


class Queue(unittest.TestCase):
    def test_episodes(self):
        a, b = m.run_specs('cp1'), m.run_specs('cp2', m.DBONLY)
        self.assertEqual((len(a), len(b)), (384, 480))
        for s in (a, b):
            self.assertEqual(len({(x[0], x[1], x[4]) for x in s}), len(s))
        self.assertEqual({m.who_of_arm(x[1]) for x in a}, {m.HOLD1, m.DBONLY})
        self.assertEqual({m.who_of_arm(x[1]) for x in b}, {m.REF, m.DBONLY})
        self.assertEqual({x[0] for x in b}, {'s3l', 's2l', 's4l', 's5n', 's6e'})
        with self.assertRaises(ValueError):
            m.run_specs('cp2')

    def test_shards_are_mixed(self):
        for cp, ch in (('cp1', None), ('cp2', m.HOLD1)):
            for i in range(m.SHARDS[cp]):
                s = m.fec.shard_of(m.run_specs(cp, ch), i, m.SHARDS[cp])
                self.assertEqual(len(s), 32)
                self.assertEqual(({x[0] for x in s}, len({m.lineage_of(x[1]) for x in s}), len({m.who_of_arm(x[1]) for x in s})), (set(m.cp_rows(cp)), 3, 2))

    def test_stops(self):
        r = m.shard_stops('cp1', m.CHECKS_LIMIT)
        self.assertTrue(r['ok'])
        self.assertEqual(r['stops'], {i: m.shard_worst('cp1', i) for i in range(12)})
        r = m.shard_stops('cp2', 8_900_000, m.HOLD1)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 20_000_000)
        self.assertTrue(all(r['stops'][i] <= m.shard_worst('cp2', i, m.HOLD1) for i in r['stops']))


class Gates(unittest.TestCase):
    def test_seeds(self):
        ok = m.seed_allowed
        for c in (H5, D5):
            self.assertTrue(ok(ns(c, 3, 4, 180215), [PRE]))
            self.assertTrue(ok(ns(c, 5, 2, 185100), [PRE]))
            self.assertFalse(ok(ns(c, 3, 4, 180215), [PRE150]))
        self.assertFalse(ok(ns(R5, 3, 4, 180215), [PRE, CP1]))                     # REF is committed
        self.assertFalse(ok(ns(H5, 3, 4, 180216), [PRE, CP1]))
        self.assertFalse(ok(ns(H5, 3, 4, 178400), [PRE]))                          # CP2 seed before CP1 passed
        self.assertTrue(ok(ns(H5, 3, 4, 178400), [PRE, CP1]))
        self.assertTrue(ok(ns(R5, 6, 1, 178495), [PRE, CP1]))
        self.assertFalse(ok(ns(D5, 3, 4, 178400), [PRE, CP1]))                     # not the chosen arm
        self.assertFalse(ok(ns(H5, 2, 4, 178400), [PRE, CP1]))                     # another row's seed
        self.assertFalse(ok(ns(H5, 3, 4, 43048), [PRE, CP1]))
        self.assertFalse(ok(ns(H5, 3, 4, 42152, dev=True), [PRE, CP1]))
        self.assertTrue(ok(ns(R6, 3, 4, 180201, identity=True), []))
        self.assertFalse(ok(ns(H6, 3, 4, 180201, identity=True), []))
        self.assertTrue(ok(ns(H6, 3, 4, 175930, check=True), []))
        self.assertFalse(ok(ns(D6, 3, 4, 175930, check=True), []))
        self.assertTrue(ok(ns(D6, 5, 2, 175931, check=True), []))

    def test_cp2_arm(self):
        bad = {**CP1, 'status': 'review_required', 'metrics': {**CP1['metrics'], 'cp1_unambiguous': False}}
        amend = {'event_id': 'T-3', 'kind': 'experiment_plan', 'intervention': 'M152 Amendment A', 'parent_ids': ['T-2']}
        none = {**CP1, 'metrics': {**CP1['metrics'], 'chosen_arm': None}}
        self.assertEqual([m.cp2_arm(x) for x in ([PRE], [PRE, CP1], [PRE, bad], [PRE, bad, amend], [PRE, none])], [None, 'hold1', None, 'hold1', None])

    def test_m150_gate(self):
        cp1 = {'event_id': 'T-7', 'kind': 'measurement', 'intervention': 'M150 CP1 (lane B)', 'metrics': {'task': 'M150', 'checkpoint': 'CP1', 'verdict': 'SUPPORTED'}}
        res = {'event_id': 'T-9', 'kind': 'measurement', 'intervention': 'M150 result (lane B)', 'metrics': {'task': 'M150', 'checkpoint': 'final', 'verdict': 'FALSIFIED'}}
        other = {**res, 'intervention': 'M151 result', 'metrics': {'task': 'M151', 'verdict': 'SUPPORTED'}}
        self.assertEqual([m.m150_final(x) for x in ([PRE150, cp1], [cp1, other], [cp1, res])], [None, None, 'T-9'])

    def test_load_ref_is_gated(self):
        old = m.m112._events
        m.m112._events = lambda: [PRE150]
        try:
            with self.assertRaises(RuntimeError):
                m.load_ref('s2l', [175000])
        finally:
            m.m112._events = old

    def test_blocks(self):
        new = [x for g in m.CP2_ROWS for x in m.CP2_SEEDS[g]] + [x for _, x in m.PIPE.values()]
        self.assertEqual(len(new), len(set(new)))
        self.assertTrue(all(any(lo <= x <= hi for lo, hi in m.SCAN_BLOCKS) for x in new))
        self.assertFalse(any(lo <= x <= hi for x in new for lo, hi in m.USED))
        self.assertFalse(any(x in m.m144.SEALED for g in m.ROWS for x in m.STAGES[g][3]))

    def test_not_seed_is_a_decision_count(self):
        (eid, x), key = next(iter(m.NOT_SEED.items()))
        e = next(q for q in m.m112._events() if q['event_id'] == eid)
        self.assertEqual(m.fec.dotted(e['metrics'], key), x)


if __name__ == '__main__':
    unittest.main()
