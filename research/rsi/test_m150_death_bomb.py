"""Tests for research/rsi/m150_death_bomb.py (M150: the death-bomb rule): pins and binding, the rule, criteria from brief 2026-12-16-d lane B 1,
hit anatomy, queue / shards / stops, gates. Imports only; no native library."""
import argparse
import hashlib
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m150_death_bomb as m  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M150 preregistration (lane B)'}
PRE145 = {'event_id': 'T-0', 'kind': 'experiment_plan', 'intervention': 'M145 preregistration (lane A)'}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'status': 'succeeded', 'intervention': 'M150 CP1 (lane B)',
       'metrics': {'task': 'M150', 'checkpoint': 'CP1', 'cp1_unambiguous': True}}
DB5, DB6, REF5, REF6 = 'm150_db_short143_of_48500', 'm150_db_short143_of_48600', 'm150_ref_short143_of_48500', 'm150_ref_short143_of_48600'


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


def data(rows, d, ratio, row='s3h', n=48):
    v = {g: {m.REF: [10_000] * n, m.ARM: [int(10_000 * Fraction(str(ratio)))] * n} for g in rows}
    c = {g: {m.REF: 5, m.ARM: 5} for g in rows}
    c[row][m.ARM] += d
    return v, c


class Binding(unittest.TestCase):
    def test_bind(self):
        m.check_pins()
        m.e9.bind()                                         # what the child does again: stays on M150
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR), ('M150', m.ME, m.OUT_DIR))
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)
        self.assertIs(m.m112.model_path, m.model_path)
        self.assertEqual({g: m.m112.STAGES[g][:3] for g in m.ROWS},
                         {'s3h': (3, 3, 20_000), 's4h': (4, 3, 20_000), 's4n': (4, 2, 20_000), 's3l': (3, 4, 20_000), 's2l': (2, 4, 20_000),
                          's2h': (2, 3, 20_000), 's4l': (4, 4, 20_000), 's5e': (5, 1, 30_000), 's5n': (5, 2, 30_000), 's6e': (6, 1, 30_000)})

    def test_one_model_in_both_arms(self):
        for p in m.PARENTS:
            a, r = m.cand(p, m.ARM), m.cand(p, m.REF)
            self.assertEqual(m.model_path(a), m.model_path(r))
            self.assertEqual(m.committed_model_sha(a), m.m145.SHORT_SHA[p])
            self.assertEqual(hashlib.sha256(pathlib.Path(m.model_path(a)).read_bytes()).hexdigest(), m.m145.SHORT_SHA[p])
        with self.assertRaises(ValueError):
            m.who_of_arm('m145_short143stack_of_48600')


class Rule(unittest.TestCase):
    def test_rule(self):
        r = m.db_rule
        self.assertTrue(r(0.0, 12 / 120, True, False))
        self.assertTrue(r(0.0, 1 / 120, True, False))
        self.assertFalse(r(1.0, 12 / 120, True, False))     # alive
        self.assertFalse(r(0.0, 0.0, True, False))          # window over (respawning)
        self.assertFalse(r(0.0, 12 / 120, False, False))    # no Bomb in stock / extra spell / Bomb active: the mask
        self.assertFalse(r(0.0, 12 / 120, True, True))      # another layer already asked

    def test_layer(self):
        """The layer sits on the current guard class, sets `pending` only when enabled, and logs the same requests in both arms."""
        class Inner:
            def __init__(self, state):
                self.state = state

            def __call__(self, obs, move):
                self.state.decisions += 1
                return move

        def obs(alive, timer, bombs=3.0):
            return {'skill_state': [alive, 0, 0, bombs / 8, 0, 0, 0, 0.0, 0, 0, 0], 'timing': [0, timer / 120, 0, 0, 0, 0, 0],
                    'boss': [0, 0, 0, 0, 0.0, 0], 'player': [0, 0, 0, 0, 0, 2.0, bombs, 0.0]}
        try:
            from native_rl import torch_ppo  # noqa: F401
        except ImportError:
            self.skipTest('torch not installed')
        old = m.tsb.BombGuard, m.tsb.make_bomb_env
        try:
            for on in (True, False):
                m.tsb.BombGuard = Inner
                rec = m.install_db('/nonexistent/x', on)
                st = m.tsb.BombState()
                g, pend = m.tsb.BombGuard(st), []
                for o in (obs(1.0, 0), obs(0.0, 12), obs(0.0, 11, 0.0), obs(0.0, 0), obs(1.0, 0)):
                    self.assertEqual(g(o, 7), 7)
                    pend.append(st.pending)
                    st.pending = False
                self.assertEqual(pend, [False, on, False, False, False])
                self.assertEqual((rec['requests'], rec['decisions'], [w[:4] for w in rec['window']]), ([1], 5, [[1, 12, 3, 1], [2, 11, 0, 0]]))
        finally:
            m.tsb.BombGuard, m.tsb.make_bomb_env = old


class Criteria(unittest.TestCase):
    def test_cp1(self):
        def f(d, r, gen=True, integ=True):
            return m.cp1_rule(*data(m.CP1_ROWS, d, r), gen, integ)['verdict']
        self.assertEqual([f(24, 1.08), f(23, 1.5), f(60, 1.0799), f(5, 1.02), f(4, 1.5), f(60, 1.0199)],
                         ['PASS', 'BORDERLINE', 'BORDERLINE', 'BORDERLINE', 'FALSIFIED', 'FALSIFIED'])
        self.assertEqual((f(60, 1.5, False), f(60, 1.5, True, False)), ('INTEGRITY_STOP', 'INTEGRITY_STOP'))
        self.assertTrue(m.cp1_rule(*data(m.CP1_ROWS, 24, 1.08), True, True)['self_continue'])
        self.assertFalse(m.cp1_rule(*data(m.CP1_ROWS, 23, 1.08), True, True)['self_continue'])

    def test_cp2(self):
        def f(d, r, gen=True, rep=True, integ=True):
            return m.cp2_rule(*data(m.ROWS, d, r), gen, rep, integ)['verdict']
        self.assertEqual([f(60, 1.08), f(59, 1.5), f(90, 1.0799), f(16, 1.02), f(15, 1.5), f(90, 1.0199)],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED'])
        self.assertEqual({f(60, 1.08, *x) for x in ((False,), (True, False), (True, True, False))}, {'INDETERMINATE'})

    def test_row_claims(self):
        v, c = data(('s3h',), 10, 1.03, n=96)
        self.assertEqual(m.row_claims(v, c)['s3h']['claim'], 'DB_HOLDS')
        c['s3h'][m.ARM] -= 1                                # 9 < 9.6
        self.assertEqual(m.row_claims(v, c)['s3h']['claim'], 'NOT_SHOWN')
        self.assertEqual(m.row_claims(*data(('s6e',), 5, 1.029, row='s6e'))['s6e']['claim'], 'NOT_SHOWN')
        self.assertEqual(m.row_claims(*data(('s6e',), 5, 1.03, row='s6e'))['s6e']['claim'], 'DB_HOLDS')


class Anatomy(unittest.TestCase):
    def b(self, step, before, after, delta=1, alive=(False, True)):
        return {'step': step, 'bombs_before': before, 'bombs_after': after, 'bombs_used_delta': delta, 'alive': list(alive)}

    def test_hits(self):
        ll = [{'step': 100, 'stock_before': 3}, {'step': 500, 'stock_before': 1}, {'step': 900, 'stock_before': 0}, {'step': 1500, 'stock_before': 2}]
        bs = [self.b(101, 3, 1), self.b(400, 3, 2, alive=(True, True)), self.b(513, 3, 3, delta=0, alive=(False, False)), self.b(1501, 2, 2, 0, (False, False))]
        h = m.hit_anatomy(ll, bs)
        self.assertEqual([x['saved'] for x in h], [True, False, False, False])
        self.assertEqual((h[0]['cost'], h[0]['bomb_step']), ([3, 1], 101))

    def test_native_cost(self):
        self.assertEqual([m.expected_stock_after(n) for n in (3, 2, 1)], [1, 0, 0])
        self.assertTrue(m.db_bomb_ok(self.b(1, 3, 1)))
        self.assertFalse(m.db_bomb_ok(self.b(1, 3, 2)))
        self.assertFalse(m.db_bomb_ok(self.b(1, 3, 1, alive=(False, False))))

    def test_without_db(self):
        x = {'who': m.ARM, 'db': {'requests': [5]}, 'bomb': {'bombs': [self.b(5, 3, 1), self.b(9, 1, 0)], 'requests': []}}
        self.assertEqual([b['step'] for b in m.without_db(x)['bomb']['bombs']], [9])
        self.assertEqual(len(x['bomb']['bombs']), 2)
        self.assertIs(m.without_db({**x, 'who': m.REF})['bomb'], x['bomb'])


class Queue(unittest.TestCase):
    def test_pairs(self):
        a, b = m.run_specs('cp1'), m.run_specs('cp2')
        self.assertEqual((len(a), len(b)), (192, 552 + 144))
        for s in (a, b):
            self.assertEqual(len({(x[0], x[1], x[4]) for x in s}), len(s))
        self.assertEqual({m.who_of_arm(x[1]) for x in a}, {m.ARM})
        self.assertEqual({x[0] for x in b if m.who_of_arm(x[1]) == m.REF}, set(m.NEW_ROWS))
        self.assertFalse({(x[0], x[4]) for x in a} & {(x[0], x[4]) for x in b})
        self.assertEqual(sorted({x[4] for x in a if x[0] == 's3l'}), list(range(180200, 180216)))
        self.assertEqual(sorted({x[4] for x in b if x[0] == 's4n'}), list(range(168016, 168032)))

    def test_stops(self):
        r = m.shard_stops('cp1', m.CHECKS_LIMIT)
        self.assertTrue(r['ok'])
        self.assertEqual(set(r['stops'].values()), {16 * 20_015})
        r = m.shard_stops('cp2', 4_042_880)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 20_000_000)
        self.assertTrue(all(r['stops'][i] <= m.shard_worst('cp2', i) for i in r['stops']))


class Gates(unittest.TestCase):
    def test_seeds(self):
        ok = m.seed_allowed
        self.assertTrue(ok(ns(DB5, 3, 3, 169215), [PRE]))
        self.assertFalse(ok(ns(DB5, 3, 3, 169216), [PRE]))                  # CP2 seed before CP1 passed
        self.assertTrue(ok(ns(DB5, 3, 3, 169216), [PRE, CP1]))
        self.assertFalse(ok(ns(DB5, 3, 3, 169215), [PRE145]))
        self.assertFalse(ok(ns(REF5, 3, 3, 169215), [PRE, CP1]))            # REF is committed
        self.assertFalse(ok(ns(REF5, 2, 4, 175000), [PRE, CP1]))
        self.assertTrue(ok(ns(REF5, 6, 1, 185200), [PRE, CP1]))
        self.assertFalse(ok(ns(REF5, 6, 1, 185200), [PRE]))
        self.assertFalse(ok(ns(DB5, 3, 3, 43048), [PRE, CP1]))
        self.assertFalse(ok(ns(DB5, 3, 3, 42152, dev=True), [PRE, CP1]))
        self.assertTrue(ok(ns(REF6, 3, 3, 169200, identity=True), []))
        self.assertFalse(ok(ns(DB6, 3, 3, 169200, identity=True), []))
        self.assertTrue(ok(ns(DB6, 2, 3, 185990, check=True), []))
        self.assertFalse(ok(ns(REF6, 2, 3, 185990, check=True), []))

    def test_cp2_open(self):
        bad = {**CP1, 'status': 'review_required', 'metrics': {**CP1['metrics'], 'cp1_unambiguous': False}}
        amend = {'event_id': 'T-3', 'kind': 'experiment_plan', 'intervention': 'M150 Amendment A', 'parent_ids': ['T-2']}
        self.assertEqual([m.cp2_open(x) for x in ([PRE], [PRE, CP1], [PRE, bad], [PRE, bad, amend])], [False, True, False, True])

    def test_m148_gate(self):
        ev = {'event_id': 'T-9', 'kind': 'measurement', 'intervention': 'M148 result (lane A)', 'metrics': {'task': 'M148', 'verdict': 'INDETERMINATE'}}
        plan = {'event_id': 'T-8', 'kind': 'experiment_plan', 'intervention': 'M148 preregistration', 'metrics': {'task': 'M148'}}
        self.assertEqual((m.m148_final([plan]), m.m148_final([plan, ev])), (None, 'T-9'))

    def test_blocks(self):
        new = [x for g in m.NEW_ROWS for x in m.STAGES[g][3]] + list(m.PIPE.values())
        self.assertTrue(all(any(lo <= x <= hi for lo, hi in m.SCAN_BLOCKS) for x in new))
        self.assertFalse(any(lo <= x <= hi for x in new for lo, hi in m.USED))
        self.assertFalse(any(x in m.m144.SEALED for g in m.ROWS for x in m.STAGES[g][3]))


if __name__ == '__main__':
    unittest.main()
