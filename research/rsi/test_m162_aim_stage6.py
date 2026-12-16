"""Tests for research/rsi/m162_aim_stage6.py (M162: AIM over the whole of Stage 6 against M159's map): pins, binding, queue / stops, gates, criteria from brief
2026-12-17-b lane B 4, report helpers. Imports only; no native library; reads no map or test episode."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m162_aim_stage6 as m  # noqa: E402

PRE = {'event_id': 'T-5', 'kind': 'experiment_plan', 'intervention': 'M162 preregistration (lane B)'}
PRE159 = {'event_id': 'T-4', 'kind': 'experiment_plan', 'intervention': 'M159 preregistration (lane B)'}


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


class M162(unittest.TestCase):
    def test_bind(self):
        m.check_pins()
        m.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR, m.e9.who_of_arm(m.cand(48500))), ('M162', m.ME, m.OUT_DIR, 'aim'))
        self.assertEqual({g: m.m112.STAGES[g][:3] for g in m.ROWS}, {'s6e': (6, 1, 40_000), 's6n': (6, 2, 40_000), 's6h': (6, 3, 40_000)})
        for p in m.PARENTS:
            self.assertEqual(m.committed_model_sha(m.cand(p)), m.m150.m145.SHORT_SHA[p])
        with self.assertRaises(ValueError):
            m.who_of_arm('m159_aim_short143_of_48600')
        with self.assertRaises(ValueError):
            m.cand(48600, 'ref')

    def test_queue_is_the_map_with_the_rule_on(self):
        a, b = m.run_specs(), m.m159.map_specs()
        self.assertEqual(len({(x[0], x[1], x[4]) for x in a}), 144)
        self.assertEqual([(x[0], m.lineage_of(x[1]), x[2], x[3], x[4]) for x in a], [(x[0], m.lineage_of(x[1]), x[2], x[3], x[4]) for x in b])
        self.assertEqual([len(m.fec.shard_of(a, i, 6)) for i in range(6)], [24] * 6)
        r = m.shard_stops(m.CHECKS_LIMIT)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 6_000_000 and all(r['stops'][i] <= m.shard_worst(i) for i in r['stops']))

    def test_gate(self):
        ok, c = m.seed_allowed, m.cand(48600)
        self.assertTrue(ok(ns(c, 6, 1, 188000), [PRE]) and ok(ns(c, 6, 3, 188215), [PRE]))
        self.assertFalse(ok(ns(c, 6, 1, 188000), [PRE159]) or ok(ns(c, 6, 2, 188000), [PRE]))
        for x in (42152, 43000, 43099, 187513, 188300, 188400):
            self.assertFalse(ok(ns(c, 6, 1, x), [PRE]))
        self.assertTrue(ok(ns(c, 6, 1, 187513, check=True), []) and ok(ns(m.cand(48700), 6, 2, 188312, check=True), []))
        self.assertFalse(ok(ns(c, 6, 2, 188312, check=True), []) or ok(ns(c, 6, 1, 188000, check=True), []) or ok(ns(c, 6, 1, 188000, dev=True), [PRE]))
        self.assertFalse(ok(ns('m159_aim_short143_of_48600', 6, 1, 188000), [PRE]))

    def test_criteria(self):
        def rule(ref, arm, va=103, **kw):
            c = {g: {'ref': a, 'aim': b} for g, a, b in zip(m.ROWS, ref, arm)}
            v = {g: {'ref': [100] * 48, 'aim': [va] * 48} for g in m.ROWS}
            return m.m159.final_rule(v, c, m.ARM, *(kw.get(k, True) for k in ('gen', 'rep', 'integ')))
        r = rule((20, 9, 1), (30, 12, 2))
        self.assertEqual((r['D'], r['R'], r['verdict']), (14, F(103, 100), 'SUPPORTED'))
        self.assertEqual([rule((20, 9, 1), x)['verdict'] for x in ((30, 12, 1), (22, 9, 1), (23, 9, 1))], ['INDETERMINATE', 'FALSIFIED', 'INDETERMINATE'])
        self.assertEqual(rule((20, 9, 1), (40, 12, 2), va=99)['verdict'], 'FALSIFIED')
        self.assertEqual(rule((20, 9, 1), (30, 12, 2), integ=False)['verdict'], 'INDETERMINATE')

    def test_report_helpers(self):
        b = [{'step': 10, 'bombs_used_delta': 1, 'alive': [False, True]}, {'step': 1499, 'bombs_used_delta': 1, 'alive': [True, True]},
             {'step': 1500, 'bombs_used_delta': 1, 'alive': [True, True]}, {'step': 20, 'bombs_used_delta': 0, 'alive': [True, True]}]
        self.assertEqual(m.early_bombs([{'bomb': {'bombs': b}}] * 2), [2, 2])
        s = m.boss_summary([{'boss_step': 5, 'lives': 2, 'bombs': 3}, {'boss_step': 7, 'lives': 3, 'bombs': 2}, {'boss_step': None, 'lives': None, 'bombs': None}])
        self.assertEqual(s, {'episodes': 3, 'reached_a_boss': 2, 'mean_lives': 2.5, 'mean_bombs': 2.5})
        self.assertEqual(m.boss_summary([])['mean_lives'], None)
        x = {'cand': m.cand(48500), 'ep': {'seed': 1}, 'aim': {'changed': [[5, 0, 1]]}}
        self.assertEqual((m.same_first_change([x], [x]), m.same_first_change([x], [{**x, 'aim': {'changed': [[6, 0, 1]]}}])), (0, 1))

    def test_map_is_closed_before_the_preregistration(self):
        keep = m.m112._events
        try:
            m.m112._events = lambda: [PRE159]
            with self.assertRaises(RuntimeError):
                m.load_ref('s6e')
        finally:
            m.m112._events = keep


if __name__ == '__main__':
    unittest.main()
