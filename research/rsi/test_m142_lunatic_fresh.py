"""Tests for research/rsi/m142_lunatic_fresh.py (M142: the pinned M138 rows on fresh seeds): binding and pins, criteria
from brief 2026-12-15-b lane B section 2, queue and budget, seed gate. Imports only; no native library."""
import argparse
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import fresh_eval_common as fec  # noqa: E402
import m142_lunatic_fresh as m  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M142 preregistration (lane B)'}


def ns(cand, stage, seed, diff=4, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity,
                              check=check, arm=arm)


class Binding(unittest.TestCase):
    def test_bind(self):
        m.check_m138()
        m.m136.check_pins()
        m.m136.bind()                                       # what every child does again: stays on M142
        self.assertEqual((m.m112.TASK_ID, m.m112.GROUPS, m.m112.ME), ('M142', ('s2l', 's4l', 's3l'), m.ME))
        self.assertEqual([m.m112.STAGES[g][:3] for g in m.GROUPS], [(2, 4, 20_000), (4, 4, 20_000), (3, 4, 20_000)])
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)

    def test_identities(self):
        self.assertEqual(sorted(m.IDENTITIES), ['b89_s2l', 'comb_s3l'])
        for v in m.IDENTITIES.values():
            self.assertTrue(pathlib.Path(f'{v[4]}.json').exists())


class Rules(unittest.TestCase):
    def test_rows(self):
        self.assertEqual([m.row_rule(n) for n in (0, 2, 3, 5, 6, 96)],
                         ['NOT_CONFIRMED', 'NOT_CONFIRMED', 'WEAK', 'WEAK', 'CONFIRMED', 'CONFIRMED'])

    def test_h(self):
        h = lambda *c: m.rule(dict(zip(m.GROUPS, c)))['H142']   # noqa: E731
        self.assertEqual((h(6, 6, 6), h(6, 5, 9), h(2, 9, 9), h(3, 3, 3)),
                         ('SUPPORTED', 'INDETERMINATE', 'FALSIFIED', 'INDETERMINATE'))


class Queue(unittest.TestCase):
    def test_queue_and_budget(self):
        s = m.run_specs()
        self.assertEqual((len(s), len(set((x[1], x[2], x[4]) for x in s))), (288, 288))
        for g in m.GROUPS:
            who = {m.m136.who_of_arm(x[1]) for x in s if x[0] == g}
            self.assertEqual((who, sum(x[0] == g for x in s)), ({m.STACK[g]}, 96))
        self.assertEqual({len(fec.shard_of(s, i, m.SHARDS)) for i in range(m.SHARDS)}, {48})
        self.assertLessEqual(m.CHECKS_LIMIT + m.SHARDS * m.SHARD_STOP, m.TOTAL_HARD_STOP)
        self.assertTrue(all(180000 <= x[4] <= 180999 for x in s))


class Seeds(unittest.TestCase):
    def test_gate(self):
        ok = m.seed_allowed
        self.assertTrue(ok(ns('m106_bomb_of_48500', 2, 180000), [PRE]))
        self.assertTrue(ok(ns('m136_comb_of_48700', 3, 180231), [PRE]))
        self.assertFalse(ok(ns('m136_comb_of_48700', 2, 180000), [PRE]))        # not this row's stack
        self.assertFalse(ok(ns('m106_bomb_of_48500', 2, 180000), []))
        self.assertFalse(ok(ns('m106_bomb_of_48500', 2, 180000), [dict(PRE, intervention='M138 preregistration')]))
        self.assertFalse(ok(ns('m106_bomb_of_48500', 2, 180100), [PRE]))
        self.assertFalse(ok(ns('m106_bomb_of_48500', 2, 180000, diff=3), [PRE]))
        self.assertFalse(ok(ns('m106_bomb_of_48500', 2, 42152, dev=True), [PRE]))
        self.assertFalse(ok(ns('m106_bomb_of_48500', 2, 43048), [PRE]))
        self.assertTrue(ok(ns('m106_bomb_of_48600', 2, 42152, identity=True), []))
        self.assertFalse(ok(ns('m106_bomb_of_48600', 4, 42152, identity=True), []))


if __name__ == '__main__':
    unittest.main()
