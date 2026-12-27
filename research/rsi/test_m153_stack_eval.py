"""Pure tests for M153's CP2 secondary (m153_stack_eval.py); no simulator."""
import argparse
import pathlib
import sys
import unittest
from collections import Counter
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m153_stack_eval as m  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M153 preregistration (lane B)'}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'status': 'succeeded', 'intervention': 'M153 CP1 (x)',
       'metrics': {'checkpoint': 'CP1', 'cp1_unambiguous': True}}


class Stack(unittest.TestCase):
    def test_specs(self):
        s = [x for i in range(m.SHARDS) for x in m.fec.shard_of(m.run_specs(), i, m.SHARDS)]
        self.assertEqual((len(s), len(set(s))), (144, 144))
        self.assertEqual(Counter(x[0] for x in s), {'s3l': 48, 's4l': 48, 's5n': 48})
        self.assertEqual(sum(x[-1] for x in s), 96 * 20_015 + 48 * 30_015)

    def test_rule(self):
        def f(d, r, gen=True):
            v = {g: {m.REF: [10_000] * 48, m.ARM: [int(10_000 * Fraction(r))] * 48} for g in m.ROWS}
            c = {g: {m.REF: 20, m.ARM: 20} for g in m.ROWS}
            c['s4l'][m.ARM] += d
            return m.stack_rule(v, c, gen)['verdict']
        self.assertEqual([f(10, '1.03'), f(9, '1.2'), f(30, '1.0299'), f(-9, '1'), f(-10, '1.2'), f(10, '1.03', False)],
                         ['CANDIDATE', 'OPEN', 'OPEN', 'OPEN', 'KEEP_SHORT143', 'INTEGRITY_STOP'])

    def test_gate(self):
        def ns(seed, stage=3, diff=4, **k):
            return argparse.Namespace(**{**dict(cand=m.cand(48500), stage=stage, difficulty=diff, seed=seed, dev=False, identity=False, check=False,
                                                arm='bomb'), **k})
        self.assertFalse(m.seed_allowed(ns(180200), [PRE]))
        self.assertTrue(m.seed_allowed(ns(180200), [PRE, CP1]))
        self.assertTrue(m.seed_allowed(ns(185115, 5, 2), [PRE, CP1]))
        for x in (ns(180216), ns(185100), ns(43000), ns(180200, dev=True), ns(180200, cand='m150_db_short143_of_48500')):
            self.assertFalse(m.seed_allowed(x, [PRE, CP1]))

    def test_ref_is_the_committed_m150_result(self):
        r = {g: m.load_ref(g) for g in m.ROWS}
        self.assertEqual({g: len(x) for g, x in r.items()}, {'s3l': 48, 's4l': 48, 's5n': 48})
        self.assertEqual((sum(x[0] for x in r['s3l'].values()), sum(x[0] for x in r['s5n'].values())), (34, 28))       # T-492 / T-498


if __name__ == '__main__':
    unittest.main()
