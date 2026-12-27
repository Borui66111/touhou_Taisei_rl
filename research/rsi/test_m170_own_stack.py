"""Pure tests for M170 (m170_own_stack.py); no simulator."""
import pathlib
import sys
import types
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m170_own_stack as d  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M170 preregistration (lane B)', 'status': 'running', 'parent_ids': []}


def ns(**kw):
    return types.SimpleNamespace(**dict(dict(arm=d.BOMB, dev=False, identity=False, check=False, stage=6, difficulty=3), **kw))


class Rules(unittest.TestCase):
    def vc(self, da, scale):
        v = {'s6h': {d.REF: [10_000] * 72, d.ARM: [int(10_000 * scale)] * 72}, 's6l': {d.REF: [10_000] * 48, d.ARM: [int(10_000 * scale)] * 48}}
        return v, {'s6h': {d.REF: 35, d.ARM: 35 + da - 2}, 's6l': {d.REF: 5, d.ARM: 7}}

    def test_final(self):
        for da, s, want in ((12, '1.04', 'SUPPORTED'), (11, '1.04', 'INDETERMINATE'), (12, '1.0399', 'INDETERMINATE'), (0, '1.2', 'FALSIFIED'), (1, '1.00', 'INDETERMINATE'),
                            (30, '0.9999', 'FALSIFIED')):
            self.assertEqual(d.final_rule(*self.vc(da, Fraction(s)), True, True)['verdict'], want, (da, s))
        for g, r in ((False, True), (True, False)):
            self.assertEqual(d.final_rule(*self.vc(30, Fraction(2)), g, r)['verdict'], 'INDETERMINATE')

    def test_claim(self):
        self.assertEqual([d.claim_rule(k, 48, True, True)['verdict'] for k in (7, 8)], ['NOT_SHOWN', 'SUPPORTED'])
        self.assertEqual(d.claim_rule(20, 48, True, False)['verdict'], 'NOT_SHOWN')

    def test_inputs_prefix(self):
        x, lg = np.arange(40.).reshape(10, 4), np.arange(20.).reshape(10, 2)
        y = x.copy()
        y[6:] += 1
        self.assertEqual(d.inputs_prefix((x, lg), (y, lg), 5), {'first_acting_decision': 5, 'compared': 6, 'equal': True, 'first_input_difference': 6})
        self.assertFalse(d.inputs_prefix((x, lg), (y, lg), 6)['equal'])
        self.assertFalse(d.inputs_prefix((x, lg), (y, lg), None)['equal'])
        self.assertFalse(d.inputs_prefix((x[:3], lg[:3]), (y, lg), 5)['equal'])
        tr, solo = [[1, 0], [2, 0], [3, 0]], [[0, 1, 0], [1, 2, 0], [2, 4, 0]]
        self.assertEqual(d.first_acting(tr, set(), solo), 2)
        self.assertEqual(d.first_acting(tr, {1}, solo), 1)
        self.assertEqual(d.first_acting(tr, set(), [[0, 1, 1], [1, 2, 0], [2, 3, 0]]), 0)
        self.assertIsNone(d.first_acting(tr, {1}, [[0, 1, 0], [1, 2, 1], [2, 3, 0]]))


    def test_sync_check_only_replaces_the_v1_recomputation(self):
        f = d.swept_sync_check(lambda *a, **k: ('real', a, k), lambda snap: ('brute', snap))
        self.assertEqual(f('s', None, 'v1')[0], ('brute', 's'))
        self.assertEqual(f('s', 'h', 'fd2', 0.0, horizon=60), ('real', ('s', 'h', 'fd2', 0.0), {'horizon': 60}))
        self.assertEqual(f('s', 'h', 'v1'), ('real', ('s', 'h', 'v1'), {}))
        with self.assertRaises(RuntimeError):
            f('s', None, 'v1', 1.0)


class Queue(unittest.TestCase):
    def test_design(self):
        s = [x for i in range(d.SHARDS) for x in d.shard_specs(i)]
        self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s})), (168, 168))
        n = {}
        for x in s:
            n[(x[0], d.who_of_arm(x[1]))] = n.get((x[0], d.who_of_arm(x[1])), 0) + 1
        self.assertEqual(n, {('s6l', d.REF): 48, ('s6l', d.ARM): 48, ('s6h', d.ARM): 72})
        self.assertEqual({x[-1] for x in s}, {40_015})
        for i in range(d.SHARDS):                                   # S6L first
            g = [x[0] for x in d.shard_specs(i)]
            self.assertEqual(g, sorted(g, reverse=True))
        self.assertLessEqual(d.shard_stops(300_000)['total_if_all_stop'], d.TOTAL_HARD_STOP)

    def test_seed_gate(self):
        own, ref = d.cand(48500, d.ARM), d.cand(48500, d.REF)
        self.assertTrue(d.seed_allowed(ns(cand=own, seed=182100), [PRE]) and d.seed_allowed(ns(cand=ref, seed=182400, difficulty=4), [PRE]))
        self.assertFalse(d.seed_allowed(ns(cand=own, seed=182100), []) or d.seed_allowed(ns(cand=ref, seed=182100), [PRE]))       # REF's S6H games are M166's
        self.assertFalse(d.seed_allowed(ns(cand=d.cand(48500, d.OLD), seed=182100), [PRE]) or d.seed_allowed(ns(cand=own, seed=182400), [PRE]))
        self.assertTrue(d.seed_allowed(ns(cand=ref, seed=182123, identity=True)) and d.seed_allowed(ns(cand=d.cand(48600, d.ARM), seed=187552, check=True)))
        self.assertFalse(d.seed_allowed(ns(cand=d.cand(48600, d.ARM), seed=187552), [PRE]) or d.seed_allowed(ns(cand=own, seed=187552, check=True)))
        for s in (42152, 43000, 43099, 182416):
            for c in (own, ref):
                for q in (3, 4):
                    self.assertFalse(d.seed_allowed(ns(cand=c, seed=s, difficulty=q), [PRE]))

    def test_models_and_binding(self):
        for p in d.PARENTS:
            a, b = d.committed_model_sha(d.cand(p, d.ARM)), d.committed_model_sha(d.cand(p, d.REF))
            self.assertTrue(a and b and a != b)
            self.assertEqual(b, d.m145.SHORT_SHA[p])
            with d.model_shas(d.ARM):
                self.assertEqual(d.m145.SHORT_SHA[p], a)
            self.assertEqual(b, d.m145.SHORT_SHA[p])
        self.assertEqual((d.e9.TASK_ID, d.e9.ME[-1].rsplit('/', 1)[1]), ('M170', 'm170_own_stack.py'))
        self.assertEqual(d.SWITCHES, d.m166.SWITCHES[d.m166.ARM])
        with self.assertRaises(ValueError):
            d.who_of_arm('m170_own_own215_of_43000')


if __name__ == '__main__':
    unittest.main()
