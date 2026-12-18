"""Pure tests for M173 (m173_stack_base.py); no simulator."""
import pathlib
import sys
import types
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m173_stack_base as d  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M173 preregistration (lane B)', 'status': 'running', 'parent_ids': []}


def ns(**kw):
    return types.SimpleNamespace(**dict(dict(arm=d.BOMB, dev=False, identity=False, check=False, stage=6, difficulty=3), **kw))


class Rules(unittest.TestCase):
    def vc(self, da, scale, gd=0, safe_da=0):
        v, c = {}, {}
        for g in d.ROWS:
            n = 48 if g in d.PRIMARY else 24
            s = scale if g in d.PRIMARY else 1
            v[g] = {d.REF: [10_000] * n, d.OWN: [int(10_000 * s)] * n, d.SAFE: [int(10_000 * s)] * n}
            c[g] = {d.REF: 10, d.OWN: 10, d.SAFE: 10}
        c['s6h'][d.OWN] += da
        c['s6h'][d.SAFE] += da + safe_da
        c['s5h'][d.OWN] += gd
        c['s5h'][d.SAFE] += gd
        return v, c

    def test_final(self):
        for da, s, gd, want in ((10, '1.04', 0, 'SUPPORTED'), (9, '1.04', 0, 'INDETERMINATE'), (10, '1.0399', 0, 'INDETERMINATE'), (10, '1.04', -3, 'SUPPORTED'),
                                (10, '1.04', -4, 'INDETERMINATE'), (0, '1.2', 0, 'FALSIFIED'), (1, '1.00', 0, 'INDETERMINATE'), (30, '0.9999', 0, 'FALSIFIED')):
            for arm in d.ARMS:
                self.assertEqual(d.final_rule(*self.vc(da, Fraction(s), gd), arm, True, True)['verdict'], want, (da, s, gd, arm))
        for g, r in ((False, True), (True, False)):
            self.assertEqual(d.final_rule(*self.vc(30, Fraction(2)), d.SAFE, g, r)['verdict'], 'INDETERMINATE')

    def test_base_rule(self):
        def r(vo, do, ro, vs, ds, rs):
            return {d.OWN: {'verdict': vo, 'D': do, 'R': Fraction(ro)}, d.SAFE: {'verdict': vs, 'D': ds, 'R': Fraction(rs)}}
        S, I = 'SUPPORTED', 'INDETERMINATE'
        self.assertEqual(d.base_rule(r(S, 12, '1.1', S, 15, '1.05'))['who'], d.SAFE)
        self.assertEqual(d.base_rule(r(S, 15, '1.1', S, 15, '1.05'))['who'], d.OWN)
        self.assertEqual(d.base_rule(r(S, 15, '1.05', S, 15, '1.1'))['who'], d.SAFE)
        self.assertEqual(d.base_rule(r(S, 15, '1.05', S, 15, '1.05'))['who'], d.OWN)
        self.assertEqual(d.base_rule(r(I, 30, '1.2', S, 11, '1.05'))['who'], d.SAFE)
        self.assertEqual(d.base_rule(r(I, 30, '1.2', 'FALSIFIED', 0, '1.0'))['base'], 'SHORT-143')

    def test_reports(self):
        v, c = self.vc(10, Fraction(1), 0, 4)
        h = d.head_to_head(v, c, d.PRIMARY)
        self.assertEqual((h['D'], h['arm_clears'], h['ref_clears']), (4, 34, 30))
        per = {g: {w: {'48500': 3, '48600': 5 if w == d.OWN else 3, '48700': 3} for w in d.WHO} for g in d.PRIMARY}
        self.assertEqual(d.lineage_dropped(per, d.OWN), {'48500': 4, '48600': 0, '48700': 4})

    def test_side_records(self):
        ep = {'decisions': 9, 'model_sha256': 'h'}
        sw, sk = {'calls': 10, 'independent_mismatches': 0}, {'skip': True, 'model_sha256': 'h'}
        self.assertEqual(d.check_side_records({'ep': ep, 'swept': sw, 'skip': sk}, d.SAFE), [])
        self.assertEqual(d.check_side_records({'ep': ep, 'swept': sw, 'skip': dict(sk, skip=False)}, d.OWN), [])
        self.assertEqual(d.check_side_records({'ep': ep, 'swept': None, 'skip': dict(sk, skip=False)}, d.REF), [])
        self.assertTrue(d.check_side_records({'ep': ep, 'swept': sw, 'skip': dict(sk, skip=False)}, d.SAFE))
        self.assertTrue(d.check_side_records({'ep': ep, 'swept': sw, 'skip': sk}, d.OWN))
        self.assertTrue(d.check_side_records({'ep': ep, 'swept': None, 'skip': sk}, d.SAFE))
        self.assertTrue(d.check_side_records({'ep': ep, 'swept': dict(sw, calls=9), 'skip': sk}, d.SAFE))
        self.assertTrue(d.check_side_records({'ep': ep, 'swept': sw, 'skip': dict(sk, model_sha256='x')}, d.SAFE))
        self.assertTrue(d.check_side_records({'ep': ep, 'swept': sw, 'skip': None}, d.OWN))


class Queue(unittest.TestCase):
    def test_design(self):
        s = [x for i in range(d.SHARDS) for x in d.shard_specs(i)]
        self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s})), (504, 504))
        n = {}
        for x in s:
            n[(x[0], d.who_of_arm(x[1]))] = n.get((x[0], d.who_of_arm(x[1])), 0) + 1
        self.assertEqual(n, {(g, w): 48 if g in d.PRIMARY else 24 for g in d.ROWS for w in d.WHO})
        self.assertEqual({x[-1] for x in s if x[0][1] == '6'} | {x[-1] for x in s if x[0][1] == '5'}, {40_015, 30_015})
        for i in range(d.SHARDS):                                   # primary rows first, 21 games
            g = [x[0] for x in d.shard_specs(i)]
            self.assertEqual(len(g), 21)
            self.assertEqual(set(g[:12]), set(d.PRIMARY))
            self.assertGreaterEqual(len({d.who_of_arm(x[1]) for x in d.shard_specs(i) if x[0] in d.PRIMARY}), 2)
        st = d.shard_stops(400_000)
        self.assertLessEqual(st['total_if_all_stop'], d.TOTAL_HARD_STOP)
        self.assertGreater(min(st['stops'].values()), 550_000)
        self.assertEqual(sorted(x for g in d.ROWS for x in d.SEEDS[g]), list(range(182496, 182552)))

    def test_rest(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(len(d.missing_specs(t)), 504)
            r = d.rest_stops(13_000_000, t)
            self.assertLessEqual(r['total_if_all_stop'], d.TOTAL_HARD_STOP)
            self.assertEqual(sum(len(d.rest_specs(i, t)) for i in range(d.REST_SHARDS)), 504)
            root = pathlib.Path(t) / d.JOBS['main'] / 'main-s0' / 'main' / 's6h' / d.cand(48500, d.SAFE) / d.BOMB
            root.mkdir(parents=True)
            (root / f'{d.SEEDS["s6h"][0]}.json').write_text('{}')
            self.assertEqual(len(d.missing_specs(t)), 503)

    def test_seed_gate(self):
        for w in d.WHO:
            c = d.cand(48500, w)
            self.assertTrue(d.seed_allowed(ns(cand=c, seed=182496), [PRE]) and d.seed_allowed(ns(cand=c, seed=182551, stage=5, difficulty=3), [PRE]))
            self.assertTrue(d.seed_allowed(ns(cand=c, seed=182536, difficulty=2), [PRE]) and d.seed_allowed(ns(cand=c, seed=182528, stage=5, difficulty=4), [PRE]))
            self.assertFalse(d.seed_allowed(ns(cand=c, seed=182496), []))
            self.assertFalse(d.seed_allowed(ns(cand=c, seed=182528, stage=5, difficulty=3), [PRE]))      # S5L seed on S5H
            for s in (42152, 43000, 43099, 182416, 182495, 182552, 187560):
                for q in (2, 3, 4):
                    self.assertFalse(d.seed_allowed(ns(cand=c, seed=s, difficulty=q), [PRE]))
        self.assertTrue(d.seed_allowed(ns(cand=d.cand(48500, d.REF), seed=182123, identity=True)))
        self.assertTrue(d.seed_allowed(ns(cand=d.cand(48500, d.OWN), seed=182122, identity=True)))
        self.assertFalse(d.seed_allowed(ns(cand=d.cand(48500, d.SAFE), seed=182122, identity=True)))
        self.assertTrue(d.seed_allowed(ns(cand=d.cand(48600, d.SAFE), seed=187560, check=True)))
        self.assertFalse(d.seed_allowed(ns(cand=d.cand(48600, d.OWN), seed=187560, check=True)) or d.seed_allowed(ns(cand=d.cand(48600, d.SAFE), seed=187560), [PRE]))

    def test_models_and_binding(self):
        import m169_safe_eval as e169
        for p in d.PARENTS:
            r, o, s = (d.committed_model_sha(d.cand(p, w)) for w in d.WHO)
            self.assertTrue(r and o and s and len({r, o, s}) == 3)
            self.assertEqual(r, d.m145.SHORT_SHA[p])
            self.assertEqual(o, d.m170.committed_model_sha(d.m170.cand(p, d.m170.ARM)))
            self.assertEqual(s, e169.committed_model_sha(e169.cand(p, e169.SAFE)))
            self.assertEqual(d.model_path(d.cand(p, d.SAFE)).resolve(), e169.model_path(e169.cand(p, e169.SAFE)).resolve())
            with d.model_shas(d.SAFE):
                self.assertEqual(d.m145.SHORT_SHA[p], s)
            self.assertEqual(r, d.m145.SHORT_SHA[p])
        d.bind()
        self.assertEqual((d.e9.TASK_ID, d.e9.ME[-1].rsplit('/', 1)[1]), ('M173', 'm173_stack_base.py'))
        self.assertEqual(d.SWITCHES, d.m166.SWITCHES[d.m166.ARM])
        self.assertEqual({g: d.e9.group_of_sd(*d.SD[g][:2]) for g in d.ROWS}, {g: g for g in d.ROWS})
        for w, (g, p, x, ref) in d.IDENTITY.items():
            self.assertTrue(pathlib.Path(f'{ref}.json').exists(), w)
        with self.assertRaises(ValueError):
            d.who_of_arm('m173_safe_safe215_of_43000')


if __name__ == '__main__':
    unittest.main()
