"""Pure tests for M171's driver (m171_fresh_refit.py); no simulator."""
import json
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m171_fresh_refit as d  # noqa: E402

def same(t, a, b, path=''):
    """Equal, floats to 1e-9 relative: Python 3.12+ sums floats with compensation, CI runs 3.11 (counts, bars and verdict stay exact)."""
    if isinstance(a, dict) and isinstance(b, dict):
        t.assertEqual(sorted(a), sorted(b), path)
        for k in a:
            same(t, a[k], b[k], f'{path}.{k}')
    elif isinstance(a, list) and isinstance(b, list):
        t.assertEqual(len(a), len(b), path)
        for i, (x, y) in enumerate(zip(a, b)):
            same(t, x, y, f'{path}[{i}]')
    elif isinstance(a, float) or isinstance(b, float):
        t.assertAlmostEqual(a, b, delta=1e-9 * max(1.0, abs(b)), msg=path)
    else:
        t.assertEqual(a, b, path)


PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M171 preregistration (lane A)', 'status': 'running', 'parent_ids': []}


class Rules(unittest.TestCase):
    def vc(self, dd, scale=Fraction(1), guard=0):
        v = {g: {w: [10_000] * (3 * len(d.SEEDS[g])) for w in d.PLAYED[g]} for g in d.ROWS}
        c = {g: {w: 20 for w in d.PLAYED[g]} for g in d.ROWS}
        for g in d.PRIMARY:
            v[g][d.ARM] = [int(10_000 * scale)] * 48
        c['s3h'][d.ARM] += dd
        c['s1h'][d.ARM] += guard
        return v, c

    def test_final_rule(self):
        for dd, s, g, want in ((20, '1.05', 0, 'SUPPORTED'), (20, '1.05', -4, 'SUPPORTED'), (20, '1.05', -5, 'INDETERMINATE'), (19, '1.05', 0, 'INDETERMINATE'), (20, '1.0499', 0, 'INDETERMINATE'),
                               (6, '1.2', 0, 'FALSIFIED'), (7, '1.00', 0, 'INDETERMINATE'), (60, '0.9999', 0, 'FALSIFIED')):
            self.assertEqual(d.final_rule(*self.vc(dd, Fraction(s), g), True, True)['verdict'], want, (dd, s, g))
        self.assertEqual(d.final_rule(*self.vc(30, Fraction(2)), False, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(d.final_rule(*self.vc(30, Fraction(2)), True, False)['verdict'], 'INDETERMINATE')
        self.assertEqual(d.final_rule(*self.vc(30, Fraction(2)), True, True)['D'], 30)                 # the guard rows do not count in D

    def test_claims(self):
        _, c = self.vc(0)
        c['s5n'][d.ARM], c['s3l'][d.ARM], c['s6e'][d.ARM] = 5, 4, 0
        r = d.claims(c, {g: True for g in d.ROWS})
        self.assertEqual({g: x['verdict'] for g, x in r.items()}, {'s5n': 'SUPPORTED', 's3l': 'NOT_SHOWN', 's6e': 'NOT_SHOWN'})
        self.assertEqual(d.claims(c, {**{g: True for g in d.ROWS}, 's5n': False})['s5n']['verdict'], 'NOT_SHOWN')


class Queue(unittest.TestCase):
    def test_design(self):
        self.assertEqual([(g, s[0], s[-1]) for g, s in d.SEEDS.items()],
                         [('s3h', 175700, 175715), ('s4h', 175716, 175731), ('s5e', 175732, 175747), ('s5n', 175748, 175763), ('s3l', 175764, 175779), ('s1h', 175780, 175787), ('s2h', 175788, 175795),
                          ('s6e', 175796, 175811)])
        self.assertEqual({g: d.CAPS[g] for g in d.ROWS}, {'s3h': 20_000, 's4h': 20_000, 's5e': 30_000, 's5n': 30_000, 's3l': 20_000, 's1h': 20_000, 's2h': 20_000, 's6e': 40_000})
        m, s = d.run_specs('main'), d.run_specs('side')
        self.assertEqual((len(m), len(s), len({(x[0], x[1], x[4]) for x in m + s})), (480, 144, 624))
        for ph in ('main', 'side'):
            got = [x for i in range(d.SHARDS[ph]) for x in d.shard_specs(ph, i)]
            self.assertEqual(sorted(got), sorted(d.run_specs(ph)))
        self.assertTrue(all((x[2], x[3]) == d.SD[x[0]] and x[6] == d.CAPS[x[0]] + 15 for x in m + s))
        self.assertTrue(all(d.parse(x[1])[0] == d.ARM for x in s if x[0] == 's6e'))
        for used in (0, 100_000):
            st = d.shard_stops(used)
            self.assertTrue(st['ok'] and st['total_if_all_stop'] <= d.TOTAL_HARD_STOP and min(st['stops']['main'].values()) > 950_000)

    def test_seed_gate(self):
        a, r = d.cand(48500, d.ARM), d.cand(48500, d.REF)
        ok = lambda c, g, x, *e: d.seed_allowed(c, g, x, 'run', list(e))                               # noqa: E731
        self.assertTrue(ok(a, 's3h', 175700, PRE) and ok(r, 's3l', 175779, PRE) and ok(a, 's6e', 175811, PRE) and ok(r, 's2h', 175795, PRE))
        self.assertFalse(ok(a, 's3h', 175700) or ok(r, 's6e', 175811, PRE) or ok(a, 's4h', 175700, PRE) or ok(a, 's3n', 187333, PRE))
        for x in (42152, 43000, 43099, 175452, 175812):
            for g in d.SD:
                self.assertFalse(ok(a, g, x, PRE) or ok(r, g, x, PRE))
        self.assertTrue(d.seed_allowed(d.cand(48600, d.ARM), 's6e', 175452, 'pipeline'))
        self.assertFalse(d.seed_allowed(d.cand(48600, d.REF), 's6e', 175452, 'pipeline') or d.seed_allowed(a, 's6e', 175452, 'pipeline'))
        for c, g, s, _ in d.IDENT.values():
            self.assertTrue(d.seed_allowed(c, g, s, 'identity'))
            self.assertFalse(d.seed_allowed(c, g, s, 'run', [PRE]) or d.seed_allowed(c, g, s + 1, 'identity'))

    def test_models_and_wiring(self):
        for p in d.PARENTS:
            self.assertEqual(d.committed_model_sha(d.cand(p, d.ARM)), d.REFIT_SHA[p])
            self.assertIn('m169_safe_skip_of_', str(d.model_path(d.cand(p, d.ARM))))
            self.assertIn('m165_own_of_', str(d.model_path(d.cand(p, d.REF))))
            self.assertIsNotNone(d.committed_model_sha(d.cand(p, d.REF)))
        with self.assertRaises(ValueError):
            d.parse('m169_ce_of_48600')
        self.assertIs(d.ev.install_window_recorder, d.e69.install_recorders)
        self.assertEqual((d.ev.TASK_ID, d.ev63.TASK_ID), ('M171', 'M171'))
        self.assertIs(d.ev.seed_allowed, d.seed_allowed)
        self.assertEqual(d.ev63.CAPS['s6e'], 40_000)

    def test_step0(self):
        good = {'errors': [], 'seed_scan': {'free': True}, 'models': {'a': 'x'}, 'identity': {k: {'rows_equal': True, 'whole_record_equal': True} for k in d.IDENT},
                'pipeline': {'independent_checked': 11, 'decisions': 10, 'independent_mismatches': 0, 'cap': 40_000, 'replay': {'pass': True}}}
        self.assertTrue(d.step0_pass(good))
        for k, v in (('errors', ['x']), ('seed_scan', {'free': False}), ('models', {'a': None}), ('identity', {}), ('pipeline', {}), ('pipeline', dict(good['pipeline'], cap=30_000)),
                     ('identity', {**good['identity'], 'ident_own': {'rows_equal': False, 'whole_record_equal': True}})):
            self.assertFalse(d.step0_pass(dict(good, **{k: v})), k)

    def test_committed_result_if_there(self):
        f = d.OUT_DIR / 'result.json'
        if f.exists():
            same(self, d.ev.jsonable(d.compute(json.loads((d.OUT_DIR / 'replays.json').read_text()))[0]), json.loads(f.read_text()))


if __name__ == '__main__':
    unittest.main()
