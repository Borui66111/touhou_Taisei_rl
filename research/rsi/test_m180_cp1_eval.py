"""Pure tests for M180's CP1 driver (m180_cp1_eval.py); no simulator."""
import json
import pathlib
import sys
import tempfile
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m180_cp1_eval as d  # noqa: E402


class T(unittest.TestCase):
    def _v(self, arm, ref):
        return {g: {d.ARM: [Fraction(arm)] * 48, d.REF: [Fraction(ref)] * 48} for g in d.ROWS}

    def _c(self, arm, ref):
        z = (0,) * len(d.ROWS)
        return {g: {d.ARM: a, d.REF: r} for g, a, r in zip(d.ROWS, (*arm, *z), (*ref, *z))}

    def test_amendment_b(self):
        """Bars and pairs = the supervisor's amendment B event; five fresh panel rows, S6E for the report only."""
        ev = [json.loads(x) for x in (HERE / 'trajectory' / 'events.jsonl').read_text().splitlines() if x.strip()]
        m = [e for e in ev if e['kind'] == 'experiment_plan' and str(e['intervention']).startswith(d.AMEND_B_MARK)]
        if not m:
            self.skipTest('amendment B not in this ledger')
        m = m[0]['metrics']
        self.assertEqual((d.MIN_D, float(d.MIN_R), 48 * len(d.PRIMARY)), (m['D_bar'], m['R_bar'], m['pairs']))
        self.assertEqual({g: (d.SEEDS[g][0], d.SEEDS[g][-1], len(d.SEEDS[g]), d.CAPS[g]) for g in d.ROWS},
                         {'s3l': (182776, 182791, 16, 20_000), 's4l': (182792, 182807, 16, 20_000), 's5e': (182808, 182823, 16, 30_000), 's5n': (182824, 182839, 16, 30_000),
                          's5h': (182840, 182855, 16, 30_000), 's6e': (182664, 182679, 16, 40_000)})
        self.assertNotIn('s6e', d.PRIMARY)

    def test_rule(self):
        def rule(v, c, gen=True, rep=True):
            return d.base_rule(v, c, gen, rep)
        r = rule(self._v(104, 100), self._c((18,), (0,)))
        self.assertEqual((r['D'], r['R'], r['verdict']), (18, Fraction(104, 100), 'SUPPORTED'))
        self.assertEqual(rule(self._v(104, 100), self._c((17,), (0,)))['verdict'], 'INDETERMINATE')
        self.assertEqual(rule(self._v(103, 100), self._c((40,), (0,)))['verdict'], 'INDETERMINATE')
        self.assertEqual(rule(self._v(120, 100), self._c((3,), (0,)))['verdict'], 'INDETERMINATE')
        self.assertEqual(rule(self._v(120, 100), self._c((2,), (0,)))['verdict'], 'FALSIFIED')
        self.assertEqual(rule(self._v(100, 100), self._c((40,), (0,)))['verdict'], 'INDETERMINATE')                 # R = 1.00 is not < 1.00
        self.assertEqual(rule(self._v(99, 100), self._c((40,), (0,)))['verdict'], 'FALSIFIED')
        for bad in (dict(gen=False), dict(rep=False)):
            self.assertEqual(rule(self._v(104, 100), self._c((18,), (0,)), **bad)['verdict'], 'INDETERMINATE')
        c = self._c((18,), (0,))
        c['s6e'] = {d.ARM: 0, d.REF: 48}
        self.assertEqual(rule(self._v(104, 100), c)['D'], 18)                                                         # the report row never counts

    def test_guards(self):
        r = d.base_rule(self._v(104, 100), self._c((18,), (0,)), True, True)

        def g(a, b, c, clean=(48500, 48600, 48700)):
            return d.with_guard(r, {str(p): {d.ARM: 10 + x, d.REF: 10} for p, x in zip(d.PARENTS, (a, b, c))}, clean)['verdict']
        self.assertEqual((g(20, -3, 1), g(20, -4, 2)), ('SUPPORTED', 'INDETERMINATE'))
        self.assertEqual((g(20, -1, 1, (48600, 48700)), g(20, -1, 2, (48600, 48700))), ('INDETERMINATE', 'SUPPORTED'))
        self.assertEqual(d.with_guard(dict(r, verdict='FALSIFIED'), {str(p): {d.ARM: 1, d.REF: 0} for p in d.PARENTS}, d.PARENTS)['verdict'], 'FALSIFIED')

    def test_numbers(self):
        def eps(c, v):
            return {(g, p, s): {'cleared': c(g, p), 'genuine': True, 'value': v} for g in d.ROWS for p in d.PARENTS for s in d.SEEDS[g]}
        a, b = eps(lambda g, p: g == 's5e' and p != 48500, 110), eps(lambda g, p: g == 's6e', 100)
        x = d.numbers(a, b, d.PARENTS)
        self.assertEqual((x['pairs'], x['D'], x['R'], x['only_arm'], x['only_other']), (240, 32, Fraction(11, 10), 32, 0))
        self.assertEqual((d.numbers(a, b, [48500])['D'], d.numbers(a, b, d.PARENTS, ('s6e',))['D']), (0, -48))
        a.pop(('s5e', 48500, 182808))
        with self.assertRaises(SystemExit):
            d.numbers(a, b, d.PARENTS)

    def test_raw_recount_rule(self):
        """The separate recount decides like the driver (both rules on the same numbers)."""
        import importlib.util
        sp = importlib.util.spec_from_file_location('m180_raw', d.TRAIN_OUT / 'recount' / 'cp1_raw_recount.py')
        raw = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(raw)
        self.assertEqual(raw.ROWS, {g: (d.SEEDS[g][0], d.CAPS[g]) for g in d.ROWS})
        self.assertEqual(tuple(raw.PANEL), d.PRIMARY)
        for D in (2, 3, 17, 18):
            for R in (Fraction(99, 100), Fraction(1), Fraction(103, 100), Fraction(104, 100)):
                for low in (-3, -4):
                    for clean in ((48500, 48600, 48700), (48600,)):
                        diff = {48500: D - low, 48600: low, 48700: 0}
                        base = d.base_rule({g: {d.ARM: [R * 100] * 48, d.REF: [Fraction(100)] * 48} for g in d.ROWS}, self._c((D,), (0,)), True, True)
                        mine = d.with_guard(base, {str(p): {d.ARM: 10 + x, d.REF: 10} for p, x in diff.items()}, clean)['verdict']
                        theirs = raw.verdict(D, R, {str(p): x for p, x in diff.items()}, sum(diff[p] for p in clean), 0)
                        self.assertEqual(mine, theirs.split(' ')[0], (D, R, low, clean))

    def test_specs(self):
        s = d.run_specs('cp2')
        self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s})), (288, 288))
        self.assertTrue(all(d.c74.parse(x[1])[0] == d.ARM for x in s))
        self.assertEqual(sum(d.c74.shard_worst('cp2', i) for i in range(12)), 48 * (2 * 20_015 + 3 * 30_015 + 40_015))
        self.assertTrue(d.c74.shard_stops(5_000_000)['ok'])

    def test_lane_b_records(self):
        for g, task, s in (('s6e', 'M179', 182664), ('s5h', 'M181', 182840)):
            t = task.lower()
            e = {'task': task, 'cand': f'{t}_safe215_of_48600', 'row': g, 'seed': s, 'cap': d.CAPS[g], 'model_sha256': d.SAFE215_SHA[48600], 'swept_inputs': {}}
            self.assertTrue(d.lane_b_ok(e, g, d.REF, 48600, s))
            for k, v in dict(task='M180', seed=s + 1, cap=1, model_sha256='x', swept_inputs=None, cand=f'{t}_late251_of_48600').items():
                self.assertFalse(d.lane_b_ok(dict(e, **{k: v}), g, d.REF, 48600, s), k)
            self.assertTrue(d.lane_b_ok(dict(e, cand=f'{t}_late251_of_48600', model_sha256='x'), g, d.LATE, 48600, s))
            with tempfile.TemporaryDirectory() as tmp:
                f = pathlib.Path(tmp) / f'{t}-cp1-20261221' / 'cp2-s0' / 'cp2' / g / f'{t}_safe215_of_48600' / 'learned' / f'{s}.json'
                f.parent.mkdir(parents=True)
                with self.assertRaises(SystemExit):
                    d.lane_b_file(g, d.REF, 48600, s, tmp)
                f.write_text(json.dumps(e))
                self.assertEqual(d.lane_b_file(g, d.REF, 48600, s, tmp), f)
                self.assertEqual(d.lane_b(g, d.REF, 48600, s, tmp)['row'], g)
                h = f.parents[5] / 'cp2-s1' / f.relative_to(f.parents[5] / 'cp2-s0')
                h.parent.mkdir(parents=True)
                h.write_text('{}')
                with self.assertRaises(SystemExit):
                    d.lane_b_file(g, d.REF, 48600, s, tmp)                                                             # delivered twice

    def test_before_after(self):
        r = d.before_after([{'decisions': 12_000, 'killers': [[5, 'laser'], [10_000, 'laser'], [11_000, 'body']]}, {'decisions': 4_000, 'killers': []}])
        self.assertEqual((r['before']['decisions'], r['before']['hits'], r['from']['decisions'], r['from']['hits']), (14_000, 1, 2_000, 2))
        self.assertAlmostEqual(r['from']['laser_per_1000'], 0.5)

    def test_gate_closed(self):
        ev = [{'kind': 'experiment_plan', 'intervention': 'M180 preregistration', 'event_id': 'a'}]
        b = {'kind': 'experiment_plan', 'intervention': d.AMEND_B_MARK + ' (Cycle 142)', 'event_id': 'z'}
        c = d.cand(48600, d.ARM)
        cp0 = {'kind': 'measurement', 'intervention': 'M180 CP0 (x)', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP0', 'cp0_unambiguous': True}, 'event_id': 'b'}

        def ok(evs, g='s6e', s=182664, mode='run'):
            return d.c74.seed_allowed(c, g, s, mode, evs)
        self.assertFalse(ok(ev) or ok(ev + [b]) or ok(ev + [cp0]))                                                      # CP0 and amendment B, both
        self.assertTrue(ok(ev + [b, cp0]) and ok(ev + [b, cp0], 's3l', 182776) and ok(ev + [b, cp0], 's5h', 182855))
        bad = dict(cp0, status='review_required', metrics={'checkpoint': 'CP0', 'cp0_unambiguous': False})
        self.assertFalse(ok(ev + [b, bad]) or ok(ev + [b, bad, cp0]))                                                   # the first CP0 event decides
        self.assertTrue(ok(ev + [b, bad, {'kind': 'experiment_plan', 'intervention': 'M180 Amendment A (held key)', 'event_id': 'h', 'parent_ids': ['b']}]))
        self.assertFalse(ok(ev + [b, cp0], 's6e', 182648) or ok(ev + [b, cp0], 's5n', 182648) or ok(ev + [b, cp0], 's6e', 43064) or ok(ev + [b, cp0], 's4h', 182632))
        self.assertTrue(ok(ev, 's6e', 175490, 'pipeline'))
        self.assertTrue(d.is_arm(['episode', '--cand', c]))
        self.assertFalse(d.is_arm(['episode', '--cand', d.cand(48600, d.REF)]))


if __name__ == '__main__':
    unittest.main()
