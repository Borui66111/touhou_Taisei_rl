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
        return {g: {d.ARM: a, d.REF: r} for g, a, r in zip(d.ROWS, arm, ref)}

    def test_rows_equal_m179s_preregistration(self):
        ev = [json.loads(x) for x in (HERE / 'trajectory' / 'events.jsonl').read_text().splitlines() if x.strip()]
        m = next(e for e in ev if str(e['intervention']).startswith('M179 preregistration'))['metrics']['cp1']
        self.assertEqual({g: [d.SEEDS[g][0], d.SEEDS[g][-1], d.CAPS[g]] for g in d.ROWS}, m['rows'])
        self.assertEqual((d.MIN_D, float(d.MIN_R), -d.GUARD, 48 * len(d.ROWS)), (m['D'], m['R'], m['lineage_guard'], m['pairs']))

    def test_rule(self):
        r = d.base_rule(self._v(104, 100), self._c((14, 0, 0), (0, 0, 0)), True, True)
        self.assertEqual((r['D'], r['R'], r['verdict']), (14, Fraction(104, 100), 'SUPPORTED'))
        self.assertEqual(d.base_rule(self._v(104, 100), self._c((13, 0, 0), (0, 0, 0)), True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(d.base_rule(self._v(120, 100), self._c((0, 0, 0), (0, 0, 0)), True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(d.base_rule(self._v(100, 100), self._c((40, 0, 0), (0, 0, 0)), True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(d.base_rule(self._v(104, 100), self._c((14, 0, 0), (0, 0, 0)), True, False)['verdict'], 'INDETERMINATE')
        lin = {'48500': {d.ARM: 20, d.REF: 0}, '48600': {d.ARM: 0, d.REF: 3}, '48700': {d.ARM: 0, d.REF: 3}}
        self.assertEqual(d.with_guard(r, lin)['verdict'], 'SUPPORTED')
        lin['48700'][d.REF] = 4
        self.assertEqual(d.with_guard(r, lin)['verdict'], 'INDETERMINATE')

    def test_specs(self):
        s = d.run_specs('cp2')
        self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s})), (144, 144))
        self.assertTrue(all(d.c74.parse(x[1])[0] == d.ARM for x in s))
        d._REF_HERE['on'] = True
        try:
            self.assertEqual(len(d.run_specs('cp2')), 288)
        finally:
            d._REF_HERE['on'] = False
        self.assertEqual(sum(d.c74.shard_worst('cp2', i) for i in range(12)), 48 * (20_015 + 30_015 + 40_015))
        self.assertTrue(d.c74.shard_stops(7_000_000)['ok'])

    def test_ref_records(self):
        e = {'task': 'M179', 'cand': 'm179_safe215_of_48600', 'row': 's6e', 'seed': 182664, 'cap': 40_000, 'model_sha256': d.SAFE215_SHA[48600], 'swept_inputs': {}}
        self.assertTrue(d.ref_ok(e, 's6e', 48600, 182664))
        for k, v in dict(task='M180', seed=182665, cap=30_000, model_sha256='x', swept_inputs=None, cand='m179_late251_of_48600').items():
            self.assertFalse(d.ref_ok(dict(e, **{k: v}), 's6e', 48600, 182664), k)
        with tempfile.TemporaryDirectory() as t:
            f = pathlib.Path(t) / 'm179-cp1-20261221' / 'cp1-s0' / 'cp2' / 's6e' / 'm179_safe215_of_48600' / 'learned' / '182664.json'
            f.parent.mkdir(parents=True)
            with self.assertRaises(SystemExit):
                d.m179_ref_file('s6e', 48600, 182664, t)
            f.write_text('{}')
            self.assertEqual(d.m179_ref_file('s6e', 48600, 182664, t), f)

    def test_before_after(self):
        r = d.before_after([{'decisions': 12_000, 'killers': [[5, 'laser'], [10_000, 'laser'], [11_000, 'body']]}, {'decisions': 4_000, 'killers': []}])
        self.assertEqual((r['before']['decisions'], r['before']['hits'], r['from']['decisions'], r['from']['hits']), (14_000, 1, 2_000, 2))
        self.assertAlmostEqual(r['from']['laser_per_1000'], 0.5)

    def test_gate_closed(self):
        ev = [{'kind': 'experiment_plan', 'intervention': 'M180 preregistration', 'event_id': 'a'}]
        c = d.cand(48600, d.ARM)
        self.assertFalse(d.c74.seed_allowed(c, 's6e', 182664, 'run', ev))
        cp0 = {'kind': 'measurement', 'intervention': 'M180 CP0 (x)', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP0', 'cp0_unambiguous': True}, 'event_id': 'b'}
        self.assertTrue(d.c74.seed_allowed(c, 's6e', 182664, 'run', ev + [cp0]))
        self.assertFalse(d.c74.seed_allowed(c, 's6e', 182664, 'run', ev + [dict(cp0, status='failed')]))
        self.assertFalse(d.c74.seed_allowed(c, 's6e', 182648, 'run', ev + [cp0]))
        self.assertFalse(d.c74.seed_allowed(c, 's6e', 43064, 'run', ev + [cp0]))
        self.assertTrue(d.c74.seed_allowed(c, 's6e', 175490, 'pipeline', ev))
        self.assertTrue(d.is_arm(['episode', '--cand', c]))
        self.assertFalse(d.is_arm(['episode', '--cand', d.cand(48600, d.REF)]))


if __name__ == '__main__':
    unittest.main()
