"""Pure tests for M179's CP1 driver (m179_cp1_eval.py); no simulator, no game."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy missing")
from fractions import Fraction  # noqa: E402
import m179_cp1_eval as d  # noqa: E402

c74 = d.c74


def setUpModule():
    d.rebind()                                                                  # CI discovers all test_m179_* files in one process


PRE = {'kind': 'experiment_plan', 'intervention': 'M179 preregistration ...', 'event_id': 'T-1', 'status': 'running'}
CP0 = {'kind': 'measurement', 'intervention': 'M179 CP0 ...', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP0', 'cp0_unambiguous': True}}


def verdict(dc, ratio, lin=(0, 1, 0), genuine=True, replays=True):
    v = {g: {d.REF: [100] * 48, d.ARM: [100 * ratio] * 48} for g in d.PRIMARY}
    c = {g: {d.REF: 10, d.ARM: 10 + (dc if g == 's4h' else 0)} for g in d.PRIMARY}
    by = {str(p): {d.REF: 10, d.ARM: 10 + x} for p, x in zip(d.PARENTS, lin)}
    return d.with_guard(d.base_rule(v, c, genuine, replays), by)['verdict']


class Design(unittest.TestCase):
    def test_rows_seeds_caps(self):
        self.assertEqual([(g, d.SD[g], d.SEEDS[g][0], d.SEEDS[g][-1], d.CAPS[g]) for g in d.PRIMARY],
                         [('s4h', (4, 3), 182632, 182647, 20_000), ('s5n', (5, 2), 182648, 182663, 30_000), ('s6e', (6, 1), 182664, 182679, 40_000)])
        self.assertEqual(len(c74.run_specs()), 288)
        self.assertTrue(all(s < lo or s > hi for lo, hi in d.USED for g in d.PRIMARY for s in d.SEEDS[g]))

    def test_criteria(self):
        r = Fraction(104, 100)
        self.assertEqual(verdict(14, r), 'SUPPORTED')
        self.assertEqual(verdict(13, r), 'INDETERMINATE')
        self.assertEqual(verdict(14, Fraction(1039, 1000)), 'INDETERMINATE')
        self.assertEqual(verdict(0, r), 'FALSIFIED')
        self.assertEqual(verdict(1, r), 'INDETERMINATE')
        self.assertEqual(verdict(30, Fraction(1)), 'FALSIFIED')
        self.assertEqual(verdict(14, r, lin=(10, 7, -3)), 'SUPPORTED')
        self.assertEqual(verdict(14, r, lin=(10, 8, -4)), 'INDETERMINATE')
        self.assertEqual(verdict(14, r, genuine=False), 'INDETERMINATE')
        self.assertEqual(verdict(14, r, replays=False), 'INDETERMINATE')
        self.assertEqual(verdict(-5, r, lin=(-5, 0, 0)), 'FALSIFIED')

    def test_added_condition(self):
        r = Fraction(104, 100)
        self.assertEqual(verdict(16, r, lin=(16, 2, -2)), 'INDETERMINATE')         # D = 0 over 48600 + 48700
        self.assertEqual(verdict(15, r, lin=(16, 1, -2)), 'INDETERMINATE')
        self.assertEqual(verdict(16, r, lin=(15, 2, -1)), 'SUPPORTED')
        self.assertEqual(verdict(0, r, lin=(-3, 2, 1)), 'FALSIFIED')               # the added condition never rescues
        self.assertEqual(d.CLEAN, (48600, 48700))
        self.assertTrue(d.clean_ok({'amendment_a': {'lineages_without_held_key_label': [48600, 48700]}}))
        self.assertFalse(d.clean_ok({'amendment_a': {'lineages_without_held_key_label': [48500, 48600, 48700]}}))
        self.assertFalse(d.clean_ok({'amendment_a': {'lineages_without_held_key_label': [48700]}}))
        self.assertFalse(d.clean_ok({}))

    def test_numbers(self):
        def e(won, v):
            return {'cleared': won, 'genuine': won, 'value': v, 'decisions': 100, 'killers': []}
        eps = {(g, w, p, s): e(w == d.ARM and p != 48500, 100) for g in d.ROWS for w in d.WHO for p in d.PARENTS for s in d.SEEDS[g]}
        keep, c74.side_table = c74.side_table, lambda x: len(x)
        try:
            a, b = d.numbers(eps, d.PARENTS), d.numbers({k: x for k, x in eps.items() if k[2] in d.CLEAN}, d.CLEAN)
        finally:
            c74.side_table = keep
        self.assertEqual((a['pairs'], a['D'], b['pairs'], b['D'], b['only_late'], b['only_ref'], b['table'][d.ARM]), (144, 96, 96, 96, 96, 0, 96))
        self.assertEqual(a['R'], 1)

    def test_raw_recount_has_the_same_rule(self):
        import contextlib
        import io
        import runpy
        import tempfile
        f = d.TRAIN_OUT / 'recount' / 'cp1_raw_recount.py'
        for gains, want in (({48500: 16, 48600: 0, 48700: 0}, 'INDETERMINATE'), ({48500: 8, 48600: 4, 48700: 4}, 'SUPPORTED'), ({48500: 0, 48600: 0, 48700: 0}, 'FALSIFIED')):
            with tempfile.TemporaryDirectory() as t:
                for g in d.ROWS:
                    for w in d.WHO:
                        for p in d.PARENTS:
                            q = pathlib.Path(t) / 'cp1' / 'cp2' / g / d.cand(p, w) / 'learned'
                            q.mkdir(parents=True)
                            for i, s in enumerate(d.SEEDS[g]):
                                won = w == d.ARM and g == 's4h' and i < gains[p]
                                v = d.CAPS[g] if won else 5_000
                                (q / f'{s}.json').write_text(json.dumps({'cleared': won, 'genuine': won, 'report': {'alive_frames': v}, 'value': v, 'cap': d.CAPS[g], 'seed': s, 'row': g,
                                                                        'task': 'M179', 'decisions': v, 'killers': []}))
                argv, buf = sys.argv, io.StringIO()
                sys.argv = [str(f), t]
                try:
                    with contextlib.redirect_stdout(buf):
                        x = runpy.run_path(str(f))
                finally:
                    sys.argv = argv
                self.assertTrue(x['verdict'].startswith(want), (gains, x['verdict']))
                self.assertEqual(x['clean_d'], gains[48600] + gains[48700])
                self.assertIn('without 48500', buf.getvalue())

    def test_before_after(self):
        x = d.before_after([{'decisions': 12_000, 'killers': [[9_999, 'laser'], [10_000, 'body']]}, {'decisions': 500, 'killers': []}])
        self.assertEqual((x['before']['decisions'], x['before']['hits'], x['from']['decisions'], x['from']['hits']), (10_500, 1, 2_000, 1))
        self.assertEqual(x['from']['by_killer'], {'body': 1})

    def test_stops(self):
        s = c74.shard_stops(3_500_000)
        self.assertTrue(s['ok'])
        self.assertLessEqual(s['total_if_all_stop'], 18_000_000)
        self.assertTrue(all(s['stops'][i] == c74.shard_worst('cp2', i) for i in range(12)))


class SeedScan(unittest.TestCase):
    def test_only_the_shared_plan_is_left_out(self):
        plan = {'event_id': 'T-20261128-599', 'kind': 'experiment_plan', 'intervention': 'M180 preregistration (lane A ...'}
        self.assertTrue(d.shared_plan(plan))
        for change in ({'event_id': 'T-20261128-604'}, {'kind': 'measurement'}, {'intervention': 'M180 CP1'}):
            self.assertFalse(d.shared_plan(dict(plan, **change)))
        seen, keep, evs = [], (d.fec.seed_scan, d.ev._events), [plan, dict(plan, event_id='T-9'), {'event_id': 'T-8', 'kind': 'measurement', 'intervention': 'x'}]
        d.fec.seed_scan, d.ev._events = (lambda block, lane, used, task, events: seen.append([e['event_id'] for e in events]) or {'free': True}), lambda: evs
        try:
            r = c74.seed_scan()
        finally:
            d.fec.seed_scan, d.ev._events = keep
        self.assertEqual((seen, r['plan_events_left_out'], r['free']), ([['T-9', 'T-8']] * 2, ['T-20261128-599'], True))


class Wiring(unittest.TestCase):
    def test_names(self):
        self.assertEqual((c74.ev63.TASK_ID, c74.ev63.ARM, c74.ev63.REF, c74.ev63.ME), ('M179', 'late251', 'safe215', d.ME))
        self.assertEqual(c74.parse(d.cand(48700, d.ARM)), (d.ARM, 48700))
        self.assertEqual(c74.JOBS['cp2'], 'm179-cp1-20261221')

    def test_models(self):
        for p in d.PARENTS:
            self.assertEqual(c74.committed_model_sha(d.cand(p, d.REF)), d.SAFE215_SHA[p])
            if not d.training_passed():
                self.assertIsNone(c74.committed_model_sha(d.cand(p, d.ARM)))      # no LATE game before checkpoint 0

    def test_seed_allowed(self):
        a = d.cand(48600, d.ARM)
        self.assertTrue(c74.seed_allowed(a, 's6e', 187580, 'pipeline'))
        self.assertFalse(c74.seed_allowed(d.cand(48600, d.REF), 's6e', 187580, 'pipeline'))
        self.assertTrue(c74.seed_allowed('m169_safe215_of_48600', 's3h', 175374, 'identity'))
        self.assertFalse(c74.seed_allowed(a, 's4h', 182632, 'run', events=[PRE]))
        self.assertTrue(c74.seed_allowed(a, 's4h', 182632, 'run', events=[PRE, CP0]))
        self.assertFalse(c74.seed_allowed(a, 's4h', 182632, 'run', events=[PRE, dict(CP0, status='failed')]))
        bad, am = dict(CP0, status='review_required', event_id='T-2', metrics={'checkpoint': 'CP0', 'cp0_unambiguous': False}), \
            {'kind': 'experiment_plan', 'intervention': 'M179 Amendment A ...', 'event_id': 'T-3', 'parent_ids': ['T-2'], 'status': 'running'}
        self.assertFalse(c74.seed_allowed(a, 's4h', 182632, 'run', events=[PRE, bad]))
        self.assertTrue(c74.seed_allowed(a, 's4h', 182632, 'run', events=[PRE, bad, am]))
        self.assertFalse(c74.seed_allowed(a, 's4h', 182632, 'run', events=[PRE, am, bad]))                                  # an amendment before the checkpoint
        self.assertFalse(c74.seed_allowed(a, 's4h', 182632, 'run', events=[PRE, bad, dict(am, parent_ids=['T-1'])]))        # it does not name the checkpoint
        self.assertFalse(c74.seed_allowed(a, 's4h', 182632, 'run', events=[PRE, bad, dict(am, kind='measurement')]))
        self.assertFalse(c74.seed_allowed(a, 's4h', 182632, 'run', events=[PRE, bad, dict(am, intervention='M180 Amendment A')]))
        self.assertFalse(c74.seed_allowed(a, 's4h', 43010, 'run', events=[PRE, CP0]))
        self.assertFalse(c74.seed_allowed(a, 's4h', 182680, 'run', events=[PRE, CP0]))


if __name__ == '__main__':
    unittest.main()
