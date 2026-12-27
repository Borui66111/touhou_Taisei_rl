"""Pure tests for M181 (m181_fresh_panel.py); no simulator, no game."""
import contextlib
import io
import json
import pathlib
import runpy
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy missing")
from fractions import Fraction  # noqa: E402
import m181_fresh_panel as d  # noqa: E402

c74 = d.c74
PRE = {'kind': 'experiment_plan', 'intervention': 'M181 preregistration ...', 'event_id': 'T-1', 'status': 'proposed'}


def setUpModule():
    d.rebind()


def record(g, w, p, s, won, v=5_000, genuine=None):
    return {'cleared': won, 'genuine': won if genuine is None else genuine, 'report': {'alive_frames': v, 'deaths': 0, 'frames': v}, 'value': d.CAPS[g] if won else v, 'cap': d.CAPS[g],
            'seed': s, 'row': g, 'task': 'M181', 'cand': d.cand(p, w), 'model_sha256': 'x', 'swept_inputs': {}, 'decisions': v, 'killers': [], 'window_anatomy': []}


def write(root, gains):
    """gains[arm][lineage] = number of S3L games won by that arm; everything else is lost at 5,000 frames."""
    for g in d.ROWS:
        for w in d.PLAYED[g]:
            for p in d.PARENTS:
                q = pathlib.Path(root) / 'cp2' / g / d.cand(p, w) / 'learned'
                q.mkdir(parents=True)
                for i, s in enumerate(d.SEEDS[g]):
                    (q / f'{s}.json').write_text(json.dumps(record(g, w, p, s, g == 's3l' and i < gains.get(w, {}).get(p, 0))))


class Design(unittest.TestCase):
    def test_rows_seeds_caps(self):
        self.assertEqual([(g, d.SD[g], d.SEEDS[g][0], d.SEEDS[g][-1], d.CAPS[g]) for g in d.ROWS],
                         [('s3l', (3, 4), 182776, 182791, 20_000), ('s4l', (4, 4), 182792, 182807, 20_000), ('s5e', (5, 1), 182808, 182823, 30_000),
                          ('s5n', (5, 2), 182824, 182839, 30_000), ('s5h', (5, 3), 182840, 182855, 30_000), ('s6e', (6, 1), 182664, 182679, 40_000)])
        self.assertEqual(d.PLAYED['s6e'], (d.S251,))
        self.assertTrue(all(s < lo or s > hi for lo, hi in d.USED for g in d.PANEL for s in d.SEEDS[g]))

    def test_queue(self):
        specs = c74.run_specs()
        self.assertEqual((len(specs), len({(s[0], s[1], s[4]) for s in specs})), (5 * 48 * 3 + 48, 5 * 48 * 3 + 48))
        cut = [c74.shard_specs('cp2', i) for i in range(18)]
        self.assertEqual(sorted(s for x in cut for s in x), sorted(specs))
        for x in cut:                                                           # the three arms of a pair stay in one shard, next to each other
            by = {}
            for i, s in enumerate(x):
                by.setdefault((s[0], c74.parse(s[1])[1], s[4]), []).append((i, c74.parse(s[1])[0]))
            for (g, _, _), v in by.items():
                self.assertEqual(sorted(w for _, w in v), sorted(d.PLAYED[g]))
                self.assertEqual(v[-1][0] - v[0][0], len(v) - 1)
        first = [u[0][1].split('_')[1] for u in d.units() if len(u) == 3]
        self.assertTrue(all(70 <= first.count(w) <= 90 for w in d.WHO), {w: first.count(w) for w in d.WHO})

    def test_stops(self):
        s = c74.shard_stops(150_000)
        self.assertTrue(s['ok'])
        self.assertLessEqual(s['total_if_all_stop'], 17_000_000)
        self.assertEqual(s['replay_reserve'], 260_150)
        self.assertTrue(all(s['stops'][i] <= c74.shard_worst('cp2', i) for i in range(18)))


class Rule(unittest.TestCase):
    def v(self, arm, dd, r=Fraction(104, 100), lin=(6, 6, 6), clean=1, gen=True, rep=True):
        return d.rule({'D': dd, 'R': r, 'D_by_lineage': dict(zip(('48500', '48600', '48700'), lin))}, arm, clean, gen, rep)['verdict']

    def test_primary(self):
        a = d.LATE
        self.assertEqual(self.v(a, 18), 'SUPPORTED')
        self.assertEqual(self.v(a, 17), 'INDETERMINATE')
        self.assertEqual(self.v(a, 18, Fraction(1039, 1000)), 'INDETERMINATE')
        self.assertEqual(self.v(a, 2), 'FALSIFIED')
        self.assertEqual(self.v(a, 3), 'INDETERMINATE')
        self.assertEqual(self.v(a, 40, Fraction(999, 1000)), 'FALSIFIED')
        self.assertEqual(self.v(a, 40, Fraction(1)), 'INDETERMINATE')               # R < 1.00, not <=
        self.assertEqual(self.v(a, 18, lin=(24, -3, -3)), 'SUPPORTED')
        self.assertEqual(self.v(a, 18, lin=(24, -4, -2)), 'INDETERMINATE')
        self.assertEqual(self.v(a, 18, clean=0), 'INDETERMINATE')
        self.assertEqual(self.v(a, 18, gen=False), 'INDETERMINATE')
        self.assertEqual(self.v(a, 18, rep=False), 'INDETERMINATE')

    def test_secondary(self):
        a = d.S251
        self.assertEqual(self.v(a, 22, clean=0), 'SUPPORTED')                       # no held-key condition
        self.assertEqual(self.v(a, 21), 'INDETERMINATE')
        self.assertEqual(self.v(a, 2), 'FALSIFIED')

    def test_base(self):
        self.assertEqual([d.base_for_m182(*x) for x in (('SUPPORTED', 'SUPPORTED'), ('INDETERMINATE', 'SUPPORTED'), ('FALSIFIED', 'INDETERMINATE'))], [d.LATE, d.S251, d.REF])


class Numbers(unittest.TestCase):
    def test_contrast(self):
        eps = {(g, w, p, s): record(g, w, p, s, w == d.LATE and g == 's5h' and p == 48700) for g in d.PANEL for w in d.WHO for p in d.PARENTS for s in d.SEEDS[g]}
        m = d.contrast(eps, d.LATE, d.REF)
        self.assertEqual((m['pairs'], m['D'], m['only_first'], m['only_second'], m['D_by_lineage']), (240, 16, 16, 0, {'48500': 0, '48600': 0, '48700': 16}))
        self.assertEqual(m['R'], (4 + Fraction(32 * 5_000 + 16 * 30_000, 48 * 5_000)) / 5)
        self.assertEqual(d.contrast(eps, d.LATE, d.REF, d.CLEAN)['pairs'], 160)

    def test_before_after_and_stock(self):
        x = d.before_after([{'decisions': 12_000, 'killers': [[9_999, 'laser'], [10_000, 'body'], [11_000, 'laser']]}, {'decisions': 500, 'killers': []}])
        self.assertEqual((x['before']['decisions'], x['before']['hits'], x['from']['decisions'], x['from']['hits'], x['from']['laser_per_1000']), (10_500, 1, 2_000, 2, 0.5))
        self.assertEqual(d.stock_at_hits([{'window_anatomy': [{'stock': 0, 'saved': False}, {'stock': 2, 'saved': True}, {'stock': 2, 'saved': False}]}]), {'0': [1, 0], '2': [2, 1]})

    def test_whole_path_and_raw_recount_agree(self):
        keep, side = (c74.committed_model_sha, c74.side_table, c74.e69.rate, c74.e69.hit_ratio, c74.e69.resampled_ratio), lambda *a: {}
        for gains, want in (({d.LATE: {48500: 16, 48600: 1, 48700: 1}, d.S251: {48500: 8, 48600: 7, 48700: 7}}, ('SUPPORTED', 'SUPPORTED')),
                            ({d.LATE: {48500: 16, 48600: 2}, d.REF: {48700: 2}, d.S251: {48500: 16, 48600: 7}}, ('INDETERMINATE', 'INDETERMINATE')),
                            ({d.LATE: {48500: 2}, d.S251: {48600: 2}}, ('FALSIFIED', 'FALSIFIED'))):
            with tempfile.TemporaryDirectory() as t:
                write(pathlib.Path(t) / 'games', gains)
                c74.committed_model_sha = lambda c: 'x'
                c74.side_table, c74.e69.rate, c74.e69.hit_ratio, c74.e69.resampled_ratio = side, side, side, side
                try:
                    eps = d.load(pathlib.Path(t) / 'games')
                    reps = {a: {g: {'pass': True} for g in d.lowest_clears(eps, a)} for a in (d.LATE, d.S251)}
                    r, _ = d.compute(reps, pathlib.Path(t) / 'games')
                    self.assertEqual(d.compute(None, pathlib.Path(t) / 'games')[0]['primary']['conditions']['lowest_clear_replays'], False)
                finally:
                    c74.committed_model_sha, c74.side_table, c74.e69.rate, c74.e69.hit_ratio, c74.e69.resampled_ratio = keep
                argv, buf = sys.argv, io.StringIO()
                sys.argv = ['raw_recount.py', t]
                try:
                    with contextlib.redirect_stdout(buf):
                        x = runpy.run_path(str(d.BASE_DIR / 'recount' / 'raw_recount.py'))
                finally:
                    sys.argv = argv
            self.assertEqual((r['primary']['verdict'], r['secondary']['verdict']), want)
            self.assertEqual(tuple(x['verdicts'][k].split(' ')[0] for k in ('primary', 'secondary')), want)
            self.assertEqual((r['primary']['D'], r['secondary']['D']), (x['versus'](d.LATE, d.REF)[0], x['versus'](d.S251, d.REF)[0]))
            self.assertEqual(r['primary']['R'], x['versus'](d.LATE, d.REF)[1])
            self.assertEqual(r['report_row_s6e'][d.REF]['games'], 48)                 # M179's committed games


class Gates(unittest.TestCase):
    def test_wiring(self):
        self.assertEqual((c74.ev63.TASK_ID, c74.ev63.REF, c74.ev63.ME), ('M181', 'safe215', d.ME))
        self.assertEqual(c74.parse(d.cand(48700, d.S251)), (d.S251, 48700))

    def test_models(self):
        for p in d.PARENTS:
            for w in d.WHO:
                self.assertEqual(c74.committed_model_sha(d.cand(p, w)), d.MODELS[w][0][p])
        self.assertEqual(len({h for x in d.MODELS.values() for h in x[0].values()}), 9)

    def test_seed_allowed(self):
        ok = c74.seed_allowed
        self.assertTrue(ok(d.cand(48600, d.S251), 's5n', 187600, 'pipeline'))
        self.assertFalse(ok(d.cand(48600, d.LATE), 's5n', 187600, 'pipeline'))
        self.assertTrue(ok('m169_safe215_of_48600', 's3h', 175374, 'identity'))
        self.assertFalse(ok(d.cand(48600, d.LATE), 's3l', 182776, 'run', events=[]))
        self.assertTrue(ok(d.cand(48600, d.LATE), 's3l', 182776, 'run', events=[PRE]))
        self.assertTrue(ok(d.cand(48600, d.S251), 's6e', 182664, 'run', events=[PRE]))
        self.assertFalse(ok(d.cand(48600, d.LATE), 's6e', 182664, 'run', events=[PRE]))
        self.assertFalse(ok(d.cand(48600, d.LATE), 's3l', 182792, 'run', events=[PRE]))
        self.assertFalse(ok(d.cand(48600, d.LATE), 's3l', 43080, 'run', events=[PRE]))


if __name__ == '__main__':
    unittest.main()
