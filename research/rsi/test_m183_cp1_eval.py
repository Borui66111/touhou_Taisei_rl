"""Pure tests for M183's CP1 driver (m183_cp1_eval.py) and its raw recount; no simulator, no game."""
import contextlib
import io
import json
import pathlib
import runpy
import sys
import tempfile
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m183_cp1_eval as d  # noqa: E402

c74 = d.c74
PRE = {'kind': 'experiment_plan', 'intervention': 'M183 preregistration ...', 'event_id': 'T-1', 'status': 'proposed'}
CP0 = {'kind': 'measurement', 'intervention': 'M183 CP0 ...', 'event_id': 'T-2', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP0', 'cp0_unambiguous': True}}
P = (48500, 48600, 48700)


def setUpModule():
    d.rebind()


def record(g, w, p, s, won, v=5_000, genuine=None):
    return {'cleared': won, 'genuine': won if genuine is None else genuine, 'report': {'alive_frames': v, 'deaths': 0, 'frames': v}, 'value': d.CAPS[g] if won else v, 'cap': d.CAPS[g],
            'seed': s, 'row': g, 'task': 'M183', 'cand': d.cand(p, w), 'model_sha256': 'x', 'swept_inputs': {}, 'decisions': v, 'killers': [[7, 'laser'], [v - 1, 'body']],
            'window_anatomy': [{'allowed': True, 'decision': 7, 'requests': 1, 'saved': True, 'stock': 1}]}


def games(gains):
    """gains[arm][lineage] = number of S3L games won by that arm; everything else is lost at 5,000 frames."""
    return {(g, w, p, s): record(g, w, p, s, g == 's3l' and i < gains.get(w, {}).get(p, 0)) for g in d.ROWS for w in d.WHO for p in P for i, s in enumerate(d.SEEDS[g])}


class Design(unittest.TestCase):
    def test_rows_seeds_caps(self):
        self.assertEqual([(g, d.SD[g], d.SEEDS[g][0], d.SEEDS[g][-1], d.CAPS[g]) for g in d.ROWS],
                         [('s3l', (3, 4), 173888, 173907, 20_000), ('s4l', (4, 4), 173908, 173927, 20_000), ('s5n', (5, 2), 173928, 173947, 30_000),
                          ('s5h', (5, 3), 173948, 173967, 30_000), ('s6e', (6, 1), 173968, 173983, 40_000)])
        self.assertTrue(all(s < lo or s > hi for lo, hi in d.USED for g in d.ROWS for s in d.SEEDS[g]))

    def test_queue(self):
        specs = c74.run_specs()
        self.assertEqual((len(specs), len({(s[0], s[1], s[4]) for s in specs})), (4 * 60 * 3 + 48 * 3,) * 2)
        cut = [c74.shard_specs('cp2', i) for i in range(18)]
        self.assertEqual(sorted(s for x in cut for s in x), sorted(specs))
        for x in cut:
            for i in range(0, len(x), 3):                                       # the three arms of a pair next to each other in one shard
                self.assertEqual(len({(s[0], c74.parse(s[1])[1], s[4]) for s in x[i:i + 3]}), 1)
                self.assertEqual({c74.parse(s[1])[0] for s in x[i:i + 3]}, set(d.WHO))
        first = [c74.parse(u[0][1])[0] for u in d.units()]
        self.assertEqual({w: first.count(w) for w in d.WHO}, {w: 96 for w in d.WHO})

    def test_stops(self):
        s = c74.shard_stops(3_900_000)
        self.assertTrue(s['ok'] and s['total_if_all_stop'] <= 20_000_000)
        self.assertEqual(s['replay_reserve'], 200_120)

    def test_gates(self):
        c = d.cand(48600, d.LAST)
        ok = [PRE, CP0]
        self.assertTrue(d.seed_allowed(c, 's3l', 173888, 'run', ok))
        for ev in ([PRE], [CP0], [PRE, dict(CP0, status='failed')], [PRE, dict(CP0, metrics={'checkpoint': 'CP0', 'cp0_unambiguous': False}), CP0]):
            self.assertFalse(d.seed_allowed(c, 's3l', 173888, 'run', ev))
        for g, s in (('s3l', 173908), ('s5e', 173888), ('s6e', 173967), ('s3l', 43010), ('s3l', 42152)):
            self.assertFalse(d.seed_allowed(c, g, s, 'run', ok))
        self.assertTrue(d.seed_allowed(d.cand(48600, d.AVG), 's5n', 190600, 'pipeline'))
        self.assertFalse(d.seed_allowed(d.cand(48600, d.LAST), 's5n', 190600, 'pipeline'))

    def test_clean_lineages(self):
        self.assertEqual(d.clean_lineages({'lineages_without_held_key_label': [48600, 48700]}), [48600, 48700])
        for bad in ([], [1]):
            with self.assertRaises(SystemExit):
                d.clean_lineages({'lineages_without_held_key_label': bad})


class Rule(unittest.TestCase):
    def v(self, arm, dd, r=Fraction(104, 100), lin=(6, 6, 6), clean=1, gen=True, rep=True):
        return d.rule({'D': dd, 'R': r, 'D_by_lineage': dict(zip(map(str, P), lin))}, arm, clean, gen, rep)['verdict']

    def test_bars(self):
        for arm, bar in ((d.LAST, 18), (d.AVG, 22)):
            self.assertEqual(self.v(arm, bar), 'SUPPORTED')
            self.assertEqual(self.v(arm, bar - 1), 'INDETERMINATE')
            for kw in ({'r': Fraction(1039, 1000)}, {'lin': (30, 6, -4)}, {'clean': 0}, {'gen': False}, {'rep': False}):
                self.assertEqual(self.v(arm, bar + 5, **kw), 'INDETERMINATE', kw)
            self.assertEqual(self.v(arm, bar, lin=(30, 6, -3)), 'SUPPORTED')
            self.assertEqual([self.v(arm, 2), self.v(arm, 3), self.v(arm, 40, r=Fraction(999, 1000))], ['FALSIFIED', 'INDETERMINATE', 'FALSIFIED'])

    def test_contrast(self):
        e = games({d.LAST: {48500: 8, 48600: 6, 48700: 5}, d.REF: {48500: 1}})
        m = d.contrast(e, d.LAST, d.REF)
        self.assertEqual((m['pairs'], m['D'], m['D_by_lineage'], m['only_first'], m['only_second']), (240, 18, {'48500': 7, '48600': 6, '48700': 5}, 18, 0))
        a, b = Fraction(19 * 20_000 + 41 * 5_000, 60), Fraction(20_000 + 59 * 5_000, 60)
        self.assertEqual(m['R'], (a / b + 3) / 4)
        self.assertEqual(d.contrast(e, d.LAST, d.REF, (48600, 48700))['D'], 11)

    def test_before_after(self):
        r = d.before_after([record('s5n', d.REF, 48600, 1, False, v=12_000)])
        self.assertEqual((r['before']['decisions'], r['from']['decisions'], r['before']['by_killer'], r['from']['by_killer']), (10_000, 2_000, {'laser': 1}, {'body': 1}))


class Recount(unittest.TestCase):
    def run_both(self, gains, held=None):
        """The driver's compute and the raw recount on the same written files."""
        eps = games(gains)
        with tempfile.TemporaryDirectory() as t:
            t = pathlib.Path(t)
            for (g, w, p, s), e in eps.items():
                f = t / 'cp1' / 'cp2' / g / d.cand(p, w) / 'learned' / f'{s}.json'
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(e))
            (t / 'train').mkdir()
            (t / 'train' / 'train.json').write_text(json.dumps({'per_lineage': {str(p): {'held_key': {'held_key_labels': (held or {}).get(p, 0)}} for p in P}}))
            keep = d.c74.committed_model_sha, d.c74.side_table
            d.c74.committed_model_sha, d.c74.side_table = (lambda c: 'x'), (lambda eps: {'games': len(eps)})
            try:
                r, _ = d.compute({a: {g: {'pass': True} for g in d.lowest_clears(eps, a)} for a in (d.LAST, d.AVG)}, t / 'cp1', clean=[48600, 48700])
            finally:
                d.c74.committed_model_sha, d.c74.side_table = keep
            base = HERE / 'm183_base.json'
            if not base.exists():
                return r, None
            out, argv = io.StringIO(), sys.argv
            sys.argv = ['x', str(t)]
            try:
                with contextlib.redirect_stdout(out):
                    runpy.run_path(str(HERE / 'evidence' / 'm183_long_round_20261222' / 'recount' / 'cp1_raw_recount.py'), run_name='__main__')
            finally:
                sys.argv = argv
            return r, out.getvalue()

    def test_verdicts(self):
        r, text = self.run_both({d.LAST: {48500: 8, 48600: 6, 48700: 5}, d.AVG: {48500: 8, 48600: 7, 48700: 6}})
        self.assertEqual((r['primary']['verdict'], r['primary']['D'], r['secondary']['verdict'], r['secondary']['D'], r['avg_v_last']['D']), ('SUPPORTED', 19, 'INDETERMINATE', 21, 2))
        if text is not None:
            self.assertIn('"verdict_by_numbers": "SUPPORTED (if the replays pass)"', text.splitlines()[0])
            self.assertIn('"verdict_by_numbers": "INDETERMINATE"', text.splitlines()[1])
            self.assertIn(f'"R": "{r["primary"]["R"]}"', text.splitlines()[0])
        r, _ = self.run_both({d.REF: {48500: 3}, d.LAST: {48500: 3}})
        self.assertEqual((r['primary']['verdict'], r['secondary']['verdict']), ('FALSIFIED', 'FALSIFIED'))


if __name__ == '__main__':
    unittest.main()
