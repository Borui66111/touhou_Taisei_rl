"""Pure tests for M182 (m182_late_refit.py, m182_cp1_eval.py, raw recount); no simulator, no game."""
import contextlib
import io
import json
import pathlib
import runpy
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numpy missing")
from fractions import Fraction  # noqa: E402
import m182_late_refit as d  # noqa: E402
import m182_cp1_eval as c  # noqa: E402

RECOUNT = d.OUT_DIR / 'recount' / 'raw_recount.py'
PRE = {'kind': 'experiment_plan', 'intervention': 'M182 preregistration ...', 'event_id': 'T-1', 'metrics': {'base': 'safe251'}}
G0 = {'kind': 'measurement', 'intervention': 'M182 G0 ...', 'status': 'succeeded', 'metrics': {'verdict': 'PASS'}}
G1 = {'kind': 'measurement', 'intervention': 'M182 G1 ...', 'status': 'succeeded', 'metrics': {'verdict': 'PASS'}}


def recount(*argv):
    keep, buf = sys.argv, io.StringIO()
    sys.argv = [str(RECOUNT), *map(str, argv)]
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(str(RECOUNT), run_name='__main__')
    finally:
        sys.argv = keep
    return json.loads(buf.getvalue())


def synthetic(rng, n, killers):
    M = rng.random((n, 18)) < .8
    mv = rng.integers(0, 18, n)
    M[np.arange(n), mv] = True
    f = lambda: np.where(rng.random((n, 18)) < .5, 0, rng.integers(1, 60, (n, 18))).astype(np.uint8)      # noqa: E731
    al = rng.random(n) < .97
    return {'alive': al, 'inv': np.zeros(n, bool), 'move': mv.astype(np.uint8), 'skill': np.zeros(n, np.uint8), 'old': f(), 'new': f(), 'mask': np.packbits(M, axis=1)}, M


class Design(unittest.TestCase):
    def test_seeds_and_split(self):
        for p, lo in ((48500, 187610), (48600, 187640), (48700, 187670)):
            x = d.seeds_of(p)
            self.assertEqual([s for _, s, _ in x], list(range(lo, lo + 30)))
            self.assertEqual([sum(g == r for g, _, _ in x) for r in ('s5e', 's5n', 's5h', 's6e', 's6n')], [5, 8, 5, 8, 4])
            self.assertEqual([i for i, y in enumerate(x) if y[2]], [3, 8, 12, 16, 21, 25, 29])
        self.assertEqual(sum(s[-1] for s in d.run_specs(48500)), 18 * 30_015 + 12 * 40_015)
        self.assertTrue(all(s < lo or s > hi for lo, hi in d.USED for p in d.PARENTS for _, s, _ in d.seeds_of(p)))

    def test_gates(self):
        self.assertTrue(d.gate_open([PRE, G0], d.G0_MARK))
        self.assertFalse(d.gate_open([PRE, dict(G0, status='failed'), G0], d.G0_MARK))                   # only the first event of a gate counts
        self.assertFalse(d.gate_open([PRE, dict(G0, metrics={'verdict': 'FALSIFIED'})], d.G0_MARK))
        with mock.patch.object(d, 'base_who', lambda *a: 'safe251'):
            self.assertTrue(d.seed_allowed('m182_base_of_48600', 's5e', 187640, 'run', [PRE]))
            self.assertFalse(d.seed_allowed('m182_base_of_48600', 's5e', 187610, 'run', [PRE]))
            self.assertFalse(d.seed_allowed('m182_base_of_48600', 's5e', 187640, 'run', []))
            self.assertFalse(d.seed_allowed('m182_base_of_48600', 's5e', 187640, 'run', [dict(PRE, metrics={'base': 'late251'})]))
            self.assertTrue(d.seed_allowed('m182_base_of_48600', 's5n', 187700, 'pipeline', []))
        self.assertFalse(c.seed_allowed('m182_move_of_48600', 's5n', 182696, 'run', [PRE, G0]))
        self.assertTrue(c.seed_allowed('m182_move_of_48600', 's5n', 182696, 'run', [PRE, G0, G1]))
        self.assertFalse(c.seed_allowed('m182_move_of_48600', 's5n', 182680, 'run', [PRE, G0, G1]))
        self.assertFalse(c.seed_allowed('m182_move_of_48600', 's5n', 43085, 'run', [PRE, G0, G1]))

    def test_base(self):
        with tempfile.TemporaryDirectory() as t:
            f = pathlib.Path(t) / 'r.json'
            self.assertIsNone(d.base_who(f))
            f.write_text('{"base_for_m182": "late251"}')
            self.assertEqual(d.base_who(f), 'late251')


class Measures(unittest.TestCase):
    def test_free_and_ignored(self):
        f, m = np.zeros((3, 18), int), np.ones((3, 18), bool)
        f[0, 4], f[1, 4], f[2] = 30, 31, 5
        S = d.free_moves(f, m)
        self.assertEqual([S[0, 4], S[1, 4], S[2].any()], [False, True, False])
        self.assertEqual(d.ignored(S, [4, 4, 4], [True] * 3).tolist(), [True, False, False])
        self.assertEqual(d.counting(S, m, np.ones(3, bool)).tolist(), [True, False, False])

    def test_window_and_blocks(self):
        z, M = synthetic(np.random.default_rng(0), 12_000, [])
        z['alive'][:] = True
        z['alive'][11_010:11_050] = False
        z['new'][:] = z['old'][:] = 0
        mv = z['move'].astype(int)
        z['new'][11_000 - 29, mv[11_000 - 29]] = 7                                  # first decision of the hit's window
        z['new'][11_500 - 30, mv[11_500 - 30]] = 7                                  # one too early
        z['new'][11_009 - 4, mv[11_009 - 4]] = 7                                    # the last 30 ALIVE decisions reach over the 40 dead ones
        g = d.game_g0(z, [[11_000, 'laser'], [11_065, 'body'], [11_500, 'body'], [50, 'laser']])
        self.assertEqual([h[2:] for h in g['hits']], [[1, 0, 30], [1, 0, 30], [0, 0, 30], [0, 0, 30]])
        self.assertEqual(d.far_blocks(np.ones(200, bool), [100], 0, 200), [0, 30, 101, 131, 161])
        with self.assertRaises(RuntimeError):
            d.game_g0(z, [[11_020, 'laser']])

    def test_g0_rule(self):
        def games(h, u, blocks):                                                    # one game per row: h hits, u of them unsafe, (blocks, unsafe blocks)
            return [(g, {'hits': [[10_000, 'laser', int(i < u[g]), 0, 30] for i in range(h[g])],
                         'base': {'from': {'blocks': blocks[g][0], 'new': blocks[g][1], 'n_new': blocks[g][1]}}}) for g in h]
        v = lambda *a: d.g0_rule(games(*a))['verdict']                              # noqa: E731
        one = lambda u, b: v({'s5n': 100}, {'s5n': u}, {'s5n': (100, b)})           # noqa: E731
        self.assertEqual([one(40, 0), one(39, 0), one(64, 40), one(63, 40), one(100, 100)], ['PASS', 'FALSIFIED', 'PASS', 'FALSIFIED', 'FALSIFIED'])
        m = d.g0_measure(games({'s5n': 30, 's6e': 10, 's5e': 0}, {'s5n': 20, 's6e': 10, 's5e': 0}, {'s5n': (10, 1), 's6e': (10, 9), 's5e': (0, 0)}))
        self.assertEqual((m['p_hit'], m['p_base']), (Fraction(3, 4), Fraction(3, 4) * Fraction(1, 10) + Fraction(1, 4) * Fraction(9, 10)))      # weighted by the hits
        self.assertEqual(v({'s5n': 5}, {'s5n': 5}, {'s5n': (0, 0)}), 'FALSIFIED')   # no base rate, no pass

    def test_g1_rule(self):
        def r(lm, em):
            return d.g1_rule([{'from': {'counting': 1000, 'base': 100, 'move': lm, 'static': 90}, 'before': {'counting': 500, 'base': 20, 'move': em, 'static': 20}}])['verdict']
        self.assertEqual([r(75, 21), r(76, 21), r(75, 22), r(10, 0)], ['PASS', 'FALSIFIED', 'FALSIFIED', 'PASS'])

    def test_labels_are_the_shields(self):
        rng = np.random.default_rng(1)
        z, M = synthetic(rng, 3_000, [])
        z['new'][:300] = rng.integers(1, 31, (300, 18))                             # no way out: fallback
        lg = rng.normal(size=(3_000, 18)).astype(np.float32)
        y, danger = d.labels_checked(z['new'], M, lg, z['move'])
        self.assertTrue(danger[:300].all() and (y[~danger] == z['move'][~danger]).all() and M[np.arange(3_000), y].all())


class Recounts(unittest.TestCase):
    def test_g0_and_g1_agree_with_the_raw_recount(self):
        rng = np.random.default_rng(2)
        with tempfile.TemporaryDirectory() as t:
            res, per0, per1 = pathlib.Path(t), [], []
            for p in d.PARENTS:
                held = {a: {} for a in ('base', *d.ARMS)}
                for g, s, h in d.seeds_of(p):
                    n = int(rng.integers(9_000, 12_500))
                    ks = sorted({int(x) for x in rng.integers(200, n, 6)})
                    z, M = synthetic(rng, n, ks)
                    z['alive'][ks] = True
                    for w in ('new', 'old'):                                    # mostly free, so that safe windows exist
                        z[w][rng.random(n) < (.97 if w == 'new' else .99)] = 0
                    q = d.data_dir(p, res) / 'data' / g / d.cand(p) / 'learned'
                    q.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(q / f'{s}.late.npz', **z)
                    (q / f'{s}.json').write_text(json.dumps({'killers': [[k, 'laser'] for k in ks]}))
                    per0.append((g, d.game_g0(z, [[k, 'laser'] for k in ks])))
                    if h:
                        mv = {a: np.where(M, rng.random((n, 18)), -1).argmax(1) for a in held}
                        S = d.free_moves(z['new'], M)
                        per1.append(d.g1_counts(S, d.counting(S, M, z['alive']), np.arange(n), mv))
                        for a in held:
                            held[a][f'move_{s}'] = mv[a].astype(np.uint8)
                f = d.fit_dir(p, res)
                f.mkdir(parents=True)
                for a in held:
                    np.savez_compressed(f / f'held_{a}.npz', **held[a])
            a, b = recount('g0', '--results', res), recount('g1', '--results', res)
        x, o, y = d.g0_rule(per0), d.g0_measure(per0, 'old'), d.g1_rule(per1)
        for q, w in ((x, a), (o, a['old_times_report'])):
            self.assertEqual((q['hits'], q['hits_unsafe'], q['blocks'], q['blocks_unsafe']), (w['late_hits'], w['hits_unsafe'], w['blocks'], w['blocks_unsafe']))
            self.assertEqual([round(float(q[k]), 6) for k in ('p_hit', 'p_base', 'corrected')], [w[k] for k in ('p_hit', 'p_base', 'corrected')])
        self.assertTrue(0 < x['blocks_unsafe'] < x['blocks'] and 0 < x['hits_unsafe'] < x['hits'])
        self.assertEqual(a['verdict'], x['verdict'])
        self.assertEqual((b['counts'], b['verdict']), (y['pooled'], y['verdict']))


class CP1(unittest.TestCase):
    def setUp(self):
        c.rebind()

    def test_design(self):
        self.assertEqual([(g, c.SD[g], c.SEEDS[g][0], c.SEEDS[g][-1], c.CAPS[g]) for g in c.ROWS],
                         [('s4l', (4, 4), 182680, 182695, 20_000), ('s5n', (5, 2), 182696, 182711, 30_000), ('s5h', (5, 3), 182712, 182727, 30_000), ('s6e', (6, 1), 182728, 182743, 40_000)])
        s = c.c74.run_specs()
        self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s})), (384, 384))
        self.assertEqual(sorted(x for i in range(12) for x in c.c74.shard_specs('cp2', i)), sorted(s))
        st = c.c74.shard_stops(3_500_000)
        self.assertTrue(st['ok'] and st['total_if_all_stop'] <= 13_000_000)
        self.assertEqual(c.c74.TOTAL_HARD_STOP, 13_000_000)                                                        # M182 Amendment B (budget only)

    def test_rule(self):
        def v(dd, r=Fraction(105, 100), lin=(5, 5, 5), gen=True, rep=True):
            return c.rule({'D': dd, 'R': r, 'D_by_lineage': dict(enumerate(lin))}, 0, False, gen, rep)['verdict']
        self.assertEqual([v(15), v(14), v(0), v(30, Fraction(1)), v(15, Fraction(1049, 1000)), v(15, lin=(20, -4, -1)), v(15, gen=False), v(15, rep=False)],
                         ['SUPPORTED', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED', 'INDETERMINATE', 'INDETERMINATE', 'INDETERMINATE', 'INDETERMINATE'])
        cap = lambda n, ok: c.rule({'D': 15, 'R': Fraction(2), 'D_by_lineage': {}}, n, ok, True, True)['capability_s6e_alone']['shown']      # noqa: E731
        self.assertEqual([cap(5, True), cap(4, True), cap(5, False)], [True, False, False])

    def test_whole_path_and_raw_recount(self):
        c74, side = c.c74, lambda *a: {}
        with tempfile.TemporaryDirectory() as t:
            for g in c.ROWS:
                for w in c.WHO:
                    for p in c.PARENTS:
                        q = pathlib.Path(t) / 'cp1' / 'cp2' / g / c.cand(p, w) / 'learned'
                        q.mkdir(parents=True)
                        for i, s in enumerate(c.SEEDS[g]):
                            won = w == c.ARM and i < (3 if g == 's6e' else 1)
                            (q / f'{s}.json').write_text(json.dumps({
                                'cleared': won, 'genuine': won, 'report': {'alive_frames': 5_000, 'deaths': 0, 'frames': 5_000}, 'value': c.CAPS[g] if won else 5_000, 'cap': c.CAPS[g], 'seed': s,
                                'row': g, 'task': 'M182', 'cand': c.cand(p, w), 'model_sha256': 'x', 'swept_inputs': {}, 'decisions': 5_000, 'killers': [], 'window_anatomy': []}))
            with mock.patch.object(c74, 'committed_model_sha', lambda x: 'x'), mock.patch.object(c74, 'side_table', side), mock.patch.object(c74.e69, 'rate', side), \
                    mock.patch.object(c74.e69, 'hit_ratio', side), mock.patch.object(c74.e69, 'resampled_ratio', side):
                r, _ = c.compute({g: {'pass': True} for g in c.ROWS}, pathlib.Path(t) / 'cp1')
            x = recount('cp1', '--evidence', t)
        self.assertEqual((r['D'], r['verdict'], r['capability_s6e_alone']['shown']), (18, 'SUPPORTED', True))
        self.assertEqual((x['cp1_D'], x['verdict_by_numbers'].split(' ')[0], x['R'], x['s6e_move_clears']), (18, 'SUPPORTED', round(float(r['R']), 6), 9))
        self.assertEqual(c.m181.SEEDS['s3l'][0], 182776)                              # M181's table is untouched

    def test_only_m179_is_left_out_of_the_scan(self):
        self.assertTrue(c.released({'intervention': 'M179 CP1 (lane B ...'}))
        self.assertFalse(c.released({'intervention': 'M180 preregistration (...M179 ...)'}))


if __name__ == '__main__':
    unittest.main()
