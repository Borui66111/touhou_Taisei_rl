"""Pure tests for M169's evaluation driver (m169_safe_eval.py); no simulator."""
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
import m169_safe_eval as ev  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M169 preregistration (lane B)', 'status': 'running', 'parent_ids': []}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'intervention': 'M169 CP1 (lane B)', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP1', 'cp1_unambiguous': True}, 'parent_ids': ['T-1']}
CP2 = {'event_id': 'T-3', 'kind': 'measurement', 'intervention': 'M169 CP2 (lane B)', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP2', 'cp2_unambiguous': True}, 'parent_ids': ['T-2']}


class Rules(unittest.TestCase):
    def vc(self, cp, d, scale=Fraction(1)):
        ref, arm = ev.PAIR[cp]
        v = {g: {ref: [10_000] * 48, arm: [int(10_000 * scale)] * 48} for g in ev.ROWS[cp]}
        c = {g: {ref: 20, arm: 20} for g in ev.ROWS[cp]}
        c[ev.ROWS[cp][0]][arm] += d
        return v, c

    def test_cp1(self):
        def r(hits, d, gen=True):
            return ev.cp1_rule(*self.vc('cp1', d), (hits, 100_000), (100, 100_000), gen)['verdict']
        for hits, d, want in ((85, 0, 'PASS'), (86, 0, 'BORDERLINE'), (85, -1, 'BORDERLINE'), (94, 5, 'BORDERLINE'), (95, 40, 'FALSIFIED'), (50, -8, 'FALSIFIED'), (50, -7, 'BORDERLINE')):
            self.assertEqual(r(hits, d), want, (hits, d))
        self.assertEqual(r(50, 10, False), 'INTEGRITY_STOP')
        self.assertEqual(ev.hit_ratio((10, 2_000), (10, 1_000)), Fraction(1, 2))                    # a rate, not a count: longer games do not count against the arm

    def test_cp2_cp3(self):
        for cp, good, mid in (('cp2', 'PASS', 'BORDERLINE'), ('cp3', 'SUPPORTED', 'INDETERMINATE')):
            for d, s, want in ((16, '1.04', good), (15, '1.04', mid), (16, '1.0399', mid), (2, '1.2', 'FALSIFIED'), (40, '0.9999', 'FALSIFIED'), (3, '1.00', mid)):
                self.assertEqual(ev.game_rule(cp, *self.vc(cp, d, Fraction(s)), True, True)['verdict'], want, (cp, d, s))
            self.assertEqual(ev.game_rule(cp, *self.vc(cp, 30, Fraction(2)), False, True)['verdict'], 'INTEGRITY_STOP')
        self.assertEqual(ev.game_rule('cp3', *self.vc('cp3', 30, Fraction(2)), True, False)['verdict'], 'INDETERMINATE')

    def test_identity(self):
        i = {'report_equal': True, 'record_equal': True, 'rows_equal_but_p_bomb': True, 'p_bomb_max_abs_diff': 2.0000000000575113e-06}
        j = {'report_equal': True, 'rows_equal': True, 'whole_record_equal': True}
        self.assertTrue(ev.identity_ok(i, j) and ev.identity_ok(dict(i, p_bomb_max_abs_diff=0.0), j))
        for bad in ({'p_bomb_max_abs_diff': 3e-6}, {'p_bomb_max_abs_diff': 2.4e-6}, {'rows_equal_but_p_bomb': False}, {'report_equal': False}, {'record_equal': False}):
            self.assertFalse(ev.identity_ok(dict(i, **bad), j), bad)
        for k in j:
            self.assertFalse(ev.identity_ok(i, dict(j, **{k: False})))
        self.assertFalse(ev.identity_ok(i, {}))

    def test_resampling(self):
        cells = {(g, i): ((8, 1000), (10, 1000)) for g in ev.ROWS['cp1'] for i in range(16)}
        r = ev.resampled_ratio(cells, n=200)
        self.assertAlmostEqual(r['low_2_5'], 0.8)
        self.assertAlmostEqual(r['high_97_5'], 0.8)
        cells[('s3h', 0)] = ((80, 1000), (10, 1000))
        r = ev.resampled_ratio(cells, n=400)
        self.assertLess(r['low_2_5'], r['high_97_5'])
        self.assertEqual(r, ev.resampled_ratio(cells, n=400))


class Queue(unittest.TestCase):
    def test_designs(self):
        want = {'cp1': (288, 192 * 20_015 + 96 * 30_015), 'cp2': (240, 192 * 20_015 + 48 * 30_015), 'cp3': (480, 2 * (192 * 20_015 + 48 * 30_015))}
        for cp, (n, worst) in want.items():
            s = ev.run_specs(cp)
            self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s})), (n, n))
            self.assertEqual(sum(ev.shard_worst(cp, i) for i in range(ev.SHARDS[cp])), worst)
            self.assertEqual({x[4] for x in s}, {q for b in ev.SEEDS[cp].values() for q in b})
            self.assertLessEqual(ev.shard_stops(cp, 10_000_000)['total_if_all_stop'], ev.TOTAL_HARD_STOP)
        self.assertEqual([(g, b[0], b[-1]) for g, b in ev.SEEDS['cp1'].items()], [('s3h', 175360, 175375), ('s4h', 175400, 175415), ('s5e', 175420, 175435)])
        self.assertEqual([(g, b[0], b[-1]) for g, b in ev.SEEDS['cp3'].items()],
                         [('s3n', 182416, 182431), ('s3h', 182432, 182447), ('s4n', 182448, 182463), ('s4h', 182464, 182479), ('s5e', 182480, 182495)])

    def test_seed_gate(self):
        a, b, s, o = (ev.cand(48500, w) for w in ev.WHO)
        self.assertEqual(ev.WHO, (ev.CE, ev.SKIP, ev.SAFE, ev.OWN))
        ok = lambda c, g, x, *e: ev.seed_allowed(c, g, x, 'run', list(e))                          # noqa: E731
        self.assertTrue(ok(a, 's3h', 175360, PRE) and ok(b, 's5e', 175435, PRE))
        self.assertFalse(ok(a, 's3h', 175360))
        self.assertFalse(ok(a, 's4h', 175360, PRE) or ok(a, 's3n', 175340, PRE) or ok(s, 's3h', 175360, PRE) or ok(o, 's3h', 175360, PRE, CP1, CP2))
        self.assertTrue(ok(s, 's3n', 175340, PRE, CP1))
        self.assertFalse(ok(s, 's3n', 182416, PRE, CP1))
        self.assertTrue(ok(s, 's3n', 182416, PRE, CP1, CP2) and ok(o, 's5e', 182495, PRE, CP1, CP2))
        for bad in (dict(CP1, status='failed'), dict(CP1, metrics={'checkpoint': 'CP1', 'cp1_unambiguous': False})):
            self.assertFalse(ok(s, 's3n', 175340, PRE, bad))
        amend = {'event_id': 'T-9', 'kind': 'experiment_plan', 'intervention': 'M169 Amendment A', 'parent_ids': ['T-2']}
        self.assertTrue(ok(s, 's3n', 175340, PRE, dict(CP1, status='failed'), amend))
        for x in (42152, 43000, 43099, 187550):
            for g in ev.SD:
                for c in (a, b, s, o):
                    self.assertFalse(ok(c, g, x, PRE, CP1, CP2))
        self.assertTrue(ev.seed_allowed(ev.cand(48600, ev.SKIP), 's5e', 187550, 'pipeline') and ev.seed_allowed(ev.cand(48600, ev.CE), 's4h', 187551, 'pipeline'))
        self.assertFalse(ev.seed_allowed(ev.cand(48500, ev.SKIP), 's5e', 187550, 'pipeline') or ev.seed_allowed(ev.cand(48600, ev.OWN), 's5e', 187550, 'pipeline'))
        self.assertTrue(ev.seed_allowed(ev.IDENT_CAND, *ev.IDENT, 'identity'))
        self.assertFalse(ev.seed_allowed(ev.IDENT_CAND, 's3h', 175360, 'run', [PRE, CP1, CP2]))

    def test_names_models_and_wiring(self):
        self.assertEqual([ev.parse(ev.cand(p, w)) for p in ev.PARENTS for w in ev.WHO], [(w, p) for p in ev.PARENTS for w in ev.WHO])
        for bad in ('m169_safe_of_48600', 'm169_ce_of_48601', 'm168_safe215_of_48600'):
            with self.assertRaises(ValueError):
                ev.parse(bad)
        for p in ev.PARENTS:
            self.assertIsNotNone(ev.committed_model_sha(ev.cand(p, ev.OWN)))
            self.assertIn('m165_own_of_', str(ev.model_path(ev.cand(p, ev.OWN))))
            if not ev.training_passed():
                self.assertIsNone(ev.committed_model_sha(ev.cand(p, ev.SAFE)))
        self.assertIs(ev.ev.install_window_recorder, ev.install_recorders)
        self.assertEqual((ev.ev.TASK_ID, ev.ev63.TASK_ID, ev.ev65.TASK_ID), ('M169', 'M169', 'M165'))

    def test_committed_controls_are_m165s_and_m163s(self):
        k = ev.committed_controls()
        self.assertEqual({w: sum(e['cleared'] and e['genuine'] for (g, ww, p, x), e in k.items() if ww == w) for w in ('dbt179', 'dbs215', 'own215')}, {'dbt179': 16, 'dbs215': 34, 'own215': 45})
        self.assertEqual(ev.ev63.OUT_DIR, ev.OUT_DIR)

    def test_committed_result_if_there(self):
        for cp in ev.ROWS:
            f = ev.OUT_DIR / f'{cp}.json'
            if f.exists():
                self.assertEqual(json.loads(f.read_text())['checkpoint'], cp.upper())


if __name__ == '__main__':
    unittest.main()
