"""Tests for research/rsi/m144_frontier_map.py (M144: LATEH-125 in the M121 stack vs the row holders): binding and pins,
criteria from brief 2026-12-15-d lane B, queue / shards / stops, seed and CP2 gates. Imports only; no native library."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import fresh_eval_common as fec  # noqa: E402
import m144_frontier_map as m  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M144 preregistration (lane B)'}


def cp1_event(status='succeeded', un=True, eid='T-2'):
    return {'event_id': eid, 'kind': 'measurement', 'intervention': 'M144 CP1 (lane B)', 'status': status,
            'metrics': {'task': 'M144', 'checkpoint': 'CP1', 'cp1_unambiguous': un}}


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check,
                              arm=arm)


ARM5, ARM6, B5, B6 = 'm139_lateh125stack_of_48500', 'm139_lateh125stack_of_48600', 'm106_bomb_of_48500', 'm106_bomb_of_48600'


def data(rows, d, ratio):
    """Synthetic values and clears: total clear difference d (all on the first row), every row ratio = ratio."""
    v = {g: {m.REF: [1000] * 96, m.ARM: [int(1000 * ratio)] * 96} for g in rows}
    c = {g: {m.REF: 20, m.ARM: 20} for g in rows}
    c[rows[0]][m.ARM] += d
    return v, c


class Binding(unittest.TestCase):
    def test_bind(self):
        m.check_pins()
        m.e9.bind()                                         # what the ARM child does again: stays on M144
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR), ('M144', m.ME, m.OUT_DIR))
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)
        self.assertEqual({g: m.m112.STAGES[g][:3] for g in m.GROUPS},
                         {'s3h': (3, 3, 20_000), 's4h': (4, 3, 20_000), 's4n': (4, 2, 20_000), 's3l': (3, 4, 20_000),
                          's4l': (4, 4, 20_000), 's2l': (2, 4, 20_000), 's2h': (2, 3, 20_000), 's5n': (5, 2, 30_000)})

    def test_models(self):
        import hashlib
        for c in m.ALL_CANDS:
            want = m.committed_model_sha(c)
            self.assertIsNotNone(want)
            self.assertEqual(hashlib.sha256(pathlib.Path(m.model_path(c)).read_bytes()).hexdigest(), want)
        self.assertEqual({m.committed_model_sha(m.cand(p, m.ARM)) for p in m.PARENTS}, set(m.LATEH_SHA.values()))
        with self.assertRaises(ValueError):
            m.who_of_arm('m139_late107stack_of_48600')

    def test_identity_sources(self):
        self.assertEqual(sorted(m.IDENTITIES), ['arm_s3h', 'ref_s2h'])
        for v in m.IDENTITIES.values():
            self.assertTrue(pathlib.Path(f'{v[4]}.json').exists())

    def test_committed_ref(self):
        eps = m.load_ref('s2l')
        self.assertEqual((len(eps), m.report(eps, 's2l')['genuine_clears']), (96, m.REF_CLEARS['s2l']))
        self.assertTrue(all('comb' not in x for x in eps))


class Rules(unittest.TestCase):
    def test_cp1(self):
        f = lambda d, r, gen=True: m.cp1_rule(*data(m.CP1_ROWS, d, r), gen)['verdict']   # noqa: E731
        self.assertEqual([f(16, 1.04), f(15, 1.2), f(40, 1.039), f(1, 1.0), f(0, 1.5), f(40, 0.999), f(-3, 0.9)],
                         ['PASS', 'BORDERLINE', 'BORDERLINE', 'BORDERLINE', 'FALSIFIED', 'FALSIFIED', 'FALSIFIED'])
        self.assertEqual((f(16, 1.04, False), f(0, 1.5, False)), ('INTEGRITY_STOP', 'FALSIFIED'))
        r = m.cp1_rule(*data(m.CP1_ROWS, 16, 1.04), True)
        self.assertEqual((r['self_continue'], r['pairs'], r['D']), (True, 384, 16))

    def test_r_is_the_mean_of_row_ratios(self):
        v, c = data(m.CP1_ROWS, 5, 1)
        v['s4n'] = {m.REF: [10_000] * 96, m.ARM: [20_000] * 96}
        self.assertEqual(m.measures(v, c, m.CP1_ROWS)['R'], Fraction(5, 4))

    def test_cp2(self):
        f = lambda d, r, gen=True, rep=True: m.cp2_rule(*data(m.REF_ROWS, d, r), 3, gen, rep)   # noqa: E731
        self.assertEqual([f(34, 1.05)['verdict'], f(33, 1.05)['verdict'], f(34, 1.049)['verdict'], f(0, 1.1)['verdict'],
                          f(50, 0.99)['verdict'], f(34, 1.05, False)['verdict'], f(34, 1.05, True, False)['verdict']],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED', 'INDETERMINATE',
                          'INDETERMINATE'])
        r = f(34, 1.05)
        self.assertEqual((r['pairs'], r['row_claims']['s3h'], r['row_claims']['s2h']), (672, 'ARM_HOLDS', 'TIED'))
        self.assertEqual(r['s5n_first_capability']['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(*data(m.REF_ROWS, 1, 1), 2, True, True)['s5n_first_capability']['verdict'], 'NOT_SUPPORTED')

    def test_row_claims(self):
        k = [m.row_claim(d, Fraction(r, 100)) for d, r in ((10, 103), (10, 102), (9, 150), (-9, 80), (-10, 120))]
        self.assertEqual(k, ['ARM_HOLDS', 'TIED', 'TIED', 'TIED', 'REF_HOLDS'])

    def test_reports(self):
        p = m.paired({(1, 1): (True, 9), (1, 2): (False, 3)}, {(1, 1): (False, 5), (1, 2): (True, 9)})
        self.assertEqual((p['only_arm'], p['only_ref'], p['both'], p['neither']), (1, 1, 0, 0))
        with self.assertRaises(ValueError):
            m.paired({(1, 1): (True, 9)}, {(1, 2): (True, 9)})
        r = m.loss_rates([(12_000, [50, 9_999, 10_000]), (4_000, [100])])
        self.assertEqual((r['losses_before'], r['losses_after'], r['frames_before'], r['frames_after']), (3, 1, 14_000, 2_000))
        self.assertEqual(m.cluster_bootstrap({'a': {1: 1, 2: 1}, 'b': {3: -1}}, n=200), [1, 1])


class Queue(unittest.TestCase):
    def test_cp1(self):
        s = m.run_specs('cp1')
        self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s}), {m.who_of_arm(x[1]) for x in s}), (384, 384, {m.ARM}))
        self.assertEqual({g: sum(x[0] == g for x in s) for g in m.CP1_ROWS}, dict.fromkeys(m.CP1_ROWS, 96))

    def test_cp2(self):
        s = m.run_specs('cp2')
        self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s})), (432, 432))
        self.assertEqual({x[0] for x in s if m.who_of_arm(x[1]) == m.REF}, {'s2h'})
        self.assertEqual({(g, w): sum((x[0], m.who_of_arm(x[1])) == (g, w) for x in s) for g, w in (
            ('s4l', 'arm'), ('s2l', 'arm'), ('s2h', 'arm'), ('s2h', 'ref'), ('s5n', 'arm'))},
            {('s4l', 'arm'): 96, ('s2l', 'arm'): 96, ('s2h', 'arm'): 96, ('s2h', 'ref'): 96, ('s5n', 'arm'): 48})

    def test_shards_are_a_balanced_partition(self):
        for cp, rows in (('cp1', m.CP1_ROWS), ('cp2', m.CP2_ROWS)):
            s = m.run_specs(cp)
            parts = [fec.shard_of(s, i, m.SHARDS) for i in range(m.SHARDS)]
            self.assertEqual(sorted(x for q in parts for x in q), sorted(s))
            for q in parts:
                for g in rows:
                    self.assertGreaterEqual(sum(x[0] == g for x in q), 4)
                self.assertEqual(len({m.lineage_of(x[1]) for x in q}), 3)

    def test_stops(self):
        self.assertEqual({m.shard_worst('cp1', i) for i in range(12)}, {32 * 20_015})
        self.assertEqual({m.shard_worst('cp2', i) for i in range(12)}, {32 * 20_015 + 4 * 30_015})
        r = m.shard_stops('cp1', m.CHECKS_LIMIT)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= m.BUDGET)
        r = m.shard_stops('cp2', 5_600_000, 13_500)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= m.TOTAL_HARD_STOP)
        self.assertFalse(m.shard_stops('cp2', 9_000_000, 13_500)['ok'])     # the budget share is below the projection
        self.assertTrue(all(r['stops'][i] <= m.shard_worst('cp2', i) for i in range(12)))


class Gates(unittest.TestCase):
    def test_seeds(self):
        ok = m.seed_allowed
        self.assertTrue(ok(ns(ARM5, 3, 3, 169200), [PRE]))
        self.assertFalse(ok(ns(ARM5, 3, 3, 169200), []))
        self.assertFalse(ok(ns(ARM5, 3, 3, 169232), [PRE]))
        self.assertFalse(ok(ns(B5, 3, 3, 169200), [PRE]))                   # REF is committed there
        self.assertFalse(ok(ns(ARM5, 3, 3, 42153, dev=True), [PRE, cp1_event()]))
        self.assertFalse(ok(ns(ARM5, 2, 3, 43048), [PRE, cp1_event()]))
        self.assertFalse(ok(ns(ARM5, 2, 3, 181000), [PRE]))                 # CP2 row before CP1
        self.assertTrue(ok(ns(ARM5, 2, 3, 181000), [PRE, cp1_event()]))
        self.assertTrue(ok(ns(B5, 2, 3, 181031), [PRE, cp1_event()]))
        self.assertTrue(ok(ns(ARM5, 5, 2, 181115), [PRE, cp1_event()]))
        self.assertFalse(ok(ns(B5, 5, 2, 181115), [PRE, cp1_event()]))
        self.assertTrue(ok(ns(ARM6, 3, 3, 42152, identity=True), []))
        self.assertTrue(ok(ns(B6, 2, 3, 42152, identity=True), []))
        self.assertFalse(ok(ns(ARM6, 2, 3, 42152, identity=True), []))
        self.assertTrue(ok(ns(ARM6, 5, 2, 181995, check=True), []))
        self.assertFalse(ok(ns(ARM5, 5, 2, 181995, check=True), []))
        self.assertFalse(ok(ns(ARM6, 5, 2, 181994, check=True), []))

    def test_cp2_open(self):
        amend = {'event_id': 'T-3', 'kind': 'experiment_plan', 'intervention': 'M144 Amendment A', 'parent_ids': ['T-2']}
        self.assertTrue(m.cp2_open([PRE, cp1_event()]))
        self.assertFalse(m.cp2_open([PRE]))
        self.assertFalse(m.cp2_open([PRE, cp1_event('inconclusive', False)]))
        self.assertFalse(m.cp2_open([PRE, cp1_event(un=False)]))
        self.assertTrue(m.cp2_open([PRE, cp1_event('inconclusive', False), amend]))

    def test_blocks(self):
        new = {x for g in ('s2h', 's5n') for x in m.STAGES[g][3]} | set(m.PIPE.values())
        self.assertTrue(all(181000 <= x <= 181999 for x in new))
        self.assertFalse(any(lo <= x <= hi for x in new for lo, hi in m.USED))


if __name__ == '__main__':
    unittest.main()
