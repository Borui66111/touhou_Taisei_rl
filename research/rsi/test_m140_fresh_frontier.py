"""Tests for research/rsi/m140_fresh_frontier.py (M140: M137's pinned driver on fresh seeds): binding and pins, the
D / R row rule and H140 from brief 2026-12-15, Wilson and paired reports, job queue and budget, seed gate. Imports only."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m140_fresh_frontier as m  # noqa: E402

d, K1, K2 = m.m137, m.K1, m.K2
PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M140 preregistration (lane B)'}


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity,
                              check=check, arm=arm)


def row(D, r):
    return m.row_rule([int(1000 * F(r))], [1000], 20 + D, 20)


class Binding(unittest.TestCase):
    def test_bind(self):
        m.check_m137()
        d.check_pins()
        self.assertEqual((d.TASK_ID, m.m112.TASK_ID, m.m112.GROUPS), ('M140', 'M140', ('s4n', 's3h')))
        self.assertEqual([m.m112.STAGES[g][:3] for g in m.GROUPS], [(4, 2, 20_000), (3, 3, 20_000)])
        self.assertEqual(m.m112.ME[-1], str(HERE / 'm140_fresh_frontier.py'))
        d.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.OUT_DIR), ('M140', m.OUT_DIR))
        self.assertEqual(sorted(d.IDENTITIES), ['arm_s3n', 'ref_s1l', 'ref_s3h', 'ref_s4n'])   # as M137

    def test_modes(self):
        for a in (['m137-cp1'], ['cp2-launch'], ['collect', '--cp', 'cp2']):
            with self.assertRaises(SystemExit):
                m.main(a)


class Rules(unittest.TestCase):
    def test_rows(self):
        self.assertEqual(row(8, '1.02')['verdict'], 'K2_HOLDS')
        self.assertEqual(row(7, '1.5')['verdict'], 'TIED')
        self.assertEqual(row(8, '1.019')['verdict'], 'TIED')
        self.assertEqual(row(-8, '0.98')['verdict'], 'K1_HOLDS')
        self.assertEqual(row(-8, '0.981')['verdict'], 'TIED')
        self.assertEqual(row(-7, '0.5')['verdict'], 'TIED')

    def test_h140(self):
        s4 = row(-20, '0.5')
        self.assertEqual(m.h140({'s4n': s4, 's3h': row(8, '1.02')}), 'SUPPORTED')
        self.assertEqual(m.h140({'s4n': s4, 's3h': row(0, '1.2')}), 'FALSIFIED')
        self.assertEqual(m.h140({'s4n': s4, 's3h': row(-9, '0.9')}), 'FALSIFIED')
        self.assertEqual(m.h140({'s4n': s4, 's3h': row(8, '1.01')}), 'INDETERMINATE')
        self.assertEqual(m.h140({'s4n': s4, 's3h': row(1, '1.2')}), 'INDETERMINATE')

    def test_cp1(self):
        v = {g: {K1: [1000], K2: [1100]} for g in m.GROUPS}
        r = d.cp1_rule(v, {'s4n': {K1: 70, K2: 60}, 's3h': {K1: 15, K2: 25}}, True)
        self.assertEqual((r['verdict'], r['self_continue'], r['cp2_rows']), ('SUPPORTED', False, []))
        self.assertEqual(d.final_verdicts(r, {}), {'rows': {'s4n': 'TIED', 's3h': 'K2_HOLDS'}, 'H140': 'SUPPORTED'})

    def test_reports(self):
        lo, hi = m.wilson(12, 48)
        self.assertAlmostEqual(lo, 0.1492, 3)
        self.assertAlmostEqual(hi, 0.3878, 3)
        p = m.paired({1: (True, 9), 2: (False, 3)}, {1: (False, 4), 2: (False, 3)})
        self.assertEqual((p['only_k1'], p['only_k2'], p['neither'], p['k1_value_higher']), (1, 0, 1, 1))
        with self.assertRaises(ValueError):
            m.paired({1: (True, 9)}, {2: (True, 9)})


class Jobs(unittest.TestCase):
    def test_queue_and_budget(self):
        m.ROW['row'] = 's3h'
        s = d.run_specs('cp1', 48500)
        self.assertEqual((len(s), {x[0] for x in s}, {x[4] for x in s}), (64, {'s3h'}, set(range(168100, 168132))))
        self.assertEqual([x[1] for x in s[:2]], ['m106_bomb_of_48500', 'm137_comb_of_48500'])
        self.assertEqual(sum(x[6] for x in s), m.JOB_WORST)
        self.assertEqual(m.CHECKS_LIMIT + 6 * m.JOB_STOP, m.TOTAL_HARD_STOP)
        with self.assertRaises(SystemExit):
            d.run_specs('cp2', 48500)
        m.ROW['row'] = None
        with self.assertRaises(SystemExit):
            d.run_specs('cp1', 48500)


class Seeds(unittest.TestCase):
    def test_gate(self):
        ok = m.m112.seed_allowed
        self.assertTrue(ok(ns('m106_bomb_of_48500', 4, 2, 168031), [PRE]))
        self.assertTrue(ok(ns('m137_comb_of_48700', 3, 3, 168100), [PRE]))
        self.assertFalse(ok(ns('m137_comb_of_48700', 3, 3, 168100), []))
        self.assertFalse(ok(ns('m137_comb_of_48700', 3, 3, 168000), [PRE]))
        self.assertFalse(ok(ns('m137_comb_of_48700', 3, 3, 168132), [PRE]))
        self.assertFalse(ok(ns('m137_comb_of_48700', 3, 3, 42152, dev=True), [PRE]))      # no dev in M140
        self.assertFalse(ok(ns('m137_comb_of_48700', 3, 3, 43048), [PRE]))
        self.assertTrue(ok(ns('m137_comb_of_48600', 4, 2, 168990, check=True), []))
        self.assertTrue(ok(ns('m106_bomb_of_48600', 3, 3, 42152, identity=True), []))

    def test_digest_blanking(self):
        self.assertEqual(m.HEX.sub('', 'x ' + 'a168652b' * 8 + ' 168652'), 'x  168652')
        self.assertEqual(m.HEX.sub('', '168652' * 8), '168652' * 8)                        # digits only: kept


if __name__ == '__main__':
    unittest.main()
