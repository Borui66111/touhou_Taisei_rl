"""Pure tests for research/rsi/m66_fresh_normal_transfer.py (no simulator; numpy / torch not needed)."""
import json
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m66_fresh_normal_transfer as m  # noqa: E402

OK = {'bombs': 0, 'fatal_outward': 0, 'difficulty_ok': True}
P = m.AGENTS


def d(vals):
    return dict(zip(P, vals))


def F(x):
    return Fraction(x)


class Seeds(unittest.TestCase):
    def test_fresh_block_is_disjoint_from_dev_sealed_and_training_blocks(self):
        self.assertEqual(m.FRESH, list(range(44000, 44016)))
        used = [(42152, 42167), (43000, 43099), (47000, 47999), (50500, 58799), (60500, 69499), (70500, 83199),
                (86100, 88199), (93100, 94099)]
        for s in m.FRESH:
            self.assertFalse(any(lo <= s <= hi for lo, hi in used), s)

    def test_allowed_seed(self):
        self.assertTrue(m.allowed_seed(44000))
        self.assertTrue(m.allowed_seed(44015))
        self.assertTrue(m.allowed_seed(42152))          # the check seed only
        for s in (42153, 42167, 43000, 43050, 43099, 44016, 43999, 86100):
            self.assertFalse(m.allowed_seed(s), s)


class Verdict(unittest.TestCase):
    def test_supported(self):
        v, ev = m.verdict_h66(d([12, 7, 10]), d([F(17000), F(13000), F(15000)]), F(9500), OK, True)
        self.assertEqual(v, 'SUPPORTED')
        self.assertEqual(ev['sum_C_N'], 29)

    def test_supported_boundaries(self):
        # sum C 20, ratio exactly 1.25, two candidates at C 5
        v, _ = m.verdict_h66(d([5, 5, 10]), d([F(12500), F(12500), F(12500)]), F(10000), OK, True)
        self.assertEqual(v, 'SUPPORTED')

    def test_guard_failures_block_support(self):
        for g in ({'bombs': 1, 'fatal_outward': 0, 'difficulty_ok': True},
                  {'bombs': 0, 'fatal_outward': 1, 'difficulty_ok': True},
                  {'bombs': 0, 'fatal_outward': 0, 'difficulty_ok': False}):
            v, _ = m.verdict_h66(d([12, 7, 10]), d([F(17000), F(13000), F(15000)]), F(9500), g, True)
            self.assertEqual(v, 'INDETERMINATE')

    def test_too_few_candidates_with_5_clears(self):
        v, _ = m.verdict_h66(d([16, 4, 4]), d([F(20000), F(15000), F(15000)]), F(9500), OK, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_falsified_by_clears(self):
        v, ev = m.verdict_h66(d([4, 4, 4]), d([F(20000), F(20000), F(20000)]), F(9500), OK, True)
        self.assertEqual(v, 'FALSIFIED')
        self.assertIn('12', ev['reason'])

    def test_falsified_by_ratio(self):
        v, ev = m.verdict_h66(d([10, 10, 10]), d([F(10000), F(10000), F(10900)]), F(9500), OK, True)
        # arm mean 10,300 / 9,500 = 1.084 < 1.10
        self.assertEqual(v, 'FALSIFIED')
        self.assertIn('1.10', ev['reason'])

    def test_ratio_exactly_110_is_not_falsified(self):
        v, _ = m.verdict_h66(d([13, 13, 13]), d([F(11000), F(11000), F(11000)]), F(10000), OK, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_incomplete_is_indeterminate(self):
        v, _ = m.verdict_h66(d([12, 7, 10]), d([F(17000), F(13000), F(15000)]), F(9500), OK, False)
        self.assertEqual(v, 'INDETERMINATE')
        v, _ = m.verdict_h66({48500: 12, 48600: 7}, {48500: F(1), 48600: F(1)}, F(9500), OK, True)
        self.assertEqual(v, 'INDETERMINATE')
        v, _ = m.verdict_h66(d([12, 7, 10]), d([F(17000), F(13000), F(15000)]), None, OK, True)
        self.assertEqual(v, 'INDETERMINATE')


class Helpers(unittest.TestCase):
    def test_s_n_clear_as_cap(self):
        recs = [{'seed': s, 'won': s % 2 == 0, 'alive': 1000} for s in m.FRESH]
        self.assertEqual(m.s_n(recs), Fraction(8 * 20000 + 8 * 1000, 16))
        self.assertIsNone(m.s_n(recs[:-1]))

    def test_hit_decisions(self):
        def row(i, alive, inv, d0, d1, alive1=True):
            return {'action_index': i, 'pre': {'alive': alive, 'invulnerable': inv, 'deaths': d0},
                    'post': {'alive': alive1, 'deaths': d1}}
        rows = [row(0, True, False, 0, 0), row(1, True, False, 0, 1), row(2, True, True, 1, 1),
                row(3, True, False, 1, 1, alive1=False), row(4, False, False, 2, 2)]
        self.assertEqual(m.hit_decisions(rows), [1, 3])

    def test_ints_in_range(self):
        self.assertEqual(m.ints_in_range({'a': [44000, True, 5, {'b': 44015}], 'c': 44016}, 44000, 44015),
                         [44000, 44015])

    def test_projection(self):
        r = {'student_s_per_frame': 0.0045, 'teacher_s_per_frame': 0.0018, 'student_normal_frames': 10000,
             'teacher_normal_frames': 9000, 'student_easy_frames': 12000}
        pr = m.projection(r)
        self.assertAlmostEqual(pr['primary_wall_s'], (0.0045 * 10000 * 48 + 0.0018 * 9000 * 16) / 2)
        self.assertTrue(pr['primary_within_limit'])

    def test_preregistration_constants(self):
        self.assertEqual(m.PREREGISTRATION, 'T-20261128-199')
        self.assertEqual((m.HARD_STOP, m.EASY_REPORT_LIMIT, m.CAP), (1_200_000, 600_000, 20_000))
        self.assertEqual((m.SUPPORT_SUM_C, m.FALSIFY_SUM_C, m.SUPPORT_RATIO, m.FALSIFY_RATIO),
                         (20, 12, Fraction(5, 4), Fraction(11, 10)))


class Committed(unittest.TestCase):
    """If the result is committed: its verdict follows from its own recorded numbers (light check; the full
    recompute is `m66_fresh_normal_transfer.py recompute <evidence_dir>`)."""
    def test_committed_verdict_consistent(self):
        rp = HERE / 'evidence' / 'm66_fresh_normal_transfer_20261204' / 'result.json'
        if not rp.exists():
            self.skipTest('no committed result yet')
        res = json.loads(rp.read_text())
        CN, SN = {}, {}
        for p in P:
            c = res['agents'][f'e28r_{p}']
            if 'C_N' in c:
                CN[p] = c['C_N']
                SN[p] = Fraction(*c['S_N_fraction'])
        t = res['teacher_v3m3']
        SNt = Fraction(*t['S_fraction']) if t.get('S_fraction') else None
        ev = res['verdict_h66_evidence']
        g = ev.get('guard', OK)
        v, _ = m.verdict_h66(CN, SN, SNt, g, ev['complete'])
        self.assertEqual(v, res['verdict_h66'])


if __name__ == '__main__':
    unittest.main()
