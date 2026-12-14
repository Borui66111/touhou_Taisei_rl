"""Tests for research/rsi/m137_frontier_b89_rows.py (M137: CP1 / CP2 row rules from brief 2026-12-14-g, final
verdicts incl. the no-row-opens fallback, CP2 gate / launch rule, arms / candidates / model gates, M112 binding
isolation, seed gate, identities). Needs the pinned M112 / M113 / M117 / M115 / M121 drivers (imports only; no native
library)."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m137_frontier_b89_rows as m  # noqa: E402

REF, ARM = m.REF, m.ARM


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity,
                              check=check, arm=arm)


PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M137 preregistration (lane A)'}


def cp1_event(status, rows, eid='T-2'):
    return {'event_id': eid, 'kind': 'measurement', 'status': status, 'intervention': 'M137 CP1 (lane A)',
            'metrics': {'task': 'M137', 'checkpoint': 'CP1', 'cp2_rows': rows}}


def vals(n, x):
    return [x] * n


class RowCP1(unittest.TestCase):
    def test_open(self):
        r = m.row_cp1(vals(24, 1040), vals(24, 1000), 5, 5)
        self.assertEqual(r['verdict'], 'OPEN')
        self.assertEqual(r['ratio'], F(104, 100))

    def test_open_needs_clears(self):
        self.assertEqual(m.row_cp1(vals(24, 1100), vals(24, 1000), 4, 5)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.row_cp1(vals(24, 1100), vals(24, 1000), 3, 5)['verdict'], 'FALSIFIED')

    def test_indeterminate_band(self):
        self.assertEqual(m.row_cp1(vals(24, 1039), vals(24, 1000), 9, 5)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.row_cp1(vals(24, 1000), vals(24, 1000), 4, 5)['verdict'], 'INDETERMINATE')

    def test_falsified(self):
        self.assertEqual(m.row_cp1(vals(24, 999), vals(24, 1000), 20, 5)['verdict'], 'FALSIFIED')
        self.assertEqual(m.row_cp1(vals(24, 1000), vals(24, 1000), 3, 5)['verdict'], 'FALSIFIED')

    def test_unpaired(self):
        with self.assertRaises(ValueError):
            m.row_cp1(vals(23, 1), vals(24, 1), 0, 0)


def cp1_inputs(spec):
    """spec = {row: (arm value, ref value, arm clears, ref clears)}."""
    v = {g: {ARM: vals(24, a), REF: vals(24, b)} for g, (a, b, _, _) in spec.items()}
    c = {g: {ARM: ca, REF: cr} for g, (_, _, ca, cr) in spec.items()}
    return v, c


class CP1Aggregate(unittest.TestCase):
    def test_open_continue(self):
        v, c = cp1_inputs({'s1l': (1100, 1000, 20, 19), 's4n': (990, 1000, 15, 15), 's3h': (1010, 1000, 3, 3)})
        r = m.cp1_rule(v, c, True)
        self.assertEqual(r['verdict'], 'OPEN_CP2')
        self.assertTrue(r['self_continue'])
        self.assertEqual(r['cp2_rows'], ['s1l'])
        self.assertEqual(r['closed_row_verdicts'], {'s4n': 'FALSIFIED', 's3h': 'INDETERMINATE'})

    def test_integrity_stop(self):
        v, c = cp1_inputs({'s1l': (1100, 1000, 20, 19), 's4n': (990, 1000, 15, 15), 's3h': (1010, 1000, 3, 3)})
        r = m.cp1_rule(v, c, False)
        self.assertEqual(r['verdict'], 'INTEGRITY_STOP')
        self.assertFalse(r['self_continue'])
        self.assertEqual(r['cp2_rows'], [])

    def test_none_open(self):
        v, c = cp1_inputs({'s1l': (900, 1000, 20, 19), 's4n': (990, 1000, 15, 15), 's3h': (1010, 1000, 3, 3)})
        r = m.cp1_rule(v, c, True)
        self.assertEqual(r['verdict'], 'NO_ROW_OPENS')
        fv = m.final_verdicts(r, {})
        self.assertEqual(fv['H137'], 'FALSIFIED')                         # brief fallback
        self.assertEqual(fv['rows']['s3h'], 'INDETERMINATE')
        v, c = cp1_inputs({g: (900, 1000, 1, 1) for g in m.GROUPS})
        self.assertEqual(m.cp1_rule(v, c, True)['verdict'], 'FALSIFIED')


class RowCP2(unittest.TestCase):
    def test_supported(self):
        r = m.row_cp2(vals(48, 1020), vals(48, 1000), 43, 40, True, True)
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['thresholds']['arm_clears_min'], 43)

    def test_each_condition(self):
        self.assertEqual(m.row_cp2(vals(48, 1020), vals(48, 1000), 42, 40, True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.row_cp2(vals(48, 1019), vals(48, 1000), 43, 40, True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.row_cp2(vals(48, 1020), vals(48, 1000), 43, 40, False, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.row_cp2(vals(48, 1020), vals(48, 1000), 43, 40, True, False)['verdict'], 'INDETERMINATE')

    def test_falsified(self):
        self.assertEqual(m.row_cp2(vals(48, 1100), vals(48, 1000), 39, 40, True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(m.row_cp2(vals(48, 979), vals(48, 1000), 41, 40, True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(m.row_cp2(vals(48, 980), vals(48, 1000), 40, 40, True, True)['verdict'], 'INDETERMINATE')

    def test_final(self):
        v, c = cp1_inputs({'s1l': (1100, 1000, 20, 19), 's4n': (1100, 1000, 15, 15), 's3h': (990, 1000, 3, 3)})
        cp1 = m.cp1_rule(v, c, True)
        self.assertEqual(m.final_verdicts(cp1, {'s1l': {'verdict': 'SUPPORTED'}})['H137'], 'SUPPORTED')
        self.assertEqual(m.final_verdicts(cp1, {'s1l': {'verdict': 'FALSIFIED'}, 's4n': {'verdict': 'FALSIFIED'}}
                                          )['H137'], 'FALSIFIED')
        self.assertEqual(m.final_verdicts(cp1, {'s1l': {'verdict': 'INDETERMINATE'}, 's4n': {'verdict': 'FALSIFIED'}}
                                          )['H137'], 'INDETERMINATE')
        self.assertEqual(m.final_verdicts(cp1, {'s1l': {'verdict': 'FALSIFIED'}})['H137'], 'INCOMPLETE')


class Gates(unittest.TestCase):
    def test_cp2_rows(self):
        self.assertEqual(m.cp2_rows([PRE]), [])
        self.assertEqual(m.cp2_rows([PRE, cp1_event('succeeded', ['s3h', 's1l'])]), ['s1l', 's3h'])
        self.assertEqual(m.cp2_rows([PRE, cp1_event('review_required', ['s1l'])]), [])
        amend = {'event_id': 'T-3', 'kind': 'experiment_plan', 'intervention': 'M137 Amendment A', 'parent_ids': ['T-2']}
        self.assertEqual(m.cp2_rows([PRE, cp1_event('review_required', ['s1l']), amend]), ['s1l'])

    def test_launch(self):
        rows = ['s1l', 's3h']
        ok, stop, proj, worst = m.cp2_launch(2_500_000, {p: {'s1l': 150_000, 's3h': 140_000, 's4n': 999_999}
                                                         for p in m.PARENTS}, rows)
        self.assertTrue(ok)
        self.assertEqual(worst, 16 * 2 * 20_015)
        self.assertEqual(stop, worst)
        self.assertEqual(proj[48500], 2 * F(290_000) * F(105, 100))
        ok, stop, _, _ = m.cp2_launch(5_900_000, {p: {'s1l': 100_000} for p in m.PARENTS}, rows)
        self.assertFalse(ok)                                   # projection 210,000 > stop 19,990
        self.assertEqual(stop, (6_000_000 - 5_900_000 - 2 * 20_015) // 3)
        self.assertFalse(m.cp2_launch(5_990_000, {p: {'s1l': 1} for p in m.PARENTS}, rows)[0])   # stop <= 0
        self.assertFalse(m.cp2_launch(0, {p: {} for p in m.PARENTS}, [])[0])


class Arms(unittest.TestCase):
    def test_cands(self):
        self.assertEqual(m.cand(48500, REF), 'm106_bomb_of_48500')
        self.assertEqual(m.cand(48500, ARM), 'm137_comb_of_48500')
        self.assertEqual(m.who_of_arm('m137_comb_of_48700'), ARM)
        with self.assertRaises(ValueError):
            m.who_of_arm('m121_comb_of_48600')

    def test_models(self):
        self.assertEqual(m.model_path(m.cand(48600, ARM)), m.m115.model_path('m111_late_of_48600'))
        self.assertEqual(m.model_path(m.cand(48600, REF)), m._PRISTINE['model_path']('m106_bomb_of_48600'))
        for p in m.PARENTS:
            self.assertEqual(m.committed_model_sha(m.cand(p, REF)), m._PRISTINE['B89_SHA'][p])

    def test_binding(self):
        m.bind()
        self.assertEqual(m.m112.TASK_ID, 'M137')
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)
        self.assertEqual(m.m112.GROUPS, ('s1l', 's4n', 's3h'))
        self.assertEqual(m.m112.STAGES['s3h'][:3], (3, 3, 20_000))
        self.assertEqual(m.m112.STAGES['s1l'][:2], (1, 4))
        self.assertEqual(m.m112.STAGES['s4n'][:2], (4, 2))


class Seeds(unittest.TestCase):
    def test_val_and_dev(self):
        evs = [PRE]
        a = m.cand(48500, ARM)
        self.assertTrue(m.seed_allowed(ns(a, 1, 4, 158000), evs))
        self.assertTrue(m.seed_allowed(ns(m.cand(48500, REF), 3, 3, 158207), evs))
        self.assertFalse(m.seed_allowed(ns(a, 1, 4, 158100), evs))           # S4N seed on S1L
        self.assertFalse(m.seed_allowed(ns(a, 1, 4, 158000), []))             # no prereg
        self.assertFalse(m.seed_allowed(ns(a, 1, 4, 43000), evs))             # sealed
        self.assertFalse(m.seed_allowed(ns(a, 1, 4, 42152, dev=True), evs))   # no CP1 gate
        ev2 = [PRE, cp1_event('succeeded', ['s1l'])]
        self.assertTrue(m.seed_allowed(ns(a, 1, 4, 42152, dev=True), ev2))
        self.assertFalse(m.seed_allowed(ns(a, 4, 2, 42152, dev=True), ev2))   # row not open
        self.assertFalse(m.seed_allowed(ns(m.cand(48500, REF), 1, 4, 42152, dev=True), ev2))   # REF never on dev

    def test_identity_and_pipeline(self):
        self.assertTrue(m.seed_allowed(ns(m.cand(48600, REF), 1, 4, 42152, identity=True), []))
        self.assertTrue(m.seed_allowed(ns(m.cand(48600, REF), 3, 3, 42152, identity=True), []))
        self.assertTrue(m.seed_allowed(ns(m.cand(48600, ARM), 3, 2, 42152, identity=True), []))
        self.assertFalse(m.seed_allowed(ns(m.cand(48500, ARM), 3, 2, 42152, identity=True), []))
        self.assertTrue(m.seed_allowed(ns(m.cand(48600, ARM), 4, 2, 158991, check=True), []))
        self.assertFalse(m.seed_allowed(ns(m.cand(48600, REF), 4, 2, 158991, check=True), []))
        self.assertFalse(m.seed_allowed(ns(m.cand(48600, ARM), 3, 2, 158992, check=True), []))   # s3n no pipeline

    def test_blocks(self):
        seeds = [s for g in m.GROUPS for s in m.STAGES[g][3]] + m.PIPELINE_SEEDS
        self.assertTrue(all(158000 <= s <= 158999 for s in seeds))
        self.assertEqual(len(set(seeds)), 27)
        self.assertFalse(any(u[0] <= 158999 and 158000 <= u[1] for u in m.USED))

    def test_identities(self):
        self.assertEqual(sorted(m.IDENTITIES), ['arm_s3n', 'ref_s1l', 'ref_s3h', 'ref_s4n'])
        self.assertIn('m113-cp2', str(m.IDENTITIES['ref_s4n'][4]))
        self.assertIn('m117-cp2', str(m.IDENTITIES['ref_s3h'][4]))
        self.assertIn('m121-cp2', str(m.IDENTITIES['arm_s3n'][4]))

    def test_specs(self):
        s = m.run_specs('cp1', 48500)
        self.assertEqual(len(s), 48)
        self.assertEqual(m.CP1_JOB_WORST, 960_720)
        s2 = m.run_specs('cp2', 48500, ['s3h'])
        self.assertEqual(len(s2), 16)
        self.assertTrue(all(x[1] == m.cand(48500, ARM) and x[5] for x in s2))


if __name__ == '__main__':
    unittest.main()
