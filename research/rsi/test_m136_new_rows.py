"""Tests for research/rsi/m136_new_rows.py (M136: per-row stack choice, CP1 / CP2 row rules from brief 2026-12-14-f,
final verdicts, CP2 job specs and launch rule, stacks / candidates / model gates, M112 binding isolation, seed gate incl.
the CP2 row/stack gate and Amendment A, identities). Needs the pinned M112 / M115 / M121 drivers (imports only; no
native library)."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m136_new_rows as m  # noqa: E402

K1, K2 = m.K1, m.K2


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity,
                              check=check, arm=arm)


PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M136 preregistration (lane B)'}


def cp1_event(status, rows, chosen, eid='T-2'):
    return {'event_id': eid, 'kind': 'measurement', 'status': status, 'intervention': 'M136 CP1 (lane B)',
            'metrics': {'task': 'M136', 'checkpoint': 'CP1', 'cp2_rows': rows, 'chosen_stack': chosen}}


def c(a, b):
    return {K1: a, K2: b}


class Choice(unittest.TestCase):
    def test_more_clears(self):
        self.assertEqual(m.choose_stack(c(3, 2), c(1, 9)), K1)
        self.assertEqual(m.choose_stack(c(2, 3), c(9, 1)), K2)

    def test_tie_mean_then_k1(self):
        self.assertEqual(m.choose_stack(c(2, 2), c(F(10), F(11))), K2)
        self.assertEqual(m.choose_stack(c(2, 2), c(F(12), F(11))), K1)
        self.assertEqual(m.choose_stack(c(0, 0), c(F(5), F(5))), K1)


class RowRules(unittest.TestCase):
    def test_new_rows(self):
        for g in m.NEW_ROWS:
            self.assertEqual(m.row_cp1(g, c(0, 1), c(1, 1))['verdict'], 'OPEN')
            self.assertEqual(m.row_cp1(g, c(0, 1), c(1, 1))['chosen'], K2)
            self.assertEqual(m.row_cp1(g, c(0, 0), c(9, 1))['verdict'], 'FALSIFIED')

    def test_s1h(self):
        self.assertEqual(m.row_cp1('s1h', c(14, 3), c(1, 1))['verdict'], 'OPEN')
        self.assertEqual(m.row_cp1('s1h', c(13, 13), c(1, 2))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.row_cp1('s1h', c(10, 2), c(1, 2))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.row_cp1('s1h', c(9, 9), c(1, 2))['verdict'], 'FALSIFIED')

    def test_cp1_aggregate(self):
        cl = {'s2h': c(0, 2), 's4h': c(0, 0), 's5n': c(1, 0), 's1h': c(15, 12)}
        mv = {g: c(F(1), F(1)) for g in m.GROUPS}
        r = m.cp1_rule(cl, mv, True)
        self.assertEqual(r['cp2_rows'], ['s2h', 's5n', 's1h'])
        self.assertEqual(r['chosen_stack'], {'s2h': K2, 's4h': K1, 's5n': K1, 's1h': K1})
        self.assertEqual(r['closed_row_verdicts'], {'s4h': 'FALSIFIED'})
        self.assertEqual((r['verdict'], r['self_continue']), ('OPEN_CP2', True))
        self.assertFalse(m.cp1_rule(cl, mv, False)['self_continue'])                      # integrity stop
        r2 = m.cp1_rule(dict(cl, s1h=c(11, 3)), mv, True)                                 # INDETERMINATE row stops
        self.assertEqual((r2['verdict'], r2['self_continue'], r2['indeterminate_rows']),
                         ('OPEN_STOP_REVIEW', False, ['s1h']))
        z = {g: c(0, 0) for g in m.GROUPS}
        self.assertEqual(m.cp1_rule(z, mv, True)['verdict'], 'FALSIFIED')
        self.assertEqual(m.cp1_rule(dict(z, s1h=c(12, 0)), mv, True)['verdict'], 'NO_ROW_OPENS')

    def test_cp2(self):
        self.assertEqual(m.row_cp2('s2h', 3, True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(m.row_cp2('s2h', 3, True, False)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.row_cp2('s2h', 5, False, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.row_cp2('s5n', 2, True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(m.row_cp2('s1h', 29, True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(m.row_cp2('s1h', 28, True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.row_cp2('s1h', 27, True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.row_cp2('s1h', 26, True, True)['verdict'], 'FALSIFIED')

    def test_final(self):
        cp1 = {'closed_row_verdicts': {'s4h': 'FALSIFIED'}}
        f = m.final_verdicts(cp1, {'s2h': {'verdict': 'SUPPORTED'}, 's5n': {'verdict': 'FALSIFIED'},
                                   's1h': {'verdict': 'INDETERMINATE'}})
        self.assertEqual((f['H136'], f['first_capability_rows'], f['s1h_supported']), ('SUPPORTED', ['s2h'], False))
        f2 = m.final_verdicts({'closed_row_verdicts': {g: 'FALSIFIED' for g in m.GROUPS}}, {})
        self.assertEqual(f2['H136'], 'FALSIFIED')
        f3 = m.final_verdicts(cp1, {'s2h': {'verdict': 'FALSIFIED'}})
        self.assertEqual(f3['H136'], 'INCOMPLETE')
        f4 = m.final_verdicts(cp1, {'s2h': {'verdict': 'FALSIFIED'}, 's5n': {'verdict': 'FALSIFIED'},
                                    's1h': {'verdict': 'INDETERMINATE'}})
        self.assertEqual(f4['H136'], 'INDETERMINATE')


class Budget(unittest.TestCase):
    def test_lines(self):
        self.assertEqual(m.CP1_JOB_WORST, 1_440_960)
        self.assertLessEqual(m.CP1_JOB_WORST, m.CP1_JOB_STOP)
        self.assertEqual(m.CP2_JOB_LINE, 1_440_960)
        self.assertLessEqual(m.CHECKS_LIMIT + 3 * m.CP1_JOB_STOP, m.TOTAL_HARD_STOP)
        self.assertEqual(len(m.run_specs('cp1', 48500)), 64)
        self.assertEqual(m.run_specs('cp1', 48500)[0][:2], ('s2h', 'm106_bomb_of_48500'))
        self.assertEqual(m.run_specs('cp1', 48500)[1][:2], ('s2h', 'm136_comb_of_48500'))
        self.assertEqual(m.run_specs('cp1', 48500)[4][6], 30_015)                         # s5n worst

    def test_cp2_specs_and_launch(self):
        rows = {'s1h': K1, 's2h': K2}
        self.assertEqual(m.cp2_job_specs(rows), [('s2h', K2), ('s1h', K1)])
        s = m.run_specs('cp2', 48600, rows)
        self.assertEqual(len(s), 32)
        self.assertEqual([x[1] for x in s[:2]], ['m136_comb_of_48600', 'm106_bomb_of_48600'])
        by = {p: {('s2h', K2): 100_000, ('s1h', K1): 150_000, ('s2h', K1): 9_999_999} for p in m.PARENTS}
        ok, stop, proj, worst = m.cp2_launch(4_000_000, by, rows)
        self.assertEqual(worst, 16 * 2 * 20_015)
        self.assertTrue(ok)
        self.assertEqual(stop, worst)
        self.assertEqual(proj[48500], F(525_000))
        ok2, stop2, _, _ = m.cp2_launch(6_500_000, by, rows)
        self.assertFalse(ok2)                                                             # projection above the stop
        self.assertEqual(stop2, (7_200_000 - 6_500_000 - 2 * 20_015) // 3)
        self.assertFalse(m.cp2_launch(0, by, {})[0])


class Stacks(unittest.TestCase):
    def test_cands(self):
        self.assertEqual(m.who_of_arm('m106_bomb_of_48600'), K1)
        self.assertEqual(m.who_of_arm('m136_comb_of_48700'), K2)
        with self.assertRaises(ValueError):
            m.who_of_arm('m121_comb_of_48600')
        self.assertIs(m._m112_who('m106_bomb_of_48500'), m._PRISTINE['B89'])
        self.assertIs(m._m112_who('m136_comb_of_48500'), m._PRISTINE['B89'])

    def test_models(self):
        self.assertEqual(m.model_path('m106_bomb_of_48600'), m._PRISTINE['model_path']('m106_bomb_of_48600'))
        self.assertIn('cp2_model_phase89.pt', str(m.model_path('m106_bomb_of_48600')))
        self.assertEqual(m.model_path('m136_comb_of_48600'), m.m115.model_path('m111_late_of_48600'))

    def test_binding(self):
        m.bind()
        self.assertEqual(m.m112.TASK_ID, 'M136')
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)
        self.assertIs(m.m112.who_of, m._m112_who)
        self.assertEqual(m.m112.STAGES['s5n'][:3], (5, 2, 30_000))
        self.assertEqual(m.m112.STAGES['s2h'][:3], (2, 3, 20_000))
        self.assertEqual(m.m112.GROUPS, ('s2h', 's4h', 's5n', 's1h'))
        self.assertEqual(m.m112.group_of(4, 2), 's4n')                  # identity-only groups
        self.assertEqual(m.m112.group_of(5, 1), 's5e')
        self.assertEqual(m.m112.ALL_CANDS, m.ALL_CANDS)
        self.assertEqual(m.m112.EP_WORST, m._PRISTINE['EP_WORST'])

    def test_pins(self):
        m.check_pins()
        self.assertEqual(m.FULL_PINS['m112_b89_combo.py'][:8], '4f580ac7')
        self.assertEqual(m.FULL_PINS['m121_combined_fork.py'][:8], '4c46d14c')
        self.assertEqual(m.PIN_PREFIX['m113_b89_frontier.py'], '11552eb2')
        self.assertEqual(m.PIN_PREFIX['m117_s3h_confirm.py'], 'af9fcfd1')


class Seeds(unittest.TestCase):
    def test_val(self):
        self.assertTrue(m.seed_allowed(ns('m106_bomb_of_48500', 2, 3, 166000), [PRE]))
        self.assertTrue(m.seed_allowed(ns('m136_comb_of_48500', 5, 2, 166207), [PRE]))
        self.assertTrue(m.seed_allowed(ns('m136_comb_of_48700', 1, 3, 166307), [PRE]))
        self.assertFalse(m.seed_allowed(ns('m136_comb_of_48500', 5, 2, 166207), []))          # no prereg
        self.assertFalse(m.seed_allowed(ns('m136_comb_of_48500', 4, 3, 166000), [PRE]))       # S2H seed on S4H
        self.assertFalse(m.seed_allowed(ns('m136_comb_of_48500', 4, 2, 166100), [PRE]))       # S4N identity-only
        self.assertFalse(m.seed_allowed(ns('m136_comb_of_48500', 2, 3, 43000), [PRE]))        # sealed
        self.assertFalse(m.seed_allowed(ns('m121_comb_of_48500', 2, 3, 166000), [PRE]))       # foreign cand
        self.assertFalse(m.seed_allowed(ns('m106_bomb_of_48500', 2, 3, 166000, arm='s30f'), [PRE]))

    def test_check_and_identity(self):
        self.assertTrue(m.seed_allowed(ns('m136_comb_of_48600', 2, 3, 166990, check=True), []))
        self.assertTrue(m.seed_allowed(ns('m106_bomb_of_48600', 5, 2, 166992, check=True), []))
        self.assertFalse(m.seed_allowed(ns('m106_bomb_of_48600', 5, 2, 166990, check=True), []))   # wrong row seed
        self.assertFalse(m.seed_allowed(ns('m106_bomb_of_48500', 1, 3, 166993, check=True), []))   # lineage 48600
        self.assertTrue(m.seed_allowed(ns('m106_bomb_of_48600', 4, 2, 42152, identity=True), []))
        self.assertTrue(m.seed_allowed(ns('m136_comb_of_48600', 5, 1, 42152, identity=True), []))
        self.assertFalse(m.seed_allowed(ns('m136_comb_of_48600', 4, 2, 42152, identity=True), []))
        self.assertFalse(m.seed_allowed(ns('m106_bomb_of_48500', 4, 2, 42152, identity=True), []))

    def test_dev(self):
        self.assertFalse(m.seed_allowed(ns('m136_comb_of_48500', 2, 3, 42152, dev=True), [PRE]))
        ch = {'s2h': K2, 's4h': K1, 's5n': K1, 's1h': K1}
        evs = [PRE, cp1_event('succeeded', ['s2h', 's1h'], ch)]
        self.assertEqual(m.cp2_rows(evs), {'s2h': K2, 's1h': K1})
        self.assertTrue(m.seed_allowed(ns('m136_comb_of_48500', 2, 3, 42152, dev=True), evs))
        self.assertFalse(m.seed_allowed(ns('m106_bomb_of_48500', 2, 3, 42152, dev=True), evs))  # not the chosen
        self.assertTrue(m.seed_allowed(ns('m106_bomb_of_48700', 1, 3, 42167, dev=True), evs))
        self.assertFalse(m.seed_allowed(ns('m106_bomb_of_48500', 4, 3, 42152, dev=True), evs))  # S4H not opened
        self.assertFalse(m.seed_allowed(ns('m136_comb_of_48500', 2, 3, 42168, dev=True), evs))
        rev = [PRE, cp1_event('review_required', ['s2h'], ch)]
        self.assertEqual(m.cp2_rows(rev), {})
        amend = {'event_id': 'T-3', 'kind': 'experiment_plan', 'intervention': 'M136 Amendment A (lane B)',
                 'parent_ids': ['T-2']}
        self.assertEqual(m.cp2_rows(rev + [amend]), {'s2h': K2})
        self.assertEqual(m.cp2_rows(rev + [dict(amend, parent_ids=['T-9'])]), {})

    def test_identities(self):
        self.assertEqual(sorted(m.IDENTITIES), ['k1_s4n', 'k2_s5e'])
        self.assertIn('m113-cp2-20261212', str(m.IDENTITIES['k1_s4n'][4]))
        self.assertIn('m106_bomb_of_48600', str(m.IDENTITIES['k1_s4n'][4]))
        self.assertIn('m121_comb_of_48600', str(m.IDENTITIES['k2_s5e'][4]))
        self.assertIn('/s5e/', str(m.IDENTITIES['k2_s5e'][4]))

    def test_block(self):
        blocks = [v[3] for g, v in m.STAGES.items() if g in m.GROUPS]
        allv = [s for b in blocks for s in b] + list(m.PIPE.values())
        self.assertTrue(all(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1] for s in allv))
        self.assertEqual(len(set(allv)), 36)


if __name__ == '__main__':
    unittest.main()
