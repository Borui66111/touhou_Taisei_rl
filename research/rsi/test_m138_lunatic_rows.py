"""Tests for research/rsi/m138_lunatic_rows.py (M138: M136's pinned driver rebound to S2L / S4L / S3L): binding and pins,
criteria from brief 2026-12-15 lane B, final verdicts, budget lines, CP2 launch, seed gate, identities. Imports only; no
native library."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m138_lunatic_rows as m  # noqa: E402

d, K1, K2 = m.m136, m.K1, m.K2
PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M138 preregistration (lane B)'}


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity,
                              check=check, arm=arm)


def cp1_event(status, rows, chosen, task='M138'):
    return {'event_id': 'T-2', 'kind': 'measurement', 'status': status, 'intervention': f'{task} CP1 (lane B)',
            'metrics': {'task': task, 'checkpoint': 'CP1', 'cp2_rows': rows, 'chosen_stack': chosen}}


def c(a, b):
    return {K1: a, K2: b}


class Binding(unittest.TestCase):
    def test_pins_and_names(self):
        m.check_m136()
        d.check_pins()
        self.assertEqual((d.TASK_ID, m.m112.TASK_ID), ('M138', 'M138'))
        self.assertEqual(m.m112.GROUPS, ('s2l', 's4l', 's3l'))
        self.assertEqual([m.m112.STAGES[g][:3] for g in m.GROUPS], [(2, 4, 20_000), (4, 4, 20_000), (3, 4, 20_000)])
        self.assertEqual(m.m112.ME[-1], str(HERE / 'm138_lunatic_rows.py'))
        self.assertEqual(d.ME, m.ME)
        self.assertEqual(m.m112.OUT_DIR, m.OUT_DIR)
        self.assertIs(m.m112.seed_scan, m.seed_scan)
        d.bind()                                            # what every child does again: stays on M138
        self.assertEqual((m.m112.TASK_ID, m.m112.SCAN_BLOCK), ('M138', (167000, 167999)))

    def test_stacks_are_m136s(self):
        self.assertEqual(d.ALL_CANDS, [f'm106_bomb_of_{p}' for p in (48500, 48600, 48700)]
                         + [f'm136_comb_of_{p}' for p in (48500, 48600, 48700)])
        self.assertIn('cp2_model_phase89.pt', str(d.model_path('m106_bomb_of_48600')))
        self.assertEqual(d.model_path('m136_comb_of_48600'), d.m115.model_path('m111_late_of_48600'))

    def test_m136_modes_refused(self):
        with self.assertRaises(SystemExit):
            m.main(['m136-cp1'])


class Rules(unittest.TestCase):
    def cp1(self, cl, mv=None, gen=True):
        return d.cp1_rule(cl, mv or {g: c(F(1), F(1)) for g in m.GROUPS}, gen)

    def test_cp1(self):
        cl = {'s2l': c(0, 1), 's4l': c(0, 0), 's3l': c(2, 2)}
        r = self.cp1(cl, {'s2l': c(F(9), F(1)), 's4l': c(F(1), F(1)), 's3l': c(F(1), F(2))})
        self.assertEqual(r['cp2_rows'], ['s2l', 's3l'])
        self.assertEqual(r['chosen_stack'], {'s2l': K2, 's4l': K1, 's3l': K2})
        self.assertEqual(r['closed_row_verdicts'], {'s4l': 'FALSIFIED'})
        self.assertEqual((r['verdict'], r['self_continue'], r['thresholds']), ('OPEN_CP2', True, {'open_min_clears': 1}))
        self.assertEqual(self.cp1({g: c(1, 1) for g in m.GROUPS})['chosen_stack'], {g: K1 for g in m.GROUPS})
        self.assertFalse(self.cp1(cl, gen=False)['self_continue'])
        z = self.cp1({g: c(0, 0) for g in m.GROUPS})
        self.assertEqual((z['verdict'], z['self_continue']), ('FALSIFIED', False))

    def test_cp2(self):
        for g in m.GROUPS:
            self.assertEqual(d.row_cp2(g, 3, True, True)['verdict'], 'SUPPORTED')
            self.assertEqual(d.row_cp2(g, 3, False, True)['verdict'], 'INDETERMINATE')
            self.assertEqual(d.row_cp2(g, 9, True, False)['verdict'], 'INDETERMINATE')
            self.assertEqual(d.row_cp2(g, 2, True, True)['verdict'], 'FALSIFIED')

    def test_final(self):
        cp1 = {'closed_row_verdicts': {'s4l': 'FALSIFIED'}}
        f = d.final_verdicts(cp1, {'s2l': {'verdict': 'SUPPORTED'}, 's3l': {'verdict': 'FALSIFIED'}})
        self.assertEqual((f['H138'], f['first_capability_rows']), ('SUPPORTED', ['s2l']))
        self.assertEqual(d.final_verdicts(cp1, {g: {'verdict': 'FALSIFIED'} for g in ('s2l', 's3l')})['H138'], 'FALSIFIED')
        self.assertEqual(d.final_verdicts(cp1, {'s2l': {'verdict': 'FALSIFIED'}})['H138'], 'INCOMPLETE')
        self.assertEqual(d.final_verdicts(cp1, {'s2l': {'verdict': 'FALSIFIED'},
                                                's3l': {'verdict': 'INDETERMINATE'}})['H138'], 'INDETERMINATE')


class Budget(unittest.TestCase):
    def test_lines(self):
        s = d.run_specs('cp1', 48500)
        self.assertEqual((len(s), sum(x[6] for x in s), d.CP1_JOB_STOP), (48, 960_720, 960_720))
        self.assertEqual([x[:2] for x in s[:2]], [('s2l', 'm106_bomb_of_48500'), ('s2l', 'm136_comb_of_48500')])
        self.assertTrue(all(x[3] == 4 and not x[5] for x in s))
        s2 = d.run_specs('cp2', 48700, {'s3l': K1, 's2l': K2})
        self.assertEqual((len(s2), s2[0][:2], s2[1][:2]),
                         (32, ('s2l', 'm136_comb_of_48700'), ('s3l', 'm106_bomb_of_48700')))

    def test_launch(self):
        rows = {g: K1 for g in m.GROUPS}
        by = {p: {(g, K1): 100_000 for g in m.GROUPS} for p in m.PARENTS}
        ok, stop, proj, worst = d.cp2_launch(2_000_000, by, rows)
        self.assertEqual((ok, stop, proj[48500], worst), (True, 960_720, F(630_000), 960_720))
        ok, stop, _, _ = d.cp2_launch(3_230_000, by, rows)
        self.assertEqual((ok, stop), (True, (5_400_000 - 3_230_000 - 60_045) // 3))
        self.assertFalse(d.cp2_launch(3_600_000, by, rows)[0])


class Seeds(unittest.TestCase):
    def test_val_check_identity(self):
        ok = m.m112.seed_allowed
        self.assertTrue(ok(ns('m106_bomb_of_48500', 2, 4, 167000), [PRE]))
        self.assertTrue(ok(ns('m136_comb_of_48700', 3, 4, 167207), [PRE]))
        self.assertFalse(ok(ns('m136_comb_of_48700', 3, 4, 167207), []))                # no prereg
        self.assertFalse(ok(ns('m136_comb_of_48700', 3, 4, 167207),
                            [dict(PRE, intervention='M136 preregistration')]))          # another task's prereg
        self.assertFalse(ok(ns('m136_comb_of_48700', 3, 3, 167207), [PRE]))             # Hard
        self.assertFalse(ok(ns('m136_comb_of_48700', 1, 4, 167000), [PRE]))             # S1L identity-only
        self.assertFalse(ok(ns('m136_comb_of_48700', 2, 4, 43048), [PRE]))              # sealed
        self.assertTrue(ok(ns('m106_bomb_of_48600', 4, 4, 167991, check=True), []))
        self.assertFalse(ok(ns('m106_bomb_of_48600', 4, 4, 167990, check=True), []))
        self.assertTrue(ok(ns('m106_bomb_of_48600', 1, 4, 42152, identity=True), []))
        self.assertTrue(ok(ns('m136_comb_of_48600', 5, 1, 42152, identity=True), []))
        self.assertFalse(ok(ns('m106_bomb_of_48600', 4, 2, 42152, identity=True), []))  # M136's identity, not ours

    def test_dev_gate(self):
        ok, ch = m.m112.seed_allowed, {'s2l': K2, 's4l': K1, 's3l': K1}
        dev = ns('m136_comb_of_48500', 2, 4, 42152, dev=True)
        self.assertFalse(ok(dev, [PRE]))
        self.assertTrue(ok(dev, [PRE, cp1_event('succeeded', ['s2l'], ch)]))
        self.assertFalse(ok(dev, [PRE, cp1_event('succeeded', ['s2l'], ch, task='M136')]))
        self.assertFalse(ok(dev, [PRE, cp1_event('review_required', ['s2l'], ch)]))
        self.assertFalse(ok(ns('m106_bomb_of_48500', 2, 4, 42152, dev=True), [PRE, cp1_event('succeeded', ['s2l'], ch)]))
        self.assertFalse(ok(ns('m106_bomb_of_48500', 4, 4, 42152, dev=True), [PRE, cp1_event('succeeded', ['s2l'], ch)]))

    def test_block_and_identities(self):
        allv = [s for g in m.GROUPS for s in m.STAGES[g][3]] + list(m.PIPE.values())
        self.assertEqual(len(set(allv)), 27)
        self.assertTrue(all(167000 <= s <= 167999 for s in allv))
        self.assertIn('m113-cp2-20261212/cp2-48600/cp2/s1l/m106_bomb_of_48600/bomb/42152', str(m.IDENTITIES['k1_s1l'][4]))
        self.assertIn('/s5e/m121_comb_of_48600/', str(m.IDENTITIES['k2_s5e'][4]))


if __name__ == '__main__':
    unittest.main()
