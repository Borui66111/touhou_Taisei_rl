"""Tests for research/rsi/m132_old_rows.py (M132: CP1 / CP2 per-stage rules from brief 2026-12-14-d, final verdicts,
CP2 job specs and launch rule, arms / candidates / model gates, M112 binding isolation, seed gate, identities, seed-scan
excusal). Needs the pinned M112 / M115 / M121 drivers (imports only; no native library)."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m132_old_rows as m  # noqa: E402


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity,
                              check=check, arm=arm)


PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M132 preregistration (lane A)'}


def cp1_event(status, stages):
    return {'event_id': 'T-2', 'kind': 'measurement', 'status': status, 'intervention': 'M132 CP1 (lane A)',
            'metrics': {'task': 'M132', 'checkpoint': 'CP1', 'cp2_stages': stages}}


class StageRules(unittest.TestCase):
    def test_cp1_open(self):
        r = m.stage_cp1_rule([104] * 4, [100] * 4, 5, 5)
        self.assertEqual((r['verdict'], r['ratio']), ('OPEN', F(104, 100)))
        self.assertEqual(m.stage_cp1_rule([120] * 4, [100] * 4, 6, 5)['verdict'], 'OPEN')

    def test_cp1_borderline(self):
        self.assertEqual(m.stage_cp1_rule([103] * 4, [100] * 4, 5, 5)['verdict'], 'BORDERLINE')    # ratio < 1.04
        self.assertEqual(m.stage_cp1_rule([110] * 4, [100] * 4, 4, 5)['verdict'], 'BORDERLINE')    # clears REF - 1
        self.assertEqual(m.stage_cp1_rule([100] * 4, [100] * 4, 4, 5)['verdict'], 'BORDERLINE')    # ratio = 1.00

    def test_cp1_falsified(self):
        self.assertEqual(m.stage_cp1_rule([99] * 4, [100] * 4, 9, 5)['verdict'], 'FALSIFIED')     # ratio < 1.00
        self.assertEqual(m.stage_cp1_rule([130] * 4, [100] * 4, 3, 5)['verdict'], 'FALSIFIED')    # clears REF - 2

    def test_cp1_aggregate(self):
        v = {g: {m.REF: [100] * 4, m.ARM: [x] * 4} for g, x in zip(m.GROUPS, (110, 101, 95))}
        c = {g: {m.REF: 5, m.ARM: 5} for g in m.GROUPS}
        r = m.cp1_rule(v, c, True)
        self.assertEqual(r['cp2_stages'], ['s3e'])
        self.assertEqual(r['verdict'], 'OPEN_CP2')
        self.assertTrue(r['self_continue'])
        self.assertEqual(r['closed_stage_verdicts'], {'s2n': 'INDETERMINATE', 's4e': 'FALSIFIED'})
        self.assertFalse(m.cp1_rule(v, c, False)['self_continue'])                               # integrity stop
        v2 = {g: {m.REF: [100] * 4, m.ARM: [95] * 4} for g in m.GROUPS}
        self.assertEqual(m.cp1_rule(v2, c, True)['verdict'], 'FALSIFIED')
        v3 = dict(v2, s3e={m.REF: [100] * 4, m.ARM: [101] * 4})
        r3 = m.cp1_rule(v3, c, True)
        self.assertEqual((r3['verdict'], r3['self_continue']), ('NO_STAGE_OPENS', False))

    def test_cp2(self):
        ok = m.stage_cp2_rule([102] * 4, [100] * 4, 41, 38, True, True)
        self.assertEqual(ok['verdict'], 'SUPPORTED')
        self.assertEqual(m.stage_cp2_rule([102] * 4, [100] * 4, 40, 38, True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.stage_cp2_rule([101] * 4, [100] * 4, 41, 38, True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.stage_cp2_rule([120] * 4, [100] * 4, 41, 38, False, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.stage_cp2_rule([120] * 4, [100] * 4, 41, 38, True, False)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.stage_cp2_rule([120] * 4, [100] * 4, 37, 38, True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(m.stage_cp2_rule([97] * 4, [100] * 4, 45, 38, True, True)['verdict'], 'FALSIFIED')

    def test_final_verdicts(self):
        cp1 = {'closed_stage_verdicts': {'s2n': 'INDETERMINATE', 's4e': 'FALSIFIED'}}
        self.assertEqual(m.final_verdicts(cp1, {'s3e': {'verdict': 'SUPPORTED'}}),
                         {'s3e': 'SUPPORTED', 's2n': 'INDETERMINATE', 's4e': 'FALSIFIED'})
        self.assertEqual(m.final_verdicts(cp1, {})['s3e'], 'INCOMPLETE')


class Launch(unittest.TestCase):
    def test_job_specs(self):
        self.assertEqual(m.cp2_job_specs(['s3e', 's2n', 's4e']),
                         [('s3e', m.REF), ('s3e', m.ARM), ('s2n', m.ARM), ('s4e', m.ARM)])
        self.assertEqual(m.cp2_job_specs(['s4e']), [('s4e', m.ARM)])
        self.assertEqual(m.CP1_JOB_WORST, 960_720)
        self.assertEqual(m.CP2_JOB_LINE, 1_280_960)

    def test_launch(self):
        by = {p: {('s3e', m.REF): 100_000, ('s3e', m.ARM): 110_000, ('s2n', m.ARM): 90_000} for p in m.PARENTS}
        ok, stop, proj, worst = m.cp2_launch(2_000_000, by, ['s3e', 's2n'])
        self.assertTrue(ok)
        self.assertEqual(worst, 16 * 3 * 20_015)
        self.assertEqual(stop, worst)
        self.assertEqual(proj[48500], 2 * F(300_000) * F(105, 100))
        self.assertFalse(m.cp2_launch(5_000_000, by, ['s3e', 's2n'])[0])               # budget
        big = {p: {('s4e', m.ARM): 400_000} for p in m.PARENTS}
        self.assertFalse(m.cp2_launch(1_000_000, big, ['s4e'])[0])                     # projection 840k > 320k
        self.assertFalse(m.cp2_launch(1_000_000, by, [])[0])

    def test_run_specs(self):
        s = m.run_specs('cp1', 48600)
        self.assertEqual(len(s), 48)
        self.assertEqual([x[1] for x in s[:2]], ['m75_arm_of_48600', 'm132_comb_of_48600'])
        self.assertEqual(s[0][:5], ('s3e', 'm75_arm_of_48600', 3, 1, 156000))
        d = m.run_specs('cp2', 48500, ['s3e', 's4e'])
        self.assertEqual(len(d), 48)
        self.assertTrue(all(x[5] for x in d))
        self.assertEqual({(x[0], m.who_of_arm(x[1])) for x in d}, {('s3e', m.REF), ('s3e', m.ARM), ('s4e', m.ARM)})


class Arms(unittest.TestCase):
    def test_candidates(self):
        self.assertEqual(m.who_of_arm('m75_arm_of_48500'), m.REF)
        self.assertEqual(m.who_of_arm('m132_comb_of_48700'), m.ARM)
        with self.assertRaises(ValueError):
            m.who_of_arm('m121_comb_of_48600')
        self.assertEqual(m._m112_who('m75_arm_of_48500'), m._PRISTINE['REF'])
        self.assertEqual(m._m112_who('m132_comb_of_48500'), m._PRISTINE['B89'])

    def test_models(self):
        self.assertEqual(m.model_path('m132_comb_of_48600'), m.m115.model_path('m111_late_of_48600'))
        self.assertEqual(m.model_path('m75_arm_of_48600'), m._PRISTINE['model_path']('m75_arm_of_48600'))
        self.assertIn('m111_late_of_48600', str(m.model_path('m132_comb_of_48600')))

    def test_binding(self):
        m.bind()
        self.assertEqual(m.m112.TASK_ID, 'M132')
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)
        self.assertIs(m.m112.who_of, m._m112_who)
        self.assertEqual(m.m112.STAGES['s4e'][:3], (4, 1, 20_000))
        self.assertEqual(m.m112.GROUPS, ('s3e', 's2n', 's4e'))
        self.assertEqual(m.m112.group_of(3, 2), 's3n')                  # identity-only group
        self.assertEqual(m.m112.ALL_CANDS, m.ALL_CANDS)

    def test_pins(self):
        m.check_pins()
        self.assertEqual(m.FULL_PINS['m121_combined_fork.py'][:8], '4c46d14c')
        self.assertEqual(m.FULL_PINS['m103_new_stages_bomb.py'][:8], 'd87ef01e')
        self.assertEqual(m.FULL_PINS['m107_s24_normal_bomb.py'][:8], 'e1bb8f7d')
        self.assertEqual(m.FULL_PINS['m100_s3_bomb.py'][:8], '648205c6')


class Seeds(unittest.TestCase):
    def test_val(self):
        self.assertTrue(m.seed_allowed(ns('m75_arm_of_48500', 3, 1, 156000), [PRE]))
        self.assertTrue(m.seed_allowed(ns('m132_comb_of_48500', 4, 1, 156207), [PRE]))
        self.assertFalse(m.seed_allowed(ns('m132_comb_of_48500', 4, 1, 156207), []))          # no prereg
        self.assertFalse(m.seed_allowed(ns('m132_comb_of_48500', 4, 1, 156100), [PRE]))       # S2N seed on S4E
        self.assertFalse(m.seed_allowed(ns('m132_comb_of_48500', 3, 2, 156000), [PRE]))       # S3N not a group
        self.assertFalse(m.seed_allowed(ns('m132_comb_of_48500', 3, 1, 43000), [PRE]))        # sealed
        self.assertFalse(m.seed_allowed(ns('m121_comb_of_48500', 3, 1, 156000), [PRE]))       # foreign cand
        self.assertFalse(m.seed_allowed(ns('m75_arm_of_48500', 3, 1, 156000, arm='s30f'), [PRE]))

    def test_check_and_identity(self):
        self.assertTrue(m.seed_allowed(ns('m132_comb_of_48600', 2, 2, 156991, check=True), []))
        self.assertFalse(m.seed_allowed(ns('m75_arm_of_48600', 2, 2, 156991, check=True), []))   # pipeline ARM only
        self.assertTrue(m.seed_allowed(ns('m75_arm_of_48600', 4, 1, 42152, identity=True), []))
        self.assertTrue(m.seed_allowed(ns('m75_arm_of_48600', 3, 1, 125000, identity=True), []))
        self.assertTrue(m.seed_allowed(ns('m132_comb_of_48600', 3, 2, 42152, identity=True), []))
        self.assertFalse(m.seed_allowed(ns('m132_comb_of_48600', 4, 1, 42152, identity=True), []))
        self.assertFalse(m.seed_allowed(ns('m75_arm_of_48500', 4, 1, 42152, identity=True), []))

    def test_dev(self):
        self.assertFalse(m.seed_allowed(ns('m132_comb_of_48500', 3, 1, 42152, dev=True), [PRE]))
        evs = [PRE, cp1_event('succeeded', ['s3e', 's4e'])]
        self.assertEqual(m.cp2_stages(evs), ['s3e', 's4e'])
        self.assertTrue(m.seed_allowed(ns('m132_comb_of_48500', 3, 1, 42152, dev=True), evs))
        self.assertTrue(m.seed_allowed(ns('m75_arm_of_48500', 3, 1, 42167, dev=True), evs))     # REF dev on S3E
        self.assertFalse(m.seed_allowed(ns('m75_arm_of_48500', 4, 1, 42152, dev=True), evs))    # REF dev S4E: no
        self.assertFalse(m.seed_allowed(ns('m132_comb_of_48500', 2, 2, 42152, dev=True), evs))  # S2N not opened
        self.assertFalse(m.seed_allowed(ns('m132_comb_of_48500', 3, 1, 42168, dev=True), evs))
        self.assertEqual(m.cp2_stages([PRE, cp1_event('review_required', ['s3e'])]), [])

    def test_identities(self):
        self.assertEqual(sorted(m.IDENTITIES), ['arm_s3n', 'ref_s2n', 'ref_s3e', 'ref_s4e'])
        self.assertIn('m103-cp2-20261211', str(m.IDENTITIES['ref_s4e'][4]))
        self.assertIn('m107-cp2-20261211', str(m.IDENTITIES['ref_s2n'][4]))
        self.assertIn('m100-run-20261211', str(m.IDENTITIES['ref_s3e'][4]))
        self.assertIn('m121_comb_of_48600', str(m.IDENTITIES['arm_s3n'][4]))

    def test_scan_excusal(self):
        self.assertEqual(m._dotted({'a': {'b': 156999}}, 'a.b'), 156999)
        self.assertIsNone(m._dotted({'a': 1}, 'a.b'))
        blocks = [v[3] for g, v in m.STAGES.items() if g in m.GROUPS]
        self.assertTrue(all(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1] for b in blocks for s in b))
        self.assertNotIn(156999, [s for b in blocks for s in b] + list(m.PIPE.values()))


if __name__ == '__main__':
    unittest.main()
