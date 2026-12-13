"""Tests for research/rsi/m121_combined_fork.py (M121: CP1 / CP2 rules from brief 2026-12-13-b, CP2 launch, arms /
candidates, seed gate wiring, mechanism count, comb-record check). Needs the pinned M115 / M112 / M119 drivers (imports
only)."""
import json
import pathlib
import sys
import tempfile
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m121_combined_fork as m  # noqa: E402


def vals(s5, s6, s3, ref=(100, 100, 100), n=4):
    return {'s5e': {m.REF: [ref[0]] * n, m.ARM: [s5] * n}, 's6e': {m.REF: [ref[1]] * n, m.ARM: [s6] * n},
            's3n': {m.REF: [ref[2]] * n, m.ARM: [s3] * n}}


class Rules(unittest.TestCase):
    def test_cp1(self):
        r = m.cp1_rule(vals(100, 110, 100), True)
        self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertTrue(r['self_continue'])
        self.assertEqual(m.cp1_rule(vals(100, 109, 100), True)['verdict'], 'PASS_STOP')
        self.assertEqual(m.cp1_rule(vals(97, 105, 97), True)['verdict'], 'PASS_STOP')
        self.assertEqual(m.cp1_rule(vals(99, 120, 100), True)['verdict'], 'PASS_STOP')        # S5E < 1.00
        self.assertEqual(m.cp1_rule(vals(100, 115, 99), True)['verdict'], 'PASS_STOP')        # S3N < 1.00
        self.assertEqual(m.cp1_rule(vals(96, 120, 100), True)['verdict'], 'MISS_STOP')        # S5E < 0.97
        self.assertEqual(m.cp1_rule(vals(100, 104, 100), True)['verdict'], 'MISS_STOP')       # S6E < 1.05
        self.assertEqual(m.cp1_rule(vals(100, 120, 96), True)['verdict'], 'MISS_STOP')        # S3N < 0.97
        self.assertEqual(m.cp1_rule(vals(120, 99, 120), True)['verdict'], 'FALSIFIED')        # S6E < 1.00
        bad = m.cp1_rule(vals(100, 110, 100), False)                                           # non-genuine clear
        self.assertEqual(bad['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertTrue(bad['integrity_stop'])
        self.assertFalse(bad['self_continue'])

    def test_final(self):
        ok = m.final_rule(vals(100, 105, 97), 14, True)
        self.assertEqual(ok['verdict'], 'SUPPORTED')
        self.assertEqual(ok['pooled_s56_ratio'], F(205, 200))
        self.assertEqual(m.final_rule(vals(100, 105, 97), 13, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(100, 105, 96), 14, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(100, 105, 97), 14, False)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(100, 104, 100), 20, True)['verdict'], 'INDETERMINATE')   # S6E < 1.05
        self.assertEqual(m.final_rule(vals(97, 105, 100), 20, True)['verdict'], 'INDETERMINATE')    # pooled 1.01
        self.assertEqual(m.final_rule(vals(120, 99, 120), 20, True)['verdict'], 'FALSIFIED')        # S6E < 1.00
        self.assertEqual(m.final_rule(vals(90, 104, 120), 20, True)['verdict'], 'FALSIFIED')        # pooled 0.97
        r = m.final_rule(vals(200, 100, 100, ref=(200, 50, 100)), 14, True)
        self.assertEqual(r['pooled_s56_ratio'], F(300, 250))

    def test_capability_and_launch(self):
        self.assertTrue(m.s6_capability(3, True))
        self.assertFalse(m.s6_capability(2, True) or m.s6_capability(5, False))
        ok, stop, _ = m.cp2_launch(3_500_000, {p: 400_000 for p in m.PARENTS})
        self.assertTrue(ok)
        self.assertEqual(stop, (7_200_000 - 3_500_000 - 160_090) // 3)
        ok, stop, _ = m.cp2_launch(2_000_000, {p: 400_000 for p in m.PARENTS})
        self.assertEqual(stop, 1_280_720)
        self.assertFalse(m.cp2_launch(3_500_000, {48500: 700_000, 48600: 1, 48700: 1})[0])

    def test_stock_summary(self):
        r = m.stock_summary([(0, True, 9), (2, True, 9), (0, False, None), (1, True, 3)])
        self.assertEqual((r['life_losses'], r['stock_empty'], r['at_phase_9'], r['at_phase_9_stock_empty']),
                         (4, 2, 2, 1))
        self.assertEqual(r['boss_phase_at_death'], {'3': 1, '9': 2, 'no_boss': 1})

    def test_mechanism(self):
        tr = [[0, 0, 0, 1, 1, 0]] * 50 + [[0, 0, 1, 1, 1, 0]] + [[0, 0, 0, 1, 1, 0]] * 10 + [[0, 0, 0, 1, 0, 0]]
        tr += [[0, 0, 0, 0, 0, 1]] * 5 + [[0, 0, 0, 1, 1, 1]] * 40 + [[0, 0, 0, 1, 0, 1]]
        self.assertEqual(m.mech_override_before_death(tr), (2, 1))


class Wiring(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(m.STAGES['s5e'][3], list(range(146000, 146008)))
        self.assertEqual(m.STAGES['s6e'][3], list(range(146100, 146108)))
        self.assertEqual(m.STAGES['s3n'][3], list(range(146200, 146208)))
        self.assertEqual((m.CP1_JOB_WORST, m.CP2_ARM_JOB_WORST, m.IDENTITY_WORST, m.REPLAY_RESERVE),
                         (1_280_720, 1_280_720, 80_045, 80_045))
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (6_000_000, 7_200_000))
        self.assertEqual(m.CP2_S5_CLEARS, 14)
        self.assertEqual(m.m112.TASK_ID, 'M121')
        self.assertEqual(m.m112.LANE_B, (146000, 146999))
        self.assertEqual(m.FORK2, ('fd2', 0.0))
        self.assertEqual(m.JOBS, {'cp1': 'm121-cp1-20261213', 'cp2': 'm121-cp2-20261213'})
        self.assertNotIn(43032, m.STAGES['s5e'][3] + m.DEV_SEEDS + m.PIPELINE_SEEDS)

    def test_text_not_seed_exception_is_exact(self):
        self.assertEqual(m.TEXT_NOT_SEED, {('T-20261128-223', 146285): 'tpoc_alive'})
        for _, v in m.TEXT_NOT_SEED:
            self.assertNotIn(v, m.STAGES['s5e'][3] + m.STAGES['s6e'][3] + m.STAGES['s3n'][3] + m.PIPELINE_SEEDS)

    def test_arms_same_model(self):
        for p in m.PARENTS:
            self.assertEqual(m.model_path(m.cand(p, m.REF)), m.model_path(m.cand(p, m.ARM)))
            self.assertEqual(m.who_of_arm(m.cand(p, m.ARM)), m.ARM)
            self.assertEqual(m.who_of_arm(m.cand(p, m.F2C)), m.F2C)
            self.assertEqual(m.who_of_arm(f'm119_f2_of_{p}'), m.REF)     # committed M119 ARM = CP2 REF
        with self.assertRaises(ValueError):
            m.who_of_arm('m120_tele_of_48600')

    def test_queues(self):
        q1 = m.run_specs('cp1', 48500)
        self.assertEqual(len(q1), 48)
        self.assertEqual(sum(1 for x in q1 if m.who_of_arm(x[1]) == m.ARM), 24)
        q2 = m.run_specs('cp2', 48500)
        self.assertEqual(len(q2), 48)
        self.assertTrue(all(m.who_of_arm(x[1]) == m.ARM and x[5] for x in q2))
        self.assertEqual(sorted({x[4] for x in q2}), list(range(42152, 42168)))

    def test_identities_point_at_m119(self):
        for k, v in m.IDENTITIES.items():
            self.assertIn('m119-cp1-20261212', str(v[4]))
            self.assertEqual(m.who_of_arm(v[0]), m.F2C if k.startswith('f2chk') else m.REF)
        self.assertIn('m119-cp2-20261212', str(m.ref_dev_prefix('s5e', 48600, 42152)))


class Gate(unittest.TestCase):
    PRE = {'kind': 'experiment_plan', 'intervention': 'M121 preregistration (lane B)', 'event_id': 'T-1'}
    CP1U = {'kind': 'measurement', 'intervention': 'M121 CP1 (lane B)', 'status': 'succeeded', 'event_id': 'T-2',
            'metrics': {'cp1_unambiguous': True, 'cp1_pass': True}}

    @staticmethod
    def _ns(**kw):
        import types
        d = dict(seed=42152, stage=5, difficulty=1, arm='bomb', cand='m121_comb_of_48600', identity=False, dev=True,
                 check=False)
        d.update(kw)
        return types.SimpleNamespace(**d)

    def test_marks(self):
        self.assertEqual((m.m112.AMEND_A_MARK, m.m112.CP1_MARK, m.m112.PREREG_MARK),
                         ('M121 Amendment A', 'M121 CP1', 'M121 preregistration'))

    def test_dev_only_after_unambiguous_cp1(self):
        P, C = self.PRE, self.CP1U
        self.assertEqual(m.m112.cp2_gate([P, C]), 'T-2')
        self.assertIsNone(m.m112.cp2_gate([P]))
        self.assertIsNone(m.m112.cp2_gate([P, dict(C, intervention='M120 CP1 (lane B)')]))     # other task's CP1
        self.assertTrue(m.m112.seed_allowed(self._ns(), events=[P, C]))
        self.assertFalse(m.m112.seed_allowed(self._ns(), events=[P]))
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=43032), events=[P, C]))   # sealed never

    def test_val_seeds_lane_b_only(self):
        self.assertTrue(m.m112.seed_allowed(self._ns(seed=146000, dev=False), events=[self.PRE]))
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=145000, dev=False), events=[self.PRE]))   # M120 block
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=139000, dev=False), events=[self.PRE]))   # lane A block
        # lane A's 139000 only as the declared identity re-run of a committed M119 episode
        self.assertTrue(m.m112.seed_allowed(self._ns(seed=139000, dev=False, identity=True,
                                                     cand='m121_f2_of_48600'), events=[]))
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=139001, dev=False, identity=True,
                                                      cand='m121_f2_of_48600'), events=[]))

    def test_comb_record_check(self):
        with tempfile.TemporaryDirectory() as d:
            pre = pathlib.Path(d) / 'x'
            rec = {'member': 'comb_fd2m0_r6', 'tele_r': 6.0, 'fork2': ['fd2', 0.0], 'decisions': 25,
                   'sync_checks': 3}
            pathlib.Path(f'{pre}.comb.json').write_text(json.dumps(rec))
            self.assertTrue(m.comb_record_ok({'prefix': pre, 'ep': {'decisions': 25}})[0])
            self.assertFalse(m.comb_record_ok({'prefix': pre, 'ep': {'decisions': 26}})[0])
            for bad in ({'member': 'fork2_only'}, {'tele_r': None}, {'sync_checks': 2}, {'fork2': ['fd1', 0.0]}):
                pathlib.Path(f'{pre}.comb.json').write_text(json.dumps(dict(rec, **bad)))
                self.assertFalse(m.comb_record_ok({'prefix': pre, 'ep': {'decisions': 25}})[0], bad)


if __name__ == '__main__':
    unittest.main()
