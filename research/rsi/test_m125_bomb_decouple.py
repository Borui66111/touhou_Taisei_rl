"""Tests for research/rsi/m125_bomb_decouple.py (M125: CP1 / CP2 rules from brief 2026-12-13-e, CP2 launch, arms /
candidates, M112 binding, seed gate wiring incl. that M123's Amendment A does not open M125's CP2, prefix-agreement
check, run queues). Needs the pinned M112 / M113 / M117 / M121 / M123 drivers (imports only; no native library)."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m125_bomb_decouple as m  # noqa: E402


def v2(s4, s3, n4=16, n3=8):
    return {'s4n': {m.ARM1: [100] * n4, m.ARM2: [s4] * n4}, 's3h': {m.ARM1: [100] * n3, m.ARM2: [s3] * n3}}


RB = {m.ARM1: 20, m.ARM2: 10}
CL = {'s4n': {m.ARM1: 5, m.ARM2: 5}, 's3h': {m.ARM1: 1, m.ARM2: 1}}


class Rules(unittest.TestCase):
    def test_cp1(self):
        self.assertEqual(m.cp1_rule(v2(108, 100), RB, CL, True)['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertTrue(m.cp1_rule(v2(108, 100), RB, CL, True)['self_continue'])
        self.assertEqual(m.cp1_rule(v2(107, 100), RB, CL, True)['verdict'], 'PASS_STOP')      # S4N < 1.08
        self.assertEqual(m.cp1_rule(v2(110, 99), RB, CL, True)['verdict'], 'PASS_STOP')       # S3H < 1.00
        self.assertEqual(m.cp1_rule(v2(104, 97), RB, CL, True)['verdict'], 'PASS_STOP')       # edges
        self.assertEqual(m.cp1_rule(v2(103, 100), RB, CL, True)['verdict'], 'MISS_STOP')      # S4N < 1.04
        self.assertEqual(m.cp1_rule(v2(110, 96), RB, CL, True)['verdict'], 'MISS_STOP')       # S3H < 0.97
        self.assertEqual(m.cp1_rule(v2(110, 100), {m.ARM1: 10, m.ARM2: 10}, CL, True)['verdict'], 'MISS_STOP')
        self.assertEqual(m.cp1_rule(v2(99, 120), RB, CL, True)['verdict'], 'FALSIFIED')       # S4N < 1.00
        bad = m.cp1_rule(v2(110, 100), RB, CL, False)
        self.assertTrue(bad['integrity_stop'])
        self.assertFalse(bad['self_continue'])

    def test_rule_bombs(self):
        src = {'rule': {'confirmed': 3, 'steps': 9}, 'learned': {'confirmed': 7}, 'both': {'confirmed': 2}}
        self.assertEqual(m.rule_bombs(src), 5)

    def test_final_is_m123_primary(self):
        def vals(a):
            return {g: {m.ARM2: [a] * 4, 'b89': [100] * 4} for g in m.CP2_GROUPS}

        def cl(a, r):
            return {g: {m.ARM2: x, 'b89': y} for g, x, y in zip(m.CP2_GROUPS, a, r)}
        rep = {g: True for g in m.CP2_GROUPS}
        self.assertEqual(m.final_rule(vals(102), cl((41, 40, 12), (40, 39, 8)), True, rep)['verdict'], 'SUPPORTED')
        self.assertEqual(m.final_rule(vals(102), cl((40, 39, 8), (40, 39, 8)), True, rep)['verdict'], 'FALSIFIED')
        self.assertEqual(m.final_rule(vals(102), cl((40, 40, 8), (40, 39, 8)), True, rep)['verdict'],
                         'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(101), cl((41, 40, 12), (40, 39, 8)), True, rep)['verdict'],
                         'INDETERMINATE')

    def test_launch_and_constants(self):
        self.assertEqual(m.CP1_JOB_WORST, 960_720)
        self.assertEqual(m.CP2_ARM_JOB_WORST, 960_720)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (4_500_000, 5_400_000))
        ok, stop, _ = m.cp2_launch(2_200_000, {48500: 300_000, 48600: 300_000, 48700: 300_000})
        self.assertTrue(ok)
        self.assertEqual(stop, m.CP2_ARM_JOB_WORST)
        ok, stop, _ = m.cp2_launch(3_000_000, {48500: 300_000})
        self.assertEqual(stop, (5_400_000 - 3_000_000 - m.REPLAY_RESERVE) // 3)
        self.assertFalse(m.cp2_launch(2_200_000, {48500: 600_000})[0])
        self.assertEqual(m.STAGES['s4n'][3], list(range(153000, 153016)))
        self.assertEqual(m.STAGES['s3h'][3], list(range(153100, 153108)))
        self.assertEqual([m.STAGES[g][:2] for g in m.CP2_GROUPS], [(1, 4), (4, 2), (3, 3)])
        for g in m.CP1_GROUPS:
            self.assertTrue(all(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1] for s in m.STAGES[g][3]))
        self.assertFalse(set(m.PIPELINE_SEEDS) & {s for v in m.STAGES.values() for s in v[3]})

    def test_prefix_agreement(self):
        t = [[1, 1, 0, 1, 1, 0], [2, 2, 0, 1, 1, 0], [3, 3, 0, 1, 1, 0]]
        u = [t[0], t[1], [4, 4, 0, 1, 1, 0]]
        self.assertTrue(m.prefix_agreement(t, t, t, t, None))
        self.assertFalse(m.prefix_agreement(t, u, t, u, None))
        self.assertTrue(m.prefix_agreement(t, u, t, u, 1))          # identical through d* = 1
        self.assertFalse(m.prefix_agreement(t, u, t, u, 2))
        self.assertEqual(m.first_prefix_divergence(t, u), 2)
        self.assertIsNone(m.first_prefix_divergence(t, t))


class Binding(unittest.TestCase):
    def test_bound_for_m125(self):
        b = m.bind()
        self.assertEqual(b.TASK_ID, 'M125')
        self.assertEqual(b.CP1_MARK, 'M125 CP1')
        self.assertIs(b.cp2_gate, m.cp2_gate)
        self.assertIs(b.seed_allowed, m.seed_allowed)
        self.assertEqual(b.who_of('m125_dec_of_48500'), m._PRISTINE['B89'])

    def test_arms_same_model(self):
        for p in m.PARENTS:
            self.assertEqual(m.model_path(m.cand(p, m.ARM1)), m.model_path(m.cand(p, m.ARM2)))
            self.assertEqual(m.model_path(m.cand(p, m.V1D)), m.m123.model_path(f'm106_bomb_of_{p}'))
        with self.assertRaises(ValueError):
            m.who_of_arm('m123_comb_of_48500')

    def test_queues(self):
        s1 = m.run_specs('cp1', 48600)
        self.assertEqual(len(s1), 48)
        self.assertEqual(sum(1 for x in s1 if x[0] == 's4n'), 32)
        self.assertEqual([m.who_of_arm(x[1]) for x in s1[:2]], [m.ARM1, m.ARM2])
        s2 = m.run_specs('cp2', 48600)
        self.assertEqual(len(s2), 48)
        self.assertTrue(all(m.who_of_arm(x[1]) == m.ARM2 and x[5] for x in s2))


def ns(**kw):
    d = dict(seed=153000, stage=4, difficulty=2, arm='bomb', cand='m125_dec_of_48500', identity=False, check=False,
             dev=False)
    d.update(kw)
    return argparse.Namespace(**d)


PRE = {'kind': 'experiment_plan', 'intervention': 'M125 preregistration', 'event_id': 'T-1'}
CP1U = {'kind': 'measurement', 'intervention': 'M125 CP1', 'event_id': 'T-2', 'status': 'succeeded',
        'metrics': {'cp1_unambiguous': True, 'cp1_pass': True}}
M123CP1 = {'kind': 'measurement', 'intervention': 'M123 CP1', 'event_id': 'T-407', 'status': 'review_required',
           'metrics': {'cp1_unambiguous': False, 'cp1_pass': False, 'verdict': 'MISS_STOP'}}
M123AMD = {'kind': 'experiment_plan', 'intervention': 'M123 Amendment A', 'event_id': 'T-410',
           'parent_ids': ['T-407'], 'metrics': {'cites': ['T-407']}}


class SeedGate(unittest.TestCase):
    def setUp(self):
        m.bind()

    def test_val(self):
        self.assertFalse(m.seed_allowed(ns(), events=[]))
        self.assertTrue(m.seed_allowed(ns(), events=[PRE]))
        self.assertTrue(m.seed_allowed(ns(cand='m125_comb_of_48500'), events=[PRE]))
        self.assertTrue(m.seed_allowed(ns(seed=153100, stage=3, difficulty=3), events=[PRE]))
        self.assertFalse(m.seed_allowed(ns(seed=153100), events=[PRE]))                 # S3H seed on S4N
        self.assertFalse(m.seed_allowed(ns(seed=153000, stage=1, difficulty=4), events=[PRE]))   # no S1L val
        self.assertFalse(m.seed_allowed(ns(seed=43000), events=[PRE]))

    def test_dev(self):
        self.assertFalse(m.seed_allowed(ns(seed=42152, dev=True), events=[PRE]))
        self.assertTrue(m.seed_allowed(ns(seed=42152, dev=True), events=[PRE, CP1U]))
        self.assertTrue(m.seed_allowed(ns(seed=42152, stage=1, difficulty=4, dev=True), events=[PRE, CP1U]))
        self.assertFalse(m.seed_allowed(ns(seed=42152, dev=True, cand='m125_comb_of_48500'), events=[PRE, CP1U]))
        self.assertFalse(m.seed_allowed(ns(seed=42152, dev=True), events=[M123CP1, M123AMD, PRE]))  # not M123's

    def test_identity_and_pipeline(self):
        self.assertFalse(m.seed_allowed(ns(seed=42152, cand='m125_v1dec_of_48600', identity=True), events=[]))
        m.bind(extra_cands=['m125_v1dec_of_48600'])
        self.assertTrue(m.seed_allowed(ns(seed=42152, cand='m125_v1dec_of_48600', identity=True), events=[]))
        self.assertFalse(m.seed_allowed(ns(seed=153000, cand='m125_v1dec_of_48600'), events=[PRE]))
        m.bind()
        self.assertTrue(m.seed_allowed(ns(seed=153990, check=True), events=[]))
        self.assertTrue(m.seed_allowed(ns(seed=153990, check=True, cand='m125_comb_of_48600'), events=[]))
        self.assertFalse(m.seed_allowed(ns(seed=153991, check=True), events=[]))        # S3H pipeline on S4N
        self.assertTrue(m.seed_allowed(ns(seed=153991, stage=3, difficulty=3, check=True), events=[]))


class Source(unittest.TestCase):
    def test_rule_input_source(self):
        r = m.rule_source_check()
        self.assertTrue(r['bombguard_reads_inner_last_row'] and r['bombguard_rule_call']
                        and r['m98_wraps_extguard_at_call_time'])
        self.assertEqual((r['ROW_T_NEW'], r['ROW_FALLBACK']), (4, 5))


if __name__ == '__main__':
    unittest.main()
