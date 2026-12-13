"""Tests for research/rsi/m123_comb_frontier.py (M123: CP1 / CP2 rules from brief 2026-12-13-d, CP2 launch, arms /
candidates, M112 binding isolation, seed gate wiring, identities). Needs the pinned M112 / M113 / M117 / M121 drivers
(imports only; no native library)."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m123_comb_frontier as m  # noqa: E402


def vals(s1, s4, s3, ref=(100, 100, 100), n=4):
    return {'s1l': {m.REF: [ref[0]] * n, m.ARM: [s1] * n}, 's4n': {m.REF: [ref[1]] * n, m.ARM: [s4] * n},
            's3h': {m.REF: [ref[2]] * n, m.ARM: [s3] * n}}


def clears(a, r):
    return {g: {m.ARM: x, m.REF: y} for g, x, y in zip(m.GROUPS, a, r)}


class Rules(unittest.TestCase):
    def test_cp1(self):
        c0 = clears((5, 5, 1), (5, 5, 1))
        r = m.cp1_rule(vals(106, 106, 106), c0, True)
        self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertTrue(r['self_continue'])
        self.assertEqual(r['pooled_ratio'], F(106, 100))
        self.assertEqual(m.cp1_rule(vals(105, 106, 106), c0, True)['verdict'], 'PASS_STOP')     # pooled < 1.06
        self.assertEqual(m.cp1_rule(vals(110, 110, 99), c0, True)['verdict'], 'PASS_STOP')      # a stage < 1.00
        self.assertEqual(m.cp1_rule(vals(110, 110, 110), clears((5, 5, 0), (5, 5, 1)), True)['verdict'],
                         'PASS_STOP')                                                                 # clears < REF
        self.assertEqual(m.cp1_rule(vals(110, 110, 110), clears((4, 5, 0), (5, 5, 1)), True)['verdict'],
                         'PASS_STOP')                                                                 # = REF - 2
        self.assertEqual(m.cp1_rule(vals(110, 110, 110), clears((4, 4, 0), (5, 5, 2)), True)['verdict'],
                         'MISS_STOP')                                                                 # REF - 3
        self.assertEqual(m.cp1_rule(vals(120, 120, 96), c0, True)['verdict'], 'MISS_STOP')      # a stage < 0.97
        self.assertEqual(m.cp1_rule(vals(103, 103, 102), c0, True)['verdict'], 'MISS_STOP')     # pooled < 1.03
        self.assertEqual(m.cp1_rule(vals(101, 101, 97), c0, True)['verdict'], 'FALSIFIED')      # pooled < 1.00
        bad = m.cp1_rule(vals(106, 106, 106), c0, False)
        self.assertTrue(bad['integrity_stop'])
        self.assertFalse(bad['self_continue'])

    def test_cp1_pooled_is_sum_over_pairs(self):
        v = {'s1l': {m.REF: [20000, 20000], m.ARM: [20000, 20000]}, 's4n': {m.REF: [10000, 10000], m.ARM: [10000] * 2},
             's3h': {m.REF: [5000, 5000], m.ARM: [8000, 8000]}}
        r = m.cp1_rule(v, clears((0, 0, 0), (0, 0, 0)), True)
        self.assertEqual(r['pooled_ratio'], F(76000, 70000))
        self.assertEqual(r['stage_ratios']['s3h'], F(16, 10))

    def test_final(self):
        v = vals(102, 102, 102)
        ok = clears((41, 40, 12), (40, 39, 8))              # 93 vs 87
        rep = {'s1l': True, 's4n': True, 's3h': True}
        self.assertEqual(m.final_rule(v, ok, True, rep, F(1))['verdict'], 'SUPPORTED')
        self.assertEqual(m.final_rule(v, ok, True, dict(rep, s3h=False), F(1))['verdict'], 'INDETERMINATE')
        r = m.final_rule(v, clears((40, 39, 14), (40, 39, 8)), True, {'s3h': True}, F(1))   # only S3H improved
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['improved_stages'], ['s3h'])
        self.assertEqual(m.final_rule(v, clears((37, 40, 16), (40, 39, 8)), True, rep, F(1))['verdict'],
                         'INDETERMINATE')                    # S1L loses 3
        self.assertEqual(m.final_rule(vals(101, 101, 101), ok, True, rep, F(1))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(v, ok, False, rep, F(1))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(v, clears((40, 39, 8), (40, 39, 8)), True, rep, F(1))['verdict'], 'FALSIFIED')
        self.assertEqual(m.final_rule(v, clears((40, 40, 8), (40, 39, 8)), True, rep, F(1))['verdict'],
                         'INDETERMINATE')                    # 88 clears
        self.assertEqual(m.final_rule(v, clears((40, 40, 8), (40, 39, 8)), True, rep, F(99, 100))['verdict'],
                         'FALSIFIED')                        # CP1 pooled < 1.00

    def test_launch(self):
        ok, stop, _ = m.cp2_launch(2_100_000, {48500: 300_000, 48600: 320_000, 48700: 310_000})
        self.assertTrue(ok)
        self.assertEqual(stop, m.CP2_ARM_JOB_WORST)
        ok, stop, _ = m.cp2_launch(4_000_000, {48500: 300_000})
        self.assertEqual(stop, (6_000_000 - 4_000_000 - m.REPLAY_RESERVE) // 3)
        self.assertFalse(m.cp2_launch(2_000_000, {48500: 460_000})[0])       # projection 966,000 > stop

    def test_constants(self):
        self.assertEqual(m.CP1_JOB_WORST, 960_720)
        self.assertGreaterEqual(m.CP1_JOB_STOP, m.CP1_JOB_WORST)
        self.assertEqual(m.CP2_ARM_JOB_WORST, 960_720)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (5_000_000, 6_000_000))
        self.assertEqual(sum(m.REF_DEV_CLEARS.values()), m.CP2_REF_CLEARS)
        for g, (st, d, cap, seeds) in m.STAGES.items():
            self.assertEqual(cap, 20_000)
            self.assertTrue(all(152000 <= s <= 152999 for s in seeds))
        self.assertEqual([m.STAGES[g][:2] for g in m.GROUPS], [(1, 4), (4, 2), (3, 3)])
        self.assertTrue(all(152000 <= s <= 152999 for s in m.PIPELINE_SEEDS))
        self.assertFalse(set(m.PIPELINE_SEEDS) & {s for v in m.STAGES.values() for s in v[3]})


class Binding(unittest.TestCase):
    def test_m112_bound_for_m123_only(self):
        b = m.bind()
        self.assertEqual(b.TASK_ID, 'M123')
        self.assertIs(b.cand, m.cand)
        self.assertIs(b.seed_allowed, m.seed_allowed)
        self.assertIs(b.cp2_gate, m.cp2_gate)                    # Amendment A gate (wraps M112's pinned gate)
        self.assertIs(b.load, m._PRISTINE['load'])
        self.assertEqual(b.GROUPS, m.GROUPS)
        self.assertEqual(b.who_of('m123_comb_of_48500'), m._PRISTINE['B89'])
        self.assertEqual(b.who_of('m106_bomb_of_48500'), m._PRISTINE['B89'])

    def test_arms_same_model(self):
        for p in m.PARENTS:
            self.assertEqual(m.model_path(m.cand(p, m.REF)), m.model_path(m.cand(p, m.ARM)))
            self.assertEqual(m.model_path(m.cand(p, m.V1C)), m.model_path(m.cand(p, m.REF)))
            self.assertEqual(m.who_of_arm(m.cand(p, m.ARM)), m.ARM)
        with self.assertRaises(ValueError):
            m.who_of_arm('m111_late_of_48500')

    def test_queues(self):
        s1 = m.run_specs('cp1', 48600)
        self.assertEqual(len(s1), 48)
        self.assertEqual([m.who_of_arm(x[1]) for x in s1[:2]], [m.REF, m.ARM])
        s2 = m.run_specs('cp2', 48600)
        self.assertEqual(len(s2), 48)
        self.assertTrue(all(m.who_of_arm(x[1]) == m.ARM and x[5] for x in s2))

    def test_identities_point_at_committed_b89_dev(self):
        for k, (c, st, d, seed, ref) in m.IDENTITIES.items():
            self.assertEqual(seed, 42152)
            self.assertIn('m106_bomb_of_48600', str(ref))
            g = k.split('_')[-1]
            self.assertIn(('m113-cp2' if g in ('s1l', 's4n') else 'm117-cp2'), str(ref))
        self.assertEqual(m.who_of_arm(m.IDENTITIES['v1chk_s1l'][0]), m.V1C)


def ns(**kw):
    d = dict(seed=152000, stage=1, difficulty=4, arm='bomb', cand='m123_comb_of_48500', identity=False, check=False,
             dev=False)
    d.update(kw)
    return argparse.Namespace(**d)


PRE = {'kind': 'experiment_plan', 'intervention': 'M123 preregistration', 'event_id': 'T-1'}
CP1U = {'kind': 'measurement', 'intervention': 'M123 CP1', 'event_id': 'T-2', 'status': 'succeeded',
        'metrics': {'cp1_unambiguous': True, 'cp1_pass': True}}


class SeedGate(unittest.TestCase):
    def setUp(self):
        m.bind()

    def test_val_after_prereg(self):
        self.assertFalse(m.seed_allowed(ns(), events=[]))
        self.assertTrue(m.seed_allowed(ns(), events=[PRE]))
        self.assertTrue(m.seed_allowed(ns(cand='m106_bomb_of_48500'), events=[PRE]))
        self.assertFalse(m.seed_allowed(ns(seed=152100), events=[PRE]))          # S4N seed with S1L stage
        self.assertTrue(m.seed_allowed(ns(seed=152200, stage=3, difficulty=3), events=[PRE]))
        self.assertFalse(m.seed_allowed(ns(seed=43000), events=[PRE]))

    def test_dev_arm_only_after_unambiguous_cp1(self):
        self.assertFalse(m.seed_allowed(ns(seed=42152, dev=True), events=[PRE]))
        self.assertTrue(m.seed_allowed(ns(seed=42152, dev=True), events=[PRE, CP1U]))
        self.assertFalse(m.seed_allowed(ns(seed=42152, dev=True, cand='m106_bomb_of_48500'), events=[PRE, CP1U]))
        amb = dict(CP1U, status='review_required', metrics={'cp1_unambiguous': False, 'cp1_pass': True})
        self.assertFalse(m.seed_allowed(ns(seed=42152, dev=True), events=[PRE, amb]))

    def test_identity_and_pipeline(self):
        self.assertTrue(m.seed_allowed(ns(seed=42152, cand='m106_bomb_of_48600', identity=True), events=[]))
        self.assertFalse(m.seed_allowed(ns(seed=42153, cand='m106_bomb_of_48600', identity=True), events=[]))
        self.assertFalse(m.seed_allowed(ns(seed=42152, cand='m106_bomb_of_48600', identity=True, dev=True), events=[]))
        self.assertFalse(m.seed_allowed(ns(seed=42152, cand='m123_v1chk_of_48600', identity=True), events=[]))
        m.bind(extra_cands=['m123_v1chk_of_48600'])
        self.assertTrue(m.seed_allowed(ns(seed=42152, cand='m123_v1chk_of_48600', identity=True), events=[]))
        self.assertFalse(m.seed_allowed(ns(seed=152000, cand='m123_v1chk_of_48600'), events=[PRE]))
        m.bind()
        self.assertTrue(m.seed_allowed(ns(seed=152990, check=True), events=[]))
        self.assertFalse(m.seed_allowed(ns(seed=152990, check=True, cand='m106_bomb_of_48600'), events=[]))
        self.assertFalse(m.seed_allowed(ns(seed=152000, check=True), events=[]))


CP1MISS = {'kind': 'measurement', 'intervention': 'M123 CP1 (lane A)', 'event_id': 'T-407',
           'status': 'review_required', 'metrics': {'cp1_unambiguous': False, 'cp1_pass': False, 'verdict': 'MISS_STOP'}}
AMD = {'kind': 'experiment_plan', 'intervention': 'M123 Amendment A (supervisor Cycle 87)', 'event_id': 'T-410',
       'parent_ids': ['T-407', 'T-406'], 'metrics': {'cites': ['T-407', 'T-406']}}


class AmendmentA(unittest.TestCase):
    def setUp(self):
        m.bind()

    def test_gate_order_and_citation(self):
        self.assertIsNone(m.cp2_gate([PRE, CP1MISS]))                                   # no amendment yet
        self.assertEqual(m.cp2_gate([PRE, CP1MISS, AMD]), 'T-407')
        self.assertIsNone(m.cp2_gate([PRE, AMD, CP1MISS]))                              # amendment before CP1
        self.assertIsNone(m.cp2_gate([PRE, CP1MISS, dict(AMD, parent_ids=[], metrics={})]))   # does not cite
        self.assertIsNone(m.cp2_gate([PRE, CP1MISS, dict(AMD, kind='measurement')]))
        self.assertIsNone(m.cp2_gate([PRE, CP1MISS, dict(AMD, intervention='M119 Amendment A')]))
        fals = dict(CP1MISS, metrics=dict(CP1MISS['metrics'], verdict='FALSIFIED'))
        self.assertIsNone(m.cp2_gate([PRE, fals, AMD]))                                 # FALSIFIED never opens
        self.assertEqual(m.cp2_gate([PRE, CP1U]), 'T-2')                                # pinned gate still first

    def test_dev_seed_gate_uses_amendment(self):
        self.assertFalse(m.seed_allowed(ns(seed=42152, dev=True), events=[PRE, CP1MISS]))
        self.assertTrue(m.seed_allowed(ns(seed=42152, dev=True), events=[PRE, CP1MISS, AMD]))
        self.assertFalse(m.seed_allowed(ns(seed=42152, dev=True, cand='m106_bomb_of_48500'),
                                        events=[PRE, CP1MISS, AMD]))
        self.assertFalse(m.seed_allowed(ns(seed=43000, dev=True), events=[PRE, CP1MISS, AMD]))

    def test_secondary(self):
        v = vals(105, 90, 105)
        rep = {'s1l': True, 's3h': True}
        r = m.secondary_rule(v, clears((43, 30, 12), (40, 39, 8)), rep)
        self.assertEqual((r['s3h']['verdict'], r['s1l']['verdict']), ('SUPPORTED', 'SUPPORTED'))
        self.assertNotIn('s4n', r)
        r = m.secondary_rule(v, clears((42, 30, 11), (40, 39, 8)), rep)
        self.assertEqual((r['s3h']['verdict'], r['s1l']['verdict']), ('NOT_SUPPORTED', 'NOT_SUPPORTED'))
        r = m.secondary_rule(vals(100, 100, 104), clears((43, 39, 12), (40, 39, 8)), rep)
        self.assertEqual((r['s3h']['verdict'], r['s1l']['verdict']), ('NOT_SUPPORTED', 'SUPPORTED'))   # 1.04 < 1.05
        r = m.secondary_rule(vals(99, 100, 110), clears((48, 39, 20), (40, 39, 8)), {'s3h': False, 's1l': True})
        self.assertEqual((r['s3h']['verdict'], r['s1l']['verdict']), ('NOT_SUPPORTED', 'NOT_SUPPORTED'))


if __name__ == '__main__':
    unittest.main()
