"""Tests for research/rsi/m112_b89_combo.py (M112: ARM-B-89 vs M75-107 as the BOMB-stack base; pure rules, seeds,
budget, gates, Bomb sources, pins)."""
import pathlib
import sys
import types
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m112_b89_combo as m  # noqa: E402


def _v(r5, r6, r3, ref=(10_000, 12_000, 8_000)):
    return {'s5e': {'ref': [ref[0]] * 24, 'b89': [ref[0] * r5] * 24},
            's6e': {'ref': [ref[1]] * 24, 'b89': [ref[1] * r6] * 24},
            's3n': {'ref': [ref[2]] * 24, 'b89': [ref[2] * r3] * 24}}


def _ns(**kw):
    d = dict(seed=129000, stage=5, difficulty=1, arm='bomb', cand='m106_bomb_of_48500', identity=False, dev=False,
             check=False)
    d.update(kw)
    return types.SimpleNamespace(**d)


PRE = {'kind': 'experiment_plan', 'intervention': 'M112 preregistration (lane B)', 'event_id': 'T-1'}
CP1_OK = {'kind': 'measurement', 'intervention': 'M112 CP1 (lane B)', 'status': 'succeeded', 'event_id': 'T-2',
          'metrics': {'cp1_unambiguous': True}}


class Design(unittest.TestCase):
    def test_pins(self):
        for f, h in (('m98_shield_bomb.py', m.M98_SHA), ('tti_shield_bomb.py', m.TSB_SHA),
                     ('m97_s3_clear_confirm.py', m.M97_SHA), ('m93_shield_sweep.py', m.M93_SHA),
                     ('m104_s56_easy_bomb.py', m.M104_SHA), ('m105_s56_cap30.py', m.M105_SHA)):
            self.assertEqual(m.sha256(HERE / f), h, f)
        self.assertEqual(m.M98_SHA[:8], 'f40ef906')
        self.assertEqual(m.TSB_SHA[:8], 'c3c14a5b')

    def test_b89_models_pinned(self):
        self.assertEqual({p: h[:8] for p, h in m.B89_SHA.items()},
                         {48500: 'a64701f3', 48600: '49891ff2', 48700: 'e1cdcdd7'})
        self.assertEqual(m.cand(48600, 'b89'), 'm106_bomb_of_48600')
        self.assertEqual(m.cand(48600, 'ref'), 'm75_arm_of_48600')
        self.assertEqual(m.who_of('m106_bomb_of_48700'), 'b89')
        self.assertEqual(m.who_of('m75_arm_of_48700'), 'ref')
        self.assertEqual(len(m.ALL_CANDS), 6)

    def test_seeds_lane_b_disjoint(self):
        val = [s for v in m.STAGES.values() for s in v[3]]
        self.assertEqual(val, list(range(129000, 129008)) + list(range(129100, 129108)) + list(range(129200, 129208)))
        self.assertEqual(m.PIPELINE_SEEDS, list(range(129990, 130000)))
        allv = val + m.PIPELINE_SEEDS
        self.assertEqual(len(set(allv)), len(allv))
        self.assertTrue(all(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1] for s in allv))
        self.assertFalse(set(allv) & set(m.DEV_SEEDS))
        self.assertFalse(set(allv) & m.SEALED)
        self.assertFalse(any(137000 <= s <= 137999 for s in allv))
        self.assertFalse(any(128000 <= s <= 128999 for s in allv))
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))

    def test_stages_caps(self):
        self.assertEqual({g: v[:3] for g, v in m.STAGES.items()},
                         {'s5e': (5, 1, 30_000), 's6e': (6, 1, 30_000), 's3n': (3, 2, 20_000)})
        self.assertEqual(m.value_of({'cleared': True, 'alive_frames': 17_000}, 30_000), 30_000)
        self.assertEqual(m.value_of({'cleared': False, 'alive_frames': 17_000}, 30_000), 17_000)

    def test_budget(self):
        self.assertEqual(m.CP1_JOB_WORST, 1_280_720)
        self.assertGreaterEqual(m.CP1_JOB_STOP, m.CP1_JOB_WORST)
        self.assertEqual(m.CP2_JOB_WORST, 2_561_440)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (6_000_000, 7_000_000))
        self.assertLessEqual(m.STEP0_LIMIT + 3 * m.CP1_JOB_STOP, m.TOTAL_HARD_STOP)
        ok, stop, _ = m.cp2_launch(2_000_000, {48500: 650_000, 48600: 640_000, 48700: 660_000})
        self.assertTrue(ok)
        self.assertEqual(stop, (7_000_000 - 2_000_000 - m.REPLAY_RESERVE) // 3)
        ok, stop, _ = m.cp2_launch(2_300_000, {48500: 700_000, 48600: 690_000, 48700: 710_000})
        self.assertFalse(ok)                                        # projection 1.562M > stop 1.546M
        ok, stop, _ = m.cp2_launch(500_000, {48500: 1, 48600: 1, 48700: 1})
        self.assertTrue(ok)
        self.assertEqual(stop, min(m.CP2_JOB_WORST, (7_000_000 - 500_000 - m.REPLAY_RESERVE) // 3))
        self.assertFalse(m.cp2_launch(7_000_000, {48500: 1, 48600: 1, 48700: 1})[0])

    def test_specs_order_and_counts(self):
        s = m.specs('cp1', 48600)
        self.assertEqual(len(s), 48)
        self.assertEqual([x[1] for x in s[:2]], ['m75_arm_of_48600', 'm106_bomb_of_48600'])
        self.assertEqual([x[0] for x in s[:6]], ['s5e', 's5e', 's6e', 's6e', 's3n', 's3n'])
        self.assertEqual(sum(x[6] for x in s), m.CP1_JOB_WORST)
        self.assertFalse(any(x[5] for x in s))
        d = m.specs('cp2', 48600)
        self.assertEqual(len(d), 96)
        self.assertTrue(all(x[5] and x[4] in m.DEV_SEEDS for x in d))
        self.assertEqual(sum(x[6] for x in d), m.CP2_JOB_WORST)


class Rules(unittest.TestCase):
    def test_cp1(self):
        r = m.cp1_rule(_v(Fraction(12, 10), Fraction(12, 10), Fraction(11, 10)))
        self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertEqual(r['score'], Fraction(35, 30))
        r = m.cp1_rule(_v(Fraction(13, 10), Fraction(12, 10), Fraction(99, 100)))   # stage < 1.00 -> stop
        self.assertEqual(r['verdict'], 'PASS_STOP')
        r = m.cp1_rule(_v(Fraction(11, 10), Fraction(11, 10), Fraction(11, 10)))    # 1.10 <= score < 1.15
        self.assertEqual(r['verdict'], 'PASS_STOP')
        r = m.cp1_rule(_v(Fraction(15, 10), Fraction(15, 10), Fraction(94, 100)))   # stage < 0.95 -> no pass
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        r = m.cp1_rule(_v(Fraction(1), Fraction(105, 100), Fraction(1)))            # 1.0167 < 1.10
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        r = m.cp1_rule(_v(Fraction(1), Fraction(1), Fraction(98, 100)))             # score < 1.00
        self.assertEqual(r['verdict'], 'FALSIFIED')

    def test_score_is_mean_of_stage_ratios(self):
        ratios, s = m.score_of(_v(Fraction(2), Fraction(1), Fraction(1, 2)))
        self.assertEqual(ratios, {'s5e': 2, 's6e': 1, 's3n': Fraction(1, 2)})
        self.assertEqual(s, Fraction(7, 6))

    def test_final(self):
        self.assertEqual(m.final_rule(_v(Fraction(12, 10), Fraction(11, 10), Fraction(1)), True)['verdict'],
                         'SUPPORTED')
        self.assertEqual(m.final_rule(_v(Fraction(12, 10), Fraction(11, 10), Fraction(1)), False)['verdict'],
                         'INDETERMINATE')
        self.assertEqual(m.final_rule(_v(Fraction(14, 10), Fraction(11, 10), Fraction(94, 100)), True)['verdict'],
                         'INDETERMINATE')
        self.assertEqual(m.final_rule(_v(Fraction(1), Fraction(1), Fraction(9, 10)), True)['verdict'], 'FALSIFIED')

    def test_capability(self):
        c = m.capability({'b89/s5e': 3, 'ref/s5e': 2, 'b89/s6e': 4}, {'b89/s5e': True, 'ref/s5e': True,
                                                                     'b89/s6e': False})
        self.assertEqual(c, {'b89/s5e': True, 'ref/s5e': False, 'b89/s6e': False})

    def test_bomb_sources(self):
        bomb = {'requests': [[5, 3, 8], [20, 2, 4]],
                'bombs': [{'step': 5, 'bombs_used_delta': 1, 'alive': [True, True]},
                          {'step': 9, 'bombs_used_delta': 1, 'alive': [True, True]},
                          {'step': 20, 'bombs_used_delta': 0, 'alive': [False, False]}]}
        learned = {'learned_bomb_decisions': [9, 20]}
        s = m.bomb_sources(bomb, learned)
        self.assertEqual(s['rule'], {'steps': 1, 'confirmed': 1, 'dead_state': 0})
        self.assertEqual(s['learned'], {'steps': 1, 'confirmed': 1, 'dead_state': 0})
        self.assertEqual(s['both'], {'steps': 1, 'confirmed': 0, 'dead_state': 1})
        with self.assertRaises(RuntimeError):
            m.bomb_sources({'requests': [], 'bombs': [{'step': 3, 'bombs_used_delta': 1}]}, None)


class Gates(unittest.TestCase):
    def test_cp2_gate(self):
        self.assertEqual(m.cp2_gate([PRE, CP1_OK]), 'T-2')
        self.assertIsNone(m.cp2_gate([dict(CP1_OK, status='review_required')]))
        self.assertIsNone(m.cp2_gate([dict(CP1_OK, metrics={'cp1_unambiguous': False})]))
        self.assertIsNone(m.cp2_gate([dict(CP1_OK, intervention='M111 CP1')]))

    def test_cp2_gate_amendment_a(self):
        cp1 = dict(CP1_OK, status='review_required', metrics={'cp1_unambiguous': False, 'cp1_pass': True})
        amend = {'kind': 'experiment_plan', 'intervention': 'M112 Amendment A (supervisor Cycle 73)', 'event_id': 'T-3',
                 'parent_ids': ['T-2'], 'metrics': {'cites': ['T-2']}}
        self.assertIsNone(m.cp2_gate([PRE, cp1]))                                   # no amendment: stop
        self.assertEqual(m.cp2_gate([PRE, cp1, amend]), 'T-2')
        self.assertEqual(m.cp2_gate([PRE, cp1, dict(amend, parent_ids=[], metrics={'cites': ['T-2']})]), 'T-2')
        self.assertIsNone(m.cp2_gate([PRE, amend, cp1]))                            # amendment before CP1
        self.assertIsNone(m.cp2_gate([PRE, cp1, dict(amend, parent_ids=['T-9'], metrics={})]))   # cites another
        self.assertIsNone(m.cp2_gate([PRE, cp1, dict(amend, kind='measurement')]))
        self.assertIsNone(m.cp2_gate([PRE, cp1, dict(amend, intervention='M111 Amendment A')]))
        failed = dict(cp1, metrics={'cp1_unambiguous': False, 'cp1_pass': False})
        self.assertIsNone(m.cp2_gate([PRE, failed, amend]))                         # a failed CP1 never opens CP2
        self.assertEqual(m.CP2_JOB_STOP_A, 1_600_000)
        self.assertLessEqual(3 * m.CP2_JOB_STOP_A, 4_800_000)

    def test_seed_allowed(self):
        self.assertFalse(m.seed_allowed(_ns(), events=[]))                          # val needs the prereg
        self.assertTrue(m.seed_allowed(_ns(), events=[PRE]))
        self.assertTrue(m.seed_allowed(_ns(seed=129100, stage=6), events=[PRE]))
        self.assertTrue(m.seed_allowed(_ns(seed=129200, stage=3, difficulty=2), events=[PRE]))
        self.assertFalse(m.seed_allowed(_ns(seed=129200, stage=3, difficulty=1), events=[PRE]))  # S3 Easy: no
        self.assertFalse(m.seed_allowed(_ns(seed=129100, stage=5), events=[PRE]))   # S6 seed on S5
        self.assertFalse(m.seed_allowed(_ns(arm='s30f'), events=[PRE]))
        self.assertFalse(m.seed_allowed(_ns(cand='m75_arm_of_48599'), events=[PRE]))
        self.assertTrue(m.seed_allowed(_ns(seed=129990, check=True), events=[]))
        self.assertFalse(m.seed_allowed(_ns(seed=129000, check=True), events=[]))
        self.assertFalse(m.seed_allowed(_ns(seed=42152, dev=True), events=[PRE]))
        self.assertTrue(m.seed_allowed(_ns(seed=42152, dev=True), events=[PRE, CP1_OK]))
        self.assertFalse(m.seed_allowed(_ns(seed=43005, dev=True), events=[PRE, CP1_OK]))
        self.assertTrue(m.seed_allowed(_ns(seed=126000, cand='m75_arm_of_48600', identity=True), events=[]))
        self.assertTrue(m.seed_allowed(_ns(seed=125607, stage=3, difficulty=2, cand='m75_arm_of_48600',
                                           identity=True), events=[]))
        self.assertFalse(m.seed_allowed(_ns(seed=126000, cand='m106_bomb_of_48600', identity=True), events=[]))


if __name__ == '__main__':
    unittest.main()
