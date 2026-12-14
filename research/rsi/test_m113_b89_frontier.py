"""Tests for research/rsi/m113_b89_frontier.py (M113: ARM-B-89 vs M75-107 as the BOMB-stack base on S1 Lunatic and
S4 Normal; pins, rebinding, seeds, budget, clears-based rules, gates)."""
import pathlib
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m113_b89_frontier as m  # noqa: E402
import m112_b89_combo as m112  # noqa: E402


def _c(r1, b1, r4, b4):
    return {'s1l': {'ref': r1, 'b89': b1}, 's4n': {'ref': r4, 'b89': b4}}


def _ns(**kw):
    d = dict(seed=140000, stage=1, difficulty=4, arm='bomb', cand='m106_bomb_of_48500', identity=False, dev=False,
             check=False)
    d.update(kw)
    return types.SimpleNamespace(**d)


PRE = {'kind': 'experiment_plan', 'intervention': 'M113 preregistration (lane B)', 'event_id': 'T-1'}
CP1_OK = {'kind': 'measurement', 'intervention': 'M113 CP1 (lane B)', 'status': 'succeeded', 'event_id': 'T-2',
          'metrics': {'cp1_unambiguous': True, 'cp1_pass': True}}


class Design(unittest.TestCase):
    def test_m112_pinned_and_rebound(self):
        self.assertEqual(m._sha256(HERE / 'm112_b89_combo.py'), m.M112_SHA)
        self.assertEqual((m112.TASK_ID, m112.PREREG_MARK, m112.CP1_MARK), ('M113', 'M113 preregistration', 'M113 CP1'))
        self.assertEqual(m112.GROUPS, ('s1l', 's4n'))
        self.assertIs(m112.seed_scan, m.seed_scan)
        self.assertEqual(m112.OUT_DIR, m.OUT_DIR)
        self.assertEqual(m112.ME[1], str(HERE / 'm113_b89_frontier.py'))
        self.assertEqual(m112.CP1_JOB_STOP, m.CP1_JOB_WORST)
        self.assertEqual(m112.CP2_JOB_STOP_A, m.CP2_JOB_WORST)

    def test_stages(self):
        self.assertEqual({g: v[:3] for g, v in m.STAGES.items()}, {'s1l': (1, 4, 20_000), 's4n': (4, 2, 20_000)})
        self.assertEqual(m112.group_of(1, 4), 's1l')
        self.assertEqual(m112.group_of(4, 2), 's4n')
        with self.assertRaises(SystemExit):
            m112.group_of(3, 2)

    def test_seeds(self):
        val = [s for v in m.STAGES.values() for s in v[3]]
        self.assertEqual(val, list(range(140000, 140008)) + list(range(140100, 140108)))
        self.assertEqual(m.PIPELINE_SEEDS, list(range(140990, 141000)))
        allv = val + m.PIPELINE_SEEDS
        self.assertEqual(len(set(allv)), len(allv))
        self.assertTrue(all(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1] for s in allv))
        self.assertTrue(all(m.LANE_B[0] <= s <= m.LANE_B[1] for s in allv))
        self.assertFalse(set(allv) & set(m.DEV_SEEDS))
        self.assertFalse(set(allv) & m.SEALED)
        self.assertFalse(any(137000 <= s <= 139999 for s in allv))
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))
        self.assertEqual(set(m.PIPE.values()) - set(m.PIPELINE_SEEDS), set())

    def test_budget(self):
        self.assertEqual(m.CP1_JOB_WORST, 640_480)
        self.assertEqual(m.CP2_JOB_WORST, 1_280_960)
        self.assertEqual(sum(x[6] for x in m112.specs('cp1', 48600)), m.CP1_JOB_WORST)
        self.assertEqual(sum(x[6] for x in m112.specs('cp2', 48600)), m.CP2_JOB_WORST)
        self.assertLessEqual(m.STEP0_LIMIT + 3 * (m.CP1_JOB_WORST + m.CP2_JOB_WORST) + m.REPLAY_RESERVE,
                             m.TOTAL_HARD_STOP)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (5_500_000, 6_500_000))

    def test_specs(self):
        s = m112.specs('cp1', 48600)
        self.assertEqual(len(s), 32)
        self.assertEqual([x[0] for x in s[:4]], ['s1l', 's1l', 's4n', 's4n'])
        self.assertEqual([x[1] for x in s[:2]], ['m75_arm_of_48600', 'm106_bomb_of_48600'])
        self.assertFalse(any(x[5] for x in s))
        d = m112.specs('cp2', 48600)
        self.assertEqual(len(d), 64)
        self.assertTrue(all(x[5] and x[4] in m.DEV_SEEDS for x in d))

    def test_identities(self):
        for g, (c, st, d, seed, ref) in m.IDENTITIES.items():
            self.assertEqual((st, d), m.STAGES[g][:2])
            self.assertEqual(c, 'm75_arm_of_48600')
            self.assertTrue(pathlib.Path(f'{ref}.json').exists(), ref)

    def test_non_seed_hits_are_classified(self):
        self.assertEqual(set(m.NON_SEED_LEDGER_HITS), {('T-20261128-122', 140832), ('T-20261128-203', 140000)})


class Rules(unittest.TestCase):
    def test_cp1(self):
        r = m.cp1_rule(_c(10, 13, 12, 14))          # +5, each stage >= REF - 1
        self.assertEqual((r['verdict'], r['margin']), ('PASS_STOP', 5))
        r = m.cp1_rule(_c(10, 14, 12, 16))          # +8, each stage >= REF
        self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')
        r = m.cp1_rule(_c(10, 19, 12, 11))          # +8 but S4 B89 < REF: pass, not unambiguous
        self.assertEqual(r['verdict'], 'PASS_STOP')
        r = m.cp1_rule(_c(10, 20, 12, 10))          # S4 B89 < REF - 1: not a pass; pooled > REF -> INDETERMINATE
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        r = m.cp1_rule(_c(10, 13, 12, 13))          # +4
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        r = m.cp1_rule(_c(10, 11, 12, 11))          # pooled equal
        self.assertEqual(r['verdict'], 'FALSIFIED')
        r = m.cp1_rule(_c(10, 9, 12, 12))
        self.assertEqual(r['verdict'], 'FALSIFIED')

    def test_final(self):
        ok = {'s1l': True, 's4n': True}
        r = m.final_rule(_c(30, 36, 28, 30), True, ok)        # +8, stages within -2
        self.assertEqual(r['verdict'], 'SUPPORTED')
        r = m.final_rule(_c(30, 41, 28, 25), True, ok)        # S4 below REF - 2
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        r = m.final_rule(_c(30, 37, 28, 28), True, ok)        # +7
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        r = m.final_rule(_c(30, 36, 28, 30), False, ok)       # a non-genuine reported clear
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        r = m.final_rule(_c(30, 36, 28, 30), True, {'s1l': True, 's4n': False})
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        r = m.final_rule(_c(30, 30, 28, 28), True, ok)
        self.assertEqual(r['verdict'], 'FALSIFIED')


class Gates(unittest.TestCase):
    def test_cp2_gate_unambiguous_only(self):
        self.assertEqual(m112.cp2_gate([PRE, CP1_OK]), 'T-2')
        self.assertIsNone(m112.cp2_gate([PRE, dict(CP1_OK, status='review_required')]))
        self.assertIsNone(m112.cp2_gate([PRE, dict(CP1_OK, metrics={'cp1_unambiguous': False, 'cp1_pass': True})]))
        self.assertIsNone(m112.cp2_gate([PRE, dict(CP1_OK, intervention='M112 CP1 (lane B)')]))

    def test_cp2_gate_amendment_a(self):
        # supervisor Cycle 74 (brief 2026-12-12-c rank 1): a passed, not unambiguous M113 CP1 (T-370) + an experiment_plan
        # 'M113 Amendment A' that cites it opens CP2; nothing else does
        cp1 = dict(CP1_OK, status='review_required', metrics={'cp1_unambiguous': False, 'cp1_pass': True})
        amend = {'kind': 'experiment_plan', 'intervention': 'M113 Amendment A (supervisor Cycle 74)', 'event_id': 'T-3',
                 'parent_ids': ['T-2', 'T-1'], 'metrics': {'cites': ['T-2', 'T-1']}}
        self.assertIsNone(m112.cp2_gate([PRE, cp1]))                                   # no amendment: stop
        self.assertEqual(m112.cp2_gate([PRE, cp1, amend]), 'T-2')
        self.assertIsNone(m112.cp2_gate([PRE, amend, cp1]))                            # amendment must follow CP1
        self.assertIsNone(m112.cp2_gate([PRE, cp1, dict(amend, parent_ids=['T-1'], metrics={})]))   # must cite CP1
        self.assertIsNone(m112.cp2_gate([PRE, cp1, dict(amend, intervention='M112 Amendment A')]))  # other task
        self.assertIsNone(m112.cp2_gate([PRE, cp1, dict(amend, kind='measurement')]))
        self.assertIsNone(m112.cp2_gate([PRE, dict(cp1, metrics={'cp1_pass': False}), amend]))     # CP1 must pass
        self.assertTrue(m112.seed_allowed(_ns(seed=42152, dev=True), events=[PRE, cp1, amend]))
        self.assertFalse(m112.seed_allowed(_ns(seed=42152, dev=True), events=[PRE, cp1]))

    def test_seed_allowed(self):
        self.assertFalse(m112.seed_allowed(_ns(), events=[]))
        self.assertTrue(m112.seed_allowed(_ns(), events=[PRE]))
        self.assertTrue(m112.seed_allowed(_ns(seed=140100, stage=4, difficulty=2), events=[PRE]))
        self.assertFalse(m112.seed_allowed(_ns(seed=140100), events=[PRE]))                 # S4 seed on S1L
        self.assertFalse(m112.seed_allowed(_ns(seed=140000, stage=1, difficulty=3), events=[PRE]))  # Hard: no
        self.assertFalse(m112.seed_allowed(_ns(seed=42152, dev=True), events=[PRE]))         # dev needs CP1 gate
        self.assertTrue(m112.seed_allowed(_ns(seed=42152, dev=True), events=[PRE, CP1_OK]))
        self.assertTrue(m112.seed_allowed(_ns(seed=140990, check=True), events=[]))
        self.assertFalse(m112.seed_allowed(_ns(seed=140000, check=True), events=[]))
        self.assertTrue(m112.seed_allowed(_ns(seed=135500, cand='m75_arm_of_48600', identity=True), events=[]))
        self.assertFalse(m112.seed_allowed(_ns(seed=135500, identity=True), events=[]))     # B89 not an identity
        self.assertFalse(m112.seed_allowed(_ns(seed=43000), events=[PRE]))
        self.assertFalse(m112.seed_allowed(_ns(arm='none'), events=[PRE]))


if __name__ == '__main__':
    unittest.main()
