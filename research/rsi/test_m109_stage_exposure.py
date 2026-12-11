"""Tests for research/rsi/m109_stage_exposure.py (M109 Stage 5/6 exposure training; pure rules, schedule, seeds,
budget, gates)."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m109_stage_exposure as m  # noqa: E402


def _cp1(s56_a, s56_c, s3_a, s3_c, easy):
    v = {}
    for who, s56, s3 in (('s56', s56_a, s3_a), ('ctrl', s56_c, s3_c)):
        v[who] = {p: {'s56_values': [s56] * 16, 's3_values': [s3] * 8, 'e_clears': easy // 3 + (1 if i < easy % 3 else 0)}
                  for i, p in enumerate(m.PARENTS)}
    return v


def _cp2(s56_a, s56_c, s3_a, s3_c, normal, easy, bombs=0):
    v = {'s56': {}, 'ctrl': {}}
    for i, p in enumerate(m.PARENTS):
        v['s56'][p] = {'s56_values': [s56_a] * 32, 's3_values': [s3_a] * 16,
                       'n_clears': normal // 3 + (1 if i < normal % 3 else 0),
                       'e_clears': easy // 3 + (1 if i < easy % 3 else 0), 'bombs': bombs if i == 0 else 0}
        v['ctrl'][p] = {'s56_values': [s56_c] * 32, 's3_values': [s3_c] * 16}
    return v


class Design(unittest.TestCase):
    def test_indices_and_pins(self):
        self.assertEqual((m.START, m.LO, m.CP1_INDEX, m.HI), (71, 72, 80, 89))
        self.assertEqual(m.M106_SHA256[:8], '69ec8777')
        self.assertEqual(m.WHO, ('s56', 'ctrl'))

    def test_schedule_only_changes_from_72(self):
        base = lambda j: 3 if j % 2 == 0 else 1   # noqa: E731  (the recipe's m75.stage_of)
        for j in range(0, 72):
            self.assertEqual(m.stage109(j, base), base(j))
        got = [m.stage109(j, base) for j in range(72, 90)]
        self.assertEqual(got, [5, 1, 6, 3] * 4 + [5, 1])
        self.assertEqual([m.stage109(j, base) for j in range(72, 81)].count(5), 3)
        self.assertEqual([m.stage109(j, base) for j in range(72, 90)].count(6), 4)

    def test_seed_blocks_lane_b_disjoint_and_reserved(self):
        blocks = [(m.BLOCK109[p], m.BLOCK109[p] + m.BLOCK_WIDTH109 - 1) for p in m.PARENTS]
        self.assertEqual(blocks, [(127000, 127199), (127200, 127399), (127400, 127599)])
        for lo, hi in blocks:
            self.assertTrue(m.LANE_B109[0] <= lo <= hi < m.RESERVED[0])
        val = [s for v in m.VAL109.values() for s in v[2]] + m.PIPELINE_SEEDS
        self.assertTrue(all(m.RESERVED[0] <= s <= m.RESERVED[1] for s in val))
        self.assertEqual(len(set(val)), len(val))
        self.assertFalse(set(val) & set(m.DEV_SEEDS))
        self.assertFalse(any(s in m.SEALED for s in val))
        self.assertEqual({k: (v[0], v[1], v[2][0], v[2][-1], v[3]) for k, v in m.VAL109.items()},
                         {'s5e': (5, 1, 127800, 127807, 30000), 's6e': (6, 1, 127850, 127857, 30000),
                          's3e': (3, 1, 127900, 127907, 20000), 's1e': (1, 1, 127950, 127953, 20000)})

    def test_dev_design(self):
        self.assertEqual({k: (v[0], v[1], v[3]) for k, v in m.DEV109.items()},
                         {'s5e': (5, 1, 30000), 's6e': (6, 1, 30000), 's3e': (3, 1, 20000), 's1n': (1, 2, 20000),
                          's1e': (1, 1, 20000)})
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))
        e = m.cp2_entries()
        self.assertEqual(len(e), 16 * 10)
        prim = [x for x in e if (x[0], x[1]) in m.CP2_PRIMARY]
        self.assertEqual(e[:len(prim)], prim)        # report entries queued last (cut first)

    def test_budget_lines(self):
        self.assertEqual(m.WINDOW_DECISIONS + m.TRAIN_JOB, 652_288)
        self.assertEqual(m.VAL_JOB_WORST, 720_420)
        worst = m.CHECKS_HARD_STOP + 3 * (m.JOB_HARD_STOP + m.CTRL_JOB_HARD_STOP + m.CP2_JOB_HARD_STOP)
        self.assertLessEqual(worst, m.TOTAL_HARD_STOP)
        self.assertEqual(m.TOTAL_HARD_STOP, 9_600_000)


class Rules(unittest.TestCase):
    def test_value_cap(self):
        self.assertEqual(m.value_cap({'cleared': True, 'alive_frames': 17000}, 30000), 30000)
        self.assertEqual(m.value_cap({'cleared': False, 'alive_frames': 2345}, 30000), 2345)

    def test_cp1_unambiguous(self):
        r = m.cp1_rule(_cp1(2800, 2000, 9000, 9000, 12))
        self.assertEqual(r['s56_ratio'], Fraction(14, 10))
        self.assertTrue(r['unambiguous_pass'])
        self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')

    def test_cp1_pass_but_stop(self):
        self.assertEqual(m.cp1_rule(_cp1(2700, 2000, 9000, 9000, 12))['verdict'], 'PASS_STOP')   # 1.35
        self.assertEqual(m.cp1_rule(_cp1(3000, 2000, 8800, 9000, 12))['verdict'], 'PASS_STOP')   # S3 0.978
        self.assertEqual(m.cp1_rule(_cp1(3000, 2000, 9000, 9000, 11))['verdict'], 'PASS_STOP')   # Easy 11/12

    def test_cp1_fail(self):
        self.assertEqual(m.cp1_rule(_cp1(2580, 2000, 9000, 9000, 12))['verdict'], 'INDETERMINATE')  # 1.29
        self.assertEqual(m.cp1_rule(_cp1(2600, 2000, 8500, 9000, 12))['verdict'], 'INDETERMINATE')  # S3 0.944
        self.assertEqual(m.cp1_rule(_cp1(2600, 2000, 9000, 9000, 10))['verdict'], 'INDETERMINATE')  # Easy 10
        self.assertEqual(m.cp1_rule(_cp1(2190, 2000, 9000, 9000, 12))['verdict'], 'FALSIFIED')      # 1.095
        self.assertEqual(m.cp1_rule(_cp1(2200, 2000, 9000, 9000, 12))['verdict'], 'INDETERMINATE')  # 1.10

    def test_cp1_boundaries(self):
        self.assertTrue(m.cp1_rule(_cp1(2600, 2000, 9500, 10000, 11))['pass'])    # exactly 1.30 / 0.95 / 11
        self.assertTrue(m.cp1_rule(_cp1(2800, 2000, 9800, 10000, 12))['unambiguous_pass'])   # 1.40 / 0.98 / 12

    def test_cp2(self):
        self.assertEqual(m.cp2_rule(_cp2(2600, 2000, 9500, 10000, 40, 46))['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(_cp2(2600, 2000, 9500, 10000, 39, 46))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(_cp2(2600, 2000, 9500, 10000, 40, 45))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(_cp2(2600, 2000, 9400, 10000, 40, 46))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(_cp2(2600, 2000, 9500, 10000, 40, 46, bombs=1))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(_cp2(2190, 2000, 9500, 10000, 48, 48))['verdict'], 'FALSIFIED')

    def test_cp2_gate(self):
        ok = {'kind': 'measurement', 'intervention': 'M109 CP1 (lane B)', 'status': 'succeeded', 'event_id': 'T-1',
              'metrics': {'cp1_unambiguous': True}}
        self.assertEqual(m.cp2_gate([ok]), 'T-1')
        self.assertIsNone(m.cp2_gate([dict(ok, status='failed')]))
        self.assertIsNone(m.cp2_gate([dict(ok, metrics={'cp1_unambiguous': False})]))
        self.assertIsNone(m.cp2_gate([dict(ok, intervention='M106 CP1')]))
        self.assertIsNone(m.cp2_gate([dict(ok, kind='experiment_plan')]))


if __name__ == '__main__':
    unittest.main()
