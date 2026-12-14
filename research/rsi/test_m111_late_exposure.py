"""Tests for research/rsi/m111_late_exposure.py (M111 late-stage exposure v2 on ARM-B-89; pure rules, schedule, seeds,
budget, gates, restore inputs, smoke label check)."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m111_late_exposure as m  # noqa: E402


def _split(n, i):
    return n // 3 + (1 if i < n % 3 else 0)


def _cp1(s56_a, s56_c, s3_a, s3_c, easy):
    v = {}
    for who, s56, s3 in (('late', s56_a, s3_a), ('ref', s56_c, s3_c)):
        v[who] = {p: {'s56_values': [s56] * 16, 's3_values': [s3] * 8, 'e_clears': _split(easy, i)}
                  for i, p in enumerate(m.PARENTS)}
    return v


def _cp2(s56_a, s56_c, s3_a, s3_c, normal, easy):
    v = {'late': {}, 'ref': {}}
    for i, p in enumerate(m.PARENTS):
        v['late'][p] = {'s56_values': [s56_a] * 32, 's3_values': [s3_a] * 16, 'n_clears': _split(normal, i),
                        'e_clears': _split(easy, i)}
        v['ref'][p] = {'s56_values': [s56_c] * 32, 's3_values': [s3_c] * 16}
    return v


class Design(unittest.TestCase):
    def test_indices_and_pins(self):
        self.assertEqual((m.START, m.LO, m.CP1_INDEX, m.HI), (89, 90, 98, 107))
        self.assertEqual(m.M106_SHA256[:8], '2e6ad936')
        self.assertEqual(m.M109_SHA256[:8], 'c3e08e47')
        self.assertEqual(m.WHO, ('late', 'ref'))

    def test_schedule_only_changes_from_90(self):
        base = lambda j: 3 if j % 2 == 0 else 1   # noqa: E731  (the recipe's m75.stage_of)
        for j in range(0, 90):
            self.assertEqual(m.stage111(j, base), base(j))
        got = [m.stage111(j, base) for j in range(90, 108)]
        self.assertEqual(got, [3, 5, 1, 3, 6, 3] * 3)
        self.assertEqual((got.count(3), got.count(1), got.count(5), got.count(6)), (9, 3, 3, 3))
        self.assertEqual([m.stage111(j, base) for j in range(90, 99)], [3, 5, 1, 3, 6, 3, 3, 5, 1])

    def test_seed_blocks_lane_b_disjoint_and_reserved(self):
        blocks = [(m.BLOCK111[p], m.BLOCK111[p] + m.BLOCK_WIDTH111 - 1) for p in m.PARENTS]
        self.assertEqual(blocks, [(128000, 128199), (128200, 128399), (128400, 128599)])
        for lo, hi in blocks:
            self.assertTrue(m.LANE_B111[0] <= lo <= hi < m.RESERVED[0])
        val = [s for v in m.VAL111.values() for s in v[2]] + m.PIPELINE_SEEDS
        self.assertTrue(all(m.RESERVED[0] <= s <= m.RESERVED[1] for s in val))
        self.assertEqual(len(set(val)), len(val))
        self.assertFalse(set(val) & set(m.DEV_SEEDS))
        self.assertFalse(any(s in m.SEALED for s in val))
        self.assertFalse(any(137000 <= s <= 137999 for s in val))          # lane A's M110 block
        self.assertEqual({k: (v[0], v[1], v[2][0], v[2][-1], len(v[2]), v[3]) for k, v in m.VAL111.items()},
                         {'s5e': (5, 1, 128800, 128807, 8, 30000), 's6e': (6, 1, 128850, 128857, 8, 30000),
                          's3e': (3, 1, 128900, 128907, 8, 20000), 's1e': (1, 1, 128950, 128953, 4, 20000)})
        self.assertEqual(m.PIPELINE_SEEDS, list(range(128990, 129000)))

    def test_dev_design(self):
        self.assertEqual({k: (v[0], v[1], v[3]) for k, v in m.DEV111.items()},
                         {'s5e': (5, 1, 30000), 's6e': (6, 1, 30000), 's3e': (3, 1, 20000), 's1n': (1, 2, 20000),
                          's1e': (1, 1, 20000)})
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))
        e = m.cp2_entries()
        self.assertEqual(len(e), 16 * 8)
        self.assertEqual([x[:2] for x in e[::16]], m.CP2_ENTRIES)

    def test_budget_lines(self):
        self.assertEqual(m.WINDOW_DECISIONS + m.TRAIN_JOB, 652_288)
        self.assertEqual(m.VAL_ARM_WORST, 720_420)
        worst = m.CHECKS_HARD_STOP + 3 * (m.JOB_HARD_STOP + m.CP2_JOB_HARD_STOP)
        self.assertLessEqual(worst, m.TOTAL_HARD_STOP)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (8_000_000, 9_600_000))
        self.assertLessEqual(m.JOB_WALL_S, 6 * 3600)


class Rules(unittest.TestCase):
    def test_value_cap(self):
        self.assertEqual(m.value_cap({'cleared': True, 'alive_frames': 17000}, 30000), 30000)
        self.assertEqual(m.value_cap({'cleared': False, 'alive_frames': 2345}, 30000), 2345)

    def test_cp1_unambiguous(self):
        r = m.cp1_rule(_cp1(2700, 2000, 9800, 10000, 12))
        self.assertEqual(r['s56_ratio'], Fraction(135, 100))
        self.assertTrue(r['unambiguous_pass'])
        self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')

    def test_cp1_pass_but_stop(self):
        self.assertEqual(m.cp1_rule(_cp1(2680, 2000, 9000, 9000, 12))['verdict'], 'PASS_STOP')    # 1.34
        self.assertEqual(m.cp1_rule(_cp1(3000, 2000, 9700, 10000, 12))['verdict'], 'PASS_STOP')   # S3 0.97
        self.assertEqual(m.cp1_rule(_cp1(3000, 2000, 9000, 9000, 11))['verdict'], 'PASS_STOP')    # Easy 11/12

    def test_cp1_boundaries(self):
        r = m.cp1_rule(_cp1(2500, 2000, 9500, 10000, 11))                                         # 1.25 / 0.95 / 11
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])

    def test_cp1_miss(self):
        self.assertEqual(m.cp1_rule(_cp1(2490, 2000, 9000, 9000, 12))['verdict'], 'INDETERMINATE')  # 1.245
        self.assertEqual(m.cp1_rule(_cp1(2600, 2000, 9400, 10000, 12))['verdict'], 'INDETERMINATE')  # S3 0.94
        self.assertEqual(m.cp1_rule(_cp1(2600, 2000, 9000, 9000, 10))['verdict'], 'INDETERMINATE')  # Easy 10
        self.assertEqual(m.cp1_rule(_cp1(2190, 2000, 9000, 9000, 12))['verdict'], 'FALSIFIED')      # 1.095
        self.assertEqual(m.cp1_rule(_cp1(2200, 2000, 9000, 9000, 12))['verdict'], 'INDETERMINATE')  # 1.10

    def test_cp2(self):
        self.assertEqual(m.cp2_rule(_cp2(2600, 2000, 9500, 10000, 42, 46))['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(_cp2(2600, 2000, 9500, 10000, 41, 46))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(_cp2(2600, 2000, 9500, 10000, 42, 45))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(_cp2(2600, 2000, 9400, 10000, 42, 46))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(_cp2(2590, 2000, 9500, 10000, 48, 48))['verdict'], 'INDETERMINATE')  # 1.295
        self.assertEqual(m.cp2_rule(_cp2(2190, 2000, 9500, 10000, 48, 48))['verdict'], 'FALSIFIED')

    def test_cp2_gate(self):
        ok = {'kind': 'measurement', 'intervention': 'M111 CP1 (lane B)', 'status': 'succeeded', 'event_id': 'T-1',
              'metrics': {'cp1_unambiguous': True}}
        self.assertEqual(m.cp2_gate([ok]), 'T-1')
        self.assertIsNone(m.cp2_gate([dict(ok, status='failed')]))
        self.assertIsNone(m.cp2_gate([dict(ok, metrics={'cp1_unambiguous': False})]))
        self.assertIsNone(m.cp2_gate([dict(ok, intervention='M109 CP1')]))
        self.assertIsNone(m.cp2_gate([dict(ok, kind='experiment_plan')]))

    def test_cp2_gate_amendment_a(self):
        cp1 = {'kind': 'measurement', 'intervention': 'M111 CP1 (lane B)', 'status': 'failed', 'event_id': 'T-1',
               'metrics': {'cp1_pass': False, 'cp1_unambiguous': False}}

        def amend(parents=('T-1',), kind='experiment_plan', mark='M111 Amendment A (supervisor Cycle 72)', cites=()):
            return {'kind': kind, 'intervention': mark, 'event_id': 'T-2', 'parent_ids': list(parents),
                    'metrics': {'cites': list(cites)}}
        self.assertIsNone(m.cp2_gate([cp1]))
        self.assertEqual(m.cp2_gate([cp1, amend()]), 'T-1')
        self.assertEqual(m.cp2_gate([cp1, amend(parents=('T-0',), cites=('T-1',))]), 'T-1')
        self.assertIsNone(m.cp2_gate([amend(), cp1]))                           # amendment must follow CP1
        self.assertIsNone(m.cp2_gate([cp1, amend(parents=('T-0',))]))          # must cite the CP1 event
        self.assertIsNone(m.cp2_gate([cp1, amend(kind='measurement')]))
        self.assertIsNone(m.cp2_gate([cp1, amend(mark='M92 Amendment B')]))
        self.assertIsNone(m.cp2_gate([dict(cp1, intervention='M109 CP1'), amend()]))
        self.assertEqual((m.CP2_TOTAL_HARD_STOP_A, m.CP2_JOB_HARD_STOP_A), (4_200_000, 1_400_000))
        self.assertLessEqual(m.CP2_JOB_HARD_STOP_A, m.CP2_JOB_HARD_STOP)

    def test_restore_inputs(self):
        self.assertEqual(m.restore_inputs(5, [1, 3]), [0, 1, 0, 1, 0])
        self.assertEqual(m.restore_inputs(3, []), [0, 0, 0])
        with self.assertRaises(ValueError):
            m.restore_inputs(3, [3])

    def test_smoke_label_check(self):
        rec = {'bombs': [{'step': 2, 'bombs_used_delta': 1, 'alive': [True, True]},
                         {'step': 5, 'bombs_used_delta': 0, 'alive': [False, False]}]}
        self.assertTrue(m.smoke_label_check([0, 0, 1, 0, 0, 0], rec)['ok'])
        self.assertFalse(m.smoke_label_check([0, 0, 1, 0, 0, 1], rec)['ok'])     # dead-state request labelled
        self.assertFalse(m.smoke_label_check([0, 0, 0, 0, 0, 0], rec)['ok'])     # confirmed Bomb not labelled
        r = m.smoke_label_check([0] * 4, {'bombs': []})
        self.assertTrue(r['ok'])
        self.assertEqual(r['confirmed'], 0)


if __name__ == '__main__':
    unittest.main()
