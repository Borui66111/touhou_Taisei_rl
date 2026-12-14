"""Tests for research/rsi/m90_scale_distill.py (pure parts; no simulator, no torch)."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m90_scale_distill as m  # noqa: E402


class Seeds(unittest.TestCase):
    def test_blocks_lane_b_disjoint(self):
        blocks = [(b, b + m.BLOCK_WIDTH90 - 1) for b in m.BLOCK90.values()]
        for lo, hi in blocks:
            self.assertTrue(121000 <= lo and hi <= 121999)
            self.assertFalse(lo <= 42167 and 42152 <= hi)
            self.assertFalse(lo <= 43099 and 43000 <= hi)
            self.assertFalse(lo <= 109999 and 104000 <= hi)
            self.assertFalse(lo <= 139999 and 130000 <= hi)
            self.assertFalse(lo <= 120999 and 120000 <= hi)          # M89
            self.assertFalse(lo <= 119999 and 119000 <= hi)          # M87 (incl. its val seeds = M90's val seeds)
        for (l1, h1), (l2, h2) in zip(blocks, blocks[1:]):
            self.assertLess(h1, l2)
        self.assertEqual(m.SCAN_BLOCKS, [(121000, 121999)])

    def test_indices(self):
        self.assertEqual((m.START, m.LO, m.CP1_INDEX, m.HI), (71, 72, 89, 107))
        self.assertEqual(m.HI - m.LO + 1, 36)
        self.assertEqual(m.WINDOW, list(range(64, 72)))

    def test_budget_lines(self):
        self.assertGreaterEqual(m.JOB_HARD_STOP, 200_704 + 36 * 25_088 + 8 * 10_015 + 12 * 20_015)
        self.assertLessEqual(m.CP1_HARD_STOP, m.TOTAL_HARD_STOP)
        self.assertEqual(m.TOTAL_HARD_STOP, 8_000_000)


class Refs(unittest.TestCase):
    def test_index71_refs(self):
        self.assertEqual(m.REF71_ARM_MEAN, sum(m.REF71_SCORE.values()) / 3)
        self.assertAlmostEqual(float(m.CP1_ARM * m.REF71_ARM_MEAN), 16149.95, places=2)
        self.assertEqual(float(m.REF71_S3[48600]), 8545.125)


def _v(score, s3, e=4, bombs=0):
    return {'score': Fraction(score), 's3_mean': Fraction(s3), 'e_clears': e, 'bombs': bombs}


class CP1(unittest.TestCase):
    def test_hold_is_pass_but_not_unambiguous(self):
        v = {p: _v(m.REF71_SCORE[p], m.REF71_S3[p]) for p in m.PARENTS}
        r = m.cp1_rule(v)
        self.assertTrue(r['pass'])
        self.assertTrue(r['unambiguous_by_condition']['arm_score'])            # 1.00 > 0.98 x 1.02 = 0.9996
        self.assertTrue(r['unambiguous_pass'])

    def test_thresholds(self):
        v = {p: _v(m.REF71_SCORE[p] * Fraction(97, 100), m.REF71_S3[p]) for p in m.PARENTS}
        r = m.cp1_rule(v)
        self.assertFalse(r['conditions']['arm_score'])                         # 0.97 < 0.98
        self.assertEqual(r['lineages_ok'], 3)
        v = {p: _v(m.REF71_SCORE[p], m.REF71_S3[p] * Fraction(79, 100)) for p in m.PARENTS}
        self.assertFalse(m.cp1_rule(v)['conditions']['no_collapse'])
        v = {p: _v(m.REF71_SCORE[p], m.REF71_S3[p], e=3) for p in m.PARENTS}
        r = m.cp1_rule(v)
        self.assertFalse(r['conditions']['easy_guard'])
        v = {p: _v(m.REF71_SCORE[p], m.REF71_S3[p], e=4 if p != 48500 else 2) for p in m.PARENTS}
        r = m.cp1_rule(v)
        self.assertTrue(r['conditions']['easy_guard'])
        self.assertFalse(r['unambiguous_by_condition']['easy_guard'])
        v = {p: _v(m.REF71_SCORE[p], m.REF71_S3[p], bombs=1 if p == 48700 else 0) for p in m.PARENTS}
        self.assertFalse(m.cp1_rule(v)['pass'])

    def test_lineage_count(self):
        v = {p: _v(m.REF71_SCORE[p] * (Fraction(96, 100) if p == 48500 else Fraction(102, 100)), m.REF71_S3[p])
             for p in m.PARENTS}
        r = m.cp1_rule(v)
        self.assertEqual(r['lineages_ok'], 2)
        self.assertTrue(r['conditions']['lineages'])
        self.assertFalse(r['unambiguous_by_condition']['lineages'])


class CP2(unittest.TestCase):
    def _arm(self, s3, n=14, e=16, ed=5, bombs=0):
        return {p: {'s3_values': [s3] * 16, 'n_clears': n, 'e_clears': e, 'e_deaths': ed, 'bombs': bombs}
                for p in m.PARENTS}

    def test_rule(self):
        ref = {p: {'s3_values': [8000] * 16} for p in m.PARENTS}
        self.assertEqual(m.cp2_rule(self._arm(8400), ref)['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(self._arm(8399), ref)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(self._arm(7999), ref)['verdict'], 'FALSIFIED')
        self.assertEqual(m.cp2_rule(self._arm(9000, n=13), ref)['verdict'], 'INDETERMINATE')   # 39 < 41
        self.assertEqual(m.cp2_rule(self._arm(9000, ed=9), ref)['verdict'], 'INDETERMINATE')   # 27 > 24
        self.assertEqual(m.cp2_rule(self._arm(9000, e=15), ref)['verdict'], 'INDETERMINATE')   # 45 < 46
        self.assertEqual(m.cp2_rule(self._arm(9000, bombs=1), ref)['verdict'], 'INDETERMINATE')


class Values(unittest.TestCase):
    def test_truncation_rules(self):
        self.assertEqual(m.value20({'cleared': True, 'alive_frames': 17000, 'frames': 17100}), 20000)
        self.assertEqual(m.value20({'cleared': False, 'alive_frames': 13000, 'frames': 13200}), 13000)
        self.assertEqual(m.value10({'cleared': False, 'alive_frames': 9996, 'frames': 10400}), 10000)
        self.assertEqual(m.value10({'cleared': False, 'alive_frames': 7000, 'frames': 7300}), 7000)
        self.assertEqual(m.value10_plain({'cleared': False, 'alive_frames': 9996, 'frames': 10400}), 9996)
        self.assertEqual(m.value10_plain({'cleared': True, 'alive_frames': 9000, 'frames': 9100}), 10000)


class Wiring(unittest.TestCase):
    def test_bind(self):
        m87 = m.bind()
        self.assertEqual((m87.START, m87.LO, m87.HI), (71, 72, 107))
        self.assertEqual(m87.BLOCK87, m.BLOCK90)
        self.assertEqual(m87.TASK_ID, 'M90')
        self.assertEqual(m87.ME, m.ME)
        self.assertIs(m87.prereg_id, m.prereg_id)

    def test_pin(self):
        self.assertEqual(m.sha256(HERE / 'm87_shield_distill.py'), m.M87_SHA256)

    def test_single_arm(self):
        with self.assertRaises(SystemExit):
            m.cmd_phase(['phase', '--arm', 'ctrl', '--phase', '72'])


class CP2Gates(unittest.TestCase):
    def test_episode_order_and_blocks(self):
        eps = m.cp2_episodes()
        self.assertEqual(len(eps), 80)
        self.assertEqual([e[0] for e in eps[-16:]], ['combo'] * 16)          # report-only episodes last
        self.assertEqual(len(m.cp2_episodes(combo=False)), 64)
        self.assertTrue(all(s in m.DEV_SEEDS for _, _, s in eps))
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))
        self.assertEqual(m.DEV_BLOCKS, {'arm': ('s3e', 's1n', 's1e'), 'm75': ('s3e',)})

    def test_budget(self):
        self.assertLessEqual(3 * m.CP2_JOB_HARD_STOP, m.CP2_HARD_STOP)
        self.assertLessEqual(m.CP1_HARD_STOP + m.CP2_HARD_STOP + 210_000, m.TOTAL_HARD_STOP)

    def test_dev_children_refuse_without_cp1(self):
        if m.cp1_unambiguous_id() is None:
            with self.assertRaises(SystemExit):
                m.cmd_dev_episode(['dev-episode', '--seed', '42152'])
            with self.assertRaises(SystemExit):
                m.cmd_combo_episode(['combo-episode', '--library', 'x', '--resource-path', 'y', '--parent', '48500',
                                     '--seed', '42152', '--out-prefix', 'z'])

    def test_identity_refuses_dev(self):
        with self.assertRaises(SystemExit):
            m.cmd_dev_identity_child(['dev-identity', '--block', 's3e', '--seed', '42152', '--arm', 'm75',
                                      '--parent', '48500'])


if __name__ == '__main__':
    unittest.main()
