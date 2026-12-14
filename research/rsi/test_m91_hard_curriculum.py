"""Pure tests of research/rsi/m91_hard_curriculum.py (no simulator, no torch)."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m91_hard_curriculum as m91  # noqa: E402


class Schedule(unittest.TestCase):
    def test_stage_and_difficulty(self):
        for j in range(m91.LO, m91.HI + 1):
            self.assertEqual(m91.stage_of(j), 3 if j % 2 == 0 else 1)
            self.assertEqual(m91.difficulty_of(j), m91.EASY if j % 2 == 0 else m91.HARD)
        self.assertEqual(sum(1 for j in range(m91.LO, m91.HI + 1) if m91.difficulty_of(j) == m91.HARD), 12)
        self.assertEqual(m91.CP1_IDX, 83)
        self.assertEqual(sum(1 for j in range(m91.LO, m91.CP1_IDX + 1)), 12)

    def test_torch_seed(self):
        self.assertEqual(m91.torch_seed(48500, 72), 4_850_000 + 72 + 9_100_000)

    def test_blocks(self):
        blocks = [(m91.BLOCK91[p], m91.BLOCK91[p] + 999) for p in m91.PARENTS]
        for lo, hi in blocks:
            self.assertTrue(130000 <= lo and hi <= 139999)
        self.assertEqual(len({b for b in blocks}), 3)
        for _, _, seeds in m91.VAL91.values():
            self.assertTrue(all(104000 <= s <= 109999 for s in seeds))
            self.assertFalse(any(43000 <= s <= 43099 for s in seeds))
        self.assertEqual([len(v[2]) for v in m91.VAL91.values()], [8, 8, 4])
        self.assertEqual(m91.DEV_SEEDS, list(range(42152, 42168)))


class Values(unittest.TestCase):
    def test_value20(self):
        self.assertEqual(m91.value20({'cleared': True, 'alive_frames': 12000}), 20000)
        self.assertEqual(m91.value20({'cleared': False, 'alive_frames': 7000}), 7000)

    def test_value10(self):
        self.assertEqual(m91.value10({'frames': 12000, 'alive_frames': 9990}), 10000)
        self.assertEqual(m91.value10({'frames': 8000, 'alive_frames': 7800}), 7800)

    def test_bombs(self):
        self.assertEqual(m91.bombs({}), 0)
        self.assertEqual(m91.bombs({'bomb_attempts': 1, 'bombs_used': 2}), 3)


def _cp1(hp, ha, sp, sa, e=12, b=0):
    return m91.cp1_rule({'s1h': hp, 's3e': sp, 'e_clears': 12, 'bombs': 0},
                        {'s1h': ha, 's3e': sa, 'e_clears': e, 'bombs': b})


class CP1(unittest.TestCase):
    def test_pass_and_unambiguous(self):
        r = _cp1([1000] * 24, [1200] * 24, [9000] * 24, [9000] * 24)
        self.assertTrue(r['pass'])
        self.assertTrue(r['unambiguous_pass'])          # 1.20 > 1.15 x 1.02 = 1.173

    def test_hard_threshold_exact(self):
        r = _cp1([1000] * 24, [1150] * 24, [9000] * 24, [9000] * 24)
        self.assertTrue(r['conditions']['hard_ratio'])
        self.assertFalse(r['unambiguous_pass'])
        r = _cp1([1000] * 24, [1149] * 24, [9000] * 24, [9000] * 24)
        self.assertFalse(r['pass'])

    def test_s3_floor(self):
        r = _cp1([1000] * 24, [2000] * 24, [10000] * 24, [9000] * 24)
        self.assertTrue(r['conditions']['s3_ratio'])
        self.assertFalse(r['unambiguous_by_condition']['s3_ratio'])   # 0.90 is not > 0.918
        r = _cp1([1000] * 24, [2000] * 24, [10000] * 24, [8999] * 24)
        self.assertFalse(r['pass'])

    def test_easy_and_bombs(self):
        self.assertFalse(_cp1([1000] * 24, [2000] * 24, [9000] * 24, [9000] * 24, e=9)['pass'])
        r = _cp1([1000] * 24, [2000] * 24, [9000] * 24, [9000] * 24, e=10)
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])
        self.assertFalse(_cp1([1000] * 24, [2000] * 24, [9000] * 24, [9000] * 24, b=1)['pass'])

    def test_pooled_mean(self):
        r = _cp1([0] * 8 + [3000] * 16, [2300] * 24, [9000] * 24, [9000] * 24)
        self.assertEqual(r['hard_mean']['parent'], Fraction(2000))
        self.assertTrue(r['conditions']['hard_ratio'])


def _cp2(hard=8, s3=8500, normal=38, easy=46, ed=24, bombs=0, cp1=True):
    return m91.cp2_rule({'hard_clears': hard, 's3_values': [s3] * 48, 'normal_clears': normal, 'easy_clears': easy,
                         'easy_deaths': ed, 'bombs': bombs}, cp1_pass=cp1)['verdict']


class CP2(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(m91.CP2_S3_RATIO * m91.M87_ARM71_S3_DEV20K, Fraction(8418246875, 1000000))

    def test_verdicts(self):
        self.assertEqual(_cp2(), 'SUPPORTED')
        self.assertEqual(_cp2(hard=7), 'INDETERMINATE')
        self.assertEqual(_cp2(hard=2), 'FALSIFIED')
        self.assertEqual(_cp2(hard=3, s3=1000), 'INDETERMINATE')
        self.assertEqual(_cp2(cp1=False), 'FALSIFIED')
        self.assertEqual(_cp2(s3=8418), 'INDETERMINATE')
        self.assertEqual(_cp2(normal=37), 'INDETERMINATE')
        self.assertEqual(_cp2(easy=45), 'INDETERMINATE')
        self.assertEqual(_cp2(ed=25), 'INDETERMINATE')
        self.assertEqual(_cp2(bombs=1), 'INDETERMINATE')

    def test_job_hard_stop(self):
        self.assertEqual(m91.cp2_job_hard_stop(7_500_000 - 3 * 2_000_000), 1_601_200)
        self.assertEqual(m91.cp2_job_hard_stop(3_600_000), 1_300_000)


class Gates(unittest.TestCase):
    def test_sealed_and_sets(self):
        self.assertFalse(m91._allowed('parent71', 'check', 's1h', 43010, 'none', 48500))
        self.assertTrue(m91._allowed('parent71', 'check', 's1h', m91.CHECK_SEED, 'none', 48500))
        self.assertFalse(m91._allowed('idx83', 'check', 's1h', m91.CHECK_SEED, 'none', 48500))
        self.assertTrue(m91._allowed('m75_107', 'identity', 's1e', 107200, 'none', 48500))
        self.assertFalse(m91._allowed('m75_107', 'identity', 's1e', 107200, 'combo', 48500))
        self.assertFalse(m91._allowed('m75_107', 'identity', 's1e', 107200, 'none', 48600))
        self.assertFalse(m91._allowed('idx95', 'val', 's1h', 109400, 'none', 48500))
        self.assertFalse(m91._allowed('idx83', 'val', 's1h', 109400, 'combo', 48500))

    def test_dev_needs_cp1(self):
        if not m91.cp1_unambiguous():
            self.assertFalse(m91._allowed('idx95', 'dev', 's1h', 42152, 'none', 48500))


if __name__ == '__main__':
    unittest.main()
