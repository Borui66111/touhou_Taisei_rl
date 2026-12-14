"""Tests for research/rsi/m78_t76_student.py (no simulator, no torch): pins, constants (brief thresholds), the
projection arithmetic of the committed smoke, and the label rule on the committed smoke logs."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m78_t76_student as m  # noqa: E402
from m58_oracle_relabel import read_gz  # noqa: E402

SMOKE = m.OUT_DIR / 'checks' / 'smoke.json'


class Pins(unittest.TestCase):
    def test_m76_pinned(self):
        self.assertTrue(m.m76_file_ok())

    def test_constants(self):
        self.assertEqual((m.CP1_MIN_PICKUPS, m.CP1_MAX_LOST, m.CP1_MIN_CLEARS, m.CP1_MAX_DEATHS), (13403, 3763, 11, 9))
        self.assertEqual(m.CP1_MIN_PICKUPS, -(-106 * 12644 // 100))          # ceil(1.06 x 12,644)
        self.assertEqual(m.CP1_MAX_LOST, round(0.85 * 4427))                  # brief: 3,763 (0.85 x 4,427 = 3,762.95)
        self.assertEqual((m.TOTAL_BUDGET, m.CP1_HARD_STOP, m.CP2_HARD_STOP), (10_000_000, 7_500_000, 2_000_000))
        self.assertEqual(m.ARM_DECISIONS, 526_848)
        self.assertEqual(m.CHECK_BLOCK, (113000, 113999))
        self.assertEqual(m.SMOKE_STEPS, 1024)


@unittest.skipUnless(SMOKE.exists(), 'smoke not committed')
class Smoke(unittest.TestCase):
    def test_identical_and_projection(self):
        s = json.loads(SMOKE.read_text())
        self.assertTrue(s['pass'])
        self.assertEqual(s['identical'], {'step_logs': True, 'fork_logs': True, 'train_logs': True, 'final_model': True})
        t = s['runs']['A']['t76']
        share = t['forks'] / t['decisions']
        per = t['lookahead_frames'] / t['forks']
        self.assertAlmostEqual(s['projection']['fork_share'], share)
        self.assertEqual(s['projection']['cp1_training_incl_lookahead'], round(m.ARM_DECISIONS * (1 + share * per)))
        self.assertGreater(s['projection']['cp1_training_incl_lookahead'], m.CP1_HARD_STOP)

    def test_label_rule_on_logs(self):
        d = m.OUT_DIR / 'checks' / 'smoke_A'
        steps = read_gz(d / 'steps' / 'phase0.steps.jsonl.gz')
        forks = {r[0]: r for r in read_gz(d / 't76' / 'phase0.forks.jsonl.gz')}
        for i, r in enumerate(steps):
            if i in forks:
                f = forks[i]
                self.assertEqual(r['m3'], f[2])
                self.assertEqual(r['v31'], f[2] if f[3] else f[1])
            else:
                self.assertEqual(r['v31'], r['m3'])


if __name__ == '__main__':
    unittest.main()
