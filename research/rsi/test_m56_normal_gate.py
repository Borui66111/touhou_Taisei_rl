"""Tests for M56 (research/rsi/m56_normal_gate.py). Pure; the recompute test needs the committed evidence."""
import dataclasses
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m56_normal_gate as m56  # noqa: E402

EVIDENCE = HERE / 'evidence' / 'm56_normal_gate_20261201'


@dataclasses.dataclass
class Cfg:
    max_frames: int = 10_000
    difficulty: int = 1
    stage_id: int = 1


class H56a(unittest.TestCase):
    def test_supported(self):
        self.assertEqual(m56.verdict_h56a(8, 0, True)[0], 'SUPPORTED')
        self.assertEqual(m56.verdict_h56a(16, 0, True)[0], 'SUPPORTED')

    def test_bombs_block_support(self):
        self.assertEqual(m56.verdict_h56a(12, 1, True)[0], 'INDETERMINATE')

    def test_falsified(self):
        self.assertEqual(m56.verdict_h56a(2, 0, True)[0], 'FALSIFIED')
        self.assertEqual(m56.verdict_h56a(0, 3, True)[0], 'FALSIFIED')

    def test_between(self):
        for c in (3, 5, 7):
            self.assertEqual(m56.verdict_h56a(c, 0, True)[0], 'INDETERMINATE')

    def test_incomplete(self):
        self.assertEqual(m56.verdict_h56a(16, 0, False)[0], 'INDETERMINATE')


class H56b(unittest.TestCase):
    def fam(self, e23, e22c):
        return {'E23': list(e23), 'E22c': list(e22c)}

    def test_untested_below_4(self):
        self.assertEqual(m56.verdict_h56b(3, True, self.fam([3, 3, 3], [3, 3, 3]), True)[0], 'UNTESTED')

    def test_supported_at_half(self):
        v, ev = m56.verdict_h56b(10, True, self.fam([5, 5, 5], [1, 2, 3]), True)
        self.assertEqual(v, 'SUPPORTED')
        self.assertEqual(ev['best_family'], 'E23')

    def test_best_family_by_clears(self):
        v, ev = m56.verdict_h56b(10, True, self.fam([1, 1, 1], [4, 5, 6]), True)
        self.assertEqual((v, ev['best_family']), ('SUPPORTED', 'E22c'))

    def test_falsified(self):
        self.assertEqual(m56.verdict_h56b(10, True, self.fam([2, 2, 2], [0, 1, 2]), True)[0], 'FALSIFIED')
        self.assertEqual(m56.verdict_h56b(10, True, self.fam([3, 2, 2], [0, 1, 2]), True)[0], 'INDETERMINATE')

    def test_incomplete(self):
        self.assertEqual(m56.verdict_h56b(10, True, self.fam([9, 9, 9], [9, 9]), True)[0], 'INDETERMINATE')
        self.assertEqual(m56.verdict_h56b(10, True, self.fam([9, 9, 9], [9, 9, 9]), False)[0], 'INDETERMINATE')
        self.assertEqual(m56.verdict_h56b(10, False, self.fam([9, 9, 9], [9, 9, 9]), True)[0], 'INDETERMINATE')


class Guards(unittest.TestCase):
    def test_difficulty_explicit(self):
        self.assertEqual(m56.check_difficulty(2), 2)
        with self.assertRaises(SystemExit):
            m56.check_difficulty(3)
        with self.assertRaises(SystemExit):
            m56.check_difficulty(0)

    def test_replace_cfg(self):
        c = m56.replace_cfg(Cfg(), 2)
        self.assertEqual((c.max_frames, c.difficulty, c.stage_id), (20_000, 2, 1))
        self.assertEqual(m56.replace_cfg(Cfg(), 1), Cfg(max_frames=20_000, difficulty=1))
        with self.assertRaises(RuntimeError):
            m56.replace_cfg(Cfg(difficulty=2), 2)
        with self.assertRaises(RuntimeError):
            m56.replace_cfg(Cfg(max_frames=20_000), 2)

    def test_seeds(self):
        for s in m56.AUDIT_SEEDS:
            self.assertNotIn(s, m56.EVAL_SEEDS)
            self.assertNotIn(s, m56.SEALED)
            m56.check_audit_seed(s)
        with self.assertRaises(SystemExit):
            m56.check_audit_seed(42152)
        with self.assertRaises(SystemExit):
            m56.check_eval_seed(43000)
        with self.assertRaises(SystemExit):
            m56.check_eval_seed(47970)
        self.assertEqual(m56.EVAL_SEEDS, list(range(42152, 42168)))

    def test_budget(self):
        self.assertTrue(m56.budget_ok(0, 1, 20_000))
        self.assertTrue(m56.budget_ok(2_460_000, 0, 20_000, 2_500_000) is True)
        self.assertFalse(m56.budget_ok(2_470_000, 1, 20_000, 2_500_000))
        worst = 30_000 + 4 * m56.AUDIT_CAP + len(m56.plan_eval(False)) * m56.CAP
        self.assertLessEqual(worst, m56.HARD_STOP)

    def test_plan(self):
        p = m56.plan_eval(False)
        self.assertEqual(len(p), 16 * 7)
        self.assertEqual(p[:16], [(m56.TEACHER, s) for s in m56.EVAL_SEEDS])
        self.assertNotIn(m56.TEACHER_V31, {x for x, _ in p})
        q = m56.plan_eval(True)
        self.assertEqual(q[-16:], [(m56.TEACHER_V31, s) for s in m56.EVAL_SEEDS])

    def test_clear_as_cap(self):
        self.assertEqual(m56.clear_as_cap({'won': True, 'alive_frames': 12_000}), 20_000)
        self.assertEqual(m56.clear_as_cap({'won': False, 'alive_frames': 7_000}), 7_000)

    def test_counts_differ(self):
        a = [0] * 600
        self.assertFalse(m56.counts_differ(a, list(a)))
        b = list(a)
        b[599] = 1
        self.assertTrue(m56.counts_differ(a, b))
        self.assertFalse(m56.counts_differ(a[:599], b))


@unittest.skipUnless((EVIDENCE / 'result.json').exists(), 'no committed M56 result yet')
class Recompute(unittest.TestCase):
    def test_recompute(self):
        committed = json.loads((EVIDENCE / 'result.json').read_text())
        import tempfile
        import shutil
        with tempfile.TemporaryDirectory() as td:
            dst = pathlib.Path(td) / 'ev'
            shutil.copytree(EVIDENCE, dst)
            again = json.loads(json.dumps(m56.finalize(dst), sort_keys=True))
        self.assertEqual(again, committed)


if __name__ == '__main__':
    unittest.main()
