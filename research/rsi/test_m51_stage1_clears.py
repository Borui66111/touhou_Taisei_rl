"""Tests for M51 (research/rsi/m51_stage1_clears.py). The recompute test needs the committed evidence."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m51_stage1_clears as m51  # noqa: E402

EVIDENCE = HERE / 'evidence' / 'm51_stage1_clears_20261201'


def cands(clears, bombs=(0, 0, 0), fo=(0, 0, 0)):
    return [{'clears': c, 'bombs_used': b, 'fatal_outward_command_decisions': f} for c, b, f in zip(clears, bombs, fo)]


class Verdict(unittest.TestCase):
    def test_supported(self):
        self.assertEqual(m51.verdict_family(cands([8, 8, 0]), True)[0], 'SUPPORTED')
        self.assertEqual(m51.verdict_family(cands([16, 9, 12]), True)[0], 'SUPPORTED')

    def test_supported_needs_two_of_three(self):
        self.assertEqual(m51.verdict_family(cands([16, 7, 7]), True)[0], 'INDETERMINATE')

    def test_supported_needs_zero_bombs_and_fatal_outward(self):
        self.assertEqual(m51.verdict_family(cands([16, 16, 16], bombs=(0, 1, 0)), True)[0], 'INDETERMINATE')
        self.assertEqual(m51.verdict_family(cands([16, 16, 16], fo=(0, 0, 1)), True)[0], 'INDETERMINATE')

    def test_falsified(self):
        self.assertEqual(m51.verdict_family(cands([2, 0, 1]), True)[0], 'FALSIFIED')
        self.assertEqual(m51.verdict_family(cands([3, 0, 0]), True)[0], 'INDETERMINATE')

    def test_falsified_ignores_bombs(self):
        self.assertEqual(m51.verdict_family(cands([0, 0, 0], bombs=(1, 0, 0)), True)[0], 'FALSIFIED')

    def test_incomplete_is_indeterminate(self):
        self.assertEqual(m51.verdict_family(cands([16, 16, 16]), False)[0], 'INDETERMINATE')
        self.assertEqual(m51.verdict_family(cands([16, 16]), True)[0], 'INDETERMINATE')


class Segments(unittest.TestCase):
    def test_two_runs(self):
        boss = [[0, 0, 0]] * 3 + [[1, 0, 5]] * 2 + [[0, 0, 0]] * 2 + [[1, 0, 1], [1, 2, 3]] + [[0, 0, 0]]
        lab = m51.segment_labels(boss)
        self.assertEqual(lab, ['opening'] * 3 + ['midboss_a0'] * 2 + ['post_midboss'] * 2 + ['boss_a0', 'boss_a2',
                                                                                              'post_boss'])
        self.assertEqual([m51.rollup(x) for x in lab[3:]], ['midboss'] * 2 + ['post_midboss'] * 2 + ['boss'] * 2
                         + ['post_boss'])

    def test_single_run_is_midboss(self):
        self.assertEqual(m51.segment_labels([[0, 0, 0], [1, 1, 0]]), ['opening', 'midboss_a1'])

    def test_no_run(self):
        self.assertEqual(m51.segment_labels([[0, 0, 0]] * 2), ['opening', 'opening'])
        self.assertEqual(m51.boss_runs([]), [])


class Helpers(unittest.TestCase):
    def test_hits(self):
        rows = [{'action_index': i, 'pre': {'alive': a}, 'post': {'alive': b}}
                for i, (a, b) in enumerate([(1, 1), (1, 0), (0, 0), (0, 1), (1, 0)])]
        self.assertEqual(m51.hit_indices(rows), [1, 4])
        self.assertEqual(m51.first_hit(rows), 1)
        self.assertIsNone(m51.first_hit(rows[:1]))

    def test_budget(self):
        self.assertTrue(m51.budget_ok(2_960_000, 1))
        self.assertFalse(m51.budget_ok(2_960_001, 1))
        self.assertEqual(m51.CAP, 20_000)
        self.assertEqual(m51.HARD_STOP, 3_000_000)

    def test_with_shadow(self):
        tr = [{'movement_action': 3, 'pre': {'risk_compact': {'best': 0, 'chosen': -1, 'argmax': 0}}},
              {'movement_action': 0, 'pre': {}}]
        sh = [{'move': 3, 'best': 5.0, 'chosen': 4.0, 'argmax': 2}, {'move': 0}]
        out = m51.with_shadow(tr, sh)
        self.assertEqual(out[0]['pre']['risk_compact'], {'best': 5.0, 'chosen': 4.0, 'argmax': 2})
        with self.assertRaises(ValueError):
            m51.with_shadow(tr, [dict(sh[0], move=1), sh[1]])

    def test_models_and_seeds(self):
        self.assertEqual(sorted(m51.PRIMARY), sorted(m51.MODELS))
        self.assertEqual(set(m51.UNMASKED), {'e22c_48500', 'e22c_48600', 'e22c_48700'})
        self.assertFalse(set(m51.EVAL_SEEDS) & m51.SEALED)
        for n in m51.MODELS:
            self.assertEqual(len(m51.committed_sha(n)), 64)

    def test_teacher_refs(self):
        m3, clr = m51.teacher_refs()
        self.assertEqual(sorted(m3), m51.EVAL_SEEDS)
        self.assertEqual(sum(clr.values()), m51.TEACHER_CLEARS)
        self.assertAlmostEqual(sum(m3.values()) / 16, m51.TEACHER_MEAN)


@unittest.skipUnless((EVIDENCE / 'result.json').exists(), 'M51 evidence not committed yet')
class Recompute(unittest.TestCase):
    def test_recompute(self):
        import tempfile
        import shutil
        with tempfile.TemporaryDirectory() as t:
            dst = pathlib.Path(t) / 'ev'
            shutil.copytree(EVIDENCE, dst)
            committed = json.loads((dst / 'result.json').read_text())
            again = json.loads(json.dumps(m51.finalize(dst), sort_keys=True))
            self.assertEqual(again, committed)


if __name__ == '__main__':
    unittest.main()
