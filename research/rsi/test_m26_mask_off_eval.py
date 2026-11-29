"""Tests for M26 (research/rsi/m26_mask_off_eval.py). Stdlib only (the recompute test needs no torch)."""
import json
import pathlib
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m26_mask_off_eval as m26  # noqa: E402

EVIDENCE = HERE / 'evidence' / 'm26_mask_off_eval_20261130'


class Decision(unittest.TestCase):
    def test_partly_teaches(self):
        d, _ = m26.decision([0.1, 0.1, 0.1], [0.3, 0.3, 0.3], True)
        self.assertEqual(d, 'current-state mask training partly teaches wall avoidance')

    def test_boundary_is_inclusive(self):
        d, _ = m26.decision([0.15, 0.15, 0.15], [0.3, 0.3, 0.3], True)
        self.assertEqual(d, 'current-state mask training partly teaches wall avoidance')

    def test_does_not_teach(self):
        d, _ = m26.decision([0.2, 0.2, 0.2], [0.3, 0.3, 0.3], True)
        self.assertEqual(d, 'mask training does not teach the wall')

    def test_zero_control(self):
        self.assertEqual(m26.decision([0.0] * 3, [0.0] * 3, True)[0],
                         'current-state mask training partly teaches wall avoidance')
        self.assertEqual(m26.decision([0.01, 0, 0], [0.0] * 3, True)[0], 'mask training does not teach the wall')

    def test_incomplete(self):
        self.assertEqual(m26.decision([0.1] * 3, [0.3] * 3, False)[0], 'INCOMPLETE')
        self.assertEqual(m26.decision([0.1] * 2, [0.3] * 3, True)[0], 'INCOMPLETE')


class Models(unittest.TestCase):
    def test_model_sets(self):
        self.assertEqual(len(m26.CORE), 6)
        self.assertEqual(len(m26.E17), 6)
        self.assertEqual({m26.MODELS[n][0] for n in m26.CORE}, {'fixed', 'control'})

    def test_seeds(self):
        self.assertEqual(m26.EVAL_SEEDS, list(range(42152, 42160)))
        self.assertFalse(set(m26.EVAL_SEEDS) & m26.SEALED)

    def test_committed_models_and_references(self):
        for name in m26.CORE + m26.E17:
            fam, cdir = m26.MODELS[name]
            if not (m26.FAMILY_DIR[fam] / 'SHA256SUMS').exists():
                self.skipTest('evidence missing')
            self.assertEqual(len(m26.committed_sha(fam, cdir)), 64)
            ref = m26.committed_mask_on(name)
            self.assertEqual(len(ref['per_seed_alive_frames']), 8)
        self.assertEqual(m26.committed_mask_on('control_48800')['mean_alive_frames'], 1585.25)
        self.assertEqual(m26.committed_mask_on('fixed_48800')['mean_alive_frames'], 1401.375)


@unittest.skipUnless((EVIDENCE / 'result.json').exists(), 'M26 evidence not committed yet')
class Recompute(unittest.TestCase):
    def test_committed_result_reproduces(self):
        committed = json.loads((EVIDENCE / 'result.json').read_text())
        with tempfile.TemporaryDirectory() as dd:
            dst = pathlib.Path(dd) / 'm26'
            shutil.copytree(EVIDENCE, dst)
            again = json.loads(json.dumps(m26.finalize(dst), sort_keys=True))
        self.assertEqual(again, committed)
        self.assertTrue(committed['checks']['pipeline_check_pass'])


if __name__ == '__main__':
    unittest.main()
