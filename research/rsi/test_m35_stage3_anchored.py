#!/usr/bin/env python3
"""Source tests for m35_stage3_anchored.py (pure helpers; no simulator, no torch)."""
import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import m35_stage3_anchored as m35  # noqa: E402

EVIDENCE = pathlib.Path(__file__).resolve().parent / 'evidence' / 'm35_stage3_anchored_20261130'


def means(a, b, c):
    return dict(zip(m35.CANDIDATES, (a, b, c)))


class Constants(unittest.TestCase):
    def test_reference_values_match_m7(self):
        r = json.loads((m35.ROOT / m35.M7_DIR / 'result.json').read_text())
        for arm, v in m35.M7_CHILD_MEANS.items():
            self.assertEqual(r['arms'][arm]['mean_alive_frames'], v)
        self.assertAlmostEqual(m35.REF, 1816.875)
        self.assertAlmostEqual(m35.SUPPORT_FACTOR * m35.REF, 2180.25)
        t = r['arms']['teacher']['fatal']
        self.assertEqual((t['laser_proximate_share'], t['fatal_transitions']), (m35.TEACHER_SHARE, m35.TEACHER_FATAL))
        self.assertEqual(r['arms']['e8_child_48600']['per_seed_alive_frames'][0], m35.PIPE['expected_alive'])
        self.assertEqual(r['arms']['e8_child_48600']['per_seed_frames'][0], m35.PIPE['expected_frames'])

    def test_checkpoint_hashes_match_e17_manifest(self):
        sums = (m35.ROOT / m35.E17_DIR / 'SHA256SUMS').read_text().split('\n')
        got = {l.split()[1].split('/')[0]: l.split()[0] for l in sums if l.strip().endswith('/model.pt')}
        for c, h in m35.CANDIDATES.items():
            self.assertEqual(got[c], h)

    def test_seeds_dev_only(self):
        self.assertEqual(m35.EVAL_SEEDS, list(range(42152, 42160)))
        self.assertFalse(set(m35.EVAL_SEEDS) & m35.SEALED)

    def test_plan_seed_major(self):
        p = m35.plan_jobs()
        self.assertEqual(len(p), 24)
        self.assertEqual([s for _, s in p[:3]], [42152] * 3)
        self.assertEqual([c for c, _ in p[:3]], list(m35.CANDIDATES))


class Verdict(unittest.TestCase):
    def test_supported(self):
        self.assertEqual(m35.verdict_h35(means(2300, 2000, 2300), 0, True)[0], 'SUPPORTED')

    def test_supported_boundary(self):
        self.assertEqual(m35.verdict_h35(means(2180.25, 2180.25, 2180.25), 0, True)[0], 'SUPPORTED')

    def test_bombs_block_support(self):
        self.assertEqual(m35.verdict_h35(means(2300, 2300, 2300), 1, True)[0], 'INDETERMINATE')

    def test_two_of_three_needed(self):
        # arm mean 2200 but only 1 candidate > 1897.875
        self.assertEqual(m35.verdict_h35(means(4800, 900, 900), 0, True)[0], 'INDETERMINATE')

    def test_falsified(self):
        self.assertEqual(m35.verdict_h35(means(1816.875, 1816.875, 1816.875), 0, True)[0], 'FALSIFIED')
        self.assertEqual(m35.verdict_h35(means(1500, 1900, 1900), 0, True)[0], 'FALSIFIED')

    def test_between(self):
        self.assertEqual(m35.verdict_h35(means(2000, 2000, 2000), 0, True)[0], 'INDETERMINATE')

    def test_incomplete(self):
        self.assertEqual(m35.verdict_h35(means(3000, 3000, 3000), 0, False)[0], 'INDETERMINATE')
        self.assertEqual(m35.verdict_h35({'aux_oracle_48500': 3000}, 0, True)[0], 'INDETERMINATE')

    def test_laser_blind_rule(self):
        self.assertTrue(m35.laser_blind(0.15))
        self.assertFalse(m35.laser_blind(0.149))

    def test_mask_intervention(self):
        rows = [{'mask_intervened': True}, {'mask_intervened': False}, {'mask_intervened': None}, {}]
        self.assertEqual(m35.mask_intervention(rows), 0.5)
        self.assertIsNone(m35.mask_intervention([{}]))


@unittest.skipUnless((EVIDENCE / 'result.json').exists(), 'M35 evidence not committed yet')
class Recompute(unittest.TestCase):
    def test_recompute_reproduces(self):
        committed = json.loads((EVIDENCE / 'result.json').read_text())
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d) / 'ev'
            shutil.copytree(EVIDENCE, tmp)
            m35.finalize(tmp)
            self.assertEqual(json.loads((tmp / 'result.json').read_text()), committed)


if __name__ == '__main__':
    unittest.main()
