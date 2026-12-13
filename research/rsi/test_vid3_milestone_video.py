"""Pure tests for research/rsi/vid3_milestone_video.py (VID-3, governance G4; no simulator, no game)."""
import json
import pathlib
import re
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vid3_milestone_video as m  # noqa: E402

EVID = HERE / 'evidence' / 'vid3_milestone_video_20261213'


class Pure(unittest.TestCase):
    def test_seed_and_agent(self):
        self.assertEqual(m.SEED, 42158)                     # lowest cleared S3 Easy dev seed of COMBO-48700 (M85 CP2)
        ref = json.loads((m.REF.parent / f'{m.SEED}.json').read_text())
        self.assertTrue(ref['report']['cleared'])
        self.assertEqual((ref['stage'], ref['difficulty'], ref['cap']), (3, 1, 20000))
        self.assertEqual(ref['model_sha256'], m.s3.AGENT_SHA256)
        for s in range(42152, m.SEED):
            r = json.loads((m.REF.parent / f'{s}.json').read_text())
            self.assertFalse(r['report']['cleared'], s)
        self.assertNotIn(m.SEED, m.s3.SEALED_ALL)
        self.assertEqual(m.s3.check_episode_seed(m.SEED, 'agent', False), m.SEED)

    def test_names_no_sealed_seed(self):
        self.assertIsNone(re.search(r'\b430\d\d\b', (HERE / 'vid3_milestone_video.py').read_text()))

    def test_highlight_rule_reused(self):
        s, e = m.v1.highlight_window({'B': 7856, 'D': 13797}, [6213], 13922)
        self.assertEqual((s, e), (8457, 13857))

    def test_result_if_present(self):
        p = EVID / 'result.json'
        if p.exists():
            r = json.loads(p.read_text())
            self.assertEqual(r['seed'], 42158)
            self.assertEqual(r['agent']['sha256'], m.s3.AGENT_SHA256)
            self.assertLessEqual(r['encode']['full']['bytes'], m.FULL_MAX_BYTES)
            self.assertTrue(r['pipeline_identity']['digest_equal'])


if __name__ == '__main__':
    unittest.main()
