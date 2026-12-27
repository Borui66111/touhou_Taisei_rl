"""Pure tests for research/rsi/vid4_milestone_video.py (VID-4, governance G4; no simulator, no game)."""
import json
import pathlib
import re
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vid4_milestone_video as m  # noqa: E402

EVID = HERE / 'evidence' / 'vid4_milestone_video_20261215'


class Pure(unittest.TestCase):
    def test_seed_and_agent(self):
        self.assertEqual(m.SEED, 42153)                     # lowest cleared S2 Hard dev seed of this lineage (M136 CP2)
        ref = json.loads((m.REF_DIR / f'{m.SEED}.json').read_text())
        self.assertTrue(ref['report']['cleared'])
        self.assertEqual((ref['stage'], ref['difficulty'], ref['cap']), (2, 3, 20000))
        self.assertEqual(ref['model_sha256'], m.AGENT_SHA256)
        for s in range(42152, m.SEED):
            self.assertFalse(json.loads((m.REF_DIR / f'{s}.json').read_text())['report']['cleared'], s)
        self.assertTrue(m.sha256(HERE / 'm136_new_rows.py').startswith(m.M136_SHA256))

    def test_names_no_sealed_seed(self):
        self.assertIsNone(re.search(r'\b430\d\d\b', (HERE / 'vid4_milestone_video.py').read_text()))

    def test_highlight_rule_reused(self):
        s, e = m.v1.highlight_window({'B': 7856, 'D': 13797}, [6213], 13922)
        self.assertEqual((s, e), (8457, 13857))

    def test_result_if_present(self):
        p = EVID / 'result.json'
        if p.exists():
            r = json.loads(p.read_text())
            self.assertEqual(r['seed'], 42153)
            self.assertEqual(r['agent']['sha256'], m.AGENT_SHA256)
            self.assertLessEqual(r['encode']['full']['bytes'], m.FULL_MAX_BYTES)
            self.assertTrue(r['pipeline_identity']['digest_equal'] and r['acceptance']['pass'])


if __name__ == '__main__':
    unittest.main()
