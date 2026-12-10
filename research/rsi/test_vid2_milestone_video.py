"""Pure tests for research/rsi/vid2_milestone_video.py (VID-2, governance G4; no simulator, no game)."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vid2_milestone_video as m  # noqa: E402

EVID = HERE / 'evidence' / 'vid2_milestone_video_20261210'


class Pure(unittest.TestCase):
    def test_seed_and_agent(self):
        self.assertEqual(m.SEED, 42154)                     # lowest cleared Hard dev seed of COMBO-48500 (M89 CP2)
        ref = json.loads((m.REF.parent / f'{m.SEED}.json').read_text())
        self.assertTrue(ref['report']['cleared'])
        self.assertEqual(ref['model_sha256'], m.s2.AGENT_SHA256)
        for s in range(42152, m.SEED):
            r = json.loads((m.REF.parent / f'{s}.json').read_text())
            self.assertFalse(r['report']['cleared'], s)
        self.assertNotIn(m.SEED, m.s2.SEALED_ALL)

    def test_highlight_rule_reused(self):
        s, e = m.v1.highlight_window({'B': 7856, 'D': 13797}, [6213], 13922)
        self.assertEqual((s, e), (8457, 13857))            # 90 s; the death at 6213 is before the boss fight

    def test_result_if_present(self):
        p = EVID / 'result.json'
        if p.exists():
            r = json.loads(p.read_text())
            self.assertEqual(r['seed'], 42154)
            self.assertEqual(r['agent']['sha256'], m.s2.AGENT_SHA256)
            self.assertLessEqual(r['encode']['full']['bytes'], m.FULL_MAX_BYTES)
            self.assertTrue(r['pipeline_identity']['digest_equal'])


if __name__ == '__main__':
    unittest.main()
