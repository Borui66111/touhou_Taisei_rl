"""Pure tests for research/rsi/vid1_milestone_video.py (VID-1, governance G4; no simulator, no game)."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vid1_milestone_video as m  # noqa: E402

EVID = HERE / 'evidence' / 'vid1_milestone_video_20261202'


class Pure(unittest.TestCase):
    def test_highlight_window(self):
        ev = {'B': 7441, 'D': 12466}
        self.assertEqual(m.highlight_window(ev, [10111], 12591), (7381, 12526))       # 85.75 s, hit inside
        s, e = m.highlight_window({'B': 1000, 'D': 9000}, [], 9500)
        self.assertEqual((s, e), (3660, 9060))                                          # capped at 90 s
        s, e = m.highlight_window({'B': 1000, 'D': 9000}, [2000], 9500)
        self.assertEqual((s, e), (1940, 7340))                                          # early boss-fight death kept
        s, e = m.highlight_window({'B': 8000, 'D': 9000}, [], 9500)
        self.assertEqual(e - s, 3600)                                                   # extended to 60 s

    def test_hits(self):
        def r(f, alive):
            return {'logical_frame': f, 'alive': alive, 'player': [1.0, 2.0], 'boss': {'active': 0}}
        self.assertEqual([h['frame'] for h in m.hits([r(1, True), r(2, False), r(3, False), r(4, True), r(5, False)])], [2, 5])

    def test_captured_frame_check(self):
        rows = [{'logical_frame': f, 'player': [float(f), 0.0]} for f in range(1, 201)]
        probe = []
        for s, f in enumerate(range(1, 201), start=10):
            probe.append({'swap': s, 'frames': f, 'x': float(f), 'y': 0.0, 'lasers': 0, 'projectiles': 0, 'lives': 2})
            probe.append({'swap_capture': s, 'frames': f, 'stage': 1, 'swaps_since_frames_change': 0})
        ok = m.captured_frame_check(probe, rows)
        self.assertTrue(ok['pass_'])
        self.assertEqual(ok['captured_with_stage'], 200)
        probe[2]['x'] = 99.0                     # swap 11 (frame 2) logged at the wrong position
        bad = m.captured_frame_check(probe, rows)
        self.assertFalse(bad['pass_'])
        self.assertEqual(bad['first_mismatch'], [11])

    def test_no_sealed_seed(self):
        self.assertEqual(m.SEED, 42152)
        with self.assertRaises(SystemExit):
            m.se.check_episode_seed(43000, False)

    def test_result_if_present(self):
        p = EVID / 'result.json'
        if p.exists():
            r = json.loads(p.read_text())
            self.assertEqual(r['seed'], 42152)
            self.assertEqual(r['agent']['sha256'], m.se.AGENT_SHA256)
            self.assertLessEqual(r['encode']['full']['bytes'], m.FULL_MAX_BYTES)


if __name__ == '__main__':
    unittest.main()
