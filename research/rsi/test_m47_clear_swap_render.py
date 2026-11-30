"""Pure tests for research/rsi/m47_clear_swap_render.py (no simulator, no torch, no PIL)."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m47_clear_swap_render as m  # noqa: E402

EVID = HERE / 'evidence' / 'm47_clear_swap_render_20261130'


def probe_log(last_frame=120, frozen=15, d=100, from_d=True, tail=None, after_nostage=0, drop_capture=None):
    """Synthetic probe log: swap s shows global.frames s (1..last_frame), then `frozen` swaps repeat
    last_frame, then `after_nostage` swaps without a stage. Swap capture from frames >= d."""
    rows, swap, active, since, last = [], 0, False, 0, None
    seq = [(f, 1) for f in range(1, last_frame + 1)] + [(last_frame, 1)] * frozen + [(last_frame, 0)] * after_nostage
    ncap = 0
    tail = m.SWAP_TAIL if tail is None else tail
    done = False
    for fr, stage in seq:
        swap += 1
        if stage:
            rows.append({'swap': swap, 'frames': fr, 'x': 1.0, 'y': 2.0, 'lasers': 0, 'projectiles': 3, 'lives': 2})
        else:
            rows.append({'swap': swap, 'stage': 0})
        if done:
            continue
        if not active:
            if not (stage and fr >= d and from_d):
                continue
            active, last, since = True, fr, 0
        elif stage and fr != last:
            last, since = fr, 0
        else:
            since += 1
        if since > tail:
            done = True
            rows.append({'swap_capture_done': swap, 'captures': ncap, 'swaps_since_frames_change': since})
            continue
        if drop_capture == swap:
            continue
        ncap += 1
        rows.append({'swap_capture': swap, 'frames': fr, 'stage': stage, 'swaps_since_frames_change': since,
                     'width': 800, 'height': 600})
    return rows


class Pure(unittest.TestCase):
    def test_swap_analysis_end_of_playback(self):
        r = m.swap_analysis(probe_log(), 100)
        self.assertTrue(r['pass_'], r)
        self.assertEqual(r['first_swap_captured'], 100)
        self.assertEqual(r['last_swap_captured'], 135)
        self.assertEqual(r['last_frames_value'], 120)
        self.assertEqual(r['swap_of_last_frames_change'], 120)
        self.assertEqual(r['swaps_after_last_change_captured'], 16)
        self.assertEqual(r['captures_with_frames_ge_D'], 36)
        self.assertTrue(r['end_covered'])
        self.assertFalse(r['tail_exhausted'])
        self.assertEqual(len(r['frozen_tail']), 16)

    def test_swap_analysis_no_stage_tail_and_tail_exhaustion(self):
        r = m.swap_analysis(probe_log(after_nostage=10), 100)
        self.assertTrue(r['pass_'], r)
        self.assertEqual(r['stage_inactive_swaps_logged'], 10)
        self.assertEqual(r['last_swap_captured'], 145)
        r2 = m.swap_analysis(probe_log(after_nostage=50, tail=20), 100, swap_tail=20)
        self.assertTrue(r2['tail_exhausted'])
        self.assertTrue(r2['pass_'], r2)

    def test_swap_analysis_failures(self):
        self.assertFalse(m.swap_analysis(probe_log(from_d=False), 100)['pass_'])
        gap = m.swap_analysis(probe_log(drop_capture=130), 100)
        self.assertFalse(gap['contiguous'])
        self.assertFalse(gap['pass_'])
        few = m.swap_analysis(probe_log(d=118, frozen=0), 118)
        self.assertEqual(few['captures_with_frames_ge_D'], 3)
        self.assertFalse(few['pass_'])

    def test_frame_keyed_regression(self):
        probe = [{'capture': f} for f in (5, 6, 7)]
        r = m.frame_keyed_regression(probe, {5: 'a', 6: 'b', 7: 'c'}, {5: 'a', 6: 'x', 7: 'c'})
        self.assertTrue(r['set_identical'])
        self.assertEqual((r['pixel_identical_report_only'], r['pixel_compared_report_only']), (2, 3))
        self.assertFalse(m.frame_keyed_regression(probe, {5: 'a', 6: 'b'})['set_identical'])

    def test_m46_frame_keyed_set_committed(self):
        s = m.m46_frame_keyed_set()
        self.assertEqual(len(s), 597)
        self.assertIn(12451, s)
        self.assertEqual(max(s), 12561)

    def test_acceptance(self):
        ok = {'pass': True}
        v = {'returncode': 1, 'desync_lines': ['x']}
        a = m.acceptance(ok, ok, v, {'pass_': True}, {'pass_': True}, {'set_identical': True})
        self.assertTrue(a['pass'])
        a2 = m.acceptance(ok, ok, {'returncode': 0, 'desync_lines': []}, {'pass_': True}, {'pass_': True},
                          {'set_identical': True})
        self.assertFalse(a2['pass'])
        self.assertFalse(a2['tamper_desyncs'])


@unittest.skipUnless((EVID / 'result.json').exists(), 'M47 evidence not present')
class Evidence(unittest.TestCase):
    def test_recompute(self):
        r = m.recompute(EVID)
        self.assertTrue(r['recompute_identical'], r)


if __name__ == '__main__':
    unittest.main()
