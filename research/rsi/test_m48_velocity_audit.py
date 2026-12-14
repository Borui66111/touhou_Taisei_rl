#!/usr/bin/env python3
"""Pure tests for M48 (research/rsi/m48_velocity_audit.py); no native code."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m48_velocity_audit as m  # noqa: E402

EV = HERE / 'evidence' / 'm48_velocity_audit_20261130'


def _b(sid, x, y, vx=0.0, vy=0.0, px=None, py=None, flags=0, s=7.0):
    return {'spawn_id': sid, 'x': x, 'y': y, 'vx': vx, 'vy': vy, 'px': x if px is None else px,
            'py': y if py is None else py, 'sx': s, 'sy': s, 'flags': flags}


def _snap(lf, bullets, player=(0.0, 0.0)):
    return {'lf': lf, 'player': list(player), 'by': {b['spawn_id']: b for b in bullets}}


class Pairs(unittest.TestCase):
    def test_pair_error(self):
        self.assertEqual(m.pair_error(_b(1, 0, 0, 3, 4), _b(1, 3, 4)), 0.0)
        self.assertAlmostEqual(m.pair_error(_b(1, 0, 0, 0, 0), _b(1, 3, 4)), 5.0)

    def test_frame_pairs_classes_and_gaps(self):
        tr = m.ResidualTracker()
        s0 = _snap(10, [_b(1, 10, 0, 0, 0, flags=m.PFLAG_NOMOVE), _b(2, 100, 0, 1, 0), _b(3, 5, 5)])
        s1 = _snap(11, [_b(1, 13, 0), _b(2, 101, 0)])
        counts, unpaired, near = m.frame_pairs(0, s0, s1, None, {2}, tr)
        self.assertEqual(unpaired, 1)
        self.assertTrue(near)                                   # bullet 1: 10 px away, moved 3 px with v = 0
        self.assertEqual(counts, {'m1t0n1i1': 1, 'm0t1n0i0': 1})
        self.assertEqual(len(tr.pending), 1)
        # non-contiguous frames: no pairs
        c2, u2, n2 = m.frame_pairs(1, s1, _snap(13, [_b(1, 13, 0)]), s0, set(), m.ResidualTracker())
        self.assertEqual((c2, u2, n2), ({}, 2, False))

    def test_exactly_half_pixel_is_consistent(self):
        tr = m.ResidualTracker()
        c, _, _ = m.frame_pairs(0, _snap(0, [_b(1, 0, 0)]), _snap(1, [_b(1, 0.5, 0)]), None, set(), tr)
        self.assertEqual(c, {'m0t0n1i0': 1})


class Residuals(unittest.TestCase):
    def test_fd_tracks_linear_motion_exported_zero_does_not(self):
        tr = m.ResidualTracker(k_max=5, k_short=3)
        tr.start(1, _b(7, 3, 0, 0, 0, px=0, py=0), _b(7, 0, 0), {'flags': 256})
        for T in range(2, 8):
            tr.advance(T, True, {7: _b(7, 3 * T, 0)})
        self.assertEqual(len(tr.done), 1)
        r = tr.done[0]
        self.assertEqual(r['k_avail'], 5)
        self.assertAlmostEqual(r['exp30'], 15.0)
        self.assertAlmostEqual(r['exp14'], 9.0)
        self.assertAlmostEqual(r['fd30'], 0.0)
        self.assertTrue(r['prevpos_eq_fd'])

    def test_curved_track_and_disappearance(self):
        tr = m.ResidualTracker()
        tr.start(0, _b(1, 0, 0), None, {})
        tr.advance(1, True, {1: _b(1, 1, 1)})
        tr.advance(2, True, {})
        r = tr.done[0]
        self.assertIsNone(r['fd30'])
        self.assertEqual(r['k_avail'], 1)
        self.assertAlmostEqual(r['exp30'], 2 ** 0.5, places=4)


class Segments(unittest.TestCase):
    def test_two_segments(self):
        act = [0, 0, 1, 1, 0, 1, 1, 1, 0]
        ph = [-1, -1, 0, 1, -1, 0, 0, 2, -1]
        fr = [{'boss': [a, p, 0]} for a, p in zip(act, ph)]
        self.assertEqual(m.segment_labels(fr), ['opening', 'opening', 'midboss_a0', 'midboss_a1', 'post_midboss',
                                                'boss_a0', 'boss_a0', 'boss_a2', 'post_boss'])
        self.assertEqual(m.rollup('boss_a2'), 'boss')
        self.assertEqual(m.rollup('post_midboss'), 'post_midboss')

    def test_one_and_zero_segments(self):
        fr = [{'boss': [a, 0, 0]} for a in (0, 1, 0)]
        self.assertEqual(m.segment_labels(fr), ['opening', 'boss_seg0_a0', 'after_boss_seg0'])
        self.assertEqual(m.segment_labels([{'boss': [0, -1, 0]}]), ['opening'])


class Rule(unittest.TestCase):
    def test_verdict(self):
        self.assertEqual(m.verdict(0.01, True), 'MATERIAL')
        self.assertEqual(m.verdict(0.0099, True), 'MINOR')
        self.assertEqual(m.verdict(0.001, True), 'MINOR')
        self.assertEqual(m.verdict(0.00099, True), 'NEGLIGIBLE')
        self.assertEqual(m.verdict(0.0, True), 'NEGLIGIBLE')
        self.assertEqual(m.verdict(0.5, False), 'INCONCLUSIVE')
        self.assertEqual(m.verdict(None, True), 'INCONCLUSIVE')

    def test_ab_table(self):
        t = m.ab_table({'m1t1n1i1': 2, 'm1t0n0i0': 2, 'm0t1n0i0': 4})
        self.assertEqual(t['all']['share'], 0.25)
        self.assertEqual(t['nomove']['share'], 0.5)
        self.assertEqual(t['moving_flag']['share'], 0.0)
        self.assertEqual(t['top64']['pairs'], 6)
        self.assertEqual(t['near48_nomove']['share'], 1.0)


@unittest.skipUnless((EV / 'result.json').exists(), 'no M48 result committed yet')
class Recompute(unittest.TestCase):
    def test_recompute_identical(self):
        old = json.loads((EV / 'result.json').read_text())
        new = json.loads(json.dumps(m.finalize(EV, write=False)))
        self.assertEqual(json.dumps(old, sort_keys=True), json.dumps(new, sort_keys=True))


if __name__ == '__main__':
    unittest.main()
