"""Source tests for the M5 laser-coverage analysis helpers (no simulator, no renderer)."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import m5_laser_coverage as m5  # noqa: E402


def row(f, n, active=False, pts=1):
    r = {'logical_frame': f, 'laser_count': n}
    if n:
        r['lasers'] = [{'collision_active': active, 'points': [[0, 0, 1, 0, 0]] * pts}]
    return r


class SegmentsTest(unittest.TestCase):
    def test_contiguous_ranges(self):
        rows = [row(1, 0), row(2, 1), row(3, 2), row(4, 0), row(5, 1), row(6, 1)]
        self.assertEqual(m5.laser_segments(rows), [(2, 3, 2), (5, 6, 1)])
        self.assertEqual(m5.laser_segments([row(1, 0)]), [])

    def test_pick_frames_uses_active_lasers_only(self):
        rows = [row(f, 1, active=f >= 10) for f in range(1, 111)]
        self.assertEqual(m5.pick_frames(rows), [20, 60, 100])
        self.assertEqual(m5.pick_frames([row(1, 1, active=False)]), [])


class OffsetTest(unittest.TestCase):
    def test_unique_offset_required(self):
        sim = {f: (float(f), 2.0 * f, f % 7) for f in range(1, 300)}
        game = [{'frames': f + 1, 'x': float(f), 'y': 2.0 * f, 'projectiles': f % 7} for f in range(1, 300)]
        self.assertEqual(m5.frame_offset(sim, game), (1, 299))
        flat = {f: (1.0, 1.0, 3) for f in range(1, 300)}
        game_flat = [{'frames': f, 'x': 1.0, 'y': 1.0, 'projectiles': 3} for f in range(1, 300)]
        self.assertIsNone(m5.frame_offset(flat, game_flat)[0])  # ambiguous: every offset fits


class BrightnessTest(unittest.TestCase):
    def test_bright_pixel_near_point(self):
        w, h = 800, 600
        img = bytearray(w * h * 3)
        sx, sy = 100 + 40, 50 + 20
        i = (sy * w + sx + 2) * 3
        img[i] = 255
        self.assertEqual(m5.brightness_hits(img, w, h, [(100, 50, 0.0)], 1.0, 200), 1.0)
        self.assertEqual(m5.brightness_hits(img, w, h, [(300, 300, 0.0)], 1.0, 200), 0.0)
        self.assertIsNone(m5.brightness_hits(img, w, h, [], 1.0, 200))


if __name__ == '__main__':
    unittest.main()
