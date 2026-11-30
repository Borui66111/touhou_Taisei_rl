#!/usr/bin/env python3
"""Pure tests for M45 (research/rsi/m45_stage3_diagnosis.py); no native code."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m45_stage3_diagnosis as m  # noqa: E402

EV = HERE / 'evidence' / 'm45_stage3_diagnosis_20261130'


def _row(safe, m3_fatal):
    return {'safe': safe, 'm3_fatal': m3_fatal, 'm3': 0, 'e2_fatal': False}


class Classify(unittest.TestCase):
    def test_trapped_first(self):
        probes = {47900: [_row([], True)] * 10 + [_row([1], True)] * 10}
        self.assertEqual(m.classify(probes, [10.0])[0], 'TRAPPED')

    def test_nonlinear_before_scoring(self):
        probes = {47900: [_row([1], True)] * 20}
        self.assertEqual(m.classify(probes, [3.5])[0], 'NONLINEAR')
        self.assertEqual(m.classify(probes, [3.0])[0], 'SCORING')

    def test_scoring_needs_every_complete_seed(self):
        a = [_row([1], True)] * 20
        b = [_row([1], False)] * 20
        self.assertEqual(m.classify({47900: a, 47901: b}, [0.1])[0], 'MIXED')
        self.assertEqual(m.classify({47900: a, 47901: b[:5]}, [0.1])[0], 'SCORING')  # incomplete seed ignored

    def test_no_complete_seed(self):
        self.assertEqual(m.classify({47900: [_row([1], True)] * 19}, [9.0])[0], 'INCONCLUSIVE')

    def test_trapped_needs_every_seed(self):
        a = [_row([], True)] * 20
        b = [_row([1], True)] * 20
        self.assertNotEqual(m.classify({47900: a, 47901: b}, [0.0])[0], 'TRAPPED')


class Geometry(unittest.TestCase):
    def _snap(self, t, x, y, vx, vy):
        return {'player': [0.0, 0.0], 'bullets': [{'spawn_id': 1, 'x': x, 'y': y, 'vx': vx, 'vy': vy,
                                                   'sx': 6.0, 'sy': 12.0, 'angle': 0.0}]}

    def test_linear_bullet_zero_residual(self):
        snaps = [self._snap(t, 10 + 2 * t, 0.0, 2.0, 0.0) for t in range(40)]
        r = m.residuals(snaps, 39)
        self.assertAlmostEqual(r[1]['max_residual_px'], 0.0)

    def test_stopping_bullet_residual(self):
        snaps = [self._snap(t, 10 + min(t, 5) * 2.0, 0.0, 2.0 if t < 5 else 0.0, 0.0) for t in range(40)]
        r = m.residuals(snaps, 39)
        self.assertGreater(r[1]['max_residual_px'], 3.0)

    def test_true_distance_ellipse(self):
        b = {'x': 0.0, 'y': 10.0, 'angle': 0.0, 'sx': 6.0, 'sy': 12.0}
        # angle 0 -> ellipse axis u along (cos(pi/2), sin(pi/2)) = y: semi-axis 3 along y, 6 along x
        self.assertAlmostEqual(m.true_distance(0.0, 0.0, b), 7.0, places=4)
        self.assertEqual(m.true_distance(0.0, 8.0, b), 0.0)

    def test_dominant_term(self):
        c = {'bullet_risk': 10, 'laser_risk': 0, 'wall': 0, 'position': 1, 'motion': 0}
        a = {'bullet_risk': 12, 'laser_risk': 0, 'wall': 0, 'position': 0.5, 'motion': 0.04}
        self.assertEqual(m.dominant_term(c, a)[0], 'bullet_risk')


class PartA(unittest.TestCase):
    def test_part_a_committed_m37(self):
        pa = m.part_a()
        self.assertTrue(pa['complete'])
        self.assertEqual(pa['s3_m3']['first_hits'], [635] * 8)
        self.assertTrue(pa['s3_m3']['identical_prefix_to_first_hit_all_seeds'])

    @unittest.skipUnless((EV / 'result.json').exists(), 'M45 evidence not committed yet')
    def test_recompute(self):
        old = json.loads((EV / 'result.json').read_text())
        new = json.loads(json.dumps(m.finalize(EV, write=False), sort_keys=True))
        self.assertEqual(old, new)


if __name__ == '__main__':
    unittest.main()
