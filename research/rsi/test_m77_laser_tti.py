"""Tests for TSKILL3 schema v1.2 (my_test/native_rl/obs_tskill3.py, M77) and research/rsi/m77_laser_tti.py. Needs
numpy for the schema tests (skipped in the pure CI step); no native library, no torch."""
import json
import math
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m77_laser_tti as m  # noqa: E402

try:
    import numpy  # noqa: F401
    from native_rl import obs_tskill3 as T
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False

FIXTURE = m.OUT_DIR / 'checks' / 'fixture_v1_v11.json'


@unittest.skipUnless(HAVE_NUMPY, 'numpy not available')
class SchemaV12(unittest.TestCase):
    def test_v1_v11_bit_identical_on_committed_fixture(self):
        r = m.fixture_check(FIXTURE)
        self.assertEqual(r['generated_with_obs_tskill3_sha256'], m.OBS_TSKILL3_PRE_SHA256)
        self.assertEqual((r['v1_identical'], r['v11_identical'], r['v11_identical_with_prev_snapshot']), (300, 300, 300))

    def test_fixture_specs_reproducible(self):
        f = json.loads(FIXTURE.read_text())
        self.assertEqual(f['specs'], json.loads(json.dumps(m.fixture_specs())))

    def test_translating_laser(self):
        cur, prev, exp = m.translating_case()
        self.assertEqual(exp, 32)
        self.assertEqual(math.ceil((100 - 5) / 3), 32)
        st, arr = cur
        segs = T.moving_laser_segments(arr, prev[1], 'collision')
        self.assertEqual(segs, [(100.0, 200.0, 300.0, 200.0, 5.0, 0.0, 3.0, 0.0, 3.0)])
        f = T.first_hit_frames(T.player_paths(200.0, 300.0), T.bullet_arrays([], 'fd_nomove'), lasers=segs)
        self.assertEqual(int(f[0]), 32)
        self.assertEqual(int(f[1]), math.ceil((100 - 5) / (3 + 5.625)))          # moving up into it
        self.assertEqual(int(f[2]), 0)                                            # moving down: never meets
        blk = T.tskill3_block(cur, schema=T.SCHEMA_V12, prev_snapshot=prev)
        self.assertEqual(blk[6], 1 - 32 / 60)
        self.assertEqual(T.tskill3_block(cur, schema=T.SCHEMA_V11)[6], 0.0)

    def test_rotating_laser(self):
        r = m.synthetic_check()
        self.assertTrue(r['pass'])
        self.assertEqual(r['rotating']['v12_first'], r['rotating']['expected_v12'])
        self.assertLessEqual(abs(r['rotating']['v12_first'] - r['rotating']['true_rotation_frame']), 1)

    def test_unmatched_or_no_previous_is_static(self):
        cur, prev, _ = m.translating_case()
        self.assertEqual(T.moving_laser_segments(cur[1], None, 'collision'), T.laser_segments(cur[1], 'collision'))
        other = m.snapshot_from_spec({'player': [200.0, 300.0], 'projectiles': [], 'items': [],
                                      'lasers': [[1, 8, [[100.0, 197.0, 9.0], [300.0, 197.0, 9.0]]]]})
        self.assertEqual(T.moving_laser_segments(cur[1], other[1], 'collision'), T.laser_segments(cur[1], 'collision'))
        self.assertEqual(T.tskill3_block(cur, schema=T.SCHEMA_V12),
                         T.tskill3_block(cur, schema=T.SCHEMA_V11))

    def test_inactive_previous_laser_still_matches(self):
        cur, _, _ = m.translating_case()
        prev = m.snapshot_from_spec({'player': [200.0, 300.0], 'projectiles': [], 'items': [],
                                     'lasers': [[0, 7, [[100.0, 197.0, 9.0], [300.0, 197.0, 9.0]]]]})
        self.assertEqual(len(T.moving_laser_segments(cur[1], prev[1], 'collision')[0]), 9)

    def test_schema_options(self):
        self.assertEqual(T.schema_options(T.SCHEMA_V12), ('fd_nomove', 'collision'))
        # M79 added SCHEMA_V13 ('sliding'); the three older entries are unchanged
        self.assertEqual({k: T.LASER_MOTION[k] for k in (T.SCHEMA, T.SCHEMA_V11, T.SCHEMA_V12)},
                         {T.SCHEMA: 'static', T.SCHEMA_V11: 'static', T.SCHEMA_V12: 'fd'})
        self.assertEqual(T.N_NEW, 66)


class Rules(unittest.TestCase):
    def test_confusion_and_cp1(self):
        c = m.confusion([0, 5, 0, 7], [None, 3, 4, None])
        self.assertEqual(c, {'tp': 1, 'misses': 1, 'false_alarms': 1, 'tn': 1})
        c11 = {'tp': 0, 'misses': 100, 'false_alarms': 100, 'tn': 0}
        self.assertTrue(m.cp1_pass(c11, {'tp': 0, 'misses': 50, 'false_alarms': 110, 'tn': 0})['pass'])
        self.assertFalse(m.cp1_pass(c11, {'tp': 0, 'misses': 51, 'false_alarms': 10, 'tn': 0})['pass'])
        self.assertFalse(m.cp1_pass(c11, {'tp': 0, 'misses': 10, 'false_alarms': 111, 'tn': 0})['pass'])
        self.assertFalse(m.cp1_pass(c11, {'tp': 0, 'misses': 50, 'false_alarms': 110, 'tn': 0})['unambiguous_pass'])
        self.assertTrue(m.cp1_pass(c11, {'tp': 0, 'misses': 48, 'false_alarms': 107, 'tn': 0})['unambiguous_pass'])

    def test_select_states(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest('numpy')
        rows = {s: [{'k': k, 'alive': True, 'invulnerable': False, 'laser_px': (k % 150) * 1.0}
                    for k in range(300)] for s in (112000, 112001)}
        sel, n = m.select_states(rows, n=50)
        self.assertEqual(sel, m.select_states(rows, n=50)[0])
        self.assertEqual(len(sel), 50)
        self.assertTrue(all(k > 0 and (k % 150) <= 100 for _, k in sel))
        self.assertEqual(n, 2 * sum(1 for k in range(1, 300) if k % 150 <= 100))

    def test_seeds(self):
        self.assertEqual(m.STATE_SEEDS, list(range(112000, 112020)))
        for s in m.STATE_SEEDS + [m.CHECK_SEED]:
            self.assertTrue(m.LANE_B[0] <= s <= m.LANE_B[1])
        self.assertTrue(m.allowed_seed(112000))
        self.assertFalse(m.allowed_seed(112020))
        self.assertFalse(m.allowed_seed(112500))
        self.assertTrue(m.allowed_seed(112500, check=True))
        for s in (43000, 42152, 104000, 110000):
            self.assertFalse(m.allowed_seed(s))

    def test_constants(self):
        self.assertEqual((m.N_STATES, m.SELECT_SEED, m.PROXIMITY_PX, m.HOLD_H, m.HIT_RULE),
                         (400, 7700, 100.0, 60, 'alive_drop'))
        self.assertEqual((m.CP1_MISS_RATIO, m.CP1_FA_RATIO, m.CP1_HARD_STOP), (0.5, 1.10, 1_000_000))

    def test_seg_point_dist(self):
        self.assertEqual(m.seg_point_dist(0, 5, -10, 0, 10, 0), 5.0)
        self.assertEqual(m.seg_point_dist(13, 4, -10, 0, 10, 0), 5.0)


if __name__ == '__main__':
    unittest.main()
