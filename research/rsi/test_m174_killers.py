"""Pure tests for M174's killer report (m174_killers.py); no simulator."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m174_killers as k  # noqa: E402


class Rules(unittest.TestCase):
    def test_phase_ok(self):
        s = {'digest_mismatches': 0, 'states': 25_088}
        hits = [{'killer': 'laser'}, {'killer': 'body'}]
        self.assertTrue(k.phase_ok(0, s, 'a', 'a', hits, 2))
        self.assertFalse(k.phase_ok(1, s, 'a', 'a', hits, 2))                                   # rc
        self.assertFalse(k.phase_ok(0, dict(s, digest_mismatches=1), 'a', 'a', hits, 2))        # digest
        self.assertFalse(k.phase_ok(0, dict(s, states=25_087), 'a', 'a', hits, 2))              # states
        self.assertFalse(k.phase_ok(0, s, 'a', 'b', hits, 2))                                   # inputs
        self.assertFalse(k.phase_ok(0, s, 'a', 'a', hits, 3))                                   # hit count = committed life losses

    def test_block_rates(self):
        recs = [{'ok': True, 'hits': [{'killer': 'laser'}, {'killer': 'body'}, {'killer': 'projectile_end'}]},
                {'ok': True, 'hits': [{'killer': 'laser'}, {'killer': 'unknown'}]}]
        r = k.block_rates(recs, 10_000)
        self.assertEqual(r['by_killer'], {'laser': 2, 'body': 1, 'projectile_end': 1, 'projectile_swept_only': 0, 'unknown': 1})
        self.assertEqual(r['hits'], 5)
        self.assertAlmostEqual(r['laser_per_1000'], 0.2)
        self.assertAlmostEqual(r['body_per_1000'], 0.1)
        self.assertAlmostEqual(r['laser_body_per_1000'], 0.3)
        self.assertTrue(r['ok'])
        self.assertFalse(k.block_rates([dict(recs[0], ok=False)], 1)['ok'])

    def test_blocks(self):
        self.assertEqual([list(v) for v in k.BLOCKS.values()], [list(range(216, 228)), list(range(228, 240)), list(range(240, 252))])


if __name__ == '__main__':
    unittest.main()
