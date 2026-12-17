"""Pure tests for VID-9's driver (vid9_whole_game_video.py); no simulator, no renderer."""
import pathlib
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import vid9_whole_game_video as v  # noqa: E402


class Vid9(unittest.TestCase):
    def test_order_and_pick(self):
        self.assertEqual(v.GAMES, ((48600, 42152), (48600, 42158), (48700, 42152)))
        self.assertEqual(v.pick([((48600, 42152), True, 6)]), (48600, 42152))
        self.assertIsNone(v.pick([((48600, 42152), False, 5)]))
        self.assertEqual(v.pick([((48600, 42152), False, 5), ((48600, 42158), True, 6)]), (48600, 42158))
        self.assertEqual(v.pick([((48600, 42152), False, 5), ((48600, 42158), False, 3), ((48700, 42152), False, 5)]), (48600, 42152))
        with self.assertRaises(ValueError):
            v.pick([((48700, 42152), True, 6)])
        with self.assertRaises(ValueError):
            v.pick([])

    def test_seed_gate(self):
        a = types.SimpleNamespace(cand=v.g61.cand(48600), difficulty=4, arm='bomb', stage=1, seed=42152)
        ok = lambda **k: v.seed_allowed(types.SimpleNamespace(**{**vars(a), **k}))      # noqa: E731
        self.assertTrue(ok() and ok(stage=6, seed=42157) and ok(seed=42158) and ok(stage=6, seed=175629) and ok(cand=v.g61.cand(48700)))
        self.assertFalse(ok(cand=v.g61.cand(48700), seed=42158) or ok(cand=v.g61.cand(48700), seed=175624) or ok(difficulty=3) or ok(seed=43064) or ok(seed=42153)
                         or ok(cand='m167_game_short143_of_48600') or ok(stage=7, seed=42158))

    def test_stack_and_names(self):
        self.assertEqual(v.SWITCHES, v.m167.SWITCHES[v.m167.LASER])
        self.assertEqual(v.SWITCHES['contact'], 'ltc')
        self.assertTrue(v.SWITCHES['aim'] and v.SWITCHES['db'] and v.SWITCHES['hold1'] and v.SWITCHES['life5'])
        self.assertEqual(v.at(48700).VIDEO_DIR.name, 'G2-9_whole_game_48700_lunatic')
        self.assertEqual((v.v8.LINEAGE, v.v8.DIFF, v.g61.DIFFS), (48700, 'l', {'l': 4}))
        v.at(48600)


if __name__ == '__main__':
    unittest.main()
