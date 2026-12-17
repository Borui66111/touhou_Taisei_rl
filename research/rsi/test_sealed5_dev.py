"""Tests for the DEV side of SEALED-5 (sealed5_dev.py): names over M166's module, the seed gate, the queue, the summary. No native library."""
import argparse
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import sealed5_dev as s  # noqa: E402

EV = [{'event_id': 'T-1', 'kind': 'measurement', 'intervention': 'M166 result', 'metrics': {'task': 'M166', 'verdict': 'SUPPORTED'}}]


def ns(seed, cand=None, stage=5, diff=4, **kw):
    return argparse.Namespace(cand=cand or s.m166.cand(48600, 'laser'), stage=stage, difficulty=diff, seed=seed, arm='bomb', **{**dict(dev=False, identity=False, check=False), **kw})


class Dev(unittest.TestCase):
    def setUp(self):
        self.old, s.m167.COUNTED = s.m167.COUNTED, s.m167.LASER

    def tearDown(self):
        s.m167.COUNTED = self.old

    def test_gate(self):
        self.assertTrue(all(s.seed_allowed(ns(x), EV) for x in range(42152, 42168)))
        for a in (ns(42168), ns(43064), ns(182200), ns(42152, diff=3), ns(42152, stage=6), ns(42152, s.m166.cand(48500, 'laser')), ns(42152, s.m166.cand(48600, 'full')), ns(42152, check=True)):
            self.assertFalse(s.seed_allowed(a, EV))
        self.assertFalse(s.seed_allowed(ns(42152), []))

    def test_stack_follows_m167(self):
        self.assertEqual(s.who(), 'laser')
        s.m167.COUNTED = s.m167.FULL
        self.assertEqual(s.who(), 'full')
        s.m167.COUNTED = None
        self.assertIsNone(s.who())
        self.assertFalse(s.seed_allowed(ns(42152), EV))

    def test_queue_and_names(self):
        q = s.specs()
        self.assertEqual([x[4] for x in q], s.SEEDS)
        self.assertEqual({x[:4] for x in q}, {('s5l', 'sealed5dev_laser_short143_of_48600', 5, 4)})
        self.assertEqual((s.e9.TASK_ID, s.m112.TASK_ID, s.e9.STAGES['s5l'][3]), (s.TASK_ID, s.TASK_ID, s.SEEDS))

    def test_summary(self):
        old = s.m112.genuine
        s.m112.genuine = lambda x, g: (x['ep']['seed'] != 2, [])
        try:
            def ep(seed, cl, alive, over):
                return {'ep': {'seed': seed, 'report': {'cleared': cl, 'deaths': 2, 'bombs_used': 3, 'alive_frames': alive, 'frames': alive}},
                        'obs': {'final': {'game_over': over}, 'invulnerable_unexplained_alive_frames': 0}}
            r = s.summary([ep(3, False, 1000, 1), ep(1, True, 17000, 0), ep(2, True, 17000, 0), ep(4, False, 30000, 0)])
        finally:
            s.m112.genuine = old
        self.assertEqual((r['n'], r['clears'], r['genuine_clears'], r['deaths'], r['alive_when_cut'], r['mean_value30']), (4, 2, 1, 8, 1, (30000 * 3 + 1000) / 4))


if __name__ == '__main__':
    unittest.main()
