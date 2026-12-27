"""Tests for research/rsi/cap40.py and m159_cap_check.py (M159 step 0 a): the 40k cap only where asked, the pinned 20k / 30k paths unchanged, the episode list,
gates, shards, the comparison rule. Imports only; no native library."""
import argparse
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import cap40  # noqa: E402
import m159_cap_check as m  # noqa: E402


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


class Cap40(unittest.TestCase):
    def test_pure(self):
        self.assertEqual((cap40.value40({'cleared': True, 'alive_frames': 5}), cap40.value40({'cleared': False, 'alive_frames': 5})), (40_000, 5))
        self.assertEqual(cap40.cap_fails(['before_cap'], 39_999, 40_000), [])
        self.assertEqual(cap40.cap_fails(['before_cap'], 40_000, 40_000), ['before_cap'])
        self.assertEqual(cap40.cap_fails(['no_continues'], 40_000, 40_000), ['before_cap', 'no_continues'])
        ep = {'report': {'cleared': True, 'frames': 30_000}}
        self.assertFalse(cap40.cleared_by(ep))
        self.assertTrue(cap40.cleared_by({'report': {'cleared': True, 'frames': 29_999}}))
        self.assertFalse(cap40.cleared_by({'report': {'cleared': False, 'frames': 100}}))

    def test_apply_at_each_cap(self):
        m.bind()
        m93 = m.m112.apply('s6e', 'cp1')
        self.assertEqual((m93.CAP, m.m152.m98.CAP, m.m152.m98.EP_WORST, m.m152.m98.REPLAY_LIMIT), (40_000, 40_000, 40_015, 40_015))
        self.assertIs(m93.value20, cap40.value40)
        self.assertEqual(m.epw('s6e'), 40_015)
        keep = m.m112.STAGES
        try:                                                                      # the older caps keep the pinned functions
            m.m112.STAGES = {'s6e': (6, 1, 30_000, [1]), 's3l': (3, 4, 20_000, [1])}
            self.assertIs(m.m112.apply('s6e', 'cp1').value20, m.m112.m105.value_cap)
            self.assertEqual(m93.CAP, 30_000)
            self.assertIs(m.m112.apply('s3l', 'cp1').value20, m.m112._m85().value20)
            self.assertEqual(m93.CAP, 20_000)
        finally:
            m.m112.STAGES = keep
            m.m112.apply('s6e', 'cp1')

    def test_install_is_idempotent(self):
        b = m.e9.bind
        self.assertIs(cap40.install(m.e9), b)


class CapCheck(unittest.TestCase):
    def test_list(self):
        n = [len(v) for d in m.EPISODES.values() for v in d.values()]
        self.assertEqual(n, [7, 9, 5])
        self.assertEqual(m.alive_at_cap(), {g: {w: sorted(v) for w, v in d.items()} for g, d in m.EPISODES.items()})

    def test_queue(self):
        s = m.run_specs()
        self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s})), (21, 21))
        self.assertEqual([len(m.fec.shard_of(s, i, m.SHARDS)) for i in range(m.SHARDS)], [7, 7, 7])
        self.assertEqual(sum(x[-1] for x in s), 840_315)

    def test_gate(self):
        ok, r, h = m.seed_allowed, m.cand(48500, m.REF), m.cand(48500, m.HOLD1)
        self.assertTrue(ok(ns(r, 6, 1, 178487)) and ok(ns(h, 6, 1, 178480)) and ok(ns(r, 6, 2, 186114)))
        for bad in (ns(r, 6, 1, 178480), ns(h, 6, 2, 186114), ns(r, 6, 3, 186114), ns(r, 6, 1, 42152), ns(r, 6, 1, 43064), ns(r, 6, 1, 178487, dev=True),
                    ns(r, 6, 1, 178487, check=True), ns('m152_db_short143_of_48500', 6, 1, 178487), ns(r, 6, 1, 178487, arm='none')):
            self.assertFalse(ok(bad), bad)

    def test_models(self):
        m.bind()
        for c in m.ALL_CANDS:
            self.assertEqual(m.committed_model_sha(c), m.m152.m145.SHORT_SHA[m.lineage_of(c)])

    def test_first_mismatch(self):
        old = {'trace': [[1], [2], [3]], 'shield': [[0], [0], [0]], 'bombs': [1], 'hits': [2]}
        new = {'trace': [[1], [2], [3], [4]], 'shield': [[0], [0], [0], [9]], 'bombs': [1, 3], 'hits': [2, 3]}
        self.assertIsNone(m.first_mismatch(new, old))
        self.assertEqual(m.first_mismatch({**new, 'trace': [[1], [5], [3], [4]]}, old), 1)
        self.assertEqual(m.first_mismatch({**new, 'bombs': [0, 1]}, old), 0)
        self.assertEqual(m.first_mismatch({**new, 'hits': []}, old), 2)
        self.assertEqual(m.first_mismatch({**new, 'trace': [[1], [2]]}, old), 2)


if __name__ == '__main__':
    unittest.main()
