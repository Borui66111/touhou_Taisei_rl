"""Pure tests for M179's training driver (m179_late_caps.py); no simulator."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy missing")
import m179_late_caps as d  # noqa: E402


def step(k, alive=True, post=True, **kw):
    return dict({'k': k, 'alive': alive, 'post_alive': post, 'v31': 1, 'label_mask_valid': True}, **kw)


class Rules(unittest.TestCase):
    def test_caps_one_change(self):
        self.assertEqual(d.CAPS_OLD, {2: 10_000, 3: 10_000, 4: 10_000, 5: 10_000, 6: 10_000})
        self.assertEqual({s: c for s, c in d.CAPS_LATE.items() if c != d.CAPS_OLD[s]}, {4: 20_000, 5: 30_000, 6: 40_000})
        self.assertEqual(d.CHECKS_STOP, 275_968)
        self.assertLess(d.PHASE, d.CAPS_LATE[5])                                 # S5 / S6: to the end of the phase (disclosed)

    def test_block(self):
        self.assertTrue(d.block_ok(d.BLOCK179, d.BLOCK_WIDTH179))
        self.assertEqual((min(d.BLOCK179.values()), max(d.BLOCK179.values()) + d.BLOCK_WIDTH179 - 1), (189356, 189955))
        self.assertFalse(d.block_ok({1: 189356, 2: 189400}, 200))                # overlap
        self.assertFalse(d.block_ok({1: 189900}, 200))                            # leaves lane B
        self.assertFalse(d.block_ok({1: 182600}, 200))                            # evaluation seeds
        for lo, hi in ((182632, 182775), (187580, 187599), (188456, 189355), (173096, 173887)):
            self.assertTrue(all(b + d.BLOCK_WIDTH179 - 1 < lo or hi < b for b in d.BLOCK179.values()))

    def test_late_split_and_pool(self):
        st = [step(0), step(1, True, False), step(2, False, False), step(10_000, True, False), step(10_001)]
        r = d.late_split(st, [{'step': 1, 'killer': 'laser'}, {'step': 3, 'killer': 'body'}])
        self.assertEqual((r['early']['decisions'], r['early']['alive'], r['early']['hits'], r['early']['killers']), (3, 2, 1, {'laser': 1}))
        self.assertEqual((r['late']['decisions'], r['late']['alive'], r['late']['hits'], r['late']['killers']), (2, 2, 1, {'body': 1}))
        p = d.pool_split([r, r])
        self.assertEqual((p['late']['hits'], p['late']['hits_per_1000'], p['share_past_10k']), (2, 500.0, 0.4))
        self.assertIsNone(d.pool_split([d.late_split([step(0)])])['late']['hits_per_1000'])

    def test_killers_ok(self):
        st = [step(0), step(1, True, False), step(2, False, False)]
        self.assertTrue(d.killers_ok(st, {'steps': 3, 'hits': [{'step': 1, 'killer': 'x'}]}))
        self.assertFalse(d.killers_ok(st, {'steps': 3, 'hits': []}))
        self.assertFalse(d.killers_ok(st, {'steps': 4, 'hits': [{'step': 1, 'killer': 'x'}]}))

    def test_late_rows(self):
        st = [step(0), step(10_000), step(10_001)]
        self.assertTrue(d.late_rows(st, [1, 1, 1], [1, 1, 1])['ok'])
        self.assertFalse(d.late_rows(st, [1, 1, 2], [1, 1, 1])['ok'])             # label differs from the steps log
        self.assertFalse(d.late_rows(st, [1, 1, 1], [1, 1, 0])['ok'])
        self.assertFalse(d.late_rows([step(0)], [1], [1])['ok'])                  # no episode past 10,000

    def test_step0_rule(self):
        ok = {'records_ok': True, 'late': {'ok': True}}
        rec = {'window_208_215': {'ok': True}, 'start_ok': True, 'smoke': {k: dict(ok) for k in d.SMOKES}, 'equal_to_m174': {'steps': True}}
        self.assertTrue(d.step0_rule(rec))
        self.assertFalse(d.step0_rule(dict(rec, equal_to_m174={'steps': False})))
        self.assertFalse(d.step0_rule(dict(rec, equal_to_m174={})))
        self.assertFalse(d.step0_rule(dict(rec, smoke=dict(rec['smoke'], s6e={'records_ok': True, 'late': {'ok': False}}))))


class Wiring(unittest.TestCase):
    def test_rebind(self):
        m143, m163, m149 = d.m143, d.m163, d.m149
        for late, old in ((True, False), (False, True), (True, False)):
            d.rebind179(late=late, old_block=old)
            cap = m143.bind().apply87().m61.TRAIN_CAP
            want = d.CAPS_LATE if late else d.CAPS_OLD
            self.assertEqual({s: cap[s] for s in want}, want)
            self.assertEqual(m143.CAPS['safe'], want)
            self.assertEqual(m143.BLOCK143, {48500: 176000, 48600: 176800, 48700: 177600} if old else d.BLOCK179)
        self.assertEqual((m143.START, m143.LO, m143.HI, m143.N_PHASES143), (215, 216, 251, 252))
        self.assertEqual((m143.PREREG_MARK, m143.CAP10, m149.CAP10), ('M179 preregistration', 10_000, 10_000))
        self.assertEqual(m163.chain_dir(48600), d.chain_dir(48600))
        self.assertEqual(m143.lateh_dir(48600), d.d74.safe215_dir(48600))
        self.assertEqual(m143.SMOKES, ((3, 3), (6, 1), (4, 3)))
        self.assertEqual(d.m169.cand(48500), 'm179_safe_of_48500')

    def test_schedule_is_m174s(self):
        d.rebind179(late=True)
        self.assertEqual([d.m149.scale_sd(j)[0] for j in range(216, 228)], [3, 5, 4, 3, 6, 2, 3, 5, 4, 2, 6, 4])


if __name__ == '__main__':
    unittest.main()
