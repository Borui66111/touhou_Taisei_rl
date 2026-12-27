"""Tests for research/rsi/m151_first_clears.py (M151: first clears on S5H / S6N / S5L / S6H in the DB stack): pins and binding, criteria from brief
2026-12-16-d lane B 3, queue / shards / stops, gates. Imports only; no native library."""
import argparse
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m151_first_clears as m  # noqa: E402

PRE = {'event_id': 'T-5', 'kind': 'experiment_plan', 'intervention': 'M151 preregistration (lane B)'}
PRE150 = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M150 preregistration (lane B)'}
OPEN = {'event_id': 'T-2', 'kind': 'measurement', 'status': 'succeeded', 'intervention': 'M150 CP1 (lane B)',
        'metrics': {'task': 'M150', 'checkpoint': 'CP1', 'cp1_unambiguous': True}}
MISS = {**OPEN, 'status': 'review_required', 'metrics': {**OPEN['metrics'], 'cp1_unambiguous': False}}
DB5, DB6 = 'm151_db_short143_of_48500', 'm151_db_short143_of_48600'


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


class M151(unittest.TestCase):
    def test_bind(self):
        m.check_pins()
        m.e9.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR, m.e9.TASK_ID), ('M151', m.ME, m.OUT_DIR, 'M151'))
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)
        self.assertEqual({g: m.m112.STAGES[g][:3] for g in m.ROWS},
                         {'s5h': (5, 3, 30_000), 's6n': (6, 2, 30_000), 's5l': (5, 4, 30_000), 's6h': (6, 3, 30_000)})
        for p in m.PARENTS:
            self.assertEqual(m.committed_model_sha(m.cand(p, m.ARM)), m.m145.SHORT_SHA[p])
            self.assertEqual(m.e9.who_of_arm(m.cand(p, m.ARM)), m.m150.ARM)              # the child enables the rule
        with self.assertRaises(ValueError):
            m.who_of_arm('m150_db_short143_of_48600')

    def test_verdict(self):
        v = m.row_verdict
        self.assertEqual([v(0, True, True), v(1, True, True), v(2, True, True), v(3, True, True), v(48, True, True)],
                         ['FALSIFIED', 'INDETERMINATE', 'INDETERMINATE', 'SUPPORTED', 'SUPPORTED'])
        self.assertEqual((v(3, False, True), v(3, True, False)), ('INDETERMINATE', 'INDETERMINATE'))

    def test_queue(self):
        s = m.run_specs()
        self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s})), (192, 192))
        self.assertEqual({len(m.fec.shard_of(s, i, m.SHARDS)) for i in range(m.SHARDS)}, {16})
        r = m.shard_stops(m.CHECKS_LIMIT)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 5_800_000)
        self.assertTrue(all(r['stops'][i] <= m.shard_worst(i) for i in r['stops']))

    def test_seeds(self):
        ok, evs = m.seed_allowed, [PRE150, OPEN, PRE]
        self.assertTrue(ok(ns(DB5, 5, 3, 186000), evs))
        self.assertFalse(ok(ns(DB5, 5, 3, 186000), [PRE150, OPEN]))
        self.assertFalse(ok(ns(DB5, 5, 3, 186000), [PRE150, MISS, PRE]))                 # M150 CP1 did not pass
        self.assertFalse(ok(ns(DB5, 5, 3, 186100), evs))
        self.assertFalse(ok(ns(DB5, 5, 1, 186000), evs))
        self.assertFalse(ok(ns(DB5, 5, 3, 43064), evs))
        self.assertFalse(ok(ns(DB5, 5, 3, 42152, dev=True), evs))
        self.assertTrue(ok(ns(DB6, 6, 3, 186993, check=True), [PRE150, OPEN]))
        self.assertFalse(ok(ns(DB6, 6, 3, 186993, check=True), [PRE150, MISS]))
        self.assertFalse(ok(ns(DB5, 6, 3, 186993, check=True), evs))

    def test_blocks(self):
        new = [x for g in m.ROWS for x in m.STAGES[g][3]] + list(m.PIPE.values())
        self.assertTrue(all(any(lo <= x <= hi for lo, hi in m.SCAN_BLOCKS) for x in new))
        self.assertFalse(any(lo <= x <= hi for x in new for lo, hi in m.USED))


if __name__ == '__main__':
    unittest.main()
