"""Pure tests for M179's CP1 driver (m179_cp1_eval.py); no simulator, no game."""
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
from fractions import Fraction  # noqa: E402
import m179_cp1_eval as d  # noqa: E402

c74 = d.c74


def setUpModule():
    d.rebind()                                                                  # CI discovers all test_m179_* files in one process


PRE = {'kind': 'experiment_plan', 'intervention': 'M179 preregistration ...', 'event_id': 'T-1', 'status': 'running'}
CP0 = {'kind': 'measurement', 'intervention': 'M179 CP0 ...', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP0', 'cp0_unambiguous': True}}


def verdict(dc, ratio, lin=(0, 0, 0), genuine=True, replays=True):
    v = {g: {d.REF: [100] * 48, d.ARM: [100 * ratio] * 48} for g in d.PRIMARY}
    c = {g: {d.REF: 10, d.ARM: 10 + (dc if g == 's4h' else 0)} for g in d.PRIMARY}
    by = {str(p): {d.REF: 10, d.ARM: 10 + x} for p, x in zip(d.PARENTS, lin)}
    return d.with_guard(d.base_rule(v, c, genuine, replays), by)['verdict']


class Design(unittest.TestCase):
    def test_rows_seeds_caps(self):
        self.assertEqual([(g, d.SD[g], d.SEEDS[g][0], d.SEEDS[g][-1], d.CAPS[g]) for g in d.PRIMARY],
                         [('s4h', (4, 3), 182632, 182647, 20_000), ('s5n', (5, 2), 182648, 182663, 30_000), ('s6e', (6, 1), 182664, 182679, 40_000)])
        self.assertEqual(len(c74.run_specs()), 288)
        self.assertTrue(all(s < lo or s > hi for lo, hi in d.USED for g in d.PRIMARY for s in d.SEEDS[g]))

    def test_criteria(self):
        r = Fraction(104, 100)
        self.assertEqual(verdict(14, r), 'SUPPORTED')
        self.assertEqual(verdict(13, r), 'INDETERMINATE')
        self.assertEqual(verdict(14, Fraction(1039, 1000)), 'INDETERMINATE')
        self.assertEqual(verdict(0, r), 'FALSIFIED')
        self.assertEqual(verdict(1, r), 'INDETERMINATE')
        self.assertEqual(verdict(30, Fraction(1)), 'FALSIFIED')
        self.assertEqual(verdict(14, r, lin=(10, 7, -3)), 'SUPPORTED')
        self.assertEqual(verdict(14, r, lin=(10, 8, -4)), 'INDETERMINATE')
        self.assertEqual(verdict(14, r, genuine=False), 'INDETERMINATE')
        self.assertEqual(verdict(14, r, replays=False), 'INDETERMINATE')
        self.assertEqual(verdict(-5, r, lin=(-5, 0, 0)), 'FALSIFIED')

    def test_before_after(self):
        x = d.before_after([{'decisions': 12_000, 'killers': [[9_999, 'laser'], [10_000, 'body']]}, {'decisions': 500, 'killers': []}])
        self.assertEqual((x['before']['decisions'], x['before']['hits'], x['from']['decisions'], x['from']['hits']), (10_500, 1, 2_000, 1))
        self.assertEqual(x['from']['by_killer'], {'body': 1})

    def test_stops(self):
        s = c74.shard_stops(3_500_000)
        self.assertTrue(s['ok'])
        self.assertLessEqual(s['total_if_all_stop'], 18_000_000)
        self.assertTrue(all(s['stops'][i] == c74.shard_worst('cp2', i) for i in range(12)))


class Wiring(unittest.TestCase):
    def test_names(self):
        self.assertEqual((c74.ev63.TASK_ID, c74.ev63.ARM, c74.ev63.REF, c74.ev63.ME), ('M179', 'late251', 'safe215', d.ME))
        self.assertEqual(c74.parse(d.cand(48700, d.ARM)), (d.ARM, 48700))
        self.assertEqual(c74.JOBS['cp2'], 'm179-cp1-20261221')

    def test_models(self):
        for p in d.PARENTS:
            self.assertEqual(c74.committed_model_sha(d.cand(p, d.REF)), d.SAFE215_SHA[p])
            if not d.training_passed():
                self.assertIsNone(c74.committed_model_sha(d.cand(p, d.ARM)))      # no LATE game before checkpoint 0

    def test_seed_allowed(self):
        a = d.cand(48600, d.ARM)
        self.assertTrue(c74.seed_allowed(a, 's6e', 187580, 'pipeline'))
        self.assertFalse(c74.seed_allowed(d.cand(48600, d.REF), 's6e', 187580, 'pipeline'))
        self.assertTrue(c74.seed_allowed('m169_safe215_of_48600', 's3h', 175374, 'identity'))
        self.assertFalse(c74.seed_allowed(a, 's4h', 182632, 'run', events=[PRE]))
        self.assertTrue(c74.seed_allowed(a, 's4h', 182632, 'run', events=[PRE, CP0]))
        self.assertFalse(c74.seed_allowed(a, 's4h', 182632, 'run', events=[PRE, dict(CP0, status='failed')]))
        self.assertFalse(c74.seed_allowed(a, 's4h', 43010, 'run', events=[PRE, CP0]))
        self.assertFalse(c74.seed_allowed(a, 's4h', 182680, 'run', events=[PRE, CP0]))


if __name__ == '__main__':
    unittest.main()
