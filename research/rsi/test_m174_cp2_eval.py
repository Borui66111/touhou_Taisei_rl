"""Pure tests for M174's CP2 driver (m174_cp2_eval.py); no simulator."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m174_cp2_eval as d  # noqa: E402


def vc(dd, scale):
    v = {g: {w: [Fraction(10_000)] * 48 for w in d.WHO} for g in d.ROWS}
    c = {g: {d.REF: 20, d.ARM: 20 + dd[i]} for i, g in enumerate(d.ROWS)}
    for g in d.ROWS:
        v[g][d.ARM] = [x * scale for x in v[g][d.ARM]]
    return v, c


class Rules(unittest.TestCase):
    def test_final(self):
        self.assertEqual(d.final_rule(*vc([4, 4, 4, 4, 0], Fraction(104, 100)), True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(d.final_rule(*vc([4, 4, 4, 3, 0], Fraction(104, 100)), True, True)['verdict'], 'INDETERMINATE')     # D 15
        self.assertEqual(d.final_rule(*vc([4, 4, 4, 4, 0], Fraction(103, 100)), True, True)['verdict'], 'INDETERMINATE')     # R 1.03
        self.assertEqual(d.final_rule(*vc([4, 4, 4, 4, 0], Fraction(104, 100)), False, True)['verdict'], 'INDETERMINATE')    # not genuine
        self.assertEqual(d.final_rule(*vc([4, 4, 4, 4, 0], Fraction(104, 100)), True, False)['verdict'], 'INDETERMINATE')    # replay
        self.assertEqual(d.final_rule(*vc([1, 1, 0, 0, 0], Fraction(110, 100)), True, True)['verdict'], 'FALSIFIED')         # D 2
        self.assertEqual(d.final_rule(*vc([9, 9, 0, 0, 0], Fraction(99, 100)), True, True)['verdict'], 'FALSIFIED')          # R < 1

    def test_seeds_rows(self):
        self.assertEqual(d.ROWS, ('s3l', 's4l', 's5n', 's5h', 's6e'))
        self.assertEqual([d.SEEDS[g][0] for g in d.ROWS], [178906, 178922, 178938, 178954, 178970])
        self.assertEqual(d.SEEDS['s6e'][-1], 178985)
        self.assertEqual([d.CAPS[g] for g in d.ROWS], [20_000, 20_000, 30_000, 30_000, 40_000])
        self.assertEqual([d.SD[g] for g in d.ROWS], [(3, 4), (4, 4), (5, 2), (5, 3), (6, 1)])
        allseeds = [s for g in d.ROWS for s in d.SEEDS[g]]
        self.assertEqual(len(set(allseeds)), 80)
        self.assertTrue(all(not 42152 <= s <= 42167 and not 43000 <= s <= 43099 for s in allseeds))

    def test_queue(self):
        sp = d.run_specs()
        self.assertEqual(len(sp), 480)
        self.assertEqual(len({(s[0], s[1], s[4]) for s in sp}), 480)
        self.assertEqual(sorted(x for i in range(12) for x in d.shard_specs('cp2', i)), sorted(sp))
        st = d.shard_stops(3_700_000)
        self.assertTrue(st['ok'])
        self.assertLessEqual(st['total_if_all_stop'], d.TOTAL_HARD_STOP)

    def test_gate(self):
        ev = [{'kind': 'measurement', 'intervention': 'M174 CP1 (lane A)', 'status': 'succeeded', 'event_id': 'T-1',
               'metrics': {'checkpoint': 'CP1', 'cp1_unambiguous': True}}]
        self.assertTrue(d.cp1_passed(ev))
        ev[0]['metrics']['cp1_unambiguous'] = False
        self.assertFalse(d.cp1_passed(ev))
        self.assertFalse(d.cp1_passed([]))


if __name__ == '__main__':
    unittest.main()
