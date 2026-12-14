"""Tests for research/rsi/m120_step0_select.py (M120 step 0: declared family, selection rule, gate, samples)."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m120_step0_select as m  # noqa: E402


class Rules(unittest.TestCase):
    def test_family(self):
        self.assertEqual(m.MEMBERS, ('tele_r2', 'tele_r4', 'tele_r6'))
        self.assertEqual((m.H_SHIELD, m.OFFSET, m.RATE_MAX, m.GATE), (30, 5, 0.02, 0.30))
        self.assertEqual(m.COVER_CLASSES, ('A', 'C'))
        self.assertEqual((m.BUDGET, m.HELDOUT_BUDGET), (1_200_000, 400_000))

    def test_select(self):
        t = {'tele_r2': {'coverage': 0.40, 'rate': 0.010}, 'tele_r4': {'coverage': 0.60, 'rate': 0.030},
             'tele_r6': {'coverage': 0.40, 'rate': 0.005}}
        self.assertEqual(m.select(t)[0], 'tele_r6')             # r4 ineligible; tie on coverage -> lower rate
        t['tele_r6']['rate'] = 0.010
        self.assertEqual(m.select(t)[0], 'tele_r2')             # tie on coverage and rate -> smaller R
        self.assertEqual(m.select({'tele_r2': {'coverage': 0.9, 'rate': 0.021}}), (None, []))
        self.assertEqual(m.select({'tele_r2': {'coverage': 0.9, 'rate': 0.02}})[0], 'tele_r2')   # <= 2.0 %
        self.assertEqual(m.select({'tele_r2': {'coverage': 0.9, 'rate': None}}), (None, []))

    def test_gate_and_within(self):
        self.assertTrue(m.gate(0.30))
        self.assertFalse(m.gate(0.2999))
        self.assertFalse(m.gate(None))
        self.assertTrue(m.within(30) and m.within(1))
        self.assertFalse(m.within(0) or m.within(31))

    def test_laser_ac(self):
        self.assertTrue(m.is_laser_ac({'killer': {'kind': 'laser'}, 'class': 'A'}))
        self.assertTrue(m.is_laser_ac({'killer': {'kind': 'laser'}, 'class': 'C'}))
        self.assertFalse(m.is_laser_ac({'killer': {'kind': 'laser'}, 'class': 'B'}))
        self.assertFalse(m.is_laser_ac({'killer': {'kind': 'projectile'}, 'class': 'A'}))

    def test_samples(self):
        g = m.guard_sample()
        self.assertEqual(len(g), 24)
        for p in m.PARENTS:
            self.assertEqual(sum(1 for x in g if f'run-{p}/' in x), 8)
        h = m.heldout_sample()
        self.assertEqual(len(h), 12)
        self.assertTrue(all('/m111_late_of_' in x and '/bomb/' in x for x in h))
        seeds = sorted({int(x.rsplit('/', 1)[1]) for x in h})
        self.assertEqual(seeds, [141002, 141003, 141102, 141103])
        # held-out episodes are outside M118's declared sample (seeds 141000-141001 / 141100-141101 / 129xxx)
        self.assertFalse({141000, 141001, 141100, 141101} & set(seeds))


if __name__ == '__main__':
    unittest.main()
