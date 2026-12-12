"""Tests for research/rsi/m119_step0_select.py (M119 step 0: declared family, selection rule, gate, samples)."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m119_step0_select as m  # noqa: E402


class Rules(unittest.TestCase):
    def test_family(self):
        self.assertEqual([m.mname(*x) for x in m.MEMBERS], ['fd1_m0', 'fd1_m1', 'fd2_m0', 'fd2_m1'])
        self.assertEqual((m.H_SHIELD, m.OFFSET, m.RATE_MAX, m.GATE), (30, 5, 0.02, 0.30))
        self.assertEqual(m.COVER_CLASSES, ('B', 'C'))

    def test_select(self):
        t = {'fd1_m0': {'coverage': 0.40, 'rate': 0.010}, 'fd1_m1': {'coverage': 0.60, 'rate': 0.030},
             'fd2_m0': {'coverage': 0.40, 'rate': 0.005}, 'fd2_m1': {'coverage': 0.35, 'rate': 0.019}}
        self.assertEqual(m.select(t)[0], 'fd2_m0')              # tie on coverage -> lower rate
        t['fd2_m0']['rate'] = 0.010
        self.assertEqual(m.select(t)[0], 'fd1_m0')              # tie on coverage and rate -> FD1
        t2 = {'fd1_m0': {'coverage': 0.3, 'rate': 0.01}, 'fd1_m1': {'coverage': 0.3, 'rate': 0.01}}
        self.assertEqual(m.select(t2)[0], 'fd1_m0')             # then margin 0
        self.assertEqual(m.select({'fd1_m0': {'coverage': 0.9, 'rate': 0.021}}), (None, []))
        self.assertEqual(m.select({'fd1_m0': {'coverage': 0.9, 'rate': 0.02}})[0], 'fd1_m0')   # <= 2.0 %

    def test_gate_and_within(self):
        self.assertTrue(m.gate(0.30))
        self.assertFalse(m.gate(0.2999))
        self.assertFalse(m.gate(None))
        self.assertTrue(m.within(30) and m.within(1))
        self.assertFalse(m.within(0) or m.within(31))

    def test_guard_sample(self):
        g = m.guard_sample()
        self.assertEqual(len(g), 24)
        for p in m.PARENTS:
            self.assertEqual(sum(1 for x in g if f'run-{p}/' in x), 8)
        self.assertTrue(all('/bomb/' in x for x in g))


if __name__ == '__main__':
    unittest.main()
