"""Tests for research/rsi/tti_shield_bomb2.py and m108_bomb2.py (pure parts; no simulator, no torch). Run in its own
process: importing m108 rebinds the pinned M105 / M104 drivers' module constants."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import tti_shield_bomb as tsb  # noqa: E402
import tti_shield_bomb2 as tsb2  # noqa: E402
import m108_bomb2 as m  # noqa: E402

m98 = m.m98


def row(move=0, a=0, over=0, t_chosen=None, t_new=None, fb=0):
    return [move, a, over, t_chosen, t_new, fb]


class FakeGuard:
    def __init__(self, rows):
        self._rows, self.rows = list(rows), []

    def __call__(self, obs, move):
        r = self._rows[len(self.rows)]
        self.rows.append(r)
        return r[1]


def obs(alive=1.0, stock=3.0, active=0.0):
    p = [0.0] * 8
    p[tsb.STOCK_INDEX] = stock
    s = [0.0] * 8
    s[tsb2.ALIVE_INDEX], s[tsb.BOMB_ACTIVE_INDEX] = alive, active
    return {'player': p, 'skill_state': s}


class Pins(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(m98.sha256(HERE / 'tti_shield_bomb.py'), tsb2.TSB_SHA)
        self.assertEqual(m98.sha256(HERE / 'm105_s56_cap30.py'), m.M105_SHA)
        self.assertEqual((tsb.H, tsb.FALLBACK, tsb.T_BOMB), (30, True, 10))

    def test_trigger_unset_fails_closed(self):
        # M108 step 0 chose no member (FALSIFIED at step 0), so the extra trigger stays unset and v2 cannot run.
        self.assertIsNone(tsb2.EXTRA_FAMILY)
        self.assertIsNone(tsb2.EXTRA_T)
        with self.assertRaises(RuntimeError):
            tsb2.BombGuard2(FakeGuard([]), tsb.BombState(True))
        with self.assertRaises(SystemExit):
            m.install_rule('bomb2')


class Rule(unittest.TestCase):
    def test_played_t(self):
        self.assertEqual(tsb2.played_t(row(t_chosen=40, t_new=None)), 40)
        self.assertEqual(tsb2.played_t(row(over=1, t_chosen=5, t_new=None)), None)
        self.assertEqual(tsb2.played_t(row(fb=1, t_chosen=5, t_new=12)), 12)

    def test_extra(self):
        self.assertTrue(tsb2.extra_trigger('A', 4, row(t_chosen=4)))
        self.assertFalse(tsb2.extra_trigger('A', 4, row(t_chosen=5)))
        self.assertFalse(tsb2.extra_trigger('A', 4, row(t_chosen=None)))
        self.assertTrue(tsb2.extra_trigger('B', 6, row(fb=1, t_chosen=3, t_new=6)))
        self.assertFalse(tsb2.extra_trigger('B', 6, row(over=1, t_chosen=3, t_new=None)))
        self.assertTrue(tsb2.extra_trigger('C', 2, row(), min_valid=2))
        self.assertFalse(tsb2.extra_trigger('C', 2, row(), min_valid=None))
        with self.assertRaises(ValueError):
            tsb2.extra_trigger('D', 2, row())

    def test_min_valid(self):
        t = [None] * 18
        t[3], t[5] = 7, 2
        self.assertEqual(tsb2.min_valid_t(t, [0, 3, 5]), 2)
        self.assertEqual(tsb2.min_valid_t(t, [0, 3]), 7)
        self.assertIsNone(tsb2.min_valid_t(t, [0, 1]))

    def test_rule_v2(self):
        self.assertIsNone(tsb2.rule_v2(False, 3, False, True, True))       # alive gate
        self.assertIsNone(tsb2.rule_v2(True, 0, False, True, True))        # stock
        self.assertIsNone(tsb2.rule_v2(True, 3, True, True, True))         # Bomb active
        self.assertIsNone(tsb2.rule_v2(True, 3, False, False, False))
        self.assertEqual(tsb2.rule_v2(True, 3, False, True, False), 'm98')
        self.assertEqual(tsb2.rule_v2(True, 3, False, False, True), 'extra')
        self.assertEqual(tsb2.rule_v2(True, 3, False, True, True), 'both')

    def test_guard_alive_gate_and_sources(self):
        fam, T = 'A', 2
        hit = row(t_chosen=1, t_new=1, fb=1)
        st = tsb.BombState(True)
        g = tsb2.BombGuard2(FakeGuard([hit, hit]), st, family=fam, T=T)
        g(obs(alive=0.0), 0)                       # dead -> no request
        self.assertFalse(st.pending)
        st.steps += 1
        g(obs(alive=1.0), 0)
        self.assertTrue(st.pending)
        self.assertEqual(st.requests, [[1, 3, 1, 'both']])

    def test_guard_fail_closed_sync(self):
        st = tsb.BombState(True)
        g = tsb2.BombGuard2(FakeGuard([row(), row()]), st, family='A', T=2)
        g(obs(), 0)
        with self.assertRaises(RuntimeError):
            g(obs(), 0)                            # env step not taken

    def test_guard_requires_trigger(self):
        with self.assertRaises(RuntimeError):
            tsb2.BombGuard2(FakeGuard([]), tsb.BombState(True), family='Z', T=2)


class Driver(unittest.TestCase):
    def test_seeds_disjoint_lane_b(self):
        seeds = [x for st in m.STAGES.values() for x in st['val']] + [m.STAGES[6]['check']]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertTrue(all(126400 <= x <= 126799 for x in seeds))
        self.assertFalse(set(seeds) & set(m.DEV_SEEDS))

    def test_gate(self):
        self.assertFalse(m.child_allowed(5, 126400, 'bomb2'))                       # no prereg
        self.assertTrue(m.child_allowed(5, 126400, 'bomb2', prereg='P'))
        self.assertTrue(m.child_allowed(3, 126600, 'bomb', prereg='P'))
        self.assertFalse(m.child_allowed(3, 126400, 'bomb', prereg='P'))            # wrong stage block
        self.assertFalse(m.child_allowed(5, 42152, 'bomb2', dev=True, prereg='P'))  # stage not opened
        self.assertTrue(m.child_allowed(5, 42152, 'bomb2', dev=True, prereg='P', opened=(5,)))
        self.assertFalse(m.child_allowed(5, 42152, 'bomb', dev=True, prereg='P', opened=(5,)))
        self.assertFalse(m.child_allowed(3, 42152, 'bomb2', dev=True, prereg='P', opened=(3,)))
        self.assertTrue(m.child_allowed(6, 126790, 'bomb2', check=True))
        self.assertFalse(m.child_allowed(5, 126790, 'bomb2', check=True))
        self.assertFalse(m.child_allowed(6, 43000, 'bomb2', prereg='P'))
        self.assertFalse(m.child_allowed(6, 126500, 'bomb2', identity=True, prereg='P'))

    def test_cp1_rule(self):
        r = m.cp1_rule(2, 2, 1, Fraction(100), Fraction(90), True)
        self.assertTrue(r['cp1_pass'] and r['cp1_unambiguous'] and not r['falsified'])
        r = m.cp1_rule(1, 1, 0, Fraction(100), Fraction(90), True)
        self.assertTrue(r['cp1_pass'] and not r['cp1_unambiguous'])
        r = m.cp1_rule(3, 3, 0, Fraction(100), Fraction(90), False)
        self.assertFalse(r['cp1_pass'])                                             # guard fails
        r = m.cp1_rule(1, 2, 0, Fraction(100), Fraction(90), True)
        self.assertFalse(r['cp1_pass'])                                             # a reported clear not genuine
        r = m.cp1_rule(1, 1, 1, Fraction(104), Fraction(100), True)
        self.assertTrue(r['falsified'])
        r = m.cp1_rule(1, 1, 1, Fraction(105), Fraction(100), True)
        self.assertFalse(r['falsified'])

    def test_guard_and_final(self):
        self.assertTrue(m.guard_ok(10, 12))
        self.assertFalse(m.guard_ok(9, 12))
        f = {'falsified': True}
        self.assertEqual(m.final_rule(f), 'FALSIFIED')
        self.assertEqual(m.final_rule({'falsified': False}, 3, True), 'SUPPORTED')
        self.assertEqual(m.final_rule({'falsified': False}, 3, False), 'INDETERMINATE')
        self.assertEqual(m.final_rule({'falsified': False}, 2, True), 'INDETERMINATE')

    def test_specs(self):
        s = m.specs('cp1', 48500)
        self.assertEqual(len(s), 3 * 8 * 2)
        self.assertEqual({x[5] for x in s}, {'bomb', 'bomb2'})
        self.assertEqual(s[0][5], 'bomb2')
        d = m.specs('cp2', 48500, stages=(6,))
        self.assertEqual(len(d), 16)
        self.assertTrue(all(x[5] == 'bomb2' and x[6] and x[2] == 6 for x in d))

    def test_budget_lines(self):
        worst_cp1 = 3 * 8 * 2 * (30_000 + 15)
        self.assertLess(m.CP1_JOB_STOP, worst_cp1)                                  # reservation-based hard stop
        self.assertGreaterEqual(m.CP2_JOB_STOP, 16 * (30_000 + 15))
        self.assertLessEqual(m.STEP0_SELECTION_LIMIT + m.CHECKS_LIMIT + 3 * m.CP1_JOB_STOP, m.TOTAL_HARD_STOP)


if __name__ == '__main__':
    unittest.main()
