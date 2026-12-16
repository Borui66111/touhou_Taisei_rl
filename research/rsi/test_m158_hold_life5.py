"""Tests for research/rsi/m158_hold_life5.py (M158: HOLD1 on top of LIFE5 on Stage 5): pins and binding, switches, criteria from brief 2026-12-17 lane A 2,
queue / shards / stops, gates, pairing on synthetic records. Imports only; no native library."""
import argparse
import json
import pathlib
import sys
import unittest
from fractions import Fraction
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m158_hold_life5 as m  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M158 preregistration (lane A)'}
OTHER = {'event_id': 'T-0', 'kind': 'experiment_plan', 'intervention': 'M156 preregistration (lane A)'}
R6, A6 = (m.cand(48600, w) for w in m.WHO)


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


class Binding(unittest.TestCase):
    def test_bind(self):
        m.check_pins()
        m.e9.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR), ('M158', m.ME, m.OUT_DIR))
        self.assertEqual({g: m.m112.STAGES[g][:3] for g in m.ROWS}, {'s5h': (5, 3, 30_000), 's5l': (5, 4, 30_000), 's5n': (5, 2, 30_000)})
        for p in m.PARENTS:
            self.assertEqual({m.committed_model_sha(m.cand(p, w)) for w in m.WHO}, {m.m145.SHORT_SHA[p]})
        with self.assertRaises(ValueError):
            m.who_of_arm('m156_life5_short143_of_48600')

    def test_the_arms_differ_in_one_switch(self):
        self.assertEqual({k for k in m.std.SWITCHES if m.SWITCH[m.REF][k] != m.SWITCH[m.ARM][k]}, {'hold1'})
        self.assertEqual((m.SWITCH[m.ARM], m.SWITCH[m.REF]), (m.std.STANDARD, m.std.PLAYED['life5']))


class Criteria(unittest.TestCase):
    def f(self, d, r, gd=0, gen=True, rep=True, integ=True):
        v = {g: {m.REF: [10_000] * 72, m.ARM: [int(10_000 * Fraction(str(r))) if g in m.PRIMARY else 5_000] * 72} for g in m.ROWS}
        c = {g: {m.REF: 20, m.ARM: 20 + (d if g == 's5h' else gd if g == 's5n' else 0)} for g in m.ROWS}
        return m.final_rule(v, c, gen, rep, integ)

    def test_final(self):
        f = lambda *a, **k: self.f(*a, **k)['verdict']  # noqa: E731
        self.assertEqual([f(14, 1.03), f(13, 1.5), f(40, 1.0299), f(1, 1.0), f(0, 1.5), f(40, 0.9999)],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED'])
        self.assertEqual([f(14, 1.03, gd=-5), f(14, 1.03, gd=-6)], ['SUPPORTED', 'INDETERMINATE'])
        self.assertEqual({f(14, 1.03, 0, *x) for x in ((False,), (True, False), (True, True, False))}, {'INDETERMINATE'})
        self.assertEqual((self.f(14, 1.03)['pairs'], self.f(14, 1.03, gd=9)['D']), (144, 14))   # the guard row is in neither D nor R

    def test_consequence(self):
        self.assertEqual([self.f(d, 1.1)['consequence'].startswith('HOLD1 off') for d in (20, 5, 0)], [False, False, True])

    def test_first_capability(self):
        c = {g: {m.REF: n, m.ARM: 0} for g, n in (('s5h', 5), ('s5l', 4), ('s5n', 48))}
        self.assertEqual({g: x['claim'] for g, x in m.first_capability(c, True, True).items()}, {'s5h': 'SUPPORTED', 's5l': 'NOT_SUPPORTED'})
        self.assertEqual(m.first_capability(c, False, True)['s5h']['claim'], 'NOT_SUPPORTED')
        self.assertEqual(m.first_capability(c, True, True)['s5h']['of'], 72)


class Queue(unittest.TestCase):
    def test_queue(self):
        a = m.run_specs()
        self.assertEqual((len(a), len({(x[0], x[1], x[4]) for x in a})), (384, 384))
        n = {(g, w): sum(x[0] == g and m.who_of_arm(x[1]) == w for x in a) for g in m.ROWS for w in m.WHO}
        self.assertEqual(n, {('s5h', m.REF): 72, ('s5h', m.ARM): 72, ('s5l', m.REF): 72, ('s5l', m.ARM): 72, ('s5n', m.REF): 48, ('s5n', m.ARM): 48})
        for i in range(12):
            s = m.fec.shard_of(a, i, 12)
            self.assertEqual((len(s), len({m.lineage_of(x[1]) for x in s}), len({m.who_of_arm(x[1]) for x in s})), (32, 3, 2))

    def test_stops(self):
        r = m.shard_stops(m.CHECKS_LIMIT)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= m.TOTAL_HARD_STOP)
        self.assertGreater(min(r['stops'].values()), 32 * 17_000 * 1.2)            # M156's LIFE5 episodes average ~ 16,200 decisions


class Gates(unittest.TestCase):
    def test_seeds(self):
        ok = m.seed_allowed
        for c in (R6, A6):
            self.assertTrue(ok(ns(c, 5, 3, 178620), [PRE]))
            self.assertTrue(ok(ns(c, 5, 4, 178673), [PRE]))
            self.assertTrue(ok(ns(c, 5, 2, 178695), [PRE]))
            self.assertFalse(ok(ns(c, 5, 3, 178620), [OTHER]))
            self.assertFalse(ok(ns(c, 5, 3, 178650), [PRE]))
            self.assertFalse(ok(ns(c, 5, 2, 42152, dev=True), [PRE]))
            self.assertFalse(ok(ns(c, 5, 2, 43064), [PRE]))
            self.assertFalse(ok(ns(c, 5, 3, 178620, identity=True), [PRE]))
        self.assertTrue(ok(ns(A6, 5, 4, 175961, check=True), []))
        self.assertFalse(ok(ns(R6, 5, 4, 175961, check=True), []))
        self.assertFalse(ok(ns(A6, 5, 4, 175960, check=True), []))

    def test_blocks(self):
        new = [x for g in m.ROWS for x in m.SEEDS[g]] + list(m.PIPE.values())
        self.assertEqual((len(new), len(set(new))), (67, 67))
        self.assertTrue(all(any(lo <= x <= hi for lo, hi in m.SCAN_BLOCKS) for x in new))
        self.assertFalse(any(lo <= x <= hi for x in new for lo, hi in m.USED))


class Pairing(unittest.TestCase):
    def ep(self, cancelled, changed, seek):
        return {'hold': {'cancelled': cancelled}, 'life5': {'changed': changed, 'seek': seek, 'items': []}}

    def test_life5_steering_is_compared_up_to_the_first_cancelled_request(self):
        ref = self.ep([], [[10, 0, 3], [60, 0, 4]], [10, 60])
        with mock.patch.object(m.m152, 'prefix_equal', return_value=True):
            self.assertTrue(m.prefix_equal(self.ep([50], [[10, 0, 3]], [10]), ref))      # differs only after decision 50
            self.assertFalse(m.prefix_equal(self.ep([70], [[10, 0, 3]], [10]), ref))
            self.assertFalse(m.prefix_equal(self.ep([], [[10, 0, 3]], [10]), ref))       # no cancelled request: everything must be equal
            self.assertTrue(m.prefix_equal(self.ep([], [[10, 0, 3], [60, 0, 4]], [10, 60]), ref))
        with mock.patch.object(m.m152, 'prefix_equal', return_value=False):
            self.assertFalse(m.prefix_equal(self.ep([50], [[10, 0, 3]], [10]), ref))


class Evidence(unittest.TestCase):
    def test_checks_pin_this_driver(self):
        f = m.OUT_DIR / 'checks' / 'checks.json'
        if not f.exists():
            self.skipTest('step 0 not committed yet')
        r = json.loads(f.read_text())
        self.assertTrue(r['pass'])
        self.assertEqual(r['driver']['m158_hold_life5.py'], m.fec.sha256(HERE / 'm158_hold_life5.py'))


if __name__ == '__main__':
    unittest.main()
