"""Tests for research/rsi/m166_full_lasers.py (M166: moving lasers on the complete stack): pins, binding, switches and installer order, the comparison's pure rule,
record check, queue / stops, seed gates, criteria from brief 2026-12-17-f lane B 1, report helpers. Imports only; no native library."""
import argparse
import math
import pathlib
import sys
import tempfile
import unittest
from collections import Counter
from fractions import Fraction as F
from types import SimpleNamespace
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m166_full_lasers as m  # noqa: E402

PRE = {'event_id': 'T-5', 'kind': 'experiment_plan', 'intervention': 'M166 preregistration (lane B)'}
PRE160 = {'event_id': 'T-4', 'kind': 'experiment_plan', 'intervention': 'M160 preregistration (lane A)'}


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


class M166(unittest.TestCase):
    def test_bind(self):
        m.check_pins()
        m.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR), ('M166', m.ME, m.OUT_DIR))
        self.assertEqual({g: m.m112.STAGES[g][:3] for g in m.ROWS}, {'s6n': (6, 2, 40_000), 's6h': (6, 3, 40_000), 's5l': (5, 4, 30_000), 's6e': (6, 1, 40_000),
                                                                     's6l': (6, 4, 40_000)})
        for w in m.WHO:
            for p in m.PARENTS:
                c = m.cand(p, w)
                self.assertEqual((m.who_of_arm(c), m.lineage_of(c), m.committed_model_sha(c)), (w, p, m.m150.m145.SHORT_SHA[p]))
        with self.assertRaises(ValueError):
            m.who_of_arm('m162_aim_short143_of_48600')

    def test_arms_differ_in_the_contact_only(self):
        a, b = m.SWITCHES[m.REF], m.SWITCHES[m.ARM]
        self.assertEqual({k for k in a if a[k] != b[k]}, {'contact'})
        self.assertEqual((a['contact'], b['contact'], a['db'], a['hold1'], a['life5'], a['aim']), ('body', 'ltc', True, True, True, True))

    def test_installer_order(self):
        for who, want in ((m.REF, ['full body', 'aim']), (m.ARM, ['full ltc', 'aim', 'compare True True']), ('id160', ['full ltc', 'compare False False']),
                          ('id162', ['full None', 'aim']), ('id155', ['full body'])):
            log = []
            with mock.patch.object(m.full, 'install', lambda s, p, contact, **k: log.append(f'full {contact}')), \
                    mock.patch.object(m.m159, 'install_aim', lambda p, w: log.append(w)), \
                    mock.patch.object(m, 'install_compare', lambda p, a, b: log.append(f'compare {a} {b}')):
                m.install(6, 'x', m.SWITCHES[who])
            self.assertEqual(log, want)

    def test_ref_output(self):
        safe, lg = [0] * 18, [0.0] * 18
        quiet = [3, 3, 0, None, None, 0]

        def out(shield, life=None, aim=None, stock=2, active=False, **k):
            rules = {'life5_layer': SimpleNamespace(choose=lambda *a: (life, 'x')), 'aim_layer': SimpleNamespace(choose=lambda *a: (aim, 'x'))}
            with mock.patch.dict(sys.modules, rules):                          # stand-ins: the real modules need numpy, which this CI step does not have
                return m.ref_output({}, 3, safe, lg, shield, stock, active, k.get('life5', True), k.get('aim_on', True), [])
        self.assertEqual(out(quiet), (3, 0))
        self.assertEqual((out(quiet, life=5, aim=7), out(quiet, aim=7), out(quiet, aim=7, aim_on=False), out(quiet, life=5, life5=False, aim_on=False)), ((5, 0), (7, 0), (3, 0), (3, 0)))
        fb = [3, 4, 1, 5, 6, 1]
        t = m.tsb.T_BOMB
        self.assertEqual((out(fb), out(fb, stock=0), out(fb, active=True), out([3, 4, 1, 5, t + 1, 1])), ((4, 1), (4, 0), (4, 0), (4, 0)))
        with self.assertRaises(RuntimeError):
            out([3, 4, 1, 5, None, 0], aim=7)

    def test_check_compare(self):
        rows = [[1, 1, 0], [1, 2, 1], [1, 1, 0]]
        r = {'decisions': 3, 'observations': 4, 'body_frames': 4, 'changed': [[1, 1, 2, 0, 0]]}
        c = {'changed': [[1, 1, 2, 0, 0]]}
        self.assertEqual(m.check_compare(r, rows, c, False), [])
        self.assertEqual(len(m.check_compare(r, rows, {'changed': []}, False)), 1)
        self.assertEqual(m.check_compare(r, rows, {'changed': []}, True), [])
        self.assertEqual(len(m.check_compare({**r, 'body_frames': 3}, rows, c, False)), 1)
        self.assertEqual(len(m.check_compare({**r, 'changed': [[1, 1, 3, 0, 0]]}, rows, c, True)), 1)

    def test_queue(self):
        main, side = m.all_specs('main'), m.all_specs('side')
        key = [(x[0], x[1], x[4]) for x in main + side]
        self.assertEqual((len(main), len(side), len(set(key))), (432, 96, 528))
        n = Counter((x[0], m.who_of_arm(x[1])) for x in main + side)
        self.assertEqual(n, Counter({**{(g, w): 72 for g in m.PRIMARY for w in (m.REF, m.ARM)}, ('s6e', m.REF): 24, ('s6e', m.ARM): 24, ('s6l', m.REF): 48}))
        for i in range(16):
            s = m.shard_specs('main', i)
            self.assertEqual((len(s), [x[0] for x in s[18:]], sum(x[2] == 6 for x in s)), (27, ['s5l'] * 9, 18))
            self.assertIn(sum(m.who_of_arm(x[1]) == m.REF for x in s), (12, 15))
            self.assertEqual(len({m.lineage_of(x[1]) for x in s}), 3)
        for i in range(3):
            self.assertEqual([x[0] for x in m.shard_specs('side', i)], ['s6e'] * 16 + ['s6l'] * 16)
        with self.assertRaises(ValueError):
            m.shard_specs('main', 16)

    def test_stops(self):
        for used in (0, m.CHECKS_LIMIT):
            r = m.shard_stops(used)
            self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 15_000_000)
            self.assertTrue(all(v <= m.shard_worst(ph, i) for ph, x in r['stops'].items() for i, v in x.items()))

    def test_rest_is_what_is_missing(self):
        with tempfile.TemporaryDirectory() as t:
            t = pathlib.Path(t)
            specs = m.all_specs('main') + m.all_specs('side')
            for k, ph in enumerate(('main', 'side')):
                for s in m.all_specs(ph)[k:]:
                    f = t / m.JOBS[ph] / f'{ph}-s0' / ph / s[0] / s[1] / 'bomb' / f'{s[4]}.json'
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.touch()
                    f.with_name(f'{s[4]}.aim.json').touch()
            self.assertEqual(m.missing_specs(t), [m.all_specs('side')[0]])
            self.assertEqual(len(specs), 528)

    def test_gate(self):
        ok, r, a = m.seed_allowed, m.cand(48600, m.REF), m.cand(48600, m.ARM)
        for st, d, x in ((6, 2, 182000), (6, 3, 182123), (5, 4, 182223), (6, 1, 182307)):
            self.assertTrue(ok(ns(r, st, d, x), [PRE]) and ok(ns(a, st, d, x), [PRE]))
            self.assertFalse(ok(ns(r, st, d, x), [PRE160]) or ok(ns(a, st, d, x), []) or ok(ns(a, st, d, x, dev=True), [PRE]) or ok(ns(a, st, d, x, check=True), [PRE]))
        self.assertTrue(ok(ns(r, 6, 4, 182400), [PRE]))
        self.assertFalse(ok(ns(a, 6, 4, 182400), [PRE]) or ok(ns(r, 6, 2, 182100), [PRE]) or ok(ns(r, 5, 2, 185113), [PRE]))
        for x in (42152, 42167, 43000, 43079, 43099, 182024, 182308, 187540):
            self.assertFalse(any(ok(ns(c, 6, d, x), [PRE]) for c in (r, a) for d in (1, 2, 3, 4)))
        self.assertTrue(ok(ns(r, 6, 2, 187540, check=True), []) and ok(ns(a, 6, 2, 187540, check=True), []))
        self.assertFalse(ok(ns(m.cand(48500, m.REF), 6, 2, 187540, check=True), []))
        self.assertTrue(ok(ns(m.cand(48700, 'id162'), 6, 3, 188212, identity=True), []) and ok(ns(m.cand(48600, 'id160'), 5, 2, 185113, identity=True), []))
        self.assertFalse(ok(ns(m.cand(48600, 'id155'), 5, 2, 185113, identity=True), []) or ok(ns(m.cand(48600, 'id160'), 6, 2, 182000), [PRE]))

    def test_criteria(self):
        def rule(ref, arm, va=103, g=(20, 17), **kw):
            c = {**{r: {m.REF: a, m.ARM: b} for r, a, b in zip(m.PRIMARY, ref, arm)}, 's6e': {m.REF: g[0], m.ARM: g[1]}}
            v = {r: {m.REF: [100] * 72, m.ARM: [va] * 72} for r in m.PRIMARY}
            return m.final_rule(v, c, *(kw.get(k, True) for k in ('gen', 'rep', 'integ')))
        r = rule((30, 10, 30), (40, 14, 34))
        self.assertEqual((r['D'], r['R'], r['guard_D'], r['pairs'], r['verdict']), (18, F(103, 100), -3, 216, 'SUPPORTED'))
        self.assertEqual([rule((30, 10, 30), x)['verdict'] for x in ((40, 14, 33), (31, 11, 30), (31, 11, 31))], ['INDETERMINATE', 'FALSIFIED', 'INDETERMINATE'])
        self.assertEqual(rule((30, 10, 30), (50, 14, 34), va=99)['verdict'], 'FALSIFIED')
        self.assertEqual(rule((30, 10, 30), (50, 14, 34), va=102)['verdict'], 'INDETERMINATE')
        self.assertEqual(rule((30, 10, 30), (50, 14, 34), g=(20, 16))['verdict'], 'INDETERMINATE')
        for k in ('gen', 'rep', 'integ'):
            self.assertEqual(rule((30, 10, 30), (50, 14, 34), **{k: False})['verdict'], 'INDETERMINATE')

    def test_claims(self):
        def cl(h, x, gen=True, rep=True):
            q = m.claims({'s6h': h, 's6l': x}, {'s6h': 72, 's6l': 48}, gen, {'s6h': rep, 's6l': rep})
            return q['s6h']['verdict'], q['s6l']['verdict']
        self.assertEqual((cl(8, 5), cl(7, 4), cl(8, 5, gen=False), cl(8, 5, rep=False)), (('SUPPORTED',) * 2, *(('NOT_SHOWN',) * 2,) * 3))

    def test_endings(self):
        def ep(x, frames, won, over):
            return {'cand': m.cand(48500, m.REF), 'ep': {'seed': x, 'report': {'frames': frames, 'cleared': won}}, 'obs': {'final': {'game_over': over}}}
        e = m.endings([ep(1, 29_500, True, 0), ep(2, 31_000, True, 0), ep(3, 9_000, False, 1), ep(4, 40_000, False, 0)], 's6n')
        self.assertEqual((e['cleared'], e['lost'], e['alive_when_cut'], e['cut_episodes'], e['share_cut_above_5_percent'], e['clears_by_30000']), (2, 1, 1, ['48500/4'], True, 1))
        self.assertEqual(e['clear_frames'], {'min': 29_500, 'median': 31_000, 'max': 31_000})
        self.assertTrue(math.isfinite(m.REPLAYS))


if __name__ == '__main__':
    unittest.main()
