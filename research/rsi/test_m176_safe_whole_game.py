"""Tests for M176 (m176_safe_whole_game.py): the names put over M167's / M161's module, candidates and models, seed gates, the two waves and their stops, the
wave-2 gate, the rule and its bootstrap. No native library."""
import argparse
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m176_safe_whole_game as m  # noqa: E402

S6, R6 = m.cand(48600, m.SAFE), m.cand(48600, m.REF)
PRE = {'event_id': 'T-2', 'kind': 'experiment_plan', 'intervention': 'M176 preregistration (lane A)'}


def setUpModule():
    m.rebind()


def ns(stage, diff, seed, cand=S6, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


class Names(unittest.TestCase):
    def test_m161_reads_m176_names(self):
        g = m.g61
        self.assertEqual((g.TASK_ID, g.PREREG_MARK, g.DIFFS, g.OUT_DIR, g.PREFIX), ('M176', 'M176 preregistration', {'h': 3, 'l': 4}, m.OUT_DIR, 'm176_game_safe215_of_'))
        self.assertEqual((m.e9.TASK_ID, m.m112.PREREG_MARK), ('M176', 'M176 preregistration'))
        self.assertEqual(g.STAGES['s6l'], (6, 4, 40000, [x + 5 for x in range(175600, 175696, 6)]))
        self.assertEqual(g.STAGES['s5h'][2], 30000)
        self.assertIs(g.play_stage, m.play_stage)
        self.assertIs(g.stage_argv, m.stage_argv)
        self.assertEqual(g.switches(3), m.m167.SWITCHES[m.m167.LASER])
        self.assertEqual(g.ME[1:3], ['-X', 'utf8'])

    def test_seeds_are_m167s(self):
        self.assertEqual(m.FIRST, {'h': list(range(175500, 175596, 6)), 'l': list(range(175600, 175696, 6))})

    def test_as_m167_and_back(self):
        with m.as_m167():
            self.assertEqual((m.g61.TASK_ID, m.g61.PREFIX, m.e9.TASK_ID), ('M167', 'm167_game_short143_of_', 'M167'))
        self.assertEqual((m.g61.TASK_ID, m.g61.PREFIX), ('M176', 'm176_game_safe215_of_'))

    def test_rebind_ref(self):
        m.rebind(m.REF)
        try:
            self.assertEqual(m.g61.ALL_CANDS, [f'm176_ref_short143_of_{p}' for p in m.PARENTS])
        finally:
            m.rebind()


class Models(unittest.TestCase):
    def test_who_and_paths(self):
        self.assertEqual((m.who_of(S6), m.who_of(R6)), (m.SAFE, m.REF))
        self.assertEqual(m.model_path(S6), m.m173.safe_path(48600))
        self.assertEqual(m.model_path(R6), m.m150.model_path(m.m150.cand(48600, m.m150.ARM)))
        with self.assertRaises(ValueError):
            m.who_of('m167_game_short143_of_48600')

    def test_stage_argv_uses_safe_model(self):
        a = argparse.Namespace(library='L', resource_path='R')
        v = m.stage_argv(a, 48700, 6, 3, 175505, 'P', None)
        self.assertEqual(v[v.index('--model') + 1], str(m.m173.safe_path(48700)))
        self.assertEqual(v[v.index('--cand') + 1], 'm176_game_safe215_of_48700')


class Seeds(unittest.TestCase):
    def test_counted_after_prereg_only(self):
        self.assertTrue(m.seed_allowed(ns(3, 3, 175502), [PRE]))
        self.assertTrue(m.seed_allowed(ns(6, 4, 175605), [PRE]))
        self.assertFalse(m.seed_allowed(ns(3, 3, 175502), []))
        self.assertFalse(m.seed_allowed(ns(3, 3, 175503), [PRE]))            # not a game's stage-3 seed
        self.assertFalse(m.seed_allowed(ns(1, 2, 175500), [PRE]))            # Normal is not in this task
        self.assertFalse(m.seed_allowed(ns(1, 3, 175500, cand=R6), [PRE]))   # SHORT-143 plays the reproduced game only
        self.assertFalse(m.seed_allowed(ns(1, 3, 43000), [PRE]))
        self.assertFalse(m.seed_allowed(ns(1, 3, 175500, dev=True), [PRE]))

    def test_pipeline_and_identities(self):
        self.assertTrue(m.seed_allowed(ns(2, 3, 175463, check=True), []))
        self.assertFalse(m.seed_allowed(ns(2, 3, 175463, cand=m.cand(48500, m.SAFE), check=True), []))
        self.assertFalse(m.seed_allowed(ns(1, 4, 175462, check=True), []))
        self.assertFalse(m.seed_allowed(ns(1, 3, 175460, check=True), []))
        self.assertTrue(m.seed_allowed(ns(6, 3, 175595, cand=m.cand(48500, m.REF), identity=True), []))
        self.assertFalse(m.seed_allowed(ns(6, 3, 175595, cand=m.cand(48600, m.REF), identity=True), []))
        self.assertFalse(m.seed_allowed(ns(6, 3, 175595, cand=m.cand(48500, m.SAFE), identity=True), []))
        self.assertTrue(m.seed_allowed(ns(6, 3, 187560, check=True), []))
        self.assertFalse(m.seed_allowed(ns(6, 3, 187561, check=True), []))


class Waves(unittest.TestCase):
    def test_partition(self):
        allg = [x for w in ('w1', 'w2') for s in m.wave_specs(w) for x in s]
        self.assertEqual(len(allg), 96)
        self.assertEqual(len({x[:3] for x in allg}), 96)
        self.assertEqual({(d, p, f) for d in m.DIFFS for f in m.FIRST[d] for p in m.PARENTS}, {x[:3] for x in allg})
        self.assertEqual((len(m.wave_specs('w1')), len(m.wave_specs('w2'))), (24, 8))
        for w in ('w1', 'w2'):
            for s in m.wave_specs(w):
                self.assertEqual(len({x[2] for x in s}), 1)                  # one seed group per shard
                self.assertEqual(sorted(x[1] for x in s), m.PARENTS)          # all three lineages
        self.assertTrue(all(x[3] < 12 for s in m.wave_specs('w1') for x in s))
        self.assertEqual(m.shard_specs('w2', 0), [('h', p, 175572) for p in (48500, 48600, 48700)])

    def test_stops(self):
        self.assertEqual(m.GAME_WORST, 150_090)
        self.assertEqual(set(m.wave_stops('w1').values()), {450_270})
        f = m.wave1_fits(700_000)
        self.assertTrue(f['ok'])
        self.assertEqual(f['total_if_all_stop'], 700_000 + 24 * 450_270 + 2 * 150_090)

    def test_wave2_gate(self):
        unf = list(range(24))
        self.assertFalse(m.wave2_gate(600_000, {}, unf)['ok'])
        fin = {i: 330_000 for i in range(24)}
        r = m.wave2_gate(600_000, fin, [])
        self.assertTrue(r['ok'])
        self.assertEqual(r['total_if_all_stop'], 600_000 + 24 * 330_000 + 8 * 450_270 + 300_180)
        part = {i: 330_000 for i in range(16)}
        self.assertTrue(m.wave2_gate(600_000, part, list(range(16, 24)))['ok'])
        part = {i: 330_000 for i in range(15)}
        self.assertFalse(m.wave2_gate(600_000, part, list(range(15, 24)))['ok'])
        with self.assertRaises(ValueError):
            m.wave2_gate(0, {0: 1}, list(range(23)))


class Rule(unittest.TestCase):
    def per(self, s, r):
        return {str(p): {m.SAFE: s, m.REF: r} for p in m.PARENTS}

    def test_supported(self):
        pairs = [(5, 8)] * 96
        r = m.final_rule(pairs, {m.SAFE: 90, m.REF: 89}, True, True, self.per(30, 30))
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['ratio'], Fraction(5, 8))

    def test_bars(self):
        pairs = [(93, 100)] + [(0, 0)] * 95
        self.assertTrue(m.final_rule(pairs, {m.SAFE: 89, m.REF: 89}, True, True, self.per(30, 30))['conditions']['ratio'])
        pairs = [(94, 100)] + [(0, 0)] * 95
        self.assertEqual(m.final_rule(pairs, {m.SAFE: 89, m.REF: 89}, True, True, self.per(30, 30))['verdict'], 'INDETERMINATE')
        pairs = [(5, 8)] * 96
        self.assertEqual(m.final_rule(pairs, {m.SAFE: 88, m.REF: 89}, True, True, self.per(30, 30))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(pairs, {m.SAFE: 86, m.REF: 89}, True, True, self.per(30, 30))['verdict'], 'FALSIFIED')
        self.assertEqual(m.final_rule(pairs, {m.SAFE: 90, m.REF: 89}, False, True, self.per(30, 30))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(pairs, {m.SAFE: 90, m.REF: 89}, True, False, self.per(30, 30))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule([(8, 8)] * 96, {m.SAFE: 95, m.REF: 89}, True, True, self.per(30, 30))['verdict'], 'FALSIFIED')

    def test_guard(self):
        pairs = [(5, 8)] * 96
        per = {'48500': {m.SAFE: 27, m.REF: 30}, '48600': {m.SAFE: 32, m.REF: 30}, '48700': {m.SAFE: 31, m.REF: 29}}
        r = m.final_rule(pairs, {m.SAFE: 90, m.REF: 89}, True, True, per)
        self.assertEqual((r['guard_ok'], r['verdict']), (False, 'INDETERMINATE'))
        per['48500'][m.SAFE] = 28
        self.assertEqual(m.final_rule(pairs, {m.SAFE: 91, m.REF: 89}, True, True, per)['verdict'], 'SUPPORTED')

    def test_bootstrap(self):
        up, lo = m.bootstrap_upper([(5, 8)] * 96, n=200)
        self.assertEqual((up, lo), (Fraction(5, 8), Fraction(5, 8)))
        pairs = [(0, 10), (20, 10)] * 48                                      # ratio 1 with a wide spread
        up, lo = m.bootstrap_upper(pairs, n=500)
        self.assertGreater(up, 1)
        self.assertLess(lo, 1)
        self.assertEqual(m.bootstrap_upper(pairs, n=500), m.bootstrap_upper(pairs, n=500))
        r = m.final_rule(pairs, {m.SAFE: 89, m.REF: 89}, True, True, self.per(30, 30))
        self.assertEqual(r['verdict'], 'FALSIFIED')                           # ratio exactly 1

    def test_deaths(self):
        g = {'stages': [{'start': {'deaths': 0}, 'end': {'deaths': 2}}, {'start': {'deaths': 2}, 'end': {'deaths': 5}}]}
        self.assertEqual(m.deaths(g), 5)


if __name__ == '__main__':
    unittest.main()
