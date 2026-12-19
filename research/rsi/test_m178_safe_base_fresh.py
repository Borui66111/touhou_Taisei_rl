"""Tests for M178 (m178_safe_base_fresh.py): the names put over M176's (and through it M167's / M161's) module, candidates and models of both arms, seed gates,
shards (arms interleaved, every pair complete), stops, the launch gate, the rule (M176's, unchanged) and the report helpers. No native library."""
import argparse
import json
import pathlib
import sys
import tempfile
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m178_safe_base_fresh as m  # noqa: E402

S6, R6 = m.cand(48600, m.SAFE), m.cand(48600, m.REF)
PRE = {'event_id': 'T-2', 'kind': 'experiment_plan', 'intervention': 'M178 preregistration (lane A)'}
PRE176 = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M176 preregistration (lane A)'}


def setUpModule():
    m.rebind()


def ns(stage, diff, seed, cand=S6, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


class Names(unittest.TestCase):
    def test_m161_reads_m178_names(self):
        g = m.g61
        self.assertEqual((g.TASK_ID, g.PREREG_MARK, g.DIFFS, g.OUT_DIR, g.PREFIX), ('M178', 'M178 preregistration', {'h': 3, 'l': 4}, m.OUT_DIR, 'm178_safe215_of_'))
        self.assertEqual((m.e9.TASK_ID, m.m112.PREREG_MARK), ('M178', 'M178 preregistration'))
        self.assertEqual(g.STAGES['s6l'], (6, 4, 40000, [x + 5 for x in range(173192, 173288, 6)]))
        self.assertEqual(g.STAGES['s1h'], (1, 3, 20000, list(range(173096, 173192, 6))))
        self.assertIs(g.play_stage, m.m176.play_stage)
        self.assertIs(g.REBIND['seed_allowed'], m.seed_allowed)
        self.assertEqual(g.switches(3), m.m167.SWITCHES[m.m167.LASER])
        self.assertEqual(g.ME[-1], str(pathlib.Path(m.__file__).resolve()))
        self.assertEqual(m.m176.OUT_DIR, m.OUT_DIR)

    def test_rebind_ref(self):
        m.rebind(m.REF)
        try:
            self.assertEqual(m.g61.ALL_CANDS, [f'm178_ref_short143_of_{p}' for p in m.PARENTS])
            self.assertEqual(m.g61.PREFIX, 'm178_ref_short143_of_')
        finally:
            m.rebind()

    def test_pin(self):
        self.assertEqual(m.fec.sha256(HERE / 'm176_safe_whole_game.py'), m.PIN['m176_safe_whole_game.py'])


class Models(unittest.TestCase):
    def test_who_and_paths(self):
        self.assertEqual((m.m176.who_of(S6), m.m176.who_of(R6)), (m.SAFE, m.REF))
        self.assertEqual(m.m176.model_path(S6), m.m173.safe_path(48600))
        self.assertEqual(m.m176.model_path(R6), m.m150.model_path(m.m150.cand(48600, m.m150.ARM)))
        with self.assertRaises(ValueError):
            m.m176.who_of('m176_game_safe215_of_48600')

    def test_stage_argv_per_arm(self):
        a = argparse.Namespace(library='L', resource_path='R')
        m.rebind(m.REF)
        try:
            v = m.m176.stage_argv(a, 48700, 6, 3, 173101, 'P', None)
            self.assertEqual(v[v.index('--model') + 1], str(m.m150.model_path(m.m150.cand(48700, m.m150.ARM))))
            self.assertEqual(v[v.index('--cand') + 1], 'm178_ref_short143_of_48700')
        finally:
            m.rebind()
        v = m.m176.stage_argv(a, 48700, 6, 3, 173101, 'P', None)
        self.assertEqual(v[v.index('--model') + 1], str(m.m173.safe_path(48700)))


class Seeds(unittest.TestCase):
    def test_counted_after_prereg_only_both_arms(self):
        for c in (S6, R6):
            self.assertTrue(m.seed_allowed(ns(3, 3, 173098, cand=c), [PRE]))
            self.assertTrue(m.seed_allowed(ns(6, 4, 173197, cand=c), [PRE]))
            self.assertFalse(m.seed_allowed(ns(3, 3, 173098, cand=c), []))
            self.assertFalse(m.seed_allowed(ns(3, 3, 173098, cand=c), [PRE176]))
        self.assertFalse(m.seed_allowed(ns(3, 3, 173099), [PRE]))            # not a game's stage-3 seed
        self.assertFalse(m.seed_allowed(ns(1, 3, 173192), [PRE]))            # a Lunatic first seed on Hard
        self.assertFalse(m.seed_allowed(ns(1, 2, 173096), [PRE]))            # Normal is not in this task
        self.assertFalse(m.seed_allowed(ns(1, 3, 175500), [PRE]))            # M176's / M167's seeds
        self.assertFalse(m.seed_allowed(ns(1, 3, 43000), [PRE]))
        self.assertFalse(m.seed_allowed(ns(1, 3, 173096, dev=True), [PRE]))
        self.assertFalse(m.seed_allowed(ns(7, 3, 173102), [PRE]))
        self.assertFalse(m.seed_allowed(ns(1, 3, 173096, cand='m176_game_safe215_of_48600'), [PRE]))

    def test_pipeline_and_identity(self):
        self.assertTrue(m.seed_allowed(ns(2, 3, 175481, cand=R6, check=True), []))
        self.assertFalse(m.seed_allowed(ns(2, 3, 175481, check=True), []))  # the pipeline is REF's
        self.assertFalse(m.seed_allowed(ns(2, 3, 175481, cand=m.cand(48500, m.REF), check=True), []))
        self.assertFalse(m.seed_allowed(ns(1, 4, 175486, cand=R6, check=True), []))
        self.assertFalse(m.seed_allowed(ns(1, 3, 175462, cand=R6, check=True), []))
        self.assertTrue(m.seed_allowed(ns(6, 3, 175595, cand=m.cand(48500, m.REF), identity=True), []))
        self.assertFalse(m.seed_allowed(ns(6, 3, 175595, cand=m.cand(48600, m.REF), identity=True), []))
        self.assertFalse(m.seed_allowed(ns(6, 3, 175595, cand=m.cand(48500, m.SAFE), identity=True), []))
        self.assertFalse(m.seed_allowed(ns(6, 3, 175595, cand=m.cand(48500, m.REF), identity=True, check=True), []))


class Shards(unittest.TestCase):
    def test_partition_and_interleave(self):
        allg = [x for i in range(m.N_SHARDS) for x in m.shard_games(i)]
        self.assertEqual(len(allg), 192)
        self.assertEqual(len(set(allg)), 192)
        want = {(w, d, p, f) for w in (m.SAFE, m.REF) for d in m.DIFFS for f in m.FIRST[d] for p in m.PARENTS}
        self.assertEqual(set(allg), want)
        for i in range(m.N_SHARDS):
            s = m.shard_games(i)
            self.assertEqual(len(s), 4)
            self.assertEqual([x[0] for x in s], [m.SAFE, m.REF, m.SAFE, m.REF])
            self.assertEqual(s[0][1:], s[1][1:])                             # both arms of a pair in the same shard
            self.assertEqual(s[2][1:], s[3][1:])
        self.assertEqual(m.shard_games(0)[:2], [(m.SAFE, 'h', 48500, 173096), (m.REF, 'h', 48500, 173096)])
        self.assertEqual(m.shard_games(1)[0], (m.SAFE, 'h', 48700, 173096))
        self.assertEqual(m.shard_games(1)[2], (m.SAFE, 'l', 48500, 173192))
        with self.assertRaises(ValueError):
            m.shard_games(48)

    def test_lineage_rotation(self):
        ps = m.pair_specs()
        self.assertEqual(len(ps), 96)
        self.assertEqual([p for d, p, x, i in ps if i == 4 and d == 'h'], [48600, 48700, 48500])

    def test_stops(self):
        self.assertEqual(m.GAME_WORST, 150_090)
        self.assertEqual({m.shard_worst(i) for i in range(48)}, {600_360})
        self.assertEqual(m.REPLAY_RESERVE, 300_180)


class Gate(unittest.TestCase):
    def test_launch_gate(self):
        r = m.launch_gate(310_000, {}, 38)
        self.assertTrue(r['ok'])
        self.assertEqual(r['total_if_all_stop'], 310_000 + 38 * 600_360 + 300_180)
        self.assertFalse(m.launch_gate(310_000, {}, 39)['ok'])
        self.assertEqual(m.max_upto(310_000, {}), 38)
        fin = {i: 430_000 for i in range(38)}
        self.assertEqual(m.max_upto(310_000, fin), 48)
        self.assertTrue(m.launch_gate(310_000, fin, 48)['ok'])
        self.assertEqual(m.launch_gate(310_000, fin, 48)['total_if_all_stop'], 310_000 + 38 * 430_000 + 10 * 600_360 + 300_180)
        with self.assertRaises(ValueError):
            m.launch_gate(0, {5: 1}, 5)
        with self.assertRaises(ValueError):
            m.launch_gate(0, {}, 49)

    def test_gate_covers(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertFalse(m.gate_covers(0, t))
            (pathlib.Path(t) / 'gates').mkdir()
            (pathlib.Path(t) / 'gates' / 'upto_38.json').write_text(json.dumps({'task': 'M178', 'ok': True, 'upto': 38}))
            self.assertTrue(m.gate_covers(37, t))
            self.assertFalse(m.gate_covers(38, t))
            (pathlib.Path(t) / 'gates' / 'upto_48.json').write_text(json.dumps({'task': 'M178', 'ok': False, 'upto': 48}))
            self.assertFalse(m.gate_covers(40, t))
            (pathlib.Path(t) / 'gates' / 'upto_44.json').write_text(json.dumps({'task': 'M176', 'ok': True, 'upto': 44}))
            self.assertFalse(m.gate_covers(40, t))


class Rule(unittest.TestCase):
    """The rule is M176's own function (copied criteria = the same code)."""
    def per(self, s, r):
        return {str(p): {m.SAFE: s, m.REF: r} for p in m.PARENTS}

    def test_same_thresholds(self):
        self.assertEqual((m.m176.MAX_RATIO, m.m176.MAX_UPPER, m.m176.MIN_D, m.m176.FALS_RATIO, m.m176.FALS_D, m.m176.GUARD_LOSS),
                         (Fraction(93, 100), Fraction(1), 0, Fraction(1), -3, 2))
        self.assertEqual((m.m176.BOOT_N, m.m176.BOOT_SEED), (10_000, 176))

    def test_verdicts(self):
        f = m.m176.final_rule
        self.assertEqual(f([(5, 8)] * 96, {m.SAFE: 90, m.REF: 89}, True, True, self.per(30, 30))['verdict'], 'SUPPORTED')
        self.assertEqual(f([(5, 8)] * 96, {m.SAFE: 86, m.REF: 89}, True, True, self.per(30, 30))['verdict'], 'FALSIFIED')
        per = {'48500': {m.SAFE: 32, m.REF: 27}, '48600': {m.SAFE: 31, m.REF: 30}, '48700': {m.SAFE: 28, m.REF: 32}}
        self.assertEqual(f([(5, 8)] * 96, {m.SAFE: 91, m.REF: 89}, True, True, per)['verdict'], 'INDETERMINATE')


class Report(unittest.TestCase):
    def test_per_lineage_ratios(self):
        r = m.per_lineage_ratios({'48500': [(1, 2), (1, 2)], '48600': [(3, 3)], '48700': [(0, 0)]})
        self.assertEqual(r, {'48500': 0.5, '48600': 1.0, '48700': None})

    def test_pooled_with_m176(self):
        with tempfile.TemporaryDirectory() as t:
            f = pathlib.Path(t) / 'r.json'
            f.write_text(json.dumps({'pairs': [[1, 2]] * 96}))
            r = m.pooled_with_m176([(3, 4)] * 96, f)
            self.assertEqual((r['pairs'], r['lives_lost']), (192, {m.SAFE: 384, m.REF: 576}))
            self.assertAlmostEqual(r['ratio'], 384 / 576)


if __name__ == '__main__':
    unittest.main()
