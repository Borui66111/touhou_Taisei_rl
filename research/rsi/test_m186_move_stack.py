"""Pure tests for M186 (m186_move_stack.py and its raw recount); no simulator, no game, no torch."""
import argparse
import contextlib
import io
import json
import pathlib
import random
import runpy
import sys
import tempfile
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy missing")
import m186_move_stack as m  # noqa: E402

RECOUNT = m.OUT_DIR / 'recount' / 'raw_recount.py'
PRE = {'kind': 'experiment_plan', 'intervention': 'M186 preregistration ...', 'event_id': 'T-1'}
GATE_OK = {'kind': 'measurement', 'intervention': 'M186 gate ...', 'status': 'succeeded', 'metrics': {'verdict': 'PASS'}}
GATE_MISS = {'kind': 'measurement', 'intervention': 'M186 gate ...', 'status': 'failed', 'metrics': {'verdict': 'MISS'}}


def recount(*argv):
    keep, buf = sys.argv, io.StringIO()
    sys.argv = [str(RECOUNT), *map(str, argv)]
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(str(RECOUNT), run_name='__main__')
    finally:
        sys.argv = keep
    return json.loads(buf.getvalue())


def ns(c, g, seed, **kw):
    st, d, _ = m.SD[g]
    return argparse.Namespace(cand=c, stage=st, difficulty=d, seed=seed, arm=m.BOMB, dev=False, identity=kw.get('identity', False), check=kw.get('check', False))


class Design(unittest.TestCase):
    def test_seeds(self):
        g = [s for x in m.GATE_SEEDS.values() for s in x]
        f = [s for x in m.FINAL_SEEDS.values() for s in x]
        self.assertEqual((len(g), len(f)), (32, 64))
        self.assertEqual((min(g), max(g), min(f), max(f)), (182496, 182527, 182856, 182919))
        self.assertFalse(set(g) & set(f))
        self.assertEqual(m.GATE_SEEDS['s6h'], list(range(182496, 182512)))
        self.assertEqual([len(m.FINAL_SEEDS[r]) for r in m.ROWS], [24, 24, 8, 8])
        self.assertEqual({r: m.SD[r][2] for r in m.ROWS}, {'s6h': 40000, 's6l': 40000, 's5l': 30000, 's5h': 30000})

    def test_specs_and_shards(self):
        ga, fi = m.all_specs('gate'), m.all_specs('final')
        self.assertEqual((len(ga), len(fi)), (96, 384))
        self.assertTrue(all(m.who_of_arm(s[1]) == m.MOVE for s in ga))
        self.assertEqual(sum(m.who_of_arm(s[1]) == m.SAFE for s in fi), 192)
        for ph, n in (('gate', m.GATE_SHARDS), ('final', m.FINAL_SHARDS)):
            got = [s for i in range(n) for s in m.shard_specs(ph, i)]
            self.assertEqual(sorted(got), sorted(m.all_specs(ph)))
        self.assertEqual({len(m.shard_specs('gate', i)) for i in range(8)}, {12})
        self.assertEqual({len(m.shard_specs('final', i)) for i in range(24)}, {16})
        st = m.final_stops(3_000_000)
        self.assertTrue(st['ok'])
        self.assertLessEqual(st['total_if_all_stop'], m.TOTAL_HARD_STOP)

    def test_names(self):
        for w in m.WHO:
            for p in m.PARENTS:
                self.assertEqual(m.who_of_arm(m.cand(p, w)), w)
        with self.assertRaises(ValueError):
            m.who_of_arm('m173_safe_safe215_of_48500')
        self.assertEqual(m.M173_SAFE_PREFIX, 'm173_safe_safe215_of_')
        self.assertEqual(m.m173.TASK_ID, 'M186')

    def test_seed_gate(self):
        mv, sf = m.cand(48500, m.MOVE), m.cand(48500, m.SAFE)
        self.assertFalse(m.seed_allowed(ns(mv, 's6h', 182496), events=[]))
        self.assertTrue(m.seed_allowed(ns(mv, 's6h', 182496), events=[PRE]))
        self.assertFalse(m.seed_allowed(ns(sf, 's6h', 182496), events=[PRE, GATE_OK]))
        self.assertFalse(m.seed_allowed(ns(mv, 's6h', 182856), events=[PRE]))
        self.assertTrue(m.seed_allowed(ns(mv, 's6h', 182856), events=[PRE, GATE_OK]))
        self.assertTrue(m.seed_allowed(ns(sf, 's5l', 182904), events=[PRE, GATE_OK]))
        self.assertFalse(m.seed_allowed(ns(sf, 's5l', 182904), events=[PRE, GATE_MISS, GATE_OK]))
        self.assertFalse(m.seed_allowed(ns(mv, 's6h', 43000), events=[PRE, GATE_OK]))
        self.assertFalse(m.seed_allowed(ns(mv, 's6l', 182856), events=[PRE, GATE_OK]))
        self.assertTrue(m.seed_allowed(ns(m.cand(48600, m.MOVE), 's6h', 187710, check=True)))
        self.assertFalse(m.seed_allowed(ns(m.cand(48600, m.SAFE), 's6h', 187710, check=True)))


class Rules(unittest.TestCase):
    def vc(self, mv, sf, rows):
        v = {g: {m.MOVE: [mv[g][1]] * 4, m.SAFE: [sf[g][1]] * 4} for g in rows}
        c = {g: {m.MOVE: mv[g][0], m.SAFE: sf[g][0]} for g in rows}
        return v, c

    def test_gate(self):
        v, c = self.vc({'s6h': (38, 100), 's6l': (22, 100)}, {'s6h': (35, 100), 's6l': (20, 100)}, m.PRIMARY)
        r = m.gate_rule(v, c, True, True)
        self.assertEqual((r['D'], r['R'], r['verdict']), (5, Fraction(1), 'PASS'))
        v, c = self.vc({'s6h': (38, 100), 's6l': (21, 100)}, {'s6h': (35, 100), 's6l': (20, 100)}, m.PRIMARY)
        self.assertEqual(m.gate_rule(v, c, True, True)['verdict'], 'MISS')
        v, c = self.vc({'s6h': (40, 99), 's6l': (25, 100)}, {'s6h': (35, 100), 's6l': (20, 100)}, m.PRIMARY)
        self.assertEqual(m.gate_rule(v, c, True, True)['verdict'], 'MISS')
        v, c = self.vc({'s6h': (40, 100), 's6l': (25, 100)}, {'s6h': (35, 100), 's6l': (20, 100)}, m.PRIMARY)
        self.assertEqual(m.gate_rule(v, c, False, True)['verdict'], 'MISS')

    def test_final(self):
        per = {g: {m.MOVE: {'48500': 10, '48600': 10, '48700': 10}, m.SAFE: {'48500': 6, '48600': 6, '48700': 6}} for g in m.PRIMARY}
        v, c = self.vc({'s6h': (30, 104), 's6l': (30, 104), 's5l': (20, 100), 's5h': (20, 100)}, {'s6h': (18, 100), 's6l': (18, 100), 's5l': (21, 100), 's5h': (22, 100)},
                       m.ROWS)
        r = m.final_rule(v, c, per, True, True)
        self.assertEqual((r['D'], r['guard']['D'], r['verdict']), (24, -3, 'SUPPORTED'))
        self.assertEqual(m.final_rule(v, c, per, True, False)['verdict'], 'INDETERMINATE')
        bad = {g: {m.MOVE: {'48500': 2, '48600': 14, '48700': 14}, m.SAFE: {'48500': 6, '48600': 6, '48700': 6}} for g in m.PRIMARY}
        self.assertEqual(m.final_rule(v, c, bad, True, True)['verdict'], 'INDETERMINATE')
        v, c = self.vc({'s6h': (20, 104), 's6l': (20, 104), 's5l': (20, 100), 's5h': (20, 100)}, {'s6h': (20, 100), 's6l': (20, 100), 's5l': (20, 100), 's5h': (20, 100)},
                       m.ROWS)
        self.assertEqual(m.final_rule(v, c, per, True, True)['verdict'], 'FALSIFIED')
        v, c = self.vc({'s6h': (26, 101), 's6l': (26, 101), 's5l': (20, 100), 's5h': (20, 100)}, {'s6h': (20, 100), 's6l': (20, 100), 's5l': (20, 100), 's5h': (20, 100)},
                       m.ROWS)
        self.assertEqual(m.final_rule(v, c, per, True, True)['verdict'], 'INDETERMINATE')

    def test_gate_event(self):
        self.assertTrue(m.gate_passed([PRE, GATE_OK]))
        self.assertFalse(m.gate_passed([PRE, GATE_MISS, GATE_OK]))
        self.assertFalse(m.gate_passed([PRE]))

    def test_side_records(self):
        x = {'prefix': '/nonexistent/x', 'ep': {'decisions': 10, 'model_sha256': 'h'}, 'swept': {'calls': 11, 'independent_mismatches': 0},
             'skip': {'skip': True, 'model_sha256': 'h'}, 'm186': {'input_dim': 630, 'add_in': True, 'model_sha256': 'h'}}
        self.assertEqual(m.check_side_records(x, m.MOVE), [])
        self.assertEqual(m.check_side_records(x, m.SAFE), ['MOVE input record'])
        self.assertEqual(m.check_side_records(dict(x, m186=None), m.SAFE), [])
        self.assertEqual(m.check_side_records(dict(x, m186=dict(x['m186'], input_dim=612)), m.MOVE), ['MOVE input record'])
        self.assertEqual(m.check_side_records(dict(x, skip={'skip': False, 'model_sha256': 'h'}), m.MOVE), ['skip record'])
        self.assertEqual(m.check_side_records(dict(x, swept={'calls': 10, 'independent_mismatches': 0}), m.MOVE), ['swept inputs did not answer every decision'])


class Recount(unittest.TestCase):
    def test_raw_recount_on_synthetic_records(self):
        rng = random.Random(186)
        with tempfile.TemporaryDirectory() as tmp:
            ev, m173d = pathlib.Path(tmp) / 'ev', pathlib.Path(tmp) / 'm173'
            truth = {}
            for ph, seeds in (('gate', m.GATE_SEEDS), ('final', m.FINAL_SEEDS)):
                for g, ss in seeds.items():
                    for p in m.PARENTS:
                        for s in ss:
                            for w in ((m.MOVE, 'm173') if ph == 'gate' else m.WHO):
                                cl = rng.random() < (0.6 if w == m.MOVE else 0.45)
                                val = m.SD[g][2] if cl else rng.randrange(5000, m.SD[g][2])
                                pre, task, root = ({'m173': ('m173_safe_safe215_of_', 'M173', m173d)}.get(w) or (m.PREFIX[w], 'M186', ev / ph))
                                f = root / g / f'{pre}{p}' / 'bomb' / f'{s}.json'
                                f.parent.mkdir(parents=True, exist_ok=True)
                                f.write_text(json.dumps({'seed': s, 'cand': f'{pre}{p}', 'task': task, 'cap': m.SD[g][2], 'value20': val, 'report': {'cleared': cl}}))
                                truth[(ph, g, w, p, s)] = (cl, val)
            r = recount('gate', '--evidence', ev, '--m173', m173d)
            v = {g: {m.MOVE: [truth[('gate', g, m.MOVE, p, s)][1] for p in m.PARENTS for s in m.GATE_SEEDS[g]],
                     m.SAFE: [truth[('gate', g, 'm173', p, s)][1] for p in m.PARENTS for s in m.GATE_SEEDS[g]]} for g in m.PRIMARY}
            c = {g: {m.MOVE: sum(truth[('gate', g, m.MOVE, p, s)][0] for p in m.PARENTS for s in m.GATE_SEEDS[g]),
                     m.SAFE: sum(truth[('gate', g, 'm173', p, s)][0] for p in m.PARENTS for s in m.GATE_SEEDS[g])} for g in m.PRIMARY}
            q = m.gate_rule(v, c, True, True)
            self.assertEqual((r['D'], r['R_exact'], r['verdict']), (q['D'], str(q['R']), q['verdict']))
            r = recount('final', '--evidence', ev)
            v = {g: {w: [truth[('final', g, w, p, s)][1] for p in m.PARENTS for s in m.FINAL_SEEDS[g]] for w in m.WHO} for g in m.ROWS}
            c = {g: {w: sum(truth[('final', g, w, p, s)][0] for p in m.PARENTS for s in m.FINAL_SEEDS[g]) for w in m.WHO} for g in m.ROWS}
            per = {g: {w: {str(p): sum(truth[('final', g, w, p, s)][0] for s in m.FINAL_SEEDS[g]) for p in m.PARENTS} for w in m.WHO} for g in m.PRIMARY}
            q = m.final_rule(v, c, per, True, True)
            self.assertEqual((r['D'], r['R_exact'], r['guard']['D'], r['D_by_lineage']), (q['D'], str(q['R']), q['guard']['D'], q['D_by_lineage']))
            self.assertEqual(r['verdict'].split()[0], q['verdict'])

    def test_m173_reference_matches_its_raw_games(self):
        ref = m.m173_safe_reference()
        g = runpy.run_path(str(RECOUNT))
        for row, ss in g['GATE'].items():
            x = [g['one'](m.M173_OUT / 'cp1', 'm173_safe_safe215_of_', row, p, s, 'M173') for p in g['P'] for s in ss]
            self.assertEqual(sum(a for a, _ in x), ref[row]['clears'])
            self.assertEqual(sum(b for _, b in x), sum(ref[row]['values']))
        self.assertEqual(ref['s6h']['clears'] + ref['s6l']['clears'], 55)


if __name__ == '__main__':
    unittest.main()
