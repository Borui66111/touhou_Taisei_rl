"""Pure tests for M189 (m189_hyb_stack.py and its raw recount); no simulator, no game, no torch. Run in its own process (it rebinds M186's / M185's modules)."""
import argparse
import contextlib
import io
import json
import pathlib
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
import m189_hyb_stack as s  # noqa: E402

RECOUNT = s.OUT_DIR / 'recount' / 'raw_recount.py'
PRE = {'kind': 'experiment_plan', 'intervention': 'M189 preregistration ...', 'event_id': 'T-1'}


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
    st, df = s.SD[g][:2]
    return argparse.Namespace(**{'cand': c, 'stage': st, 'difficulty': df, 'seed': seed, 'arm': s.BOMB, 'dev': False, 'identity': False, 'check': False, **kw})


class Design(unittest.TestCase):
    def test_names_and_wiring(self):
        self.assertEqual((s.m186.TASK_ID, s.m173.TASK_ID, s.m85.TASK_ID), ('M189', 'M189', 'M189'))
        self.assertIs(s.m173.seed_allowed, s.seed_allowed)
        self.assertIs(s.m173.check_side_records, s.check_side_records)
        self.assertIs(s.m85.model_path, s.model_path)
        self.assertIs(s.m85.roles, s.roles)
        self.assertEqual(s.m173.SWEPT, ('hyb', 'idm'))
        self.assertEqual(s.ROLES, {'hyb': ('move', 'base'), 'idm': ('move', 'move')})
        self.assertEqual((s.MOVE, s.SAFE), ('move', 'safe'))
        self.assertEqual(s.M186_MOVE_PREFIX, 'm186_move_move_of_')
        self.assertEqual(s.M186_FINAL_JOB, 'm186-final-20261222')
        self.assertEqual(s.M186_OUT.name, 'm186_move_stack_20261222')
        for w in ('hyb', 'idm'):
            for p in s.PARENTS:
                self.assertEqual(s.who_of_arm(s.cand(p, w)), w)
                self.assertEqual(s.roles(s.cand(p, w)), {'movement': 'move', 'skill': s.ROLES[w][1], 'lineage': p})
        with self.assertRaises(ValueError):
            s.who_of_arm('m186_move_move_of_48500')
        self.assertEqual(s.FINAL_SEEDS, {'s6h': list(range(182856, 182880)), 's6l': list(range(182880, 182904)), 's5l': list(range(182904, 182912)),
                                         's5h': list(range(182912, 182920))})
        self.assertEqual((s.PIPE_ROW, s.PIPE_SEED, s.CHECKS_LIMIT, s.BUDGET, s.TOTAL_HARD_STOP), ('s6h', 187730, 150_000, 6_500_000, 8_000_000))

    def test_networks(self):
        for p in s.PARENTS:
            h, l_ = s.model_path(s.cand(p, 'hyb')), s.skill_model_path(s.cand(p, 'hyb'))
            self.assertEqual(h, s.m82.model_path(s.m82.cand(p, 'move')))
            self.assertEqual(l_, s.m82.model_path(s.m82.cand(p, 'base')))
            self.assertEqual(s.skill_model_path(s.cand(p, 'idm')), h)
            self.assertNotEqual(s.committed_model_sha(s.cand(p, 'hyb')), s.skill_model_sha(s.cand(p, 'hyb')))
            self.assertEqual(s.committed_model_sha(s.cand(p, 'hyb')), s.m186.m82.committed_model_sha(s.m82.cand(p, 'move')))

    def test_seed_gate(self):
        c = s.cand(48500, 'hyb')
        self.assertFalse(s.seed_allowed(ns(c, 's6h', 182856), events=[]))
        self.assertTrue(s.seed_allowed(ns(c, 's6h', 182856), events=[PRE]))
        self.assertTrue(s.seed_allowed(ns(s.cand(48700, 'hyb'), 's5h', 182919), events=[PRE]))
        for g, bad in (('s6h', 182880), ('s6h', 182855), ('s5l', 182912), ('s6h', 43000), ('s6h', 187730), ('s6h', 182496)):
            self.assertFalse(s.seed_allowed(ns(c, g, bad), events=[PRE]))
        self.assertFalse(s.seed_allowed(ns(s.cand(48500, 'idm'), 's6h', 182856), events=[PRE]))
        self.assertFalse(s.seed_allowed(ns(c, 's6h', 182856, dev=True), events=[PRE]))
        self.assertTrue(s.seed_allowed(ns(s.cand(48600, 'hyb'), 's6h', 187730, check=True), events=[]))
        self.assertFalse(s.seed_allowed(ns(s.cand(48500, 'hyb'), 's6h', 187730, check=True), events=[]))
        g0, p0, s0, _ = s.identity_ref()
        self.assertEqual(p0, 48600)
        self.assertTrue(s.seed_allowed(ns(s.cand(p0, 'idm'), g0, s0, identity=True), events=[]))
        self.assertFalse(s.seed_allowed(ns(s.cand(p0, 'hyb'), g0, s0, identity=True), events=[]))

    def test_specs_and_shards(self):
        sp = s.all_specs()
        self.assertEqual(len(sp), 192)
        self.assertEqual(len({(x[0], x[1], x[4]) for x in sp}), 192)
        self.assertEqual({s.who_of_arm(x[1]) for x in sp}, {'hyb'})
        got = [x for i in range(24) for x in s.shard_specs(i)]
        self.assertEqual(sorted(got), sorted(sp))
        for i in range(24):
            sh = s.shard_specs(i)
            self.assertEqual({g: sum(1 for x in sh if x[0] == g) for g in s.ROWS}, {'s6h': 3, 's6l': 3, 's5l': 1, 's5h': 1})
            self.assertEqual(s.shard_worst(i), 6 * 40015 + 2 * 30015)
        r = s.final_stops(150_000)
        self.assertTrue(r['ok'])
        self.assertEqual(set(r['stops'].values()), {300_120})
        self.assertLessEqual(r['total_if_all_stop'], 8_000_000)
        self.assertEqual(set(s.final_stops(2_000_000)['stops'].values()), {(8_000_000 - 2_000_000 - s.REPLAYS) // 24})
        self.assertFalse(s.final_stops(8_000_000)['ok'])


def V(hyb, move, rows):
    return {g: {'hyb': hyb[g], 'move': move[g], 'safe': move[g]} for g in rows}


class Rules(unittest.TestCase):
    def world(self, dp=(6, 4), dg=(0, 0), r=Fraction(1), lin=(2, 3, 5)):
        n = {'s6h': 72, 's6l': 72, 's5l': 24, 's5h': 24}
        base = {g: 30 for g in s.ROWS}
        d = {'s6h': dp[0], 's6l': dp[1], 's5l': dg[0], 's5h': dg[1]}
        c = {g: {'hyb': base[g] + d[g], 'move': base[g], 'safe': base[g]} for g in s.ROWS}
        v = {g: {'hyb': [int(30000 * r)] * n[g], 'move': [30000] * n[g], 'safe': [30000] * n[g]} for g in s.ROWS}
        per = {g: {'hyb': {'48500': 0, '48600': 0, '48700': 0}, 'move': {'48500': 0, '48600': 0, '48700': 0}} for g in s.ROWS}
        for p, x in zip(('48500', '48600', '48700'), lin):
            per['s6h']['hyb'][p] = x
        return v, c, per

    def test_final_rule(self):
        v, c, per = self.world(r=Fraction(102, 100))
        self.assertEqual(s.final_rule(v, c, per, True, True)['verdict'], 'SUPPORTED')              # D +10, R 1.02: bars inclusive
        v, c, per = self.world(dp=(5, 4), r=Fraction(102, 100))
        self.assertEqual(s.final_rule(v, c, per, True, True)['verdict'], 'INDETERMINATE')
        v, c, per = self.world(r=Fraction(101, 100))
        self.assertEqual(s.final_rule(v, c, per, True, True)['verdict'], 'INDETERMINATE')
        v, c, per = self.world(dg=(-2, -2), r=Fraction(11, 10))
        self.assertEqual(s.final_rule(v, c, per, True, True)['verdict'], 'INDETERMINATE')
        v, c, per = self.world(dg=(-2, -1), r=Fraction(11, 10))
        self.assertEqual(s.final_rule(v, c, per, True, True)['verdict'], 'SUPPORTED')
        v, c, per = self.world(r=Fraction(11, 10), lin=(14, 0, -4))
        self.assertEqual(s.final_rule(v, c, per, True, True)['verdict'], 'INDETERMINATE')
        v, c, per = self.world(r=Fraction(11, 10))
        self.assertEqual(s.final_rule(v, c, per, False, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(s.final_rule(v, c, per, True, False)['verdict'], 'INDETERMINATE')
        v, c, per = self.world(dp=(0, 0), r=Fraction(11, 10))
        self.assertEqual(s.final_rule(v, c, per, True, True)['verdict'], 'FALSIFIED')
        v, c, per = self.world(r=Fraction(99, 100))
        self.assertEqual(s.final_rule(v, c, per, True, True)['verdict'], 'FALSIFIED')

    def test_check_side_records(self):
        c = s.cand(48600, 'hyb')
        h, k = s.committed_model_sha(c), s.skill_model_sha(c)
        good = {'prefix': '/nonexistent', 'ep': {'decisions': 9, 'model_sha256': h, 'cand': c}, 'swept': {'calls': 10, 'independent_mismatches': 0},
                'skip': {'skip': True, 'model_sha256': h}, 'm186': {'input_dim': s.m175.N_WIDE, 'add_in': True, 'model_sha256': h},
                'm185': {'cand': c, 'movement': 'move', 'skill': 'base', 'movement_model_sha256': h, 'skill_model_sha256': k, 'hybrid_loads': 1, 'other_loads': []}}
        self.assertEqual(s.check_side_records(json.loads(json.dumps(good)), 'hyb'), [])
        for path, val in ((('m185', 'skill'), 'move'), (('m185', 'skill_model_sha256'), h), (('m185', 'hybrid_loads'), 0), (('m185', 'other_loads'), ['x']),
                          (('m186', 'input_dim'), 612), (('skip', 'skip'), False), (('swept', 'calls'), 9)):
            x = json.loads(json.dumps(good))
            x[path[0]][path[1]] = val
            self.assertTrue(s.check_side_records(x, 'hyb'), path)
        x = json.loads(json.dumps(good))
        x['m185'] = None
        self.assertEqual(s.check_side_records(x, 'hyb'), ['hybrid record'])
        self.assertTrue(s.check_side_records(json.loads(json.dumps(good)), 'idm'))                     # idm's skill network is MOVE

    def test_m186_reference(self):
        r = s.m186_reference()
        self.assertEqual({g: (r[g]['move']['clears'], r[g]['safe']['clears']) for g in s.ROWS}, {'s6h': (62, 47), 's6l': (46, 33), 's5l': (24, 24), 's5h': (24, 23)})
        self.assertEqual(sum(r['s6h']['move']['per_lineage'].values()), 62)
        self.assertEqual(len(r['s6l']['safe']['values']), 72)


class Recount(unittest.TestCase):
    def test_recount_on_m186s_own_games(self):
        """HYB := copies of M186's MOVE games: D 0 (FALSIFIED) against MOVE, and against SAFE M186's own D +28 / guard +1."""
        with tempfile.TemporaryDirectory() as tmp:
            for g, ss in s.FINAL_SEEDS.items():
                for p in s.PARENTS:
                    d = pathlib.Path(tmp) / 'final' / g / f'm189_hyb_hybm_of_{p}' / 'bomb'
                    d.mkdir(parents=True)
                    for x in ss:
                        e = json.loads((s.M186_OUT / 'final' / g / f'm186_move_move_of_{p}' / 'bomb' / f'{x}.json').read_text())
                        e.update(task='M189', cand=f'm189_hyb_hybm_of_{p}')
                        (d / f'{x}.json').write_text(json.dumps(e))
            r = recount('--evidence', tmp)
            self.assertEqual((r['D'], r['R'], r['verdict']), (0, 1.0, 'FALSIFIED'))
            self.assertEqual((r['report_v_safe']['D'], r['report_v_safe']['guard']['D']), (28, 1))
            self.assertEqual(r['report_v_safe']['D_by_lineage'], {'48500': 3, '48600': 3, '48700': 22})
            self.assertEqual(r['clears'], {'hyb': 156, 'move': 156, 'safe': 127})


if __name__ == '__main__':
    unittest.main()
