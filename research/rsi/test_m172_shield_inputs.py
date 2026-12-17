"""Pure tests for M172's drivers (m172_shield_inputs.py, m172_shield_eval.py); no simulator."""
import ast
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m172_shield_inputs as si  # noqa: E402
import m172_shield_eval as d  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M172 preregistration (lane A)', 'status': 'running', 'parent_ids': []}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'intervention': 'M172 CP1 (lane A)', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP1', 'cp1_unambiguous': True}, 'parent_ids': ['T-1']}


class Inputs(unittest.TestCase):
    def test_encoding_round_trip(self):
        f = np.array([[0, 1, 7, 30, 59, 60] + [0] * 12])
        self.assertEqual(si.decoded_frames(si.encoded(f)).tolist(), [[0, 1, 7, 30, 59, 0] + [0] * 12])
        self.assertEqual(si.encoded(f).dtype, np.float32)

    def test_announced(self):
        steps = [{'ep': 1, 'alive': True, 'move': 3}] * 10 + [{'ep': 2, 'alive': True, 'move': 3}] * 10
        old, new = np.zeros((20, 18), int), np.zeros((20, 18), int)
        old[5, 3], new[5, 3], new[6, 3] = 8, 7, 1
        hits = [{'step': 9, 'killer': 'laser'}, {'step': 10, 'killer': 'body'}, {'step': 12, 'killer': 'body'}, {'step': 9, 'killer': 'projectile_end'}]
        r = si.announced(hits, steps, old, new)
        self.assertEqual(len(r), 3)                                   # projectiles are not counted
        self.assertEqual((r[0]['counted'], r[0]['old'], r[0]['new']), (True, False, True))      # j = 9 - 4 = 5: old 8 > 7, new 7
        self.assertFalse(r[1]['counted'])                             # j = 6 is in the episode before
        self.assertFalse(r[2]['counted'])                             # j = 8 < 0 of episode 2? no: j = 8 is episode 1
        steps2 = [dict(s, alive=(i != 5)) for i, s in enumerate(steps)]
        self.assertFalse(si.announced(hits[:1], steps2, old, new)[0]['counted'])

    def test_gate_rule(self):
        def per(n, o, nw, c, nr, mr):
            return {str(p): {'hits': {'n': n, 'old': o, 'new': nw}, 'unsafe': {'counting': c, 'new_refit': nr, 'm169_refit': mr}} for p in si.PARENTS}
        self.assertEqual(si.gate_rule(per(100, 20, 35, 1000, 30, 50))['verdict'], 'PASS')
        self.assertEqual(si.gate_rule(per(100, 24, 35, 1000, 30, 50))['verdict'], 'FALSIFIED')      # 35 < 1.5 x 24
        self.assertEqual(si.gate_rule(per(100, 20, 34, 1000, 30, 50))['verdict'], 'FALSIFIED')      # 34 % < 35 %
        self.assertEqual(si.gate_rule(per(100, 20, 35, 1000, 31, 50))['verdict'], 'FALSIFIED')      # 0.62 > 0.6
        self.assertEqual(si.gate_rule(per(100, 0, 35, 1000, 30, 50))['verdict'], 'PASS')
        self.assertEqual(si.gate_rule(per(0, 0, 0, 1000, 30, 50))['verdict'], 'FALSIFIED')
        with self.assertRaises(ValueError):
            si.gate_rule({'48600': per(1, 1, 1, 1, 1, 1)['48600']})

    def test_unsafe_counts(self):
        S = np.array([[True, False], [False, True], [True, True]])
        self.assertEqual(si.unsafe_counts(S, np.array([True, True, False]), np.array([1, 1, 0])), 1)

    def test_final_reads_snapshots_only(self):
        tree = ast.parse((HERE / 'm172_shield_inputs.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Final')
        names = {x.id for x in ast.walk(cls) if isinstance(x, ast.Name)} | {x.attr for x in ast.walk(cls) if isinstance(x, ast.Attribute)}
        self.assertFalse(names & {'env', 'prev', 'step', 'reset', 'ffi'})
        self.assertIs(si.FC_FIRST.__module__, 'tti_fork_comb')
        self.assertEqual((si.FS_FIRST.__module__, si.MEMBER), ('tti_fork_swept', 'ltc'))


class Games(unittest.TestCase):
    def vc(self, cp, dd, scale=Fraction(1)):
        v = {g: {d.OLD: [10_000] * 48, d.NEW: [int(10_000 * scale)] * 48} for g in d.ROWS[cp]}
        c = {g: {d.OLD: 20, d.NEW: 20} for g in d.ROWS[cp]}
        c[d.ROWS[cp][0]][d.NEW] += dd
        return v, c

    def test_cp1(self):
        def r(lb, al, dd, gen=True):
            return d.cp1_rule(*self.vc('cp1', dd), ((lb, 1000), (100, 1000)), ((al, 1000), (100, 1000)), gen)['verdict']
        for lb, al, dd, want in ((75, 92, 0, 'PASS'), (76, 92, 0, 'BORDERLINE'), (75, 93, 0, 'BORDERLINE'), (75, 92, -1, 'BORDERLINE'), (50, 100, 10, 'FALSIFIED'), (50, 80, -8, 'FALSIFIED'),
                                (50, 99, -7, 'BORDERLINE')):
            self.assertEqual(r(lb, al, dd), want, (lb, al, dd))
        self.assertEqual(r(10, 10, 10, False), 'INTEGRITY_STOP')

    def test_cp2(self):
        for dd, s, want in ((16, '1.04', 'SUPPORTED'), (15, '1.04', 'INDETERMINATE'), (16, '1.0399', 'INDETERMINATE'), (2, '1.2', 'FALSIFIED'), (30, '0.9999', 'FALSIFIED')):
            self.assertEqual(d.cp2_rule(*self.vc('cp2', dd, Fraction(s)), True, True)['verdict'], want, (dd, s))
        self.assertEqual(d.cp2_rule(*self.vc('cp2', 30, Fraction(2)), False, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(d.cp2_rule(*self.vc('cp2', 30, Fraction(2)), True, False)['verdict'], 'INDETERMINATE')

    def test_design(self):
        self.assertEqual([(g, x[0], x[-1]) for g, x in d.SEEDS['cp2'].items()],
                         [('s3h', 175812, 175827), ('s4h', 175828, 175843), ('s5e', 175844, 175859), ('s5n', 175860, 175875), ('s6e', 175876, 175891)])
        self.assertEqual({g: x[0] for g, x in d.SEEDS['cp1'].items()}, {'s5e': 175732, 's5n': 175748, 's6e': 175796, 's4h': 175716})
        for cp, n in (('cp1', 192), ('cp2', 480)):
            s = d.run_specs(cp)
            self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s})), (n, n))
            self.assertEqual(sorted(x for i in range(d.SHARDS[cp]) for x in d.fec.shard_of(s, i, d.SHARDS[cp])), sorted(s))
            self.assertLessEqual(d.shard_stops(cp, 4_000_000)['total_if_all_stop'], d.TOTAL_HARD_STOP)
        self.assertEqual({d.CAPS[g] for g in ('s3h', 's4h')} | {d.CAPS['s6e']}, {20_000, 40_000})

    def test_seed_gate(self):
        n, o = d.cand(48500, d.NEW), d.cand(48500, d.OLD)
        ok = lambda c, g, x, *e: d.seed_allowed(c, g, x, 'run', list(e))                               # noqa: E731
        if not d.gate_passed():
            self.assertFalse(ok(n, 's5e', 175732, PRE, CP1))
            return
        self.assertTrue(ok(n, 's5e', 175732, PRE) and ok(n, 's6e', 175811, PRE))
        self.assertFalse(ok(o, 's5e', 175732, PRE) or ok(n, 's3h', 175700, PRE) or ok(n, 's3h', 175812, PRE))
        self.assertTrue(ok(n, 's3h', 175812, PRE, CP1) and ok(o, 's6e', 175891, PRE, CP1))
        for x in (42152, 43000, 43099, 175453):
            for g in d.SD:
                self.assertFalse(ok(n, g, x, PRE, CP1) or ok(o, g, x, PRE, CP1))

    def test_wiring(self):
        self.assertEqual((d.ev.TASK_ID, d.ev63.TASK_ID), ('M172', 'M172'))
        self.assertIs(d.ev.seed_allowed, d.seed_allowed)
        self.assertIs(d.ev.install_window_recorder, d.e69.install_recorders)
        for p in d.PARENTS:
            self.assertEqual(d.committed_model_sha(d.cand(p, d.OLD)), d.m171.REFIT_SHA[p])


if __name__ == '__main__':
    unittest.main()
