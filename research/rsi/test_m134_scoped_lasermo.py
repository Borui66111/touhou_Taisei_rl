"""Tests for research/rsi/m134_scoped_lasermo.py (M134: CP1 / CP2 rules from brief 2026-12-14-e, CP2 launch, the stage
scope, candidates / arms, the rebinding of the pinned M129 / M112 drivers, the CP1 compute hook and the checks' Bomb
rule). Needs the pinned M129 / M121 / M115 / M112 drivers (imports only); no native library, numpy or torch."""
import ast
import inspect
import pathlib
import sys
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m134_scoped_lasermo as m  # noqa: E402

A1, A2 = m.A1, m.A2


def vals(s5, s6, ref=(100, 100), n=4):
    return {'s5e': {A1: [ref[0]] * n, A2: [s5] * n}, 's6e': {A1: [ref[1]] * n, A2: [s6] * n}}


def cl(a1, a2):
    return {A1: a1, A2: a2}


class Rules(unittest.TestCase):
    def test_cp1(self):
        self.assertEqual(m.cp1_rule(vals(108, 100), cl(5, 5), True)['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertTrue(m.cp1_rule(vals(108, 100), cl(5, 6), True)['self_continue'])
        self.assertEqual(m.cp1_rule(vals(108, 100), cl(6, 5), True)['verdict'], 'PASS_STOP')   # fewer ARM clears
        self.assertEqual(m.cp1_rule(vals(107, 100), cl(5, 5), True)['verdict'], 'PASS_STOP')
        self.assertEqual(m.cp1_rule(vals(108, 99), cl(5, 5), True)['verdict'], 'PASS_STOP')
        self.assertEqual(m.cp1_rule(vals(104, 97), cl(5, 5), True)['verdict'], 'PASS_STOP')    # inclusive
        self.assertEqual(m.cp1_rule(vals(103, 100), cl(5, 5), True)['verdict'], 'MISS_STOP')
        self.assertEqual(m.cp1_rule(vals(110, 96), cl(5, 9), True)['verdict'], 'MISS_STOP')
        self.assertEqual(m.cp1_rule(vals(99, 120), cl(0, 9), True)['verdict'], 'FALSIFIED')
        self.assertEqual(m.cp1_rule(vals(100, 120), cl(5, 5), True)['verdict'], 'MISS_STOP')   # 1.00 not < 1.00
        r = m.cp1_rule(vals(110, 100), cl(5, 5), False)
        self.assertTrue(r['integrity_stop'])
        self.assertFalse(r['self_continue'])
        self.assertEqual(m.cp1_rule(vals(108, 100), cl(5, 5), True)['stage_ratios']['s5e'], F(108, 100))

    def test_final(self):
        ok = {'s5e': True, 's6e': True}
        self.assertEqual(m.final_rule(vals(104, 100), 25, True, ok)['verdict'], 'SUPPORTED')
        self.assertEqual(m.final_rule(vals(104, 100), 24, True, ok)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(104, 100), 21, True, ok)['verdict'], 'FALSIFIED')   # < 22 clears
        self.assertEqual(m.final_rule(vals(104, 99), 25, True, ok)['verdict'], 'INDETERMINATE')  # pooled 1.015
        self.assertEqual(m.final_rule(vals(110, 100), 30, False, ok)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(110, 100), 30, True, dict(ok, s5e=False))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(110, 100), 30, True, dict(ok, s6e=False))['verdict'], 'SUPPORTED')
        self.assertEqual(m.final_rule(vals(99, 130), 30, True, ok)['verdict'], 'FALSIFIED')
        self.assertTrue(m.s6_capability(3, True))
        self.assertFalse(m.s6_capability(2, True))
        self.assertFalse(m.s6_capability(3, False))

    def test_launch(self):
        ok, stop, _ = m.cp2_launch(3_000_000, {48500: 300_000, 48600: 320_000, 48700: 310_000})
        self.assertTrue(ok)
        self.assertEqual(stop, (5_400_000 - 3_000_000 - 120_060) // 3)
        ok, _, _ = m.cp2_launch(3_000_000, {48500: 300_000, 48600: 400_000, 48700: 310_000})
        self.assertFalse(ok)                                     # projection 840,000 > stop
        ok, _, _ = m.cp2_launch(5_300_000, {48500: 1, 48600: 1, 48700: 1})
        self.assertFalse(ok)

    def test_budget_lines(self):
        self.assertEqual(m.CP1_JOB_WORST, 960_480)
        self.assertGreaterEqual(m.CP1_JOB_STOP, m.CP1_JOB_WORST)
        self.assertEqual(m.CP2_ARM_JOB_WORST, 960_480)
        self.assertEqual((m.IDENTITY_WORST, m.REPLAY_RESERVE), (60_030, 60_030))
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP, m.CHECKS_LIMIT), (4_500_000, 5_400_000, 250_000))
        self.assertEqual(m.STEP0_DECLARED, 944_166)

    def test_bombs_confirmed(self):
        def src(r, lr, b):
            return {A2: {'bombs_by_source': {'rule': {'confirmed': r}, 'learned': {'confirmed': lr},
                                             'both': {'confirmed': b}}}}
        self.assertEqual(m.bombs_confirmed({'s5e': src(1, 0, 0), 's6e': src(0, 2, 1)}), (2, 3))


class Scope(unittest.TestCase):
    def test_scope_on(self):
        self.assertTrue(m.scope_on(5))
        self.assertTrue(m.scope_on(6))
        self.assertTrue(m.scope_on('6'))
        for s in (1, 2, 3, 4, 7):
            self.assertFalse(m.scope_on(s))

    def test_scope_reads_only_configured_stage(self):
        f = ast.parse(inspect.getsource(m.scope_on)).body[0]
        names = {n.id for n in ast.walk(f) if isinstance(n, ast.Name)}
        self.assertEqual(names - {'int', 'SCOPE_STAGES'}, {'stage'})
        f = ast.parse(inspect.getsource(m.cmd_episode)).body[0]
        calls = [n for n in ast.walk(f) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == 'scope_on']
        self.assertEqual(len(calls), 2)
        for c in calls:                     # every scope decision reads the configured --stage argument only
            self.assertEqual(ast.unparse(c.args[0]), 'a.stage')
        install = [n for n in ast.walk(f) if isinstance(n, ast.If) and 'install_lasermo' in ast.unparse(n)
                   and isinstance(n.test, ast.BoolOp)]
        self.assertEqual(len(install), 1)
        self.assertIn('scope_on(a.stage)', ast.unparse(install[0].test))

    def test_groups_and_seeds(self):
        self.assertEqual(m.GROUPS, ('s5e', 's6e'))
        self.assertEqual(m.STAGES['s5e'][3], list(range(165000, 165008)))
        self.assertEqual(m.STAGES['s6e'][3], list(range(165100, 165108)))
        self.assertEqual(m.STAGES['s3n'][3], [])
        self.assertEqual(m.STAGES['s5e'][:3], (5, 1, 30000))
        self.assertEqual(m.STAGES['s6e'][:3], (6, 1, 30000))
        self.assertEqual(m.IDENTITIES['scope_s3n'][:4], ('m134_lm_of_48600', 3, 2, 146200))
        self.assertIn((164000, 164999), m.USED)
        for g in m.GROUPS:
            for s in m.STAGES[g][3] + [m.PIPE[g]]:
                self.assertTrue(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1])


class Binding(unittest.TestCase):
    def test_candidates(self):
        self.assertEqual(m.cand(48500, A1), 'm134_a1_of_48500')
        self.assertEqual(m.cand(48500, A2), 'm134_lm_of_48500')
        self.assertEqual(m.who_of_arm('m134_lm_of_48700'), A2)
        self.assertEqual(m.who_of_arm('m121_comb_of_48700'), A1)
        self.assertEqual(m.who_of_arm('m134_ald_of_48600'), m.ALD)
        with self.assertRaises(ValueError):
            m.who_of_arm('m129_lm_of_48600')

    def test_rebound(self):
        m.bind()
        self.assertEqual(m.m112.TASK_ID, 'M134')
        self.assertEqual(m.m112.PREREG_MARK, 'M134 preregistration')
        self.assertEqual(m.m112.GROUPS, ('s5e', 's6e'))
        self.assertIs(m.m112.seed_scan, m.seed_scan)
        self.assertEqual(m.m112.ME, m.ME)
        self.assertIs(m.m129.compute, m.compute)
        self.assertIs(m.m129.final_rule, m.final_rule)
        self.assertEqual(m.m129.SELECTION, m.SELECTION)
        self.assertEqual(m.m129.TOTAL_HARD_STOP, 5_400_000)
        self.assertEqual(m.m112.model_path('m134_lm_of_48600'), m.m115.model_path('m111_late_of_48600'))

    def test_compute_hook(self):
        orig = m._ORIG_COMPUTE
        try:
            def fake(out_dir, cp):
                r = {'genuine_clears': {'s5e': cl(4, 6)}, 'all_reported_clears_genuine': True}
                r['rule'] = m.m129.cp1_rule(vals(110, 101), True)
                r['verdict'] = r['rule']['verdict']
                return r
            m._ORIG_COMPUTE = fake
            r = m.compute('x', 'cp1')
            self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')
            self.assertEqual(r['rule']['s5e_genuine_clears'], cl(4, 6))
        finally:
            m._ORIG_COMPUTE = orig


if __name__ == '__main__':
    unittest.main()
