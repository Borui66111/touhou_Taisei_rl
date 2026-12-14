"""Tests for intercept_layer.py (pure, observation-only) and the M133 driver's binding over the pinned M130 driver
(rules with M133's thresholds, guard composition, seeds, vertical-change check). Imports only; no native library."""
import ast
import math
import pathlib
import sys
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import intercept_layer as il  # noqa: E402

INF = float('-inf')


def row(y=400.0, boss=0.0, items=((40.0, -100.0),)):
    x = [0.0] * 612
    x[1] = y / 560.0
    x[8] = boss
    for k, (dx, dy) in enumerate(items):
        x[570 + 5 * k] = dx / 480.0
        x[570 + 5 * k + 1] = dy / 560.0
    return x


LG = [0.0] * 18


class Pure(unittest.TestCase):
    def test_imports_only_math(self):
        tree = ast.parse((HERE / 'intercept_layer.py').read_text())
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module)
        self.assertEqual(mods, {'__future__', 'math'})

    def test_directions_match_ppo_v2(self):
        from native_rl import ppo_v2
        self.assertEqual(tuple(il.DIRECTIONS), tuple(ppo_v2.DIRECTIONS))
        self.assertEqual((il.WIDTH, il.HEIGHT), (ppo_v2.WIDTH, ppo_v2.HEIGHT))

    def test_item_layout_matches_obs_tskill3(self):
        try:
            from native_rl import obs_tskill3 as ot      # imports numpy (absent in the light CI job)
        except ImportError as e:
            self.skipTest(f'obs_tskill3 not importable here: {e}')
        k0 = ot.FIELDS.index('item0_dx')
        self.assertEqual(ot.N_BASE + k0, il.ITEM_OFFSET)
        self.assertEqual(ot.FIELDS[k0 + 1], 'item0_dy')
        self.assertEqual(ot.FIELDS[k0 + il.ITEM_STRIDE], 'item1_dx')
        self.assertEqual(ot.N_ITEMS, il.N_ITEMS)
        self.assertEqual(il.ITEM_OFFSET, 570)

    def test_gate(self):
        items = [(40.0, -100.0)] + [(0.0, 0.0)] * 7
        self.assertEqual(il.select_target(0.0, 400.0, items), 0)
        self.assertIsNone(il.select_target(1.0, 400.0, items))                  # boss active
        self.assertIsNone(il.select_target(0.0, 299.9, items))                  # above the lower band
        self.assertEqual(il.select_target(0.0, 300.0, items), 0)                # y >= 300 inclusive
        self.assertIsNone(il.select_target(0.0, 400.0, [(10.0, -100.0)] + [(0.0, 0.0)] * 7))   # |dx| <= 10
        self.assertIsNone(il.select_target(0.0, 400.0, [(40.0, 100.0)] + [(0.0, 0.0)] * 7))    # below the player
        self.assertIsNone(il.select_target(0.0, 400.0, [(120.0, -100.0)] + [(0.0, 0.0)] * 7))  # |dx| > |dy|
        self.assertEqual(il.select_target(0.0, 400.0, [(100.0, -100.0)] + [(0.0, 0.0)] * 7), 0)  # |dx| = |dy|
        self.assertIsNone(il.select_target(0.0, 400.0, [(0.0, 0.0)] * 8))       # empty slots never qualify

    def test_target_smallest_abs_dy(self):
        items = [(-50.0, -200.0), (30.0, -60.0), (-20.0, -60.0), (5.0, -10.0)] + [(0.0, 0.0)] * 4
        self.assertEqual(il.select_target(0.0, 400.0, items), 1)                # |dy| 60 ties -> lower slot

    def test_proposal_keeps_vertical_and_focus(self):
        for a in range(18):
            dx, dy = il.DIRECTIONS[a % 9]
            for tdx in (25.0, -25.0):
                p = il.proposal_for(a, tdx)
                self.assertEqual(il.DIRECTIONS[p % 9], (1 if tdx > 0 else -1, dy))
                self.assertEqual(p >= 9, a >= 9)

    def test_propose(self):
        p, info = il.propose(row(), LG, 0)                      # stay -> right
        self.assertEqual((p, info['gate'], info['target']), (4, True, 0))
        p, _ = il.propose(row(items=((-40.0, -100.0),)), LG, 10)  # focus up -> focus up-left
        self.assertEqual(p, 9 + 5)
        p, _ = il.propose(row(items=((40.0, -100.0),)), LG, 2)  # down -> down-right (never climbs)
        self.assertEqual(p, 8)
        p, info = il.propose(row(boss=1.0), LG, 3)
        self.assertEqual((p, info['gate']), (3, False))
        masked = list(LG)
        masked[4] = INF
        p, info = il.propose(row(), masked, 0)
        self.assertEqual((p, info['masked_proposal']), (0, True))
        with self.assertRaises(ValueError):
            il.propose(row(), masked, 4)                        # policy action masked
        with self.assertRaises(ValueError):
            il.propose(row()[:600], LG, 0)
        bad = row()
        bad[570] = math.nan
        with self.assertRaises(ValueError):
            il.propose(bad, LG, 0)

    def test_never_adds_up(self):
        for a in range(18):
            for items in (((40.0, -100.0),), ((-40.0, -100.0),), ((0.0, 0.0),)):
                p, _ = il.propose(row(items=items), LG, a)
                self.assertEqual(il.DIRECTIONS[p % 9][1], il.DIRECTIONS[a % 9][1])
                self.assertEqual(p >= 9, a >= 9)


class Driver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import m133_intercept_layer as m
        cls.m = m
        cls.m130 = m.m130

    def test_binding(self):
        m, m130 = self.m, self.m130
        m.bind()
        self.assertIs(m130.poc_layer, il)
        self.assertIs(m130.PocShieldGuard, m.InterceptShieldGuard)
        self.assertEqual(m130.TASK_ID, 'M133')
        self.assertEqual(m130.VAL, list(range(157000, 157016)))
        self.assertEqual(m130.PIPE, {48500: 157990, 48600: 157991, 48700: 157992})
        self.assertEqual(m130.IDENTITY, [(48600, 42152)])
        self.assertEqual(m130.JOB_WORST, 640_480)
        self.assertEqual(m130.ME[-1], str((HERE / 'm133_intercept_layer.py').resolve()))
        self.assertIs(m130.cmd_checks, m.cmd_checks)
        self.assertEqual(m.M130_SHA[:8], '1db53a91')

    def test_guard_gate(self):
        g = self.m.InterceptShieldGuard(None, 30)
        self.assertIs(g.gate_fn, il.select_target)
        self.assertTrue(g.layer)
        self.assertFalse(self.m.InterceptShieldGuard(None, 30, layer=False).layer)

    def test_cp1_rule_thresholds(self):
        m130 = self.m130
        ref = {'pickups': 1000, 'share': F(70, 100), 'clears': 48, 'deaths': 3, 'bombs': 0, 'genuine_clears': 48}

        def arm(pick, share, clears, deaths, bombs=0):
            return {'pickups': pick, 'share': share, 'clears': clears, 'deaths': deaths, 'bombs': bombs,
                    'genuine_clears': clears}
        self.assertEqual(m130.cp1_rule(ref, arm(1080, F(76, 100), 48, 5))['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertEqual(m130.cp1_rule(ref, arm(1079, F(76, 100), 48, 5))['verdict'], 'PASS_STOP')
        self.assertEqual(m130.cp1_rule(ref, arm(1080, F(75, 100), 48, 5))['verdict'], 'PASS_STOP')
        self.assertEqual(m130.cp1_rule(ref, arm(1080, F(76, 100), 47, 5))['verdict'], 'PASS_STOP')
        self.assertEqual(m130.cp1_rule(ref, arm(1080, F(76, 100), 48, 6))['verdict'], 'PASS_STOP')
        self.assertEqual(m130.cp1_rule(ref, arm(1050, F(74, 100), 47, 7))['verdict'], 'PASS_STOP')
        self.assertEqual(m130.cp1_rule(ref, arm(1049, F(74, 100), 47, 7))['verdict'], 'MISS_STOP')
        self.assertEqual(m130.cp1_rule(ref, arm(1100, F(73, 100), 48, 3))['verdict'], 'MISS_STOP')
        self.assertEqual(m130.cp1_rule(ref, arm(1100, F(80, 100), 46, 3))['verdict'], 'MISS_STOP')
        self.assertEqual(m130.cp1_rule(ref, arm(1100, F(80, 100), 48, 3, bombs=1))['verdict'], 'MISS_STOP')
        self.assertEqual(m130.cp1_rule(ref, arm(1019, F(80, 100), 48, 3))['verdict'], 'FALSIFIED')
        self.assertEqual(m130.cp1_rule(ref, arm(1200, F(80, 100), 44, 3))['verdict'], 'FALSIFIED')

    def test_cp2_rule_thresholds(self):
        m130 = self.m130
        ref = {'pickups': 1000, 'share': F(70, 100), 'clears': 48, 'deaths': 4, 'bombs': 0, 'genuine_clears': 48}

        def arm(pick, clears, deaths=6, share=F(74, 100)):
            return {'pickups': pick, 'share': share, 'clears': clears, 'deaths': deaths, 'bombs': 0,
                    'genuine_clears': clears}
        lin = {48500: (300, 320), 48600: (300, 320), 48700: (400, 410)}
        self.assertEqual(m130.cp2_rule(ref, arm(1050, 47), lin, True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(m130.cp2_rule(ref, arm(1050, 46), lin, True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m130.cp2_rule(ref, arm(1019, 48), lin, True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(m130.cp2_rule(ref, arm(1100, 44), lin, True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(m130.cp2_rule(ref, arm(1050, 47, deaths=9), lin, True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m130.cp2_rule(ref, arm(1050, 47), {**lin, 48700: (400, 399)}, True, True)['verdict'],
                         'INDETERMINATE')
        self.assertEqual(m130.cp2_rule(ref, arm(1050, 47), lin, False, True)['verdict'], 'REF_NOT_REPRODUCED')

    def test_seeds(self):
        m130 = self.m130
        self.assertTrue(m130.seed_allowed('pipeline', 'arm', 48600, 157991))
        self.assertFalse(m130.seed_allowed('pipeline', 'arm', 48600, 157990))
        self.assertTrue(m130.seed_allowed('identity', 'ref', 48600, 42152))
        self.assertFalse(m130.seed_allowed('identity', 'ref', 48600, 42153))
        self.assertTrue(m130.seed_allowed('layeroff', 'armoff', 48600, 42152))
        self.assertFalse(m130.seed_allowed('cp1', 'arm', 48600, 43000))

    def test_vertical_changes(self):
        sh = [[0, 4, 0, None, None], [10, 14, 0, None, None], [2, 1, 0, None, None]]
        ly = [[1, 4, 1, 0, 1], [1, 14, 1, 0, 1], [1, 2, 0, 0, 1]]
        self.assertEqual(self.m.vertical_changes(sh, ly), 0)
        self.assertEqual(self.m.vertical_changes([[0, 1, 0, None, None]], [[1, 6, 1, 0, 1]]), 1)   # adds UP
        self.assertEqual(self.m.vertical_changes([[0, 0, 0, None, None]], [[1, 13, 1, 0, 1]]), 1)  # adds focus


if __name__ == '__main__':
    unittest.main()
