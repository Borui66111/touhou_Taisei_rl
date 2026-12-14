"""Tests for poc_layer.py (pure, observation-only) and the M130 driver's pure parts (rules, guard composition)."""
import ast
import math
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import poc_layer as pl  # noqa: E402

INF = float('-inf')


def row(y=300.0, boss=0.0, item_dys=(-50.0,)):
    x = [0.0] * 612
    x[1] = y / 560.0
    x[8] = boss
    for k, d in enumerate(item_dys):
        x[570 + 5 * k + 1] = d / 560.0
    return x


def gate(boss, items):        # m74.gate1_from_features re-stated for the pure tests (binding tested separately)
    dys = [float(items[5 * k + 1]) * 560.0 for k in range(8)]
    return (not bool(boss)) and sum(1 for d in dys if d < -28.0) >= 1


class TestPocLayerPure(unittest.TestCase):
    def test_imports_only_math(self):
        tree = ast.parse((HERE / 'poc_layer.py').read_text())
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module)
        self.assertEqual(mods, {'__future__', 'math'})
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
                {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        for bad in ('get_state', 'fork', 'oracle', 'env', 'prev', 'native', 'taisei_ffi'):
            self.assertNotIn(bad, names)

    def test_directions_match_ppo_v2(self):
        try:
            from native_rl import ppo_v2
        except Exception:  # noqa: BLE001
            self.skipTest('native_rl not importable')
        self.assertEqual(tuple(pl.DIRECTIONS), tuple(ppo_v2.DIRECTIONS))
        self.assertEqual(pl.HEIGHT, ppo_v2.HEIGHT)

    def test_constants(self):
        self.assertEqual(pl.POC_TARGET_Y, 140.0)
        self.assertEqual(pl.ITEM_OFFSET, 546 + 4 + 2 + 18)
        self.assertEqual(pl.BOSS_ACTIVE_INDEX, 8)

    def test_proposal_keeps_horizontal_and_focus(self):
        # action 7 = (-1, +1) unfocused -> (-1, -1) = 5 when below 140; focused 16 -> 14
        self.assertEqual(pl.proposal_for(7, 300.0), 5)
        self.assertEqual(pl.proposal_for(16, 300.0), 14)
        # at / above 140: vertical none -> (-1, 0) = 3 / 12
        self.assertEqual(pl.proposal_for(7, 140.0), 3)
        self.assertEqual(pl.proposal_for(16, 100.0), 12)
        # stay -> up / stay
        self.assertEqual(pl.proposal_for(0, 300.0), 1)
        self.assertEqual(pl.proposal_for(9, 120.0), 9)
        # down -> up
        self.assertEqual(pl.proposal_for(2, 141.0), 1)

    def test_gate_false_unchanged(self):
        lg = [0.0] * 18
        a, info = pl.propose(row(item_dys=(-20.0,)), lg, 2, gate)
        self.assertEqual((a, info['gate']), (2, False))
        a, info = pl.propose(row(boss=1.0), lg, 2, gate)
        self.assertEqual((a, info['gate']), (2, False))

    def test_gate_true_proposes_up(self):
        lg = [0.0] * 18
        a, info = pl.propose(row(y=300.0), lg, 8, gate)       # (1, 1) -> (1, -1) = 6
        self.assertTrue(info['gate'])
        self.assertEqual(a, 6)

    def test_masked_proposal_keeps_policy(self):
        lg = [0.0] * 18
        lg[6] = INF
        a, info = pl.propose(row(y=300.0), lg, 8, gate)
        self.assertEqual(a, 8)
        self.assertTrue(info['masked_proposal'])

    def test_rejects_bad_inputs(self):
        lg = [0.0] * 18
        lg[3] = INF
        with self.assertRaises(ValueError):
            pl.propose(row(), lg, 3, gate)
        with self.assertRaises(ValueError):
            pl.propose([0.0] * 100, [0.0] * 18, 0, gate)
        x = row()
        x[1] = math.nan
        with self.assertRaises(ValueError):
            pl.propose(x, [0.0] * 18, 0, gate)

    def test_gate_binding_is_m74(self):
        try:
            import m74_gate_teacher as m74
        except Exception:  # noqa: BLE001
            self.skipTest('m74 not importable')
        for dys, boss in (((-50.0,), 0.0), ((-20.0,), 0.0), ((-50.0,), 1.0), ((), 0.0), ((10.0, -29.0), 0.0)):
            x = row(item_dys=dys, boss=boss)
            items = x[570:610]
            self.assertEqual(gate(boss, items), m74.gate1_from_features(boss, items))


class TestM130Rules(unittest.TestCase):
    def setUp(self):
        try:
            import m130_poc_layer as m
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f'driver not importable: {exc}')
        self.m = m

    def pooled(self, pick, lost, clears, deaths, genuine=None, bombs=0):
        return {'pickups': pick, 'lost': lost, 'share': Fraction(pick, pick + lost), 'clears': clears,
                'genuine_clears': clears if genuine is None else genuine, 'deaths': deaths, 'bombs': bombs}

    def test_cp1_unambiguous(self):
        r = self.m.cp1_rule(self.pooled(1000, 1000, 40, 10), self.pooled(1150, 650, 40, 12))
        self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')

    def test_cp1_pass_stop(self):
        r = self.m.cp1_rule(self.pooled(1000, 1000, 40, 10), self.pooled(1100, 700, 39, 14))
        self.assertEqual(r['verdict'], 'PASS_STOP')

    def test_cp1_falsified(self):
        self.assertEqual(self.m.cp1_rule(self.pooled(1000, 1000, 40, 10), self.pooled(1049, 500, 40, 10))['verdict'],
                         'FALSIFIED')
        self.assertEqual(self.m.cp1_rule(self.pooled(1000, 1000, 40, 10), self.pooled(1300, 500, 36, 10))['verdict'],
                         'FALSIFIED')

    def test_cp1_miss(self):
        r = self.m.cp1_rule(self.pooled(1000, 1000, 40, 10), self.pooled(1080, 900, 40, 10))
        self.assertEqual(r['verdict'], 'MISS_STOP')

    def test_cp1_integrity_blocks_self_continue(self):
        r = self.m.cp1_rule(self.pooled(1000, 1000, 40, 10), self.pooled(1150, 650, 40, 10, genuine=39))
        self.assertEqual(r['verdict'], 'PASS_STOP')

    def test_cp2(self):
        ref, arm = self.pooled(3000, 3000, 48, 4), self.pooled(3400, 2000, 47, 8)
        lin = {48500: (1000, 1100), 48600: (1000, 1200), 48700: (1000, 1100)}
        self.assertEqual(self.m.cp2_rule(ref, arm, lin, True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(self.m.cp2_rule(ref, arm, lin, True, False)['verdict'], 'INDETERMINATE')
        self.assertEqual(self.m.cp2_rule(ref, arm, lin, False, True)['verdict'], 'REF_NOT_REPRODUCED')
        self.assertEqual(self.m.cp2_rule(ref, self.pooled(3400, 2000, 44, 8), lin, True, True)['verdict'],
                         'FALSIFIED')
        lin2 = {**lin, 48700: (1000, 1000)}
        self.assertEqual(self.m.cp2_rule(ref, arm, lin2, True, True)['verdict'], 'INDETERMINATE')

    def test_seed_gate(self):
        m = self.m
        self.assertFalse(m.seed_allowed('cp1', 'arm', 48600, 43010))
        self.assertTrue(m.seed_allowed('identity', 'ref', 48600, 42152))
        self.assertFalse(m.seed_allowed('identity', 'arm', 48600, 42152))
        self.assertTrue(m.seed_allowed('pipeline', 'arm', 48500, 155990))
        self.assertFalse(m.seed_allowed('pipeline', 'arm', 48500, 155991))
        self.assertTrue(m.seed_allowed('layeroff', 'armoff', 48600, 42152))
        self.assertFalse(m.seed_allowed('cp1', 'arm', 48600, 155990))

    def test_job_worst(self):
        self.assertEqual(self.m.JOB_WORST, 640_480)
        self.assertLessEqual(self.m.JOB_WORST, self.m.JOB_STOP)

    def test_mechanism(self):
        trace = [[0, 0, 0, 1, 1, 0], [1, 1, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1]]
        pos = [[100.0, 1, 0, 1, 1], [200.0, 1, 0, 1, 1], [200.0, 0, 0, 1, 1]]
        r = self.m.pos_mechanism(pos, trace)
        self.assertEqual((r['alive_above_poc'], r['deaths_below_poc'], r['deaths_above_poc']), (1, 1, 0))
        lay = [[1, 1, 1, 0, 1], [0, 1, 0, 0, 1], [0, 0, 0, 0, 1]]
        sh = [[0, 5, 1, None, 3], [1, 1, 0, None, None], [0, 0, 0, None, None]]
        r = self.m.layer_mechanism(lay, sh, trace)
        self.assertEqual((r['gate_true'], r['layer_changed'], r['shield_overrides_on_layer_changed']), (1, 1, 1))


class TestGuardComposition(unittest.TestCase):
    """PocShieldGuard with the layer off == m81 ShieldGuard on the same inputs (needs torch)."""

    def test_layeroff_equals_shieldguard(self):
        try:
            import torch
            import m130_poc_layer as m
            import m81_tti_shield as m81
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f'torch / driver not importable: {exc}')

        class Cap:
            pass
        import random
        rnd = random.Random(0)
        for _ in range(50):
            cap = Cap()
            x = [0.0] * 612
            for a in range(18):
                x[552 + a] = rnd.choice([0.0, 0.0, 1 - rnd.randint(1, 59) / 60])
            x[0], x[1] = rnd.uniform(0.05, 0.95), rnd.uniform(0.05, 0.95)
            for k in range(8):
                x[570 + 5 * k + 1] = rnd.uniform(-0.3, 0.3)
            cap.x = torch.tensor([x], dtype=torch.float32)
            cap.logits = torch.tensor([[rnd.gauss(0, 1) for _ in range(18)]])
            obs = {'player': [x[0], x[1]]}
            from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
            move = int(apply_movement_mask(cap.logits, [movement_action_mask(obs)]).argmax(dim=1).item())
            g0, g1 = m81.ShieldGuard(cap, 30), m.PocShieldGuard(cap, 30, layer=False, gate_fn=gate)
            self.assertEqual(g0(obs, move), g1(obs, move))
            self.assertEqual(g0.rows, g1.rows)
            g2 = m.PocShieldGuard(cap, 30, layer=True, gate_fn=gate)
            a2 = g2(obs, move)
            self.assertEqual(len(g2.layer_rows), 1)
            lr = g2.layer_rows[0]
            if not lr[0]:
                self.assertEqual(a2, g0.rows[0][1])
            with self.assertRaises(RuntimeError):
                g1(obs, (move + 1) % 18 if (move + 1) % 18 != move else 0)


if __name__ == '__main__':
    unittest.main()
