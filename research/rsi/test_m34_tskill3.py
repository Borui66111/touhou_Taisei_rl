"""Tests for my_test/native_rl/obs_tskill3.py and research/rsi/m34_tskill3_validate.py (M34).
Needs numpy (torch for the expand_input tests); no native library."""
import json
import math
import pathlib
import random
import subprocess
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
try:
    import numpy as np
    from native_rl import obs_tskill3 as T
    import m34_tskill3_validate as m34
except ImportError:  # pure CI step without numpy
    np = None
try:
    import torch
except ImportError:
    torch = None

EVID = HERE / 'evidence' / 'm34_tskill3_validate_20261130'


def V(x, y):
    return types.SimpleNamespace(x=x, y=y)


def bullets(rows):
    return {'pos': np.array([r[0:2] for r in rows], float).reshape(-1, 2), 'vel': np.array([r[2:4] for r in rows], float).reshape(-1, 2),
            'axes': np.array([r[4:6] for r in rows], float).reshape(-1, 2), 'angle': np.array([r[6] for r in rows], float)}


@unittest.skipIf(np is None, 'numpy not available')
class Schema(unittest.TestCase):
    def test_sizes_and_directions(self):
        from native_rl.ppo_v2 import DIRECTIONS
        self.assertEqual(T.DIRECTIONS, DIRECTIONS)
        self.assertEqual((T.N_BASE, T.N_NEW, T.N_TOTAL), (546, 66, 612))
        self.assertEqual(len(T.FIELDS), 66)
        for a in range(18):
            vx, vy = T.action_velocity(a)
            sp = math.hypot(vx, vy)
            self.assertAlmostEqual(sp, 0.0 if a % 9 == 0 else (2.5 if a >= 9 else 5.625))

    def test_tti_circle_and_e2(self):
        b = bullets([(270, 300, 0, 0, 12, 12, 0.0)])
        p = T.player_paths(240.0, 300.0)
        self.assertEqual(T.first_hit_frames(p, b, 'true')[4], 5)      # 24 / 5.625 -> 5
        self.assertEqual(T.first_hit_frames(p, b, 'true')[13], 10)    # 24 / 2.5 -> 10
        self.assertEqual(T.first_hit_frames(p, b, 'e2')[4], 3)        # radius 18: 12 / 5.625 -> 3
        self.assertEqual(T.first_hit_frames(p, b, 'true')[3], 0)      # moving away

    def test_ellipse_orientation(self):
        # axes (6, 12), angle 0 -> direction angle + pi/2 = +y carries axis 6 (semi 3); x carries semi 6
        b = bullets([(240, 300, 0, 0, 6, 12, 0.0)])
        inside = lambda px, py: T.first_hit_frames(np.array([[[px, py]]] * 18), b, 'true')[0] == 1  # noqa: E731
        self.assertTrue(inside(245.5, 300))
        self.assertFalse(inside(246.5, 300))
        self.assertTrue(inside(240, 302.5))
        self.assertFalse(inside(240, 303.5))
        b = bullets([(240, 300, 0, 0, 6, 12, math.pi / 2)])  # rotated: swapped
        inside = lambda px, py: T.first_hit_frames(np.array([[[px, py]]] * 18), b, 'true')[0] == 1  # noqa: E731
        self.assertFalse(inside(244, 300))
        self.assertTrue(inside(240, 305.5))

    def test_bullet_motion_and_wall_clamp(self):
        b = bullets([(240, 200, 0, 10, 12, 12, 0.0)])            # falling onto a staying player at y 300
        self.assertEqual(T.first_hit_frames(T.player_paths(240.0, 300.0), b, 'true')[0], 10)  # 200+10t >= 294
        b = bullets([(5, 300, 0, 0, 12, 12, 0.0)])                # bullet left of the wall
        p = T.player_paths(20.0, 300.0)
        self.assertEqual(T.first_hit_frames(p, b, 'true')[3], 0)  # clamped at x = 16, 11 px away
        self.assertTrue(np.all(p[:, :, 0] >= 16) and np.all(p[:, :, 0] <= 464))

    def test_lasers(self):
        p = T.player_paths(240.0, 300.0)
        f = T.first_hit_frames(p, bullets([]), 'true', lasers=[(250, 0, 250, 600, 3.0)])
        self.assertEqual(f[4], 2)    # x = 245.6 (t = 1) outside 3 px, 251.25 (t = 2) inside
        self.assertEqual(f[0], 0)

    def test_encode_items_block(self):
        self.assertEqual(T.encode_tti([0, 1, 60, 30]), [0.0, 1 - 1 / 60, 0.0, 0.5])
        it = lambda t, x, y: types.SimpleNamespace(item_type=t, position=V(x, y))  # noqa: E731
        blk = T.item_block([it(9, 300, 300), it(3, 250, 300), it(2, 240, 295)], 240.0, 300.0)
        self.assertEqual(len(blk), 40)
        self.assertEqual(blk[:5], [0.0, -5 / 560, 0.0, 1.0, 0.0])    # point, nearest
        self.assertEqual(blk[5:10], [10 / 480, 0.0, 1.0, 0.0, 0.0])  # power
        self.assertEqual(blk[10:15], [60 / 480, 0.0, 0.0, 0.0, 1.0])  # other
        self.assertEqual(blk[15:], [0.0] * 25)

    def test_block_from_fake_snapshot(self):
        proj = [types.SimpleNamespace(category=1, position=V(250, 300), velocity=V(0, 0), collision_size=V(12, 12), angle=0.0),
                types.SimpleNamespace(category=4, position=V(241, 300), velocity=V(0, 0), collision_size=V(50, 50), angle=0.0)]
        st = types.SimpleNamespace(player=types.SimpleNamespace(position=V(240, 300), velocity=V(5.625, 0)))
        blk = T.tskill3_block((st, {'projectiles': proj, 'items': [], 'lasers': [], 'laser_points': []}))
        self.assertEqual(len(blk), 66)
        self.assertAlmostEqual(blk[0], (240 - 16) / 448)
        self.assertAlmostEqual(blk[4], 1.0)
        self.assertAlmostEqual(blk[6 + 4], 1 - 1 / 60)   # right: 245.6 within 6 of 250
        self.assertEqual(blk[-2:], [1 / 64, 1 / 64])       # the player shot (category 4) is ignored


@unittest.skipIf(np is None, 'numpy not available')
class Driver(unittest.TestCase):
    def test_item_law(self):
        frames, x, y = [], 100.0, 50.0
        vx, vy = 3.0, -20.0
        x0, y0 = x, y
        for age in range(1, 40):
            t = age - 1
            f = math.log(t / 5 + 1) * 5
            frames.append({'7': (x0 + f * vx, y0 + f * (vy + 2) + 2 * t, vx, vy, age, False)})
        st = m34.item_pairs_stats(frames)
        self.assertEqual(st['law_pairs'], 38)
        self.assertEqual(st['law_within_1e-3_offset_-1'], 38)
        self.assertLess(st['law_within_1e-3_offset_0'], 38)
        self.assertEqual(st['vel_as_displacement_within_0.5'], 0)

    def test_confusion(self):
        c = m34.confusion([(5, 5), (3, 6), (0, 0), (4, 0), (0, 9)])
        self.assertEqual((c['tp'], c['fp'], c['fn'], c['tn']), (2, 1, 1, 1))
        self.assertAlmostEqual(c['agreement'], 0.6)
        self.assertAlmostEqual(c['mae_t_both_hit'], 1.5)
        self.assertAlmostEqual(c['mean_signed_error_t'], -1.5)
        self.assertAlmostEqual(c['exact_t_share_both_hit'], 0.5)

    def test_select_states(self):
        rng = random.Random(0)
        ro = {}
        for s in m34.SEEDS:
            ro[s] = [{'i': i, 'alive': not (300 <= i < 400), 'invulnerable': rng.random() < 0.1, 'pre_deaths': 0,
                      'post_deaths': 0} for i in range(1500)]
        a, b = m34.select_states(ro), m34.select_states(ro)
        self.assertEqual(a, b)
        self.assertEqual(sum(d['stratum'] == 'pre_hit' for d in a['tti']), 100)
        self.assertEqual(sum(d['stratum'] == 'other' for d in a['tti']), 100)
        self.assertEqual(len(a['expand']), 1000)

    def test_seeds(self):
        self.assertEqual(m34.SEEDS, tuple(range(47800, 47810)))
        for s in m34.SEEDS:
            self.assertNotIn(s, m34.DEV_SEALED)


@unittest.skipIf(np is None or torch is None, 'torch not available')
class Expand(unittest.TestCase):
    def test_random_model_bitwise(self):
        from native_rl.torch_ppo import SkillActorCritic
        torch.manual_seed(0)
        m = SkillActorCritic(546)
        x = torch.randn(257, 612)
        with torch.no_grad():
            a = m(x[:, :546])
        big = T.expand_input(m, 66)
        with torch.no_grad():
            b = big(x)
        for u, v in zip(a, b):
            self.assertTrue(torch.equal(u, v))
        out = big(x)
        (out[0].sum() + out[2].sum()).backward()
        self.assertGreater(float(big.base[0].w_new.grad.abs().sum()), 0.0)

    def test_committed_states_e17(self):
        p = EVID / 'expand_states.npz'
        if not p.exists():
            self.skipTest('M34 evidence not committed yet')
        x = np.load(p)['x']
        self.assertEqual(x.shape, (1000, 612))
        r = m34.expandcheck(ROOT / m34.MODEL[0], x)
        self.assertTrue(r['bitwise_equal'])
        self.assertEqual(r['max_abs_delta'], {'move_logits': 0.0, 'skill_logits': 0.0, 'value': 0.0})

    def test_recompute(self):
        if not (EVID / 'result.json').exists():
            self.skipTest('M34 result not committed yet')
        p = subprocess.run([sys.executable, str(HERE / 'm34_tskill3_validate.py'), 'recompute', '--out-dir', str(EVID)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('"recompute_identical": true', p.stdout)


if __name__ == '__main__':
    unittest.main()
