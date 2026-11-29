#!/usr/bin/env python3
"""M10 tests: reward v1 unchanged, reward v2 components, shaping telescopes, wall mask, KL anchor,
freeze gate, M10 pure helpers. No simulator. The torch tests are skipped when torch is absent
(the research-validation CI installs CPU torch for this file)."""
import gzip
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))

from native_rl import env as envmod  # noqa: E402
from native_rl.env import EnvConfig, reward_v1, reward_v2_components, shaping_potential  # noqa: E402
from native_rl import ppo_v2  # noqa: E402
import idle_audit  # noqa: E402
import m10_ppo_v2_tooling as m10  # noqa: E402

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False

M1 = ROOT / 'research/rsi/evidence/m1_e7_a3_rerun_20261128'


def cfg(**kw):
    base = dict(library_path='x', reward_version='v2', shaping_scale=100.0)
    base.update(kw)
    return EnvConfig(**base)


def obs(px=240.0, py=400.0, alive=True, inv=False):
    return {'player': [px / 480.0, py / 560.0, 0, 0, 0, 3, 0, float(inv)],
            'skill_state': [float(alive)] + [0.0] * 10}


class RewardV1Unchanged(unittest.TestCase):
    def test_defaults_are_v1(self):
        c = EnvConfig(library_path='x')
        self.assertEqual(c.reward_version, 'v1')
        self.assertEqual((c.death_penalty, c.loss_penalty, c.win_bonus), (-10.0, -10.0, 20.0))

    def test_committed_m1_traces_replay_to_report_reward(self):
        c = EnvConfig(library_path='x')
        checked = 0
        for arm in ('heuristic', 'e2_risk_teacher', 'e7_dagger_seed48700'):
            rows = [json.loads(x) for x in gzip.open(M1 / f'{arm}.trace.jsonl.gz', 'rt')]
            reps = {r['seed']: r for r in (json.loads(x) for x in gzip.open(M1 / f'{arm}.report.jsonl.gz', 'rt'))}
            by_seed = {}
            for r in rows:
                by_seed.setdefault(r['seed'], []).append(r)
            for seed, ep in by_seed.items():
                rep = reps[seed]
                total = 0.0
                for i, r in enumerate(ep):
                    pre, post = r['pre'], r['post']
                    survival = (max(0, post['logical_frame'] - pre['logical_frame']) * c.survival_weight
                                if post['alive'] else 0.0)
                    last = i == len(ep) - 1
                    total += reward_v1(c, survival_reward=survival,
                                       graze_delta=rep['graze'] if last else 0,  # graze is not in the trace
                                       boss_damage=post['boss_damage'], death_delta=post['deaths'] - pre['deaths'],
                                       won=False, lost=last and rep['terminated'] and not rep['won'])
                self.assertAlmostEqual(total, rep['reward'], delta=2e-3, msg=f'{arm} {seed}')
                checked += 1
        self.assertGreaterEqual(checked, 6)


class RewardV2(unittest.TestCase):
    def comp(self, c=None, **kw):
        args = dict(survival_reward=1.0, graze_delta=0, boss_damage=0.0, death_delta=0, bombs_used_delta=0,
                    won=False, terminated=False, move=1, pre_obs=obs(), pre_scores=[0.0] * 18,
                    post_scores=[0.0] * 18)
        args.update(kw)
        return reward_v2_components(c or cfg(), **args)

    def test_survival_and_scale(self):
        r = self.comp()
        self.assertEqual(r['survival'], 1.0)
        self.assertAlmostEqual(r['total'], 0.01)

    def test_death_bomb_no_game_over_penalty(self):
        r = self.comp(survival_reward=0.0, death_delta=1, bombs_used_delta=1, terminated=True)
        self.assertEqual((r['death'], r['bomb']), (-300.0, -100.0))
        self.assertAlmostEqual(r['total_unscaled'], -400.0)

    def test_graze_damage_win_as_v1(self):
        r = self.comp(graze_delta=3, boss_damage=50.0, won=True, terminated=True)
        self.assertAlmostEqual(r['graze'], 0.003)
        self.assertAlmostEqual(r['damage'], 1.0)
        self.assertEqual(r['win'], 20.0)

    def test_conditional_stay_penalty(self):
        scores = [0.0] * 18
        scores[3] = 6.0  # some move is > 5 better than staying
        self.assertEqual(self.comp(move=0, pre_scores=scores, post_scores=scores)['stay'], -0.5)
        self.assertEqual(self.comp(move=9, pre_scores=scores, post_scores=scores)['stay'], -0.5)
        scores[3] = 5.0  # not > 5
        self.assertEqual(self.comp(move=0, pre_scores=scores, post_scores=scores)['stay'], 0.0)
        scores[3] = 6.0
        self.assertEqual(self.comp(move=4, pre_scores=scores, post_scores=scores)['stay'], 0.0)  # not a stay
        self.assertEqual(self.comp(move=0, pre_scores=scores, post_scores=scores,
                                   pre_obs=obs(inv=True))['stay'], 0.0)                     # invulnerable
        self.assertEqual(self.comp(move=0, pre_scores=scores, post_scores=scores,
                                   pre_obs=obs(alive=False))['stay'], 0.0)                  # dead

    def test_potential(self):
        self.assertEqual(shaping_potential([-50.0] * 18, 1.0, 100.0), -0.5)
        self.assertEqual(shaping_potential([-500.0] * 18, 1.0, 100.0), -1.0)
        self.assertEqual(shaping_potential([5.0] * 18, 1.0, 100.0), 0.0)

    def test_shaping_telescopes(self):
        c = cfg(shaping_gamma=0.999)
        traj = [[-float(10 * ((i * 7) % 13))] * 18 for i in range(40)]
        total = 0.0
        for t in range(39):
            term = t == 38
            r = self.comp(c, pre_scores=traj[t], post_scores=traj[t + 1], terminated=term)
            total += 0.999 ** t * r['shaping']
        phi0 = shaping_potential(traj[0], 1.0, 100.0)
        self.assertAlmostEqual(total, 0.999 ** 39 * 0.0 - phi0, places=9)  # Phi(terminal) = 0
        total = 0.0  # truncated (non-terminal) end keeps Phi(s_T)
        for t in range(39):
            total += 0.999 ** t * self.comp(c, pre_scores=traj[t], post_scores=traj[t + 1])['shaping']
        self.assertAlmostEqual(total, 0.999 ** 39 * shaping_potential(traj[39], 1.0, 100.0) - phi0, places=9)

    def test_env_rejects_v2_without_scale(self):
        with self.assertRaises(ValueError):
            envmod.TaiseiEnv(EnvConfig(library_path='x', reward_version='v2'), native=object())
        with self.assertRaises(ValueError):
            envmod.TaiseiEnv(EnvConfig(library_path='x', reward_version='v3'), native=object())


class WallMask(unittest.TestCase):
    def test_bounds_verified_constant(self):
        self.assertEqual(ppo_v2.PLAYABLE_BOUNDS, (16.0, 464.0, 16.0, 544.0))

    def blocked(self, px, py):
        m = ppo_v2.movement_action_mask(obs(px, py))
        return {a for a in range(18) if not m[a]}

    def test_walls_and_corners(self):
        L, R, U, D = {3, 5, 7}, {4, 6, 8}, {1, 5, 6}, {2, 7, 8}
        foc = lambda s: s | {a + 9 for a in s}  # noqa: E731
        self.assertEqual(self.blocked(240, 300), set())
        self.assertEqual(self.blocked(20, 300), foc(L))
        self.assertEqual(self.blocked(28, 300), foc(L))      # 16 + 12 inclusive
        self.assertEqual(self.blocked(28.5, 300), set())
        self.assertEqual(self.blocked(460, 300), foc(R))
        self.assertEqual(self.blocked(240, 18), foc(U))
        self.assertEqual(self.blocked(240, 540), foc(D))
        self.assertEqual(self.blocked(16, 16), foc(L | U))
        self.assertEqual(self.blocked(464, 16), foc(R | U))
        self.assertEqual(self.blocked(16, 544), foc(L | D))
        self.assertEqual(self.blocked(464, 544), foc(R | D))

    def test_never_empty(self):
        for px in range(0, 481, 4):
            for py in range(0, 561, 4):
                m = ppo_v2.movement_action_mask(obs(px, py))
                self.assertTrue(m[0] and m[9])
                self.assertTrue(any(m))

    def test_game_seed_cycle(self):
        self.assertEqual(ppo_v2.game_seed(47000, 0), 47000)
        self.assertEqual(ppo_v2.game_seed(47000, 1001), 47001)
        self.assertEqual(ppo_v2.kl_coef(0.1, 0.01, 0.5), 0.055)
        self.assertEqual(ppo_v2.parse_kl_anchor('0.1:0.01'), (0.1, 0.01))


@unittest.skipUnless(HAVE_TORCH, 'torch not installed')
class TorchParts(unittest.TestCase):
    def test_kl_zero_when_child_equals_parent(self):
        import torch
        from native_rl.torch_ppo import SkillActorCritic
        torch.manual_seed(0)
        child = SkillActorCritic(546)
        parent = SkillActorCritic(546)
        parent.load_state_dict(child.state_dict())
        x = torch.randn(32, 546)
        kl = ppo_v2.categorical_kl(child(x)[0], parent(x)[0])
        self.assertLess(float(kl.abs().max()), 1e-6)
        masks = [ppo_v2.movement_action_mask(obs(16, 300))] * 32
        lc = ppo_v2.apply_movement_mask(child(x)[0], masks)
        lp = ppo_v2.apply_movement_mask(parent(x)[0], masks)
        self.assertLess(float(ppo_v2.categorical_kl(lc, lp).abs().max()), 1e-6)
        other = SkillActorCritic(546)
        self.assertGreater(float(ppo_v2.categorical_kl(child(x)[0], other(x)[0]).mean()), 0)

    def test_mask_logits_and_optimize_options(self):
        import numpy as np
        import torch
        from native_rl.torch_ppo import SkillActorCritic, optimize
        from torch.optim import Adam
        torch.manual_seed(1)
        np.random.seed(1)
        model = SkillActorCritic(546)
        parent = SkillActorCritic(546)
        parent.load_state_dict(model.state_dict())
        n = 64
        rollout = {'states': [np.random.randn(546).astype('float32') for _ in range(n)],
                   'actions': [[0, 0]] * n, 'logprobs': [-2.9] * n, 'values': [0.0] * n,
                   'next_values': [0.0] * n, 'rewards': list(np.random.randn(n)), 'terminated': [False] * n,
                   'truncated': [False] * n, 'skill_masks': [[True, False, False]] * n,
                   'movement_masks': [ppo_v2.movement_action_mask(obs(16, 16))] * n}
        before = {k: v.clone() for k, v in model.state_dict().items()}
        stats = optimize(model, Adam(model.parameters(), lr=1e-3), rollout, gamma=0.999, critic_only=True,
                         parent=parent, kl_coefficient=0.1)
        after = model.state_dict()
        for k in before:
            changed = not torch.equal(before[k], after[k])
            self.assertEqual(changed, k.startswith('critic.'), k)
        self.assertTrue(stats['critic_only'])
        stats = optimize(model, Adam(model.parameters(), lr=1e-3), rollout, gamma=0.999,
                         parent=parent, kl_coefficient=0.1)
        self.assertGreaterEqual(stats['kl_to_parent'], 0.0)
        with self.assertRaises(ValueError):
            ppo_v2.apply_movement_mask(torch.zeros(1, 18), [[False] * 18])


def trow(i, a, scores, *, alive=True, inv=False, threat=False, seed=42152, x=0.5, y=0.7):
    near = {'current_separation_px': 10.0, 'predicted_closest_separation_px': 2.0, 'time_to_closest_frames': 3.0,
            'collision_width_px': 4.0, 'collision_height_px': 4.0}
    return {'seed': seed, 'episode_index': 0, 'action_index': i, 'movement_action': a,
            'pre': {'alive': alive, 'invulnerable': inv, 'risk_scores': scores, 'player_x': x, 'player_y': y,
                    'nearest_projectile': near if threat else None}}


class FreezeGate(unittest.TestCase):
    def test_teacher_like_passes(self):
        s = [0.0] * 18
        rows = [trow(i, 0, s) for i in range(10)]  # teacher argmax of all-equal scores = 0 (stay)
        m = idle_audit.analyze(rows)
        self.assertEqual((m['stay_rate'], m['teacher_shadow_stay_rate'], m['unjustified_stay_rate']), (1.0, 1.0, 0.0))
        self.assertEqual(m['freeze']['gate'], 'PASS')

    def test_unjustified_stay_fails(self):
        s = [0.0] * 18
        s[4] = 10.0  # moving right is clearly better; teacher shadow = 4
        rows = [trow(i, 0, s) for i in range(10)]
        m = idle_audit.analyze(rows)
        self.assertEqual(m['unjustified_stay_rate'], 1.0)
        self.assertEqual(m['teacher_shadow_unjustified_stay_rate'], 0.0)
        self.assertEqual(m['freeze']['gate'], 'FAIL')

    def test_threshold_and_stay_margin(self):
        s_bad = [0.0] * 18
        s_bad[4] = 10.0
        s_ok = [0.0] * 18
        s_ok[4] = 1.0  # stay regret 1: justified, but shadow says move
        rows = [trow(0, 0, s_bad)] + [trow(i, 4, s_bad) for i in range(1, 60)]  # 1/60 = 0.0167 <= 0.02
        self.assertEqual(idle_audit.analyze(rows)['freeze']['gate'], 'PASS')
        self.assertEqual(idle_audit.analyze(rows)['freeze']['gate_alt_floor_on_threshold'], 'FAIL')
        rows = [trow(0, 0, s_bad), trow(1, 0, s_bad)] + [trow(i, 4, s_bad) for i in range(2, 60)]  # 0.033
        self.assertEqual(idle_audit.analyze(rows)['freeze']['gate'], 'FAIL')
        rows = [trow(i, 0 if i < 21 else 4, s_ok) for i in range(100)]  # stay 0.21 vs shadow 0.0
        m = idle_audit.analyze(rows)
        self.assertEqual(m['unjustified_stay_rate'], 0.0)
        self.assertEqual(m['freeze']['gate'], 'FAIL')
        rows = [trow(i, 0 if i < 20 else 4, s_ok) for i in range(100)]  # exactly 0.20: not more than
        self.assertEqual(idle_audit.analyze(rows)['freeze']['gate'], 'PASS')

    def test_jitter_streak_outward_and_vulnerability(self):
        s = [0.0] * 18
        rows = [trow(0, 3, s, threat=True), trow(1, 4, s, threat=True), trow(2, 4, s, threat=True),
                trow(3, 4, s, threat=True), trow(4, 4, s, threat=False), trow(5, 3, s, inv=True),
                trow(6, 3, s, x=16 / 480)]
        m = idle_audit.analyze(rows)
        self.assertEqual(m['vulnerable_decisions'], 6)
        self.assertEqual(m['jitter_pairs'], 4)  # 0-1, 1-2, 2-3, 3-4 (5 is invulnerable, breaks 4-6)
        self.assertEqual(m['counts']['jitter'], 1)
        self.assertEqual(m['max_identical_action_streak_under_threat'], 3)
        self.assertEqual(m['counts']['outward'], 1)

    def test_requires_scores(self):
        r = trow(0, 0, None)
        with self.assertRaises(idle_audit.InvalidTrace):
            idle_audit.analyze([r])


class M10Helpers(unittest.TestCase):
    def test_percentile_and_s(self):
        self.assertEqual(m10.nearest_rank_percentile(list(range(1, 101)), 95), 95)
        self.assertEqual(m10.nearest_rank_percentile([3.0], 95), 3.0)
        rows = [{'pre': {'risk_scores': [-float(i)] * 18}} for i in range(1, 21)]
        self.assertEqual(m10.shaping_scale(rows), (19.0, 20))

    def test_budget_and_seeds(self):
        self.assertTrue(m10.budget_allows(0, 10_000))
        self.assertFalse(m10.budget_allows(50_000, 6_000))
        self.assertTrue(set(m10.S_SEEDS).isdisjoint(range(42152, 42168)))
        self.assertTrue(set(m10.S_SEEDS + m10.FREEZE_SEEDS + [m10.PIPELINE_SEED]).isdisjoint(m10.SEALED))
        planned = m10.ENGINEERING_CHECK_DECISIONS + 19_514 + 15 * m10.FREEZE_MAX_FRAMES + 4 * m10.S_MAX_FRAMES + m10.SMOKE_DECISIONS
        self.assertLessEqual(planned, m10.TOTAL_CAP)


if __name__ == '__main__':
    unittest.main()
