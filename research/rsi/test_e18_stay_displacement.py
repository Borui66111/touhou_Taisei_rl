"""Tests for M28 / E18 (research/rsi/e18_stay_displacement.py) and the v2.2 stay term in
my_test/native_rl/env.py. Pure tests need only the stdlib; the recompute test needs the committed
evidence and runs where numpy is installed (CI torch step)."""
import importlib.util
import json
import pathlib
import random
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import e18_stay_displacement as e18  # noqa: E402
from native_rl import env as envmod  # noqa: E402
from native_rl.env import (EnvConfig, REWARD_PRESETS, reward_v2_components, update_stay_window,  # noqa: E402
                           window_net_displacement, shaping_potential, is_vulnerable_alive)

HAS_NUMPY = importlib.util.find_spec('numpy') is not None
S = e18.TRAIN_SEEDS
EVIDENCE = HERE / 'evidence' / 'e18_stay_displacement_20261130'


def _reference_v21(cfg, *, survival_reward, graze_delta, boss_damage, death_delta,
                   bombs_used_delta, won, terminated, move, pre_obs, pre_scores, post_scores):
    """Frozen copy of env.reward_v2_components as of 0acdef6 (before M28)."""
    phi_s = shaping_potential(pre_scores, cfg.shaping_weight, cfg.shaping_scale) if pre_scores else 0.0
    phi_next = (0.0 if terminated or not post_scores else
                shaping_potential(post_scores, cfg.shaping_weight, cfg.shaping_scale))
    stay = 0.0
    if (move % 9 == 0 and pre_scores and is_vulnerable_alive(pre_obs)
            and max(pre_scores) - pre_scores[move] > cfg.stay_regret_threshold):
        stay = float(cfg.stay_penalty)
    comp = {
        'survival': float(survival_reward),
        'death': float(cfg.v2_death_penalty) * max(0, int(death_delta)),
        'bomb': float(cfg.v2_bomb_cost) * max(0, int(bombs_used_delta)),
        'graze': max(0, int(graze_delta)) * cfg.graze_weight,
        'damage': max(0.0, float(boss_damage)) * cfg.damage_weight,
        'win': float(cfg.win_bonus) if won else 0.0,
        'shaping': float(cfg.shaping_gamma) * phi_next - phi_s,
        'stay': stay,
    }
    comp['total_unscaled'] = sum(comp.values())
    comp['phi_s'] = phi_s
    comp['phi_next'] = phi_next
    comp['reward_scale'] = float(cfg.reward_scale)
    comp['total'] = comp['total_unscaled'] * float(cfg.reward_scale)
    return comp


def _obs(alive=1.0, invuln=0.0):
    return {'skill_state': [alive], 'player': [0.5, 0.5, 0, 0, 0, 3, 2, invuln]}


def _kw(rng, move=None, pre_obs=None):
    pre = [rng.uniform(-40, 5) for _ in range(18)]
    return dict(survival_reward=rng.choice([0.0, 1.0]), graze_delta=rng.randint(-1, 3),
                boss_damage=rng.uniform(0, 2), death_delta=rng.choice([0, 0, 0, 1]),
                bombs_used_delta=rng.choice([0, 0, 1]), won=rng.random() < 0.05,
                terminated=rng.random() < 0.05, move=rng.randrange(18) if move is None else move,
                pre_obs=pre_obs or _obs(rng.choice([0.0, 1.0, 1.0]), rng.choice([0.0, 0.0, 1.0])),
                pre_scores=pre if rng.random() > 0.05 else [],
                post_scores=[rng.uniform(-40, 5) for _ in range(18)])


class V21BitIdentity(unittest.TestCase):
    def test_v21_and_v20_components_equal_frozen_reference(self):
        rng = random.Random(28)
        for preset in (REWARD_PRESETS['v2.1'], dict(reward_version='v2', shaping_scale=29.4489)):
            cfg = EnvConfig(library_path='x', **preset)
            self.assertEqual(cfg.stay_rule, 'command')
            for _ in range(4000):
                kw = _kw(rng)
                new = reward_v2_components(cfg, **kw, net_displacement=rng.choice([None, 0.0, 3.0, 20.0]))
                self.assertEqual(new, _reference_v21(cfg, **kw))

    def test_v22_preset_equals_v21_except_stay_rule(self):
        a, b = REWARD_PRESETS['v2.1'], REWARD_PRESETS['v2.2']
        self.assertEqual({k: v for k, v in b.items() if k not in ('stay_rule', 'stay_window_frames',
                                                                  'stay_min_displacement_px')}, a)
        self.assertEqual((b['stay_rule'], b['stay_window_frames'], b['stay_min_displacement_px']),
                         ('displacement', 16, 5.625))

    def test_new_fields_have_resume_defaults(self):
        # Pre-M28 checkpoints lack the new fields; torch_ppo fills them from REWARD_V2_DEFAULTS.
        for k, v in (('stay_rule', 'command'), ('stay_window_frames', 16), ('stay_min_displacement_px', 5.625)):
            self.assertIn(k, envmod.REWARD_V2_FIELDS)
            self.assertEqual(envmod.REWARD_V2_DEFAULTS[k], v)


class V22StayTerm(unittest.TestCase):
    CFG = EnvConfig(library_path='x', **REWARD_PRESETS['v2.2'])

    def comp(self, move, net, scores=None, obs=None):
        sc = scores if scores is not None else [-10.0] + [0.0] * 17   # staying clearly worse (regret 10)
        return reward_v2_components(self.CFG, survival_reward=1.0, graze_delta=0, boss_damage=0.0,
                                    death_delta=0, bombs_used_delta=0, won=False, terminated=False, move=move,
                                    pre_obs=obs or _obs(), pre_scores=sc, post_scores=[0.0] * 18,
                                    net_displacement=net)

    def test_dither_and_wall_clamp_are_penalised(self):
        # Dither: a move command (not a stay) with ~0 net displacement fires; v2.1 would not.
        c = self.comp(move=3, net=0.0)
        self.assertEqual(c['stay'], -3.0)
        self.assertEqual((c['tele_v22_stay_fired'], c['tele_v21_stay_would_fire']), (1.0, 0.0))
        self.assertEqual(self.comp(move=7, net=5.624)['stay'], -3.0)

    def test_real_movement_is_not_penalised_even_on_stay_command(self):
        c = self.comp(move=0, net=5.625)
        self.assertEqual(c['stay'], 0.0)
        self.assertEqual((c['tele_v22_stay_fired'], c['tele_v21_stay_would_fire']), (0.0, 1.0))

    def test_regret_evaluated_for_the_stay_action_regardless_of_command(self):
        sc = [0.0] * 18
        sc[3] = -10.0        # the command is bad, but staying is fine -> no penalty
        self.assertEqual(self.comp(move=3, net=0.0, scores=sc)['stay'], 0.0)
        sc = [0.0] * 18
        sc[0] = -5.0         # regret exactly 5 is not > 5
        self.assertEqual(self.comp(move=0, net=0.0, scores=sc)['stay'], 0.0)

    def test_needs_full_window_and_vulnerable_alive(self):
        self.assertEqual(self.comp(move=0, net=None)['stay'], 0.0)
        self.assertEqual(self.comp(move=0, net=None)['tele_v22_window_full'], 0.0)
        self.assertEqual(self.comp(move=0, net=0.0, obs=_obs(invuln=1.0))['stay'], 0.0)
        self.assertEqual(self.comp(move=0, net=0.0, obs=_obs(alive=0.0))['stay'], 0.0)

    def test_telemetry_not_in_total(self):
        c = self.comp(move=3, net=0.0)
        keys = ('survival', 'death', 'bomb', 'graze', 'damage', 'win', 'shaping', 'stay')
        self.assertEqual(c['total_unscaled'], sum(c[k] for k in keys))

    def test_unknown_rule_rejected(self):
        cfg = EnvConfig(library_path='x', **{**REWARD_PRESETS['v2.2'], 'stay_rule': 'bogus'})
        with self.assertRaises(ValueError):
            reward_v2_components(cfg, survival_reward=1.0, graze_delta=0, boss_damage=0.0, death_delta=0,
                                 bombs_used_delta=0, won=False, terminated=False, move=0, pre_obs=_obs(),
                                 pre_scores=[0.0] * 18, post_scores=[0.0] * 18)


class Window(unittest.TestCase):
    def test_net_displacement_covers_exactly_w_frames(self):
        h = [(float(i), 0.0) for i in range(16)]   # pre-step x of the last 16 steps
        self.assertEqual(window_net_displacement(h, (16.0, 0.0), 16), 16.0)
        self.assertIsNone(window_net_displacement(h[:15], (16.0, 0.0), 16))

    def test_update_resets_on_death_and_caps_length(self):
        h = []
        nets = []
        for t in range(20):                    # alternate left/right: dither nets ~0
            x = 100.0 + (5.625 if t % 2 else 0.0)
            nets.append(update_stay_window(h, True, (x, 50.0), (100.0 + (0.0 if t % 2 else 5.625), 50.0), 16))
        self.assertEqual(len(h), 16)
        self.assertEqual(nets[:15], [None] * 15)
        self.assertTrue(all(n is not None and n < 5.625 for n in nets[15:]))
        self.assertIsNone(update_stay_window(h, False, (0.0, 0.0), (0.0, 0.0), 16))
        self.assertEqual(h, [])
        self.assertIsNone(update_stay_window(h, True, (240.0, 496.0), (240.0, 496.0), 16))
        self.assertEqual(len(h), 1)

    def test_steady_movement_never_fires(self):
        h = []
        for t in range(40):
            net = update_stay_window(h, True, (100.0 + 5.625 * t, 50.0), (100.0 + 5.625 * (t + 1), 50.0), 16)
            if net is not None:
                self.assertAlmostEqual(net, 16 * 5.625)


def d(*v):
    return dict(zip(S, v))


class Verdict(unittest.TestCase):
    M = e18.CONTROL_ARM_MEAN

    def test_constants(self):
        self.assertAlmostEqual(self.M, (1401.375 + 1982.25 + 1973.0) / 3)

    def test_supported(self):
        v, _ = e18.verdict(d(self.M, self.M, self.M), d(True, True, False), d(True, False, True), 0, True)
        self.assertEqual(v, 'SUPPORTED')

    def test_bombs_or_unjustified_block_support(self):
        self.assertEqual(e18.verdict(d(2000, 2000, 2000), d(1, 1, 1), d(1, 1, 1), 1, True)[0], 'INDETERMINATE')
        self.assertEqual(e18.verdict(d(2000, 2000, 2000), d(1, 1, 1), d(1, 0, 0), 0, True)[0], 'INDETERMINATE')

    def test_falsified_by_jitter_or_survival(self):
        self.assertEqual(e18.verdict(d(3000, 3000, 3000), d(0, 0, 0), d(1, 1, 1), 0, True)[0], 'FALSIFIED')
        lo = 0.9 * self.M - 0.01
        self.assertEqual(e18.verdict(d(lo, lo, lo), d(1, 1, 1), d(1, 1, 1), 0, True)[0], 'FALSIFIED')
        ok = 0.9 * self.M
        self.assertEqual(e18.verdict(d(ok, ok, ok), d(1, 1, 1), d(1, 1, 1), 0, True)[0], 'INDETERMINATE')

    def test_incomplete(self):
        self.assertEqual(e18.verdict(None, None, None, None, False)[0], 'INDETERMINATE')

    def test_fallback(self):
        self.assertEqual(e18.fallback('SUPPORTED', 3, 1.2), 'leave-one-out ablations start on v2.2')
        self.assertIn('trade-off', e18.fallback('INDETERMINATE', 2, 0.95))
        self.assertIn('not a reward loophole', e18.fallback('FALSIFIED', 0, 1.1))
        self.assertIsNone(e18.fallback('INDETERMINATE', 1, 1.1))


class Helpers(unittest.TestCase):
    def test_budget(self):
        self.assertTrue(e18.budget_ok(1_180_000, 10_000))
        self.assertFalse(e18.budget_ok(1_180_001, 10_000))

    def test_stay_telemetry(self):
        rows = [{'steps': 512, 'reward_components': {'tele_v22_stay_fired': 256.0, 'tele_v21_stay_would_fire': 51.2,
                                                     'tele_v22_window_full': 512.0}},
                {'steps': 1024, 'reward_components': {'tele_v22_stay_fired': 0.0, 'tele_v21_stay_would_fire': 0.0,
                                                      'tele_v22_window_full': 500.0}}]
        t = e18.stay_telemetry(rows)
        self.assertEqual(t['decisions'], 1024)
        self.assertAlmostEqual(t['v22_fired_share'], 0.25)
        self.assertEqual(t['v22_fired_share_curve'], [0.5, 0.0])
        self.assertAlmostEqual(t['v21_counterfactual_share'], 0.05)

    def test_detcheck_compare(self):
        rows = [{'steps': 512 * (i + 1), 'x': i} for i in range(40)]
        self.assertTrue(e18.detcheck_compare(rows, [dict(r) for r in rows])['identical'])
        bad = [dict(r) for r in rows]
        bad[7]['x'] = -1
        r = e18.detcheck_compare(rows, bad)
        self.assertEqual((r['identical'], r['first_mismatch_row'], r['mismatch_keys']), (False, 8, ['x']))

    def test_component_share(self):
        self.assertAlmostEqual(e18.component_share({'survival': 900.0, 'stay': -100.0}, 'stay'), 0.1)


@unittest.skipUnless(HAS_NUMPY and (EVIDENCE / 'result.json').exists(), 'needs numpy + committed E18 evidence')
class Recompute(unittest.TestCase):
    def test_recompute_reproduces_result(self):
        import shutil
        import tempfile
        committed = json.loads((EVIDENCE / 'result.json').read_text())
        with tempfile.TemporaryDirectory() as td:
            dst = pathlib.Path(td) / 'ev'
            shutil.copytree(EVIDENCE, dst)
            again = json.loads(json.dumps(e18.finalize(dst), sort_keys=True))
        self.assertEqual(again, committed)


if __name__ == '__main__':
    unittest.main()
