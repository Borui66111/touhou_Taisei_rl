"""Tests for M29 / E19 (research/rsi/e19_aux_only.py) and torch_ppo's opt-in policy_loss_coef.
Pure tests need only the stdlib; model tests run where numpy + torch are installed (CI torch step)."""
import importlib.util
import json
import pathlib
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import e19_aux_only as e19  # noqa: E402
from test_e15_ppo_action_repeat import FakeEnv  # noqa: E402

HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('numpy') is not None
HAS_NUMPY = importlib.util.find_spec('numpy') is not None
EVIDENCE = HERE / 'evidence' / 'e19_aux_only_20261130'
P = e19.PARENTS


def d(*v):
    return dict(zip(P, v))


class Constants(unittest.TestCase):
    def test_spec(self):
        self.assertEqual((e19.POLICY_LOSS_COEF, e19.ENTROPY_COEF, e19.SUPPORT_REL, e19.BUDGET), (0.0, 0.0, 0.05, 800_000))
        self.assertEqual(e19.CONTROL_MEANS, d(6509.6875, 5125.6875, 6102.5625))
        self.assertEqual(e19.MASKED_PARENT, d(5171.625, 5320.3125, 5314.5))
        self.assertEqual(e19.EVAL_SEEDS, list(range(42152, 42168)))
        self.assertEqual(e19.MASKOFF_SEEDS, list(range(42152, 42160)))
        self.assertFalse(set(e19.EVAL_SEEDS) & e19.SEALED)

    def test_control_means_match_committed_e17(self):
        r = json.loads((e19.E17_DIR / 'result.json').read_text())
        self.assertEqual({p: r['candidates'][e19.ctrl(p)]['mean_alive'] for p in P}, e19.CONTROL_MEANS)


class Verdict(unittest.TestCase):
    def test_supported(self):
        v, ev = e19.verdict(d(5000, 5000, 5000), d(5600, 5300, 4900), 0, True)
        self.assertEqual(v, 'SUPPORTED')
        self.assertEqual(ev['aux_teacher_beats_aux_only_parents'], 2)

    def test_needs_two_of_three(self):
        v, _ = e19.verdict(d(5000, 5000, 5000), d(6500, 4990, 4990), 0, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_bombs_block(self):
        v, _ = e19.verdict(d(5000, 5000, 5000), d(6000, 6000, 6000), 1, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_falsified(self):
        self.assertEqual(e19.verdict(d(5000, 5000, 5000), d(5000, 5000, 5000), 0, True)[0], 'FALSIFIED')
        self.assertEqual(e19.verdict(d(5000, 5000, 5000), d(5200, 4800, 4900), 0, True)[0], 'FALSIFIED')

    def test_between(self):
        self.assertEqual(e19.verdict(d(5000, 5000, 5000), d(5100, 5100, 5100), 0, True)[0], 'INDETERMINATE')

    def test_incomplete(self):
        self.assertEqual(e19.verdict(d(5000, 5000, 5000), d(9000, 9000, 9000), 0, False)[0], 'INDETERMINATE')
        self.assertEqual(e19.verdict({48500: 5000}, d(9000, 9000, 9000), 0, True)[0], 'INDETERMINATE')

    def test_change_direction(self):
        _, ev = e19.verdict(d(4000, 5000, 5000), d(5000, 5000, 5000), 0, True)
        self.assertAlmostEqual(ev['change_teacher_vs_aux_only']['48500'], 0.25)


class Helpers(unittest.TestCase):
    def test_compare_rows(self):
        n, same, first = e19.compare_rows([{'a': 1, 'b': 2}, {'a': 1, 'b': 3}], [{'b': 2, 'a': 1}, {'a': 1, 'b': 4}, {}])
        self.assertEqual((n, same), (2, 1))
        self.assertEqual(first, {'row': 1, 'keys': ['b']})

    def test_card_worst_case(self):
        b = e19.card_worst_case(140_832, {47001: 5000, 47002: 300}, 100)
        self.assertEqual(b['total'], 140_832 + 160_000 + 80_000 + 5_300 + 108_000)
        self.assertLessEqual(b['total'], e19.BUDGET)

    def test_patched_train_injects(self):
        seen = []

        def orig(cfg, **kw):
            seen.append(kw)
            return 'ok'
        f = e19.patched_train(orig, entropy_coef=0.0, policy_loss_coef=0.0)
        self.assertEqual(f('cfg', entropy_coef=0.0, total_steps=10, seed=1), 'ok')
        self.assertEqual(seen[0]['policy_loss_coef'], 0.0)
        self.assertEqual(f.calls, [{'entropy_coef': 0.0, 'policy_loss_coef': 0.0, 'total_steps': 10, 'seed': 1}])
        with self.assertRaises(RuntimeError):
            f('cfg', entropy_coef=0.01, total_steps=10, seed=1)
        with self.assertRaises(RuntimeError):
            f('cfg', entropy_coef=0.0, policy_loss_coef=1.0, total_steps=10, seed=1)


@unittest.skipUnless(HAS_TORCH, 'torch not installed')
class TorchPolicyLossCoef(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from native_rl import torch_ppo
        self.tp, self.np = torch_ppo, np
        self.saved = (torch_ppo.TaiseiEnv, torch_ppo.skill_features, torch_ppo.movement_action_mask,
                      torch_ppo.checkpoint, torch_ppo._skill_action_mask_for_obs)
        torch_ppo._skill_action_mask_for_obs = lambda obs: [True, True, True]
        torch_ppo.TaiseiEnv = FakeEnv
        torch_ppo.skill_features = lambda obs: np.array([obs['t'] % 7, 1.0, 0.5, -0.5], dtype=np.float32)
        torch_ppo.movement_action_mask = lambda obs: [True] + [obs['t'] % 3 != 0] + [True] * 16
        torch_ppo.checkpoint = lambda *a, **k: None

    def tearDown(self):
        (self.tp.TaiseiEnv, self.tp.skill_features, self.tp.movement_action_mask,
         self.tp.checkpoint, self.tp._skill_action_mask_for_obs) = self.saved

    def train(self, **kw):
        import torch
        from native_rl.env import EnvConfig
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as dd:
            log = pathlib.Path(dd) / 'log.jsonl'
            self.tp.train(EnvConfig(library_path='fake', max_frames=10_000), outfile=str(pathlib.Path(dd) / 'm.pt'),
                          rollout_steps=8, total_steps=32, seed=48800, gamma=0.999, log_path=str(log),
                          policy_type='skill', skill_action_mask=True, movement_mask=True,
                          force_skill_none=True, game_seed_base=47000, critic_warmup=8, **kw)
            return [json.loads(x) for x in log.read_text().splitlines()]

    def test_default_coef_is_bit_identical(self):
        self.assertEqual(self.train(), self.train(policy_loss_coef=1.0))
        self.assertEqual(self.train(entropy_coef=0.0), self.train(entropy_coef=0.0, policy_loss_coef=1.0))

    def test_zero_coef_changes_only_after_warmup(self):
        base = self.train()
        off = self.train(policy_loss_coef=0.0, entropy_coef=0.0)
        self.assertEqual(base[0], off[0])            # critic-only warm-up rollout identical
        self.assertTrue(base[0]['critic_only'])
        self.assertNotEqual(base[1:], off[1:])

    def _rollout(self, n=32):
        np = self.np
        rng = np.random.default_rng(3)
        return {'states': [rng.normal(size=4).astype(np.float32) for _ in range(n)],
                'actions': [[int(rng.integers(18)), 0] for _ in range(n)],
                'logprobs': [-2.9] * n, 'rewards': list(rng.normal(size=n)), 'values': [0.0] * n,
                'next_values': [0.0] * n, 'terminated': [False] * n, 'truncated': [False] * n,
                'movement_masks': [[True] * 18] * n, 'skill_masks': [[True, False, False]] * n}

    def _opt(self, **kw):
        import torch
        from native_rl.torch_ppo import SkillActorCritic, optimize
        torch.manual_seed(0)
        self.np.random.seed(0)
        model = SkillActorCritic(4)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        stats = optimize(model, opt, self._rollout(), gamma=0.999, extra_stats=True, **kw)
        after = model.state_dict()
        changed = {k for k in before if not torch.equal(before[k], after[k])}
        return changed, stats, after

    def test_zero_coef_freezes_actor_head_without_aux(self):
        changed, stats, _ = self._opt(policy_loss_coef=0.0, entropy_coef=0.0)
        self.assertFalse([k for k in changed if k.startswith('actor.')])
        self.assertTrue([k for k in changed if k.startswith('critic.')])
        self.assertTrue(stats['policy_loss'] == stats['policy_loss'])   # reported, not NaN
        changed1, _, _ = self._opt(entropy_coef=0.0)
        self.assertTrue([k for k in changed1 if k.startswith('actor.')])

    def test_explicit_one_equals_default_in_optimize(self):
        import torch
        _, s0, a0 = self._opt()
        _, s1, a1 = self._opt(policy_loss_coef=1.0)
        self.assertEqual(s0, s1)
        self.assertTrue(all(torch.equal(a0[k], a1[k]) for k in a0))


@unittest.skipUnless((EVIDENCE / 'result.json').exists() and HAS_NUMPY, 'E19 evidence not committed yet or numpy missing')
class Recompute(unittest.TestCase):
    def test_committed_result_reproduces(self):
        committed = json.loads((EVIDENCE / 'result.json').read_text())
        with tempfile.TemporaryDirectory() as dd:
            dst = pathlib.Path(dd) / 'e19'
            shutil.copytree(EVIDENCE, dst)
            again = e19.aggregate(dst)
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(committed, sort_keys=True))


if __name__ == '__main__':
    unittest.main()
