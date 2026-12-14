"""Tests for M15 / E14 (research/rsi/e14_ppo_core.py) and torch_ppo.CoreSkillActorCritic / RunningObsNorm.
Pure tests need only the stdlib; model tests run where torch is installed (CI torch step)."""
import importlib.util
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import e14_ppo_core as e14  # noqa: E402

HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('numpy') is not None


class Verdict(unittest.TestCase):
    def m(self, sh, co):
        return {'shared': dict(zip(e14.TRAIN_SEEDS, sh)), 'core': dict(zip(e14.TRAIN_SEEDS, co))}

    def gates(self, *g):
        return dict(zip(e14.TRAIN_SEEDS, g))

    def test_supported(self):
        v, _ = e14.verdict(self.m([1000, 1000, 1000], [1400, 1300, 1300]), self.gates('PASS', 'PASS', 'FAIL'), True)
        self.assertEqual(v, 'SUPPORTED')

    def test_gate_blocks_support(self):
        v, _ = e14.verdict(self.m([1000, 1000, 1000], [1400, 1400, 1400]), self.gates('PASS', 'FAIL', 'FAIL'), True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_falsified_ratio(self):
        v, _ = e14.verdict(self.m([1000, 1000, 1000], [1050, 1050, 1050]), self.gates('PASS', 'PASS', 'PASS'), True)
        self.assertEqual(v, 'FALSIFIED')

    def test_falsified_losses(self):
        v, _ = e14.verdict(self.m([1000, 1000, 1000], [3000, 990, 990]), self.gates('PASS', 'PASS', 'PASS'), True)
        self.assertEqual(v, 'FALSIFIED')

    def test_indeterminate_and_incomplete(self):
        v, _ = e14.verdict(self.m([1000, 1000, 1000], [1200, 1200, 1100]), self.gates('PASS', 'PASS', 'PASS'), True)
        self.assertEqual(v, 'INDETERMINATE')
        self.assertEqual(e14.verdict(None, None, False)[0], 'INDETERMINATE')


class Helpers(unittest.TestCase):
    def test_slope(self):
        rows = [{'steps': s, 'mean_finished_episode_alive_frames': 1000 + 0.001 * s} for s in range(0, 1_000_001, 50_000)]
        self.assertAlmostEqual(e14.last_quarter_slope(rows), 100.0, places=6)
        self.assertIsNone(e14.ols_slope([(1, 2)]))

    def test_diversity(self):
        d = e14.diversity({48800: [1, 2, 3], 48900: [1, 5, 3], 49000: [0, 0, 0]})
        self.assertEqual(d, {'48800_vs_48900': 2, '48800_vs_49000': 0, '48900_vs_49000': 0})

    def test_seed_partitions(self):
        self.assertFalse(set(e14.EVAL_SEEDS) & e14.SEALED)
        self.assertTrue(set(e14.EVAL_SEEDS) <= e14.DEV)
        self.assertNotIn(e14.GAME_SEED_BASE, e14.DEV | e14.SEALED)

    def test_v21_values(self):
        self.assertEqual((e14.V21_ENV['shaping_weight'], e14.V21_ENV['stay_penalty']), (250.0, -3.0))
        self.assertEqual((e14.GAMMA, e14.ENTROPY, e14.TRAIN_DECISIONS), (0.999, 0.01, 1_000_000))


@unittest.skipUnless(HAS_TORCH, 'torch not installed')
class CoreModel(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch
        from native_rl import torch_ppo
        self.np, self.torch, self.tp = np, torch, torch_ppo
        torch.manual_seed(0)

    def test_norm_matches_numpy_and_identity(self):
        np, torch = self.np, self.torch
        n = self.tp.RunningObsNorm(5)
        x = torch.randn(3, 5)
        self.assertTrue(torch.equal(n(x), x))  # count 0 -> identity
        rng = np.random.default_rng(1)
        a, b = rng.normal(3, 2, (40, 5)), rng.normal(-1, 0.5, (25, 5))
        n.update(a)
        n.update(b)
        allx = np.concatenate([a, b])
        np.testing.assert_allclose(n.mean.numpy(), allx.mean(0), rtol=1e-10)
        np.testing.assert_allclose(n.var.numpy(), allx.var(0), rtol=1e-10)
        self.assertEqual(float(n.count), 65.0)
        z = n(torch.as_tensor(allx, dtype=torch.float32))
        self.assertEqual(z.dtype, torch.float32)
        self.assertLess(abs(float(z.mean())), 1e-4)

    def test_forward_never_updates(self):
        m = self.tp.CoreSkillActorCritic(546)
        m.obs_norm.update(self.np.ones((4, 546)))
        before = {k: v.clone() for k, v in m.state_dict().items()}
        m.train()
        m(self.torch.randn(8, 546))
        m.eval()
        m(self.torch.randn(8, 546))
        for k, v in m.state_dict().items():
            self.assertTrue(self.torch.equal(v, before[k]), k)

    def test_separate_trunks(self):
        torch = self.torch
        m = self.tp.CoreSkillActorCritic(546)
        logits, skill, value = m(torch.randn(16, 546))
        self.assertEqual((tuple(logits.shape), tuple(skill.shape), tuple(value.shape)), ((16, 18), (16, 3), (16,)))
        value.sum().backward()
        self.assertTrue(all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in m.base.parameters()))
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.critic_base.parameters()))
        m.zero_grad()
        logits, _, _ = m(torch.randn(16, 546))
        logits.sum().backward()
        self.assertTrue(all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in m.critic_base.parameters()))
        self.assertIsInstance(m, self.tp.SkillActorCritic)

    def test_checkpoint_roundtrip(self):
        from native_rl.env import EnvConfig
        m = self.tp.CoreSkillActorCritic(546)
        m.obs_norm.update(self.np.random.default_rng(2).normal(size=(30, 546)))
        opt = self.torch.optim.Adam(m.parameters(), lr=3e-4)
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / 'm.pt'
            self.tp.checkpoint(m, opt, path, EnvConfig(library_path='x'), 1, 512,
                               skill_action_mask_version=self.tp.SKILL_ACTION_MASK_VERSION)
            m2, meta = self.tp.load_policy(str(path))
        self.assertEqual(meta['architecture'], 'core_v1')
        self.assertIsInstance(m2, self.tp.CoreSkillActorCritic)
        x = self.torch.randn(4, 546)
        m.eval()
        for a, b in zip(m(x), m2(x)):
            self.assertTrue(self.torch.allclose(a, b))

    def test_shared_checkpoint_unchanged(self):
        from native_rl.env import EnvConfig
        m = self.tp.SkillActorCritic(546)
        opt = self.torch.optim.Adam(m.parameters(), lr=3e-4)
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / 'm.pt'
            self.tp.checkpoint(m, opt, path, EnvConfig(library_path='x'), 1, 512)
            blob = self.torch.load(path, weights_only=False)
            m2, _ = self.tp.load_policy(str(path))
        self.assertNotIn('architecture', blob)
        self.assertIs(type(m2), self.tp.SkillActorCritic)

    def test_critic_only_includes_critic_trunk(self):
        """optimize(critic_only=True) must train critic_base and leave the actor untouched."""
        np, torch = self.np, self.torch
        m = self.tp.CoreSkillActorCritic(546)
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        n = 64
        rollout = {'states': list(np.random.default_rng(3).normal(size=(n, 546)).astype(np.float32)),
                   'actions': [(0, 0)] * n, 'logprobs': [0.0] * n, 'values': [0.0] * n,
                   'rewards': [1.0] * n, 'next_values': [0.0] * n, 'terminated': [False] * n,
                   'truncated': [False] * n}
        base0 = [p.clone() for p in m.base.parameters()]
        cb0 = [p.clone() for p in m.critic_base.parameters()]
        self.tp.optimize(m, opt, rollout, critic_only=True, extra_stats=True)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(base0, m.base.parameters())))
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(cb0, m.critic_base.parameters())))


if __name__ == '__main__':
    unittest.main()
