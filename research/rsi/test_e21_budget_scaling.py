"""Tests for M30 / E21 (research/rsi/e21_budget_scaling.py) and torch_ppo's opt-in init_optimizer.
Pure tests need only the stdlib; model tests run where numpy + torch are installed (CI torch step)."""
import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import e21_budget_scaling as e21  # noqa: E402

HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('numpy') is not None
P = e21.PARENTS
EVIDENCE = HERE / 'evidence' / 'e21_budget_scaling_20261201'


def d(*v):
    return dict(zip(P, v))


class Constants(unittest.TestCase):
    def test_spec(self):
        self.assertEqual((e21.PHASE, e21.N_PHASES, e21.PPO_DECISIONS), (25_088, 12, 301_056))
        self.assertEqual(e21.LC_STEPS, (100_352, 200_704))
        self.assertEqual(e21.PPO_DECISIONS % e21.ROLLOUT, 0)
        self.assertTrue(all(s % e21.ROLLOUT == 0 for s in e21.LC_STEPS))
        self.assertEqual((e21.SUPPORT_REL, e21.REGRESS_REL, e21.BUDGET, e21.TOTAL_BUDGET),
                         (0.05, -0.10, 1_000_000, 6_000_000))
        self.assertEqual(e21.EVAL_SEEDS, list(range(42152, 42168)))
        self.assertEqual(e21.MASKOFF_SEEDS, list(range(42152, 42160)))
        self.assertTrue(set(e21.LC_SEEDS) <= set(e21.EVAL_SEEDS))
        self.assertFalse(set(e21.EVAL_SEEDS) & e21.SEALED)
        self.assertEqual(e21.SOURCE['TEACHER'][2:4], (0.01, 1.0))
        self.assertEqual(e21.SOURCE['ONLY'][2:4], (0.0, 0.0))
        self.assertEqual(e21.LAUNCH_NOT_BEFORE_UTC.isoformat(), '2026-11-30T16:00:00+00:00')

    def test_start_means_and_checkpoints_match_committed(self):
        for arm in e21.ARMS:
            r = json.loads((e21.SOURCE[arm][0] / 'result.json').read_text())
            sums = dict(reversed(l.split('  ', 1)) for l in (e21.SOURCE[arm][0] / 'SHA256SUMS').read_text().splitlines())
            for p in P:
                name = e21.SOURCE[arm][1].format(p)
                self.assertEqual(r['candidates'][name]['mean_alive'], e21.START_MEANS[arm][p])
                self.assertEqual(sums[f'{name}/model.pt'], e21.START_SHA256[arm][p])


class Pure(unittest.TestCase):
    def test_verdict(self):
        s = d(1000.0, 1000.0, 1000.0)
        self.assertEqual(e21.verdict(d(1100.0, 1060.0, 1000.0), s, True)[0], 'SUPPORTED')      # +5.33%, 2/3 up
        self.assertEqual(e21.verdict(d(1200.0, 1100.0, 880.0), s, True)[0], 'INDETERMINATE')   # one < -10%
        self.assertEqual(e21.verdict(d(1200.0, 1000.0, 1000.0), s, True)[0], 'INDETERMINATE')  # 1/3 up
        self.assertEqual(e21.verdict(d(1000.0, 1000.0, 1000.0), s, True)[0], 'FALSIFIED')      # mean 0
        self.assertEqual(e21.verdict(d(900.0, 1050.0, 1040.0), s, True)[0], 'FALSIFIED')       # mean < 0
        self.assertEqual(e21.verdict(d(1100.0, 1060.0, 1000.0), s, False)[0], 'INDETERMINATE')
        self.assertEqual(e21.verdict({48500: 2000.0}, s, True)[0], 'INDETERMINATE')

    def test_seed_base(self):
        self.assertEqual(e21.seed_base(61), 47061)
        with self.assertRaises(ValueError):
            e21.seed_base(700)

    def test_episodes_in_order(self):
        log = [{'ep': 47001, 'k': 0}, {'ep': 47001, 'k': 1}, {'ep': 47000, 'k': 0}]
        self.assertEqual(list(e21.episodes_in_order(log)), [47001, 47000])
        with self.assertRaises(ValueError):
            e21.episodes_in_order([{'ep': 1, 'k': 0}, {'ep': 1, 'k': 2}])

    def test_qa9_summary(self):
        rows = [{'updates': 1, 'grad_telemetry': {'clip_factor_mean': 0.1, 'clipped_share': 1.0}},
                {'updates': 2, 'grad_telemetry': {'clip_factor_mean': 0.3, 'clipped_share': 0.5}}]
        norms = [{'update': 1, 'norm': 2.0}, {'update': 2, 'norm': 4.0}, {'update': 2, 'norm': 6.0}]
        q = e21.qa9_summary(rows, norms)
        self.assertAlmostEqual(q['clip_factor_median'], 0.2)
        self.assertEqual(q['aux_grad_norm_median'], 4.0)
        self.assertAlmostEqual(q['effective_aux_step_median'], 1.2)
        self.assertEqual(q['aux_minibatches'], 3)

    def test_worst_case(self):
        self.assertEqual(e21.worst_case(500_000, 'maskoff'), 580_000)
        self.assertEqual(e21.worst_case(500_000, 'lc'), 580_000)


@unittest.skipUnless(HAS_TORCH, 'needs numpy + torch')
class Torch(unittest.TestCase):
    def _ckpt(self, tmp, lr=1e-4):
        import torch
        from native_rl import torch_ppo
        from native_rl.env import EnvConfig
        torch.manual_seed(0)
        m = torch_ppo.SkillActorCritic(546)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        for _ in range(3):
            opt.zero_grad()
            sum(o.sum() for o in m(torch.randn(4, 546))).backward()
            opt.step()
        p = pathlib.Path(tmp) / 'src.pt'
        torch_ppo.checkpoint(m, opt, p, EnvConfig(library_path='unused.so'), 3, 1536)
        return p, opt

    def test_restore_init_optimizer(self):
        import torch
        from native_rl import torch_ppo
        with tempfile.TemporaryDirectory() as tmp:
            p, opt = self._ckpt(tmp)
            m2 = torch_ppo.SkillActorCritic(546)
            o2 = torch.optim.Adam(m2.parameters(), lr=1e-4)
            torch_ppo._restore_init_optimizer(o2, str(p), 1e-4)
            a, b = opt.state_dict(), o2.state_dict()
            self.assertEqual(a['param_groups'], b['param_groups'])
            for k in a['state']:
                for key in ('step', 'exp_avg', 'exp_avg_sq'):
                    self.assertTrue(torch.equal(a['state'][k][key], b['state'][k][key]))
            o3 = torch.optim.Adam(torch_ppo.SkillActorCritic(546).parameters(), lr=3e-4)
            with self.assertRaises(ValueError):
                torch_ppo._restore_init_optimizer(o3, str(p), 3e-4)

    def test_train_refuses_init_optimizer_without_init(self):
        from native_rl import torch_ppo
        from native_rl.env import EnvConfig
        with self.assertRaises(ValueError):
            torch_ppo.train(EnvConfig(library_path='unused.so'), init_optimizer=True)
        with self.assertRaises(ValueError):
            torch_ppo.train(EnvConfig(library_path='unused.so'), init='x.pt', resume='y.pt', init_optimizer=True)

    def test_aux_with_norms_leaves_grads_and_loss_unchanged(self):
        import torch
        from native_rl import torch_ppo
        torch.manual_seed(1)
        m = torch_ppo.SkillActorCritic(546)
        x = torch.randn(8, 546)
        y = torch.randint(0, 18, (8,))

        def fn(model):
            return torch.nn.functional.cross_entropy(model(x)[0], y), {'n': 8}
        store, counter = [], {'updates': 4}
        loss, info = e21.aux_with_norms(fn, store, counter)(m)
        self.assertTrue(all(q.grad is None for q in m.parameters()))
        loss.backward()
        ref = sum(float(q.grad.pow(2).sum()) for q in m.parameters() if q.grad is not None) ** 0.5
        self.assertAlmostEqual(store[0]['norm'], ref, places=5)
        self.assertEqual(store[0]['update'], 5)
        self.assertEqual(info, {'n': 8})


@unittest.skipUnless(HAS_TORCH and (EVIDENCE / 'result.json').exists(), 'needs the committed M30 evidence')
class Recompute(unittest.TestCase):
    def test_recompute(self):
        self.assertEqual(e21.recompute(type('A', (), {'evidence_dir': str(EVIDENCE)})()), 0)

    def test_qa14_posthoc_summary_reproduces(self):
        # brief 2026-12-01 report-only addition (post hoc): summary.json = summarize() of the per-candidate JSONs
        import json
        import m30_qa14_posthoc as q
        stored = json.loads((EVIDENCE / 'qa14_posthoc' / 'summary.json').read_text())
        self.assertEqual(json.dumps(q.summarize(EVIDENCE), sort_keys=True), json.dumps(stored, sort_keys=True))
        self.assertTrue(stored['all_start_equal_m52_committed'])


if __name__ == '__main__':
    unittest.main()
