"""Tests for M23 / E17 (research/rsi/e17_ppo_aux_oracle.py) and torch_ppo's opt-in aux_loss_fn / after_update.
Pure tests need only the stdlib; buffer/model tests run where numpy + torch are installed (CI torch step)."""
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
import e17_ppo_aux_oracle as e17  # noqa: E402
from test_e15_ppo_action_repeat import FakeEnv  # noqa: E402

HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('numpy') is not None
HAS_NUMPY = importlib.util.find_spec('numpy') is not None
EVIDENCE = HERE / 'evidence' / 'e17_ppo_aux_oracle_20261130'
P = e17.PARENTS


def d(*v):
    return dict(zip(P, v))


class Constants(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(e17.PHASE, 25_088)
        self.assertEqual(e17.PPO_DECISIONS, 100_352)
        self.assertEqual(e17.TOTAL_STEPS, 120_832)
        self.assertEqual((e17.WARMUP, e17.WARMUP_EXTEND), (20_000, (0.2, 20_000)))
        self.assertEqual((e17.LR, e17.GAMMA, e17.ENTROPY, e17.ROLLOUT), (1e-4, 0.999, 0.01, 512))
        self.assertEqual((e17.LAMBDA_AUX, e17.AUX_BATCH, e17.BUFFER_CAP), (1.0, 64, 200_000))
        self.assertEqual((e17.WINDOW, e17.HIT_RULE), (120, 'alive_drop'))
        self.assertTrue(set(e17.EVAL_SEEDS) <= e17.FORBIDDEN and not set(range(47000, 48000)) & e17.FORBIDDEN)

    def test_masked_parent_reference_matches_brief(self):
        ref = e17.masked_parent_reference()
        self.assertEqual([ref[p]['mean'] for p in P], [5171.625, 5320.3125, 5314.5])


class BoundaryLogic(unittest.TestCase):
    def info(self, start, critic_only, warm=20_000, total=e17.TOTAL_STEPS):
        return {'steps': start + 512, 'rollout_start': start, 'critic_only': critic_only, 'critic_warmup': warm,
                'total_steps': total}

    def run_schedule(self, extended):
        b = e17.Boundaries()
        warm, total, out, s = 20_000, e17.TOTAL_STEPS, [], 0
        while s < total:
            if extended and s == 20_480:
                warm, total = 40_000, total + 20_000
            co = s < warm
            name = b.check(self.info(s, co, warm, total))
            if name:
                out.append((name, s + 512))
            s += 512
        return out

    def test_plain(self):
        self.assertEqual(self.run_schedule(False),
                         [('warmup_end_20480', 20_480), ('ppo_phase_1', 45_568), ('ppo_phase_2', 70_656),
                          ('ppo_phase_3', 95_744)])

    def test_extended_warmup(self):
        self.assertEqual(self.run_schedule(True),
                         [('warmup_end_20480', 20_480), ('warmup_end_40448', 40_448), ('ppo_phase_1', 65_536),
                          ('ppo_phase_2', 90_624), ('ppo_phase_3', 115_712)])


def ep_rows(n, hits, ep=47000, g0=0, dead=()):
    """n decisions; hits at the given k (alive -> not alive); decisions in `dead` are not alive."""
    rows = []
    for k in range(n):
        alive = k not in dead
        rows.append({'ep': ep, 'k': k, 'g': g0 + k, 'alive': alive, 'post_alive': not (k in hits) and alive,
                     'pre_deaths': 0, 'post_deaths': 0})
    return rows


class PlanTargets(unittest.TestCase):
    def test_window_and_exclusion(self):
        eps = {47000: ep_rows(300, {200})}
        t, cost, n, drop = e17.plan_targets(eps, set(), 10 ** 9)
        self.assertEqual(t[47000], list(range(81, 201)))
        self.assertEqual((n, drop), (120, 0))
        self.assertEqual(cost, 120 * 540 + 201)
        done = {(47000, k) for k in range(81, 150)}
        t2, _, n2, _ = e17.plan_targets(eps, done, 10 ** 9)
        self.assertEqual(t2[47000], list(range(150, 201)))
        self.assertEqual(n2, 51)

    def test_cap_keeps_most_recent_hits(self):
        eps = {47000: ep_rows(300, {100}), 47001: ep_rows(300, {50}, ep=47001, g0=300)}
        # the hit of episode 47001 is the most recent globally (g = 350)
        t, cost, n, drop = e17.plan_targets(eps, set(), 51 * 540 + 51)
        self.assertEqual(list(t), [47001])
        self.assertEqual(t[47001], list(range(0, 51)))
        self.assertEqual(n, 101 + 51)
        self.assertEqual(drop, 101)


class Verdict(unittest.TestCase):
    J = d(True, True, False)

    def test_both_supported(self):
        v, ev = e17.verdict(d(0.08, 0.06, 0.04), d(0.0, 0.0, 0.01), self.J, 0, True, True)
        self.assertEqual(v, {'H23a': 'SUPPORTED', 'H23b': 'SUPPORTED'})

    def test_a_blocks(self):
        self.assertEqual(e17.verdict(d(0.2, 0.2, -0.11), d(0, 0, 0), self.J, 0, True, True)[0]['H23a'],
                         'INDETERMINATE')
        self.assertEqual(e17.verdict(d(0.08, 0.06, 0.04), d(0, 0, 0), d(True, False, False), 0, True, True)[0]['H23a'],
                         'INDETERMINATE')
        self.assertEqual(e17.verdict(d(0.08, 0.06, 0.04), d(0, 0, 0), self.J, 1, True, True)[0]['H23a'],
                         'INDETERMINATE')
        self.assertEqual(e17.verdict(d(0.3, -0.01, -0.02), d(0, 0, 0), self.J, 0, True, True)[0]['H23a'],
                         'INDETERMINATE')

    def test_a_falsified(self):
        self.assertEqual(e17.verdict(d(0.05, -0.05, 0.0), d(0, 0, 0), self.J, 0, True, True)[0]['H23a'], 'FALSIFIED')

    def test_b_rules(self):
        self.assertEqual(e17.verdict(d(0.1, 0.1, 0.1), d(0.1, 0.1, 0.1), self.J, 0, True, True)[0]['H23b'],
                         'FALSIFIED')
        self.assertEqual(e17.verdict(d(0.1, 0.1, 0.1), d(0.0, 0.0, 0.0), self.J, 0, False, True)[0]['H23b'],
                         'INDETERMINATE')
        self.assertEqual(e17.verdict(d(0.3, 0.0, 0.0), d(0.0, 0.01, 0.01), self.J, 0, True, True)[0]['H23b'],
                         'INDETERMINATE')   # +9.3 points but only 1/3 parents better
        self.assertEqual(e17.verdict(d(0.06, 0.06, 0.06), d(0.02, 0.02, 0.02), self.J, 0, True, True)[0]['H23b'],
                         'INDETERMINATE')   # +4 points

    def test_incomplete(self):
        self.assertEqual(e17.verdict(d(0.3, 0.3, 0.3), d(0, 0, 0), self.J, 0, True, False)[0],
                         {'H23a': 'INDETERMINATE', 'H23b': 'INDETERMINATE'})

    def test_mechanism(self):
        self.assertTrue(e17.mechanism_pass(0.15, 0.20))
        self.assertFalse(e17.mechanism_pass(0.16, 0.20))
        self.assertFalse(e17.mechanism_pass(None, 0.2))
        self.assertFalse(e17.mechanism_pass(0.0, 0.0))


@unittest.skipUnless(HAS_NUMPY, 'numpy not installed')
class Buffer(unittest.TestCase):
    def test_add_relabel_fifo(self):
        b = e17.AuxBuffer(cap=5)
        b.add(range(3), [[0.0]] * 3, [[True] * 18] * 3, [1, 2, 3])
        self.assertTrue(b.relabel(1, 9))
        self.assertEqual(b.Y.tolist(), [1, 9, 3])
        b.add(range(3, 7), [[1.0]] * 4, [[True] * 18] * 4, [4, 5, 6, 7])
        self.assertEqual(b.G.tolist(), [2, 3, 4, 5, 6])
        self.assertFalse(b.relabel(0, 1))
        self.assertEqual(len(b), 5)


@unittest.skipUnless(HAS_TORCH, 'torch not installed')
class TorchAuxHooks(unittest.TestCase):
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
                          rollout_steps=8, total_steps=24, seed=48800, gamma=0.999, log_path=str(log),
                          policy_type='skill', skill_action_mask=True, movement_mask=True,
                          force_skill_none=True, game_seed_base=47000, **kw)
            return [json.loads(x) for x in log.read_text().splitlines()]

    def test_default_path_unchanged_by_noop_hooks(self):
        base = self.train(critic_warmup=8)
        hooked = self.train(critic_warmup=8, after_update=lambda info: None)
        self.assertEqual(base, hooked)

    def test_hooks_called_and_aux_only_after_warmup(self):
        calls, infos = [], []

        def aux(model):
            calls.append(1)
            return None, {'n': 0}
        rows = self.train(critic_warmup=8, aux_loss_fn=aux, after_update=lambda i: infos.append(
            {k: i[k] for k in ('steps', 'rollout_start', 'critic_only', 'critic_warmup')}) or {'seen': i['steps']})
        self.assertEqual([i['critic_only'] for i in infos], [True, False, False])
        self.assertEqual([r['after_update'] for r in rows], [{'seen': 8}, {'seen': 16}, {'seen': 24}])
        # 4 epochs x 1 minibatch (8 decisions, batch 64) per non-critic rollout
        self.assertEqual(len(calls), 8)
        self.assertNotIn('aux', rows[0])
        self.assertEqual(rows[1]['aux']['minibatches'], 4)

    def test_aux_loss_moves_policy_toward_labels(self):
        import torch
        from native_rl.torch_ppo import SkillActorCritic
        np = self.np
        buf = e17.AuxBuffer()
        X = np.random.default_rng(0).normal(size=(256, 4)).astype(np.float32)
        M = np.ones((256, 18), bool)
        M[:, 5] = False      # label 5 is masked out -> excluded
        Y = np.full(256, 7)
        Y[:16] = 5
        buf.add(range(256), X, M, Y)
        fn = e17.aux_loss_factory(buf, np.random.default_rng(1))
        torch.manual_seed(0)
        model = SkillActorCritic(4)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        excl = 0
        for _ in range(60):
            loss, st = fn(model)
            excl += st['excluded_masked_label']
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertGreater(st['accuracy'], 0.95)
        self.assertGreater(excl, 0)
        self.assertLess(st['loss'], 0.5)

    def test_aux_summary(self):
        from native_rl.torch_ppo import _aux_summary
        s = _aux_summary([{'n': 2, 'loss': 1.0, 'accuracy': 0.5, 'excluded_masked_label': 1},
                          {'n': 6, 'loss': 3.0, 'accuracy': 1.0, 'excluded_masked_label': 0},
                          {'n': 0, 'excluded_masked_label': 2}])
        self.assertEqual(s, {'minibatches': 3, 'n': 8, 'loss': 2.5, 'accuracy': 0.875, 'excluded_masked_label': 3})


@unittest.skipUnless((EVIDENCE / 'result.json').exists() and HAS_NUMPY, 'E17 evidence not committed yet or numpy missing')
class Recompute(unittest.TestCase):
    def test_committed_result_reproduces(self):
        committed = json.loads((EVIDENCE / 'result.json').read_text())
        with tempfile.TemporaryDirectory() as dd:
            dst = pathlib.Path(dd) / 'e17'
            shutil.copytree(EVIDENCE, dst)
            again = e17.aggregate(dst)
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(committed, sort_keys=True))


if __name__ == '__main__':
    unittest.main()
