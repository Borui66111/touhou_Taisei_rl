"""Tests for M18 / E15 (research/rsi/e15_ppo_action_repeat.py) and the torch_ppo action-repeat path
(repeat_step, gae discounts, train(action_repeat=k), evaluate(action_repeat=k), grad telemetry).
Pure tests need only the stdlib; model tests run where torch is installed (CI torch step)."""
import importlib.util
import math
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import e15_ppo_action_repeat as e15  # noqa: E402

HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('numpy') is not None
S = e15.TRAIN_SEEDS


class Verdict(unittest.TestCase):
    def d(self, *v):
        return dict(zip(S, v))

    def test_supported(self):
        v, _ = e15.verdict(self.d(1400, 1300, 1300), self.d(1000, 1000, 1000), self.d('PASS', 'PASS', 'FAIL'), 0, True)
        self.assertEqual(v, 'SUPPORTED')

    def test_bombs_block_support(self):
        v, _ = e15.verdict(self.d(1400, 1400, 1400), self.d(1000, 1000, 1000), self.d('PASS', 'PASS', 'PASS'), 1, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_gate_blocks_support(self):
        v, _ = e15.verdict(self.d(1400, 1400, 1400), self.d(1000, 1000, 1000), self.d('PASS', 'FAIL', 'FAIL'), 0, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_one_loss_blocks_support(self):
        v, _ = e15.verdict(self.d(2000, 2000, 990), self.d(1000, 1000, 1000), self.d('PASS', 'PASS', 'PASS'), 0, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_falsified_ratio(self):
        v, _ = e15.verdict(self.d(1050, 1050, 1050), self.d(1000, 1000, 1000), self.d('PASS', 'PASS', 'PASS'), 0, True)
        self.assertEqual(v, 'FALSIFIED')

    def test_falsified_losses(self):
        v, _ = e15.verdict(self.d(3000, 990, 990), self.d(1000, 1000, 1000), self.d('PASS', 'PASS', 'PASS'), 0, True)
        self.assertEqual(v, 'FALSIFIED')

    def test_incomplete(self):
        self.assertEqual(e15.verdict(None, None, None, None, False)[0], 'INDETERMINATE')

    def test_e14_control_values(self):
        import json
        r = json.loads((e15.E14_DIR / 'result.json').read_text())
        self.assertEqual([r['means']['shared'][str(s)] for s in S], [1585.25, 2012.875, 2689.875])


class Pure(unittest.TestCase):
    def test_detcheck_compare(self):
        rows = [{'steps': 512 * (i + 1), 'x': i} for i in range(40)]
        self.assertTrue(e15.detcheck_compare(rows, [dict(r) for r in rows])['identical'])
        bad = [dict(r) for r in rows]
        bad[7]['x'] = 0.5
        out = e15.detcheck_compare(rows, bad)
        self.assertFalse(out['identical'])
        self.assertEqual(out['first_mismatch_row'], 8)
        self.assertEqual(out['mismatch_keys'], ['x'])
        self.assertFalse(e15.detcheck_compare(rows[:10], rows)['identical'])

    def test_decision_rows_and_mask_intervention(self):
        rows = []
        for f in range(10):
            d, i = divmod(f, 4)
            rows.append({'seed': 1, 'episode_index': 0, 'action_index': f, 'decision_index': d,
                         'repeat_index': i, 'mask_intervened': d == 1})
        dr = e15.decision_rows(rows)
        self.assertEqual([r['action_index'] for r in dr], [0, 1, 2])
        self.assertEqual(rows[4]['action_index'], 4)  # input not mutated
        mi = e15.mask_intervention(rows)
        self.assertEqual((mi['decisions'], mi['intervened']), (3, 1))

    def test_last_quarter_slope_uses_frames(self):
        rows = [{'frames': f, 'steps': f // 4, 'mean_finished_episode_alive_frames': 1000 + f / 1000}
                for f in range(0, 1_000_001, 50_000)]
        self.assertAlmostEqual(e15.last_quarter_slope(rows), 100.0)

    def test_grad_summary(self):
        g = {'actor_norm_mean': 1.0, 'critic_norm_mean': 4.0, 'shared_norm_mean': 2.0, 'total_norm_mean': 5.0,
             'clip_factor_mean': 0.1, 'clipped_share': 1.0, 'clip_factor_min': 0.05}
        s = e15.grad_summary([{'grad_telemetry': g}] * 20 + [{}])
        self.assertEqual(s['updates'], 20)
        self.assertAlmostEqual(s['critic_over_actor_norm_ratio_mean'], 4.0)
        self.assertIsNone(e15.grad_summary([{}]))


EVIDENCE = HERE / 'evidence' / 'e15_ppo_action_repeat_20261129'


@unittest.skipUnless((EVIDENCE / 'result.json').exists(), 'E15 evidence not committed yet')
class Recompute(unittest.TestCase):
    def test_committed_result_reproduces(self):
        import json
        import shutil
        committed = json.loads((EVIDENCE / 'result.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            dst = pathlib.Path(d) / 'e15'
            shutil.copytree(EVIDENCE, dst)
            again = json.loads(json.dumps(e15.finalize(dst), sort_keys=True))
        self.assertEqual(again, committed)
        self.assertEqual(committed['verdict'], 'FALSIFIED')
        self.assertTrue(committed['detcheck']['identical'])


# ------------------------------------------------------------------ fake env (torch tests)
class FakeEnv:
    """Deterministic fake: per-frame reward r_t = 1 + 0.01 t (t = global frame index), alive flag
    True; terminates at frame `term_at` of each episode; obs carries the frame counter."""
    frames_log = []

    def __init__(self, cfg, term_at=11):
        self.cfg, self.term_at, self.t, self.ep_t = cfg, term_at, 0, 0
        FakeEnv.frames_log = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def _obs(self):
        return {'skill_state': [True, 0, 0, 0, 0, 0, 0, 0, 0], 't': self.t}

    def reset(self, seed=None):
        self.ep_t = 0
        return self._obs(), {}

    def step(self, action):
        r = 1.0 + 0.01 * self.t
        FakeEnv.frames_log.append((self.t, action, r))
        self.t += 1
        self.ep_t += 1
        term = self.ep_t >= self.term_at
        info = {'won': False, 'death_delta': int(term), 'graze_delta': 0, 'frames': self.ep_t,
                'reward_components': {'survival': 1.0, 'shaping': 0.01 * (self.t - 1)}, 'digest': 'x'}
        return self._obs(), r, term, False, info


@unittest.skipUnless(HAS_TORCH, 'torch not installed')
class TorchRepeat(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from native_rl import torch_ppo
        self.tp, self.np = torch_ppo, np
        self.saved = (torch_ppo.TaiseiEnv, torch_ppo.skill_features, torch_ppo.movement_action_mask,
                      torch_ppo.checkpoint, torch_ppo.optimize, torch_ppo._skill_action_mask_for_obs)
        torch_ppo._skill_action_mask_for_obs = lambda obs: [True, True, True]
        torch_ppo.TaiseiEnv = FakeEnv
        torch_ppo.skill_features = lambda obs: np.array([obs['t'] % 7, 1.0, 0.5, -0.5], dtype=np.float32)
        self.mask_calls = []

        def mask(obs):
            self.mask_calls.append(obs['t'])
            return [True] * 18
        torch_ppo.movement_action_mask = mask
        torch_ppo.checkpoint = lambda *a, **k: None
        self.rollouts = []
        real = self.saved[4]

        def capture(model, opt, rollout, **kw):
            self.rollouts.append({k: [x.tolist() if hasattr(x, 'tolist') else x for x in v]
                                  for k, v in rollout.items()})
            return real(model, opt, rollout, **kw)
        torch_ppo.optimize = capture

    def tearDown(self):
        (self.tp.TaiseiEnv, self.tp.skill_features, self.tp.movement_action_mask,
         self.tp.checkpoint, self.tp.optimize, self.tp._skill_action_mask_for_obs) = self.saved

    def cfg(self):
        from native_rl.env import EnvConfig
        return EnvConfig(library_path='fake', max_frames=10_000)

    def train(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            log = pathlib.Path(d) / 'log.jsonl'
            self.tp.train(self.cfg(), outfile=str(pathlib.Path(d) / 'm.pt'), rollout_steps=8, seed=48800,
                          gamma=0.999, log_path=str(log), policy_type='skill', skill_action_mask=True,
                          movement_mask=True, force_skill_none=True, game_seed_base=47000, **kw)
            import json
            return [json.loads(x) for x in log.read_text().splitlines()]

    def test_repeat_step_k1_equals_step(self):
        a = FakeEnv(None)
        b = FakeEnv(None)
        o1, r1, t1, u1, _ = a.step((3, 0))
        o2, r2, t2, u2, _, n, infos, alive = self.tp.repeat_step(b, (3, 0), 1, 0.999)
        self.assertEqual((o1, r1, t1, u1), (o2, r2, t2, u2))
        self.assertEqual((n, len(infos), alive), (1, 1, 1))

    def test_repeat_step_sum_and_early_stop(self):
        env = FakeEnv(None, term_at=6)
        _, R, term, _, _, n, _, _ = self.tp.repeat_step(env, 5, 4, 0.9)
        self.assertEqual(n, 4)
        self.assertAlmostEqual(R, sum(0.9 ** i * (1 + 0.01 * i) for i in range(4)), places=12)
        self.assertFalse(term)
        _, R2, term2, _, _, n2, _, _ = self.tp.repeat_step(env, 5, 4, 0.9)
        self.assertEqual(n2, 2)  # frames 4, 5; terminal at episode frame 6
        self.assertTrue(term2)
        self.assertAlmostEqual(R2, (1 + 0.04) + 0.9 * (1 + 0.05), places=12)

    def test_shaping_telescopes(self):
        g, phi = 0.999, [0.0, -3.0, -2.5, -7.0, -1.0]

        class PotEnv(FakeEnv):
            def step(self, action):
                i = self.t
                self.t += 1
                return {'skill_state': [True], 't': self.t}, g * phi[i + 1] - phi[i], False, False, {}
        _, R, *_ = self.tp.repeat_step(PotEnv(None), 0, 4, g)
        self.assertAlmostEqual(R, g ** 4 * phi[4] - phi[0], places=12)

    def test_gae_discounts_none_and_constant_equal(self):
        rng = self.np.random.default_rng(0)
        r, v, nv = rng.normal(size=20), rng.normal(size=20), rng.normal(size=20)
        term = [i == 9 for i in range(20)]
        trunc = [i == 15 for i in range(20)]
        a1, r1 = self.tp.gae(r, v, nv, term, trunc, gamma=0.996, lam=0.95)
        a2, r2 = self.tp.gae(r, v, nv, term, trunc, gamma=0.5, lam=0.95, discounts=[0.996] * 20)
        self.assertTrue(self.np.array_equal(a1, a2))
        self.assertTrue(self.np.array_equal(r1, r2))

    def test_gae_truncation_uses_own_discount(self):
        a, _ = self.tp.gae([1.0], [0.0], [10.0], [False], [True], gamma=0.9, lam=0.95, discounts=[0.5])
        self.assertAlmostEqual(float(a[0]), 1.0 + 0.5 * 10.0, places=6)

    def test_train_k1_rollout_is_per_frame(self):
        rows = self.train(total_steps=24)
        b = self.rollouts[0]
        self.assertNotIn('discounts', b)
        self.assertNotIn('frames', rows[0])
        log = FakeEnv.frames_log
        self.assertEqual(len(log), 24)
        self.assertEqual(b['rewards'], [x[2] for x in log[:8]])
        self.assertEqual([a[0] for a in b['actions']], [x[1][0] for x in log[:8]])
        # W-1 fixed (supervisor Cycle 8): the rollout masks are computed on the current observation.
        self.assertEqual(self.mask_calls[:8], list(range(8)))

    def test_train_k1_legacy_stale_mask_obs_reproduces_w1(self):
        # legacy_stale_mask_obs=True reproduces the pre-fix defect W-1 (M18 finding): masks computed on
        # the run's first reset observation (frame counter 0) at every step; rewards/actions path unchanged.
        rows = self.train(total_steps=24, legacy_stale_mask_obs=True)
        self.assertEqual(self.mask_calls, [0] * 24)
        self.assertEqual(rows[-1]['steps'], 24)

    def test_w1_fix_changes_only_the_mask_input(self):
        import torch
        torch.manual_seed(0)
        r1 = self.train(total_steps=16)
        roll1, log1 = self.rollouts, list(FakeEnv.frames_log)
        self.rollouts, self.mask_calls = [], []
        torch.manual_seed(0)
        r2 = self.train(total_steps=16, legacy_stale_mask_obs=True)
        # the fake mask is all-True, so with identical masks the runs must be identical
        self.assertEqual(r1, r2)
        self.assertEqual(roll1, self.rollouts)
        self.assertEqual(log1, FakeEnv.frames_log)

    def test_train_k1_default_equals_explicit(self):
        import torch
        torch.manual_seed(0)
        r1 = self.train(total_steps=16)
        roll1 = self.rollouts
        self.rollouts = []
        r2 = self.train(total_steps=16, action_repeat=1)
        self.assertEqual(r1, r2)
        self.assertEqual(roll1, self.rollouts)

    def test_train_k4_rewards_discounts_mask_budget(self):
        rows = self.train(total_steps=40, action_repeat=4, frame_budget=40, grad_telemetry=True)
        log = FakeEnv.frames_log
        self.assertEqual(sum(len(x['rewards']) for x in self.rollouts), len(rows[-1:]) and rows[-1]['steps'])
        self.assertEqual(rows[-1]['frames'], len(log))
        self.assertGreaterEqual(len(log), 40)
        self.assertEqual(rows[-1]['action_repeat'], 4)
        self.assertIn('grad_telemetry', rows[0])
        gt = rows[0]['grad_telemetry']
        self.assertLessEqual(gt['clip_factor_mean'], 1.0)
        b = self.rollouts[0]
        # episodes terminate at episode frame 11: decisions hold 4, 4, 3 frames
        frames_held = [round(math.log(d) / math.log(0.999)) for d in b['discounts']]
        self.assertEqual(frames_held[:3], [4, 4, 3])
        self.assertEqual(b['terminated'][:3], [False, False, True])
        pos, i = 0, 0
        for held in frames_held:
            seg = log[pos:pos + held]
            self.assertEqual(len({x[1] for x in seg}), 1)  # same action held
            self.assertAlmostEqual(b['rewards'][i], sum(0.999 ** j * x[2] for j, x in enumerate(seg)), places=9)
            pos += held
            i += 1
        # mask evaluated once per decision (never inside a hold), at the decision state (W-1 fixed)
        self.assertEqual(len(self.mask_calls), rows[-1]['steps'])
        starts = [0]
        for held in frames_held[:-1]:
            starts.append(starts[-1] + held)
        self.assertEqual(self.mask_calls[:len(frames_held)], starts)
        self.assertAlmostEqual(rows[0]['reward_components']['survival'], float(sum(frames_held)))

    def test_bad_repeat_args(self):
        with self.assertRaises(ValueError):
            self.train(total_steps=8, frame_budget=8)
        with self.assertRaises(ValueError):
            self.train(total_steps=8, action_repeat=0)


@unittest.skipUnless(HAS_TORCH, 'torch not installed')
class TorchEvaluateRepeat(unittest.TestCase):
    def test_evaluate_holds_and_traces(self):
        import numpy as np
        from native_rl import torch_ppo

        class EvalEnv(FakeEnv):
            def _obs(self):
                return {'skill_state': [True, 0, 0, 0, 0, 0, 0, 0, 0], 't': self.t, 'player': [0.5, 0.5, 0, 0, 0, 0, 0, 0],
                        'deaths': 0, 'graze': 0, 'projectile_count': 0, 'laser_count': 0, 'logical_frame': self.t}

            def step(self, action):
                o, r, term, trunc, info = super().step(action)
                return o, r, term, trunc, info
        calls = []

        def planner(obs):
            calls.append(obs['t'])
            return obs['t'] % 18
        saved = (torch_ppo.TaiseiEnv, torch_ppo._nearest_projectile_trace, torch_ppo._nearest_laser_trace,
                 torch_ppo._laser_geometry_status, torch_ppo.features)
        try:
            torch_ppo.features = lambda obs: np.zeros(4, dtype=np.float32)
            torch_ppo.TaiseiEnv = lambda cfg: EvalEnv(cfg, term_at=10)
            torch_ppo._nearest_projectile_trace = lambda o: None
            torch_ppo._nearest_laser_trace = lambda o: None
            torch_ppo._laser_geometry_status = lambda o: None
            from native_rl.env import EnvConfig
            trace = []
            reps = torch_ppo.evaluate(EnvConfig(library_path='fake'), None, episodes=1, seed=1, planner=planner,
                                      trace_callback=trace.append, action_repeat=4)
        finally:
            (torch_ppo.TaiseiEnv, torch_ppo._nearest_projectile_trace, torch_ppo._nearest_laser_trace,
             torch_ppo._laser_geometry_status, torch_ppo.features) = saved
        self.assertEqual(calls, [0, 4, 8])
        self.assertEqual(len(trace), 10)
        self.assertEqual([r['movement_action'] for r in trace], [0] * 4 + [4] * 4 + [8] * 2)
        self.assertEqual([r['repeat_index'] for r in trace], [0, 1, 2, 3, 0, 1, 2, 3, 0, 1])
        self.assertEqual([r['decision_index'] for r in trace], [0] * 4 + [1] * 4 + [2] * 2)
        self.assertEqual([r['action_index'] for r in trace], list(range(10)))
        self.assertEqual((reps[0]['decisions'], reps[0]['action_repeat'], reps[0]['alive_frames']), (3, 4, 10))
        self.assertTrue(np.isfinite(reps[0]['reward']))


if __name__ == '__main__':
    unittest.main()
