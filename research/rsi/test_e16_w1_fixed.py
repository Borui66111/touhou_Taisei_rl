"""Tests for M22 / E16 (research/rsi/e16_w1_fixed.py) and torch_ppo.train(mask_telemetry=True).
Pure tests need only the stdlib; model tests run where torch is installed (CI torch step)."""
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
import e16_w1_fixed as e16  # noqa: E402
from test_e15_ppo_action_repeat import FakeEnv  # noqa: E402

HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('numpy') is not None
S = e16.TRAIN_SEEDS
EVIDENCE = HERE / 'evidence' / 'e16_w1_fixed_20261129'


def d(*v):
    return dict(zip(S, v))


class Verdict(unittest.TestCase):
    C = d(1000, 1000, 1000)
    MIC = d(0.4, 0.4, 0.4)

    def test_supported(self):
        v, _ = e16.verdict(d(1400, 1300, 990), self.C, d(0.1, 0.2, 0.25), self.MIC, 0, True)
        self.assertEqual(v, 'SUPPORTED')

    def test_mask_rate_blocks_support(self):
        v, _ = e16.verdict(d(1500, 1500, 1500), self.C, d(0.3, 0.2, 0.2), self.MIC, 0, True)
        self.assertEqual(v, 'INDETERMINATE')   # mean 0.233 > 0.5 x 0.4

    def test_bombs_block_support(self):
        v, _ = e16.verdict(d(1500, 1500, 1500), self.C, d(0, 0, 0), self.MIC, 1, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_ratio_boundary(self):
        v, _ = e16.verdict(d(1200, 1200, 1200), self.C, d(0, 0, 0), self.MIC, 0, True)
        self.assertEqual(v, 'SUPPORTED')
        v, _ = e16.verdict(d(1199, 1200, 1200), self.C, d(0, 0, 0), self.MIC, 0, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_one_win_blocks_support(self):
        v, _ = e16.verdict(d(3000, 999, 1000), self.C, d(0, 0, 0), self.MIC, 0, True)
        self.assertEqual(v, 'INDETERMINATE')  # 1 win, 1 loss, 1 tie; ratio 1.666

    def test_falsified_ratio(self):
        v, _ = e16.verdict(d(1050, 1050, 1050), self.C, d(0, 0, 0), self.MIC, 0, True)
        self.assertEqual(v, 'FALSIFIED')

    def test_falsified_losses(self):
        v, _ = e16.verdict(d(4000, 999, 999), self.C, d(0, 0, 0), self.MIC, 0, True)
        self.assertEqual(v, 'FALSIFIED')

    def test_incomplete(self):
        self.assertEqual(e16.verdict(None, None, None, None, None, False)[0], 'INDETERMINATE')

    def test_control_values_match_e14(self):
        p = e16.E14_DIR / 'result.json'
        if not p.exists():
            self.skipTest('E14 evidence missing')
        r = json.loads(p.read_text())
        for s in S:
            self.assertEqual(r['candidates'][f'shared_{s}']['mean_alive_frames'], e16.E14_CONTROL[s])


class Pure(unittest.TestCase):
    def test_mask_intervention(self):
        rows = [{'mask_intervened': True}, {'mask_intervened': False}, {'mask_intervened': None}, {}]
        self.assertEqual(e16.mask_intervention(rows), {'decisions': 2, 'intervened': 1, 'rate': 0.5})

    def test_detcheck_ignores_only_telemetry(self):
        com = [{'steps': 512 * (i + 1), 'x': i} for i in range(40)]
        new = [dict(r, train_mask_activity={'decisions': 512, 'mask_removed_any': 0}) for r in com]
        self.assertTrue(e16.detcheck_compare(new, com)['identical'])
        bad = [dict(r) for r in new]
        bad[7]['x'] = -1
        res = e16.detcheck_compare(bad, com)
        self.assertEqual((res['identical'], res['first_mismatch_row'], res['mismatch_keys']), (False, 8, ['x']))
        self.assertFalse(e16.detcheck_compare(new[:39], com)['identical'])
        # telemetry key in the committed log would mean the comparison is not against the E14 log
        self.assertFalse(e16.detcheck_compare(new, new)['identical'])

    def test_train_mask_activity(self):
        rows = [{'train_mask_activity': {'decisions': 10, 'mask_removed_any': k}} for k in range(10)]
        a = e16.train_mask_activity(rows)
        self.assertEqual((a['decisions'], a['mask_removed_any']), (100, 45))
        self.assertAlmostEqual(a['share'], 0.45)
        self.assertAlmostEqual(a['share_first_10pct_rollouts'], 0.0)
        self.assertAlmostEqual(a['share_last_10pct_rollouts'], 0.9)

    def test_jitter_rule(self):
        self.assertTrue(e16.jitter_rule_pass({'jitter_rate': 0.1, 'freeze_v2': {'jitter_limit': 0.11}}))
        self.assertFalse(e16.jitter_rule_pass({'jitter_rate': 0.2, 'freeze_v2': {'jitter_limit': 0.11}}))

    def test_seed_sets(self):
        self.assertEqual(e16.EVAL_MAIN, list(range(42152, 42160)))
        self.assertEqual(e16.EVAL_EXTRA, list(range(42160, 42168)))
        self.assertFalse(set(e16.EVAL_SEEDS) & e16.SEALED)
        self.assertTrue(47000 <= e16.GAME_SEED_BASE <= 47999)
        self.assertLessEqual(e16.TRAIN_DECISIONS + len(e16.EVAL_SEEDS) * e16.MAX_EPISODE, e16.CAP)


@unittest.skipUnless(HAS_TORCH, 'torch not installed')
class TorchMaskTelemetry(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from native_rl import torch_ppo
        self.tp = torch_ppo
        self.saved = (torch_ppo.TaiseiEnv, torch_ppo.skill_features, torch_ppo.movement_action_mask,
                      torch_ppo.checkpoint, torch_ppo._skill_action_mask_for_obs)
        torch_ppo._skill_action_mask_for_obs = lambda obs: [True, True, True]
        torch_ppo.TaiseiEnv = FakeEnv
        torch_ppo.skill_features = lambda obs: np.array([obs['t'] % 7, 1.0, 0.5, -0.5], dtype=np.float32)
        # the mask removes action 1 whenever the frame counter is a multiple of 3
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

    def test_fixed_counts_current_state_mask(self):
        rows = self.train(mask_telemetry=True)
        # decision t sees obs frame t (W-1 fixed): t = 0..23, multiples of 3 -> 3 per rollout of 8
        self.assertEqual([r['train_mask_activity'] for r in rows],
                         [{'decisions': 8, 'mask_removed_any': 3}, {'decisions': 8, 'mask_removed_any': 3},
                          {'decisions': 8, 'mask_removed_any': 2}])

    def test_legacy_counts_stale_mask(self):
        rows = self.train(mask_telemetry=True, legacy_stale_mask_obs=True)
        # stale obs frame 0 every step: the mask removes action 1 on every decision
        self.assertEqual([r['train_mask_activity']['mask_removed_any'] for r in rows], [8, 8, 8])

    def test_telemetry_is_report_only(self):
        a = self.train(mask_telemetry=True)
        b = self.train()
        self.assertNotIn('train_mask_activity', b[0])
        self.assertEqual([{k: v for k, v in r.items() if k != 'train_mask_activity'} for r in a], b)

    def test_requires_movement_mask(self):
        from native_rl.env import EnvConfig
        with self.assertRaises(ValueError):
            self.tp.train(EnvConfig(library_path='fake'), outfile='x.pt', total_steps=8, rollout_steps=8,
                          policy_type='skill', mask_telemetry=True)


@unittest.skipUnless((EVIDENCE / 'result.json').exists(), 'E16 evidence not committed yet')
class Recompute(unittest.TestCase):
    def test_committed_result_reproduces(self):
        committed = json.loads((EVIDENCE / 'result.json').read_text())
        with tempfile.TemporaryDirectory() as dd:
            dst = pathlib.Path(dd) / 'e16'
            shutil.copytree(EVIDENCE, dst)
            again = json.loads(json.dumps(e16.finalize(dst), sort_keys=True))
        self.assertEqual(again, committed)
        self.assertTrue(committed['checks']['detcheck']['identical'])
        self.assertTrue(committed['checks']['control_pipeline_check_pass'])


if __name__ == '__main__':
    unittest.main()
