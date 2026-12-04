import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import m71_lr_premise_check as m71  # noqa: E402


class TestM71PremiseCheck(unittest.TestCase):
    def test_clip_by_phase_skips_critic_only_and_weights_minibatches(self):
        g = lambda share, mb, cf: {'clipped_share': share, 'minibatches': mb, 'clip_factor_mean': cf,
                                   'clip_factor_min': cf / 2}
        rows = [{'phase': 0, 'critic_only': True, 'grad_telemetry': g(0.0, 32, 1.0)},
                {'phase': 0, 'critic_only': False, 'grad_telemetry': g(1.0, 32, 0.1)},
                {'phase': 0, 'critic_only': False, 'grad_telemetry': g(0.5, 96, 0.3)},
                {'phase': 1, 'critic_only': False, 'grad_telemetry': g(1.0, 32, 0.2)}]
        out = m71.clip_by_phase(rows)
        self.assertEqual(out['0']['ppo_updates'], 2)
        self.assertEqual(out['0']['minibatches'], 128)
        self.assertAlmostEqual(out['0']['clipped_share'], (32 + 48) / 128)
        self.assertAlmostEqual(out['0']['clip_factor_mean'], 0.2)
        self.assertAlmostEqual(out['0']['clip_factor_min'], 0.05)
        self.assertEqual(out['1']['clipped_share'], 1.0)

    def test_premise_verdict(self):
        self.assertEqual(m71.premise_verdict(1e-4, [1e-4, 1e-4]), 'premise_false_noop')
        self.assertEqual(m71.premise_verdict(3e-4, [3e-4]), 'premise_holds')
        self.assertEqual(m71.premise_verdict(1e-4, [1e-4, 3e-4]), 'premise_holds')

    def test_committed_result_if_present(self):
        p = m71.OUT / 'premise_check.json'
        if not p.exists():
            self.skipTest('no committed result')
        r = json.loads(p.read_text())
        self.assertEqual(r['native_decisions'], 0)
        self.assertEqual(r['recipe']['m61_LR'], 1e-4)
        self.assertEqual(r['verdict'], 'premise_false_noop')
        for k, v in r['checkpoints'].items():
            self.assertEqual(v['adam_lr'], [1e-4], k)
        for k, v in r['clip_telemetry'].items():
            for j, ph in v['by_phase'].items():
                self.assertGreaterEqual(ph['clipped_share'], 0.99, (k, j))


if __name__ == '__main__':
    unittest.main()
