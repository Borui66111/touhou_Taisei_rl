"""Source tests for the committed E7/A3 driver (brief M1). No simulator or torch required."""
import argparse
import contextlib
import io
import json
import unittest
from pathlib import Path

import run_e7_a3_eval as drv

EVIDENCE = Path(__file__).resolve().parent / 'evidence' / 'm1_e7_a3_rerun_20261128'


class Args:
    library = '/lib/libtaisei_sim.so'
    resource_path = '/res'


class DriverTest(unittest.TestCase):
    def test_command_flags_are_explicit_and_deterministic(self):
        cmd = drv.evaluate_command(Args, 'e7_dagger_seed48700', 42152, 2, 'r.jsonl', 't.jsonl')
        joined = ' '.join(cmd)
        for flag in ('--stage 1', '--difficulty 1', '--max-frames 10000', '--policy ppo',
                     '--seed 42152', '--episodes 2', '--no-skills', '--trace-out t.jsonl'):
            self.assertIn(flag, joined)
        self.assertNotIn('--sampled', cmd)
        teacher = drv.evaluate_command(Args, 'e2_risk_teacher', 42152, 1, 'r', 't')
        self.assertIn('risk_teacher', teacher)
        self.assertNotIn('--no-skills', teacher)  # evaluate_native refuses it for planners
        self.assertNotIn('--model', teacher)

    def test_every_t66_arm_is_covered(self):
        t66 = json.loads(drv.T66_EVIDENCE.read_text())
        self.assertEqual(set(t66['arms']), set(drv.ARMS))

    def test_arm_spec_rejects_sealed_and_unknown(self):
        self.assertEqual(drv.parse_arm('heuristic:42152:4'), ('heuristic', 42152, 4))
        for bad in ('heuristic:42998:3', 'heuristic:43000:1', 'nope:1:1', 'heuristic:1'):
            with self.assertRaises(argparse.ArgumentTypeError):
                drv.parse_arm(bad)

    @unittest.skipUnless(EVIDENCE.is_dir(), 'committed M1 evidence absent')
    def test_committed_evidence_recomputes_exactly(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(drv.cmd_recompute(argparse.Namespace(evidence_dir=str(EVIDENCE))), 0)
        result = json.loads((EVIDENCE / 'result.json').read_text())
        self.assertEqual(result['schema'], drv.SCHEMA)
        self.assertTrue(result['all_t66_match'])
        self.assertLessEqual(result['total_decisions'], 20000)
        for arm in result['arms'].values():
            self.assertEqual(arm['audit_v2']['schema'], 'taisei_survival_dodge_wall_audit_v2')
            self.assertIn('unknown_vulnerability_decisions', arm['audit_v2']['metrics'])


if __name__ == '__main__':
    unittest.main()
