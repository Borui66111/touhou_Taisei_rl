"""Source tests for E10 (brief -h M20 = brief -c M9): soft target, assertion, preregistered verdict."""
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import e10_soft_target as e10  # noqa: E402

E8 = {48500: 5085.0, 48600: 5909.375, 48700: 5616.25}


def pairs(**rel):
    return {p: (E8[p], E8[p] * (1 + rel[f'p{p}'])) for p in E8}


class SoftTargetTest(unittest.TestCase):
    def test_softmax_tau2(self):
        logq, q = e10.soft_target([0.0, -5.0] + [-1e3] * 16, 2.0)
        self.assertAlmostEqual(math.fsum(q), 1.0, places=12)
        self.assertAlmostEqual(q[1] / q[0], math.exp(-2.5), places=12)  # regret-5 action ~ 0.08 of best
        self.assertEqual(e10.first_argmax(logq), 0)

    def test_first_max_tie_rule_matches_teacher(self):
        sc = [-3.0, -1.0, -1.0] + [-9.0] * 15
        self.assertEqual(e10.first_argmax(e10.soft_target(sc)[0]), 1)
        e10.check_target(sc, 1)
        with self.assertRaises(AssertionError):
            e10.check_target(sc, 2)

    def test_teacher_consistency(self):
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from risk_aware_teacher import risk_aware_action, risk_aware_scores
        obs = {'player': [0.5, 0.85, 0, 0, 0, 0, 0, 0], 'boss': [0, 0.0],
               'bullets': [[0.02, -0.05, 0.0, 0.01, 0.01, 0.02, 1]], 'lasers': []}
        sc = risk_aware_scores(obs)
        e10.check_target(sc, risk_aware_action(obs))

    def test_large_scale_scores_stable(self):
        logq, q = e10.soft_target([-5000.0, -5001.0] + [-6000.0] * 16)
        self.assertTrue(all(math.isfinite(v) for v in logq))
        self.assertAlmostEqual(math.fsum(q), 1.0, places=12)


class VerdictTest(unittest.TestCase):
    def test_supported_requires_every_condition(self):
        good = pairs(p48500=0.12, p48600=0.10, p48700=0.12)
        self.assertEqual(e10.verdict_h10(good, 0.09, True, True)[0], 'SUPPORTED')
        self.assertEqual(e10.verdict_h10(good, 0.0934, True, True)[0], 'INDETERMINATE')  # mechanism
        self.assertEqual(e10.verdict_h10(good, None, True, True)[0], 'INDETERMINATE')
        self.assertEqual(e10.verdict_h10(good, 0.09, False, True)[0], 'INDETERMINATE')  # guardrails
        self.assertEqual(e10.verdict_h10(good, 0.09, True, False)[0], 'INDETERMINATE')  # incomplete
        one_pos = pairs(p48500=0.40, p48600=-0.05, p48700=-0.01)  # mean +11% but 1/3 positive
        self.assertEqual(e10.verdict_h10(one_pos, 0.09, True, True)[0], 'INDETERMINATE')
        big_drop = pairs(p48500=0.30, p48600=0.20, p48700=-0.11)
        self.assertEqual(e10.verdict_h10(big_drop, 0.09, True, True)[0], 'INDETERMINATE')
        small = pairs(p48500=0.05, p48600=0.05, p48700=0.05)
        self.assertEqual(e10.verdict_h10(small, 0.09, True, True)[0], 'INDETERMINATE')

    def test_falsified(self):
        self.assertEqual(e10.verdict_h10(pairs(p48500=0.0, p48600=0.0, p48700=0.0), 0.09, True, True)[0],
                         'FALSIFIED')
        self.assertEqual(e10.verdict_h10(pairs(p48500=0.2, p48600=-0.3, p48700=0.05), 0.05, True, True)[0],
                         'FALSIFIED')
        self.assertEqual(e10.verdict_h10(pairs(p48500=-0.2, p48600=-0.3, p48700=-0.05), 0.05, True, False)[0],
                         'INDETERMINATE')  # incomplete first

    def test_constants(self):
        self.assertEqual(e10.TAU, 2.0)
        self.assertEqual((e10.ITERATIONS, e10.STEPS_PER_ITERATION, e10.BETA), (6, 25_000, 0.0))
        self.assertEqual((e10.LR, e10.BATCH, e10.EPOCHS), (1e-3, 512, 4))
        self.assertEqual(e10.EVAL_SEEDS, list(range(42152, 42160)))
        self.assertEqual(e10.MECH_THRESHOLD, 0.0933)
        self.assertEqual([e10.e8.train_seed(p) for p in e10.PARENTS], [50500, 51600, 52700])
        self.assertFalse(set(e10.EVAL_SEEDS) & set(range(43000, 43100)))
        self.assertTrue(set(range(43000, 43100)) <= e10.FORBIDDEN)

    def test_e8_reference_values(self):
        for p, m in E8.items():
            self.assertEqual(e10.mean(e10.e8_reference_8(p).values()), m)


class RecomputeTest(unittest.TestCase):
    def test_committed_evidence_recomputes(self):
        d = pathlib.Path(__file__).resolve().parent / 'evidence' / 'e10_soft_target_20261129'
        if not (d / 'result.json').exists():
            self.skipTest('evidence not committed yet')

        class A:
            evidence_dir = str(d)
        self.assertEqual(e10.cmd_recompute(A()), 0)


if __name__ == '__main__':
    unittest.main()
