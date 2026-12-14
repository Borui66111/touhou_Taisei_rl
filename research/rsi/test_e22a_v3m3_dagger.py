"""Source tests for E22a (brief 2026-11-30-d M38): v3-m3 DAgger, preregistered verdict, it0 identity check."""
import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import e22a_v3m3_dagger as e22a  # noqa: E402

E8 = e22a.E8_CHILD_MEANS
OK = {p: {'bombs': 0, 'fatal_outward': 0} for p in E8}
EVID = pathlib.Path(__file__).resolve().parent / 'evidence' / 'e22a_v3m3_dagger_20261130'


def pairs(r1, r2, r3):
    return {p: (E8[p], E8[p] * (1 + r)) for p, r in zip(sorted(E8), (r1, r2, r3))}


class VerdictTest(unittest.TestCase):
    def test_supported(self):
        self.assertEqual(e22a.verdict_h38(pairs(0.15, 0.12, 0.05), OK, True)[0], 'SUPPORTED')

    def test_supported_needs_two_positive(self):
        self.assertEqual(e22a.verdict_h38(pairs(0.40, -0.05, -0.04), OK, True)[0], 'INDETERMINATE')

    def test_one_below_minus_10_blocks_support(self):
        self.assertEqual(e22a.verdict_h38(pairs(0.30, 0.15, -0.11), OK, True)[0], 'INDETERMINATE')

    def test_mean_below_10_is_indeterminate(self):
        self.assertEqual(e22a.verdict_h38(pairs(0.09, 0.09, 0.09), OK, True)[0], 'INDETERMINATE')

    def test_falsified_at_zero(self):
        self.assertEqual(e22a.verdict_h38(pairs(0.05, -0.05, 0.0), OK, True)[0], 'FALSIFIED')
        self.assertEqual(e22a.verdict_h38(pairs(-0.2, 0.1, -0.1), OK, True)[0], 'FALSIFIED')

    def test_guardrails(self):
        g = dict(OK)
        g[48600] = {'bombs': 0, 'fatal_outward': 2}
        self.assertEqual(e22a.verdict_h38(pairs(0.15, 0.12, 0.05), g, True)[0], 'INDETERMINATE')
        g[48600] = {'bombs': 0, 'fatal_outward': 1}
        self.assertEqual(e22a.verdict_h38(pairs(0.15, 0.12, 0.05), g, True)[0], 'SUPPORTED')
        g[48600] = {'bombs': 1, 'fatal_outward': 0}
        self.assertEqual(e22a.verdict_h38(pairs(0.15, 0.12, 0.05), g, True)[0], 'INDETERMINATE')

    def test_incomplete_is_indeterminate_even_if_negative(self):
        self.assertEqual(e22a.verdict_h38(pairs(-0.5, -0.5, -0.5), OK, False)[0], 'INDETERMINATE')
        p = pairs(-0.5, -0.5, -0.5)
        p.pop(48700)
        self.assertEqual(e22a.verdict_h38(p, OK, True)[0], 'INDETERMINATE')

    def test_control_means_are_t73(self):
        for p in E8:
            self.assertEqual(e22a.e9.e8_reference(p).keys(), set(e22a.EVAL_SEEDS))
            self.assertEqual(e22a.mean(e22a.e9.e8_reference(p).values()), E8[p])


class HelperTest(unittest.TestCase):
    def test_first_argmax_tie_rule(self):
        self.assertEqual(e22a.first_argmax([-3.0, -1.0, -1.0] + [-9.0] * 15), 1)

    def test_label_stats(self):
        s = e22a.label_stats([0, 9, 3, 4], [0, 1, 3, 9])
        self.assertEqual(s['label_change_rate_vs_e2'], 0.5)
        self.assertEqual(s['v3m3_stay_share'], 0.5)
        self.assertEqual(s['e2_stay_share'], 0.5)

    def test_it0_compare(self):
        row = {k: 0 for k in e22a.IT0_KEYS}
        mine = [dict(row, v3m3=5)]
        rec = {'episodes': [], 'rollout_mean_alive_frames': None, 'rollout_completed_episodes': 0,
               'e2_label_histogram': [1] + [0] * 17, 'executed_e2_agreement': 1.0}
        e8 = {'episodes': [], 'rollout_mean_alive_frames': None, 'rollout_completed_episodes': 0,
              'teacher_action_histogram': [1] + [0] * 17, 'executed_teacher_agreement': 1.0}
        self.assertTrue(e22a.it0_compare(mine, [dict(row)], rec, e8)['all_identical'])
        self.assertFalse(e22a.it0_compare([dict(row, move=1)], [dict(row)], rec, e8)['all_identical'])
        self.assertFalse(e22a.it0_compare(mine, [dict(row)], dict(rec, executed_e2_agreement=0.5), e8)['all_identical'])

    def test_it0check_committed(self):
        p = EVID / 'it0check' / 'it0check.json'
        if not p.exists():
            self.skipTest('it0check evidence not committed')
        chk = json.loads(p.read_text())
        self.assertTrue(chk['passed'])
        self.assertEqual(sorted(chk['parents']), [str(x) for x in e22a.PARENTS])


class RecomputeTest(unittest.TestCase):
    def test_recompute(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest('numpy not installed')
        if not (EVID / 'result.json').exists():
            self.skipTest('result not committed yet')

        class A:
            evidence_dir = str(EVID)
        self.assertEqual(e22a.cmd_recompute(A), 0)


if __name__ == '__main__':
    unittest.main()
