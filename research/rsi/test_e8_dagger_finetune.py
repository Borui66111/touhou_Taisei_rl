"""Source tests for the E8 (brief M4) preregistered verdict and paired-divergence logic."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import e8_dagger_finetune as e8  # noqa: E402

BASE = e8.M2_BASELINE_HIGH_REGRET


class VerdictTest(unittest.TestCase):
    def test_supported_requires_every_condition(self):
        kids = {48500: (2160.8, 4600.0), 48600: (3827.3, 4700.0), 48700: (4128.3, 4800.0)}
        self.assertEqual(e8.verdict(kids, 0.7 * BASE, True, True)[0], 'SUPPORTED')
        self.assertEqual(e8.verdict(kids, 0.7 * BASE + 1e-6, True, True)[0], 'INDETERMINATE')
        self.assertEqual(e8.verdict(kids, 0.05, False, True)[0], 'INDETERMINATE')  # guardrail
        self.assertEqual(e8.verdict(kids, None, True, True)[0], 'INDETERMINATE')
        low = {48500: (2160.8, 4000.0), 48600: (3827.3, 4100.0), 48700: (4128.3, 4500.0)}
        self.assertEqual(e8.verdict(low, 0.05, True, True)[0], 'INDETERMINATE')  # mean < 4500

    def test_falsified_rules_take_precedence(self):
        small = {48500: (2000.0, 2040.0), 48600: (3000.0, 3060.0), 48700: (4000.0, 4080.0)}
        self.assertEqual(e8.verdict(small, 0.01, True, True)[0], 'FALSIFIED')  # +2% < +5%
        regress = {48500: (2160.8, 9000.0), 48600: (3827.3, 9000.0), 48700: (4128.3, 3700.0)}
        self.assertEqual(e8.verdict(regress, 0.01, True, True)[0], 'FALSIFIED')  # >10% regression
        ok = {48500: (2160.8, 9000.0), 48600: (3827.3, 9000.0), 48700: (4128.3, 3716.0)}
        self.assertNotEqual(e8.verdict(ok, 0.01, True, True)[0], 'FALSIFIED')  # exactly -9.99%

    def test_incomplete_evaluation_is_indeterminate(self):
        kids = {48500: (2000.0, 2000.0), 48600: (3000.0, 3000.0), 48700: (4000.0, 4000.0)}
        self.assertEqual(e8.verdict(kids, 0.5, True, False)[0], 'INDETERMINATE')


class DivergenceTest(unittest.TestCase):
    def test_first_differing_action(self):
        steps = [{'action_index': i, 'student': 3, 'parent': 3} for i in range(5)]
        self.assertIsNone(e8.divergence_step(steps))
        steps[3]['parent'] = 4
        steps[4]['parent'] = 5
        self.assertEqual(e8.divergence_step(steps), 3)

    def test_training_seeds_avoid_dev_and_sealed(self):
        seeds = {p: e8.train_seed(p) for p in e8.PARENTS}
        self.assertEqual(seeds, {48500: 50500, 48600: 51600, 48700: 52700})
        for s in seeds.values():
            self.assertFalse(any(x in e8.FORBIDDEN for x in range(s, s + 1000)))

    def test_budget_constants(self):
        self.assertEqual(e8.TRAIN_DECISIONS, 150_000)
        self.assertLessEqual(e8.TRAIN_DECISIONS + 9 * e8.MAX_EPISODE_DECISIONS, e8.BUDGET)


class CompactionTest(unittest.TestCase):
    def test_derived_values_survive_compaction_exactly(self):
        import json
        sc = [0.1 * i - 3.7 for i in range(18)]
        sc[4] = sc[13] = 9.25  # an exact tie
        r = {'scores': sc, 'student': 2}
        d = e8.derived(r)
        again = e8.derived(json.loads(json.dumps(d)))  # compacted record: no scores
        self.assertEqual(d, again)
        self.assertEqual(d['regret'], 9.25 - sc[2])
        self.assertEqual(d['margin'], 0.0)


if __name__ == '__main__':
    unittest.main()
