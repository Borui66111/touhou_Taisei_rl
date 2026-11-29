"""Source tests for the E9 (brief M6) preregistered verdicts, seeds and budget."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import e9_dagger_continue as e9  # noqa: E402


class H9aTest(unittest.TestCase):
    C = {48500: 5173.75, 48600: 5547.0625, 48700: 5392.3125}

    def pairs(self, g):
        return {p: (self.C[p], g[p]) for p in self.C}

    def test_supported_requires_every_condition(self):
        good = self.pairs({48500: 5900.0, 48600: 6000.0, 48700: 5900.0})
        self.assertEqual(e9.verdict_h9a(good, True, True)[0], 'SUPPORTED')
        self.assertEqual(e9.verdict_h9a(good, False, True)[0], 'INDETERMINATE')  # guardrail
        self.assertEqual(e9.verdict_h9a(good, True, False)[0], 'INDETERMINATE')  # incomplete
        low = self.pairs({48500: 5800.0, 48600: 5850.0, 48700: 5800.0})  # mean < 5900
        self.assertEqual(e9.verdict_h9a(low, True, True)[0], 'INDETERMINATE')
        one = self.pairs({48500: 7500.0, 48600: 5100.0, 48700: 5300.0})  # only 1 of 3 beats
        self.assertEqual(e9.verdict_h9a(one, True, True)[0], 'INDETERMINATE')

    def test_falsified_first(self):
        flat = self.pairs({48500: 5200.0, 48600: 5600.0, 48700: 5450.0})  # +0.8% < +2%
        self.assertEqual(e9.verdict_h9a(flat, True, True)[0], 'FALSIFIED')
        reg = self.pairs({48500: 9000.0, 48600: 9000.0, 48700: 0.89 * 5392.3125})
        self.assertEqual(e9.verdict_h9a(reg, True, True)[0], 'FALSIFIED')
        edge = self.pairs({48500: 9000.0, 48600: 9000.0, 48700: 0.9 * 5392.3125})  # exactly -10%
        self.assertNotEqual(e9.verdict_h9a(edge, True, True)[0], 'FALSIFIED')


class H9bTest(unittest.TestCase):
    E = {48500: 5085.0, 48600: 5909.375, 48700: 5616.25}

    def pairs(self, off):
        return {p: (self.E[p], off[p]) for p in self.E}

    def test_rules(self):
        sup = self.pairs({p: v / 1.15 for p, v in self.E.items()})
        self.assertEqual(e9.verdict_h9b(sup, True)[0], 'SUPPORTED')
        self.assertEqual(e9.verdict_h9b(sup, False)[0], 'INDETERMINATE')
        mixed = self.pairs({48500: 4000.0, 48600: 6000.0, 48700: 4500.0})  # E8 loses one pair
        self.assertEqual(e9.verdict_h9b(mixed, True)[0], 'INDETERMINATE')
        small = self.pairs({p: v / 1.05 for p, v in self.E.items()})  # +5% < +10%
        self.assertEqual(e9.verdict_h9b(small, True)[0], 'INDETERMINATE')
        same = self.pairs(dict(self.E))
        self.assertEqual(e9.verdict_h9b(same, True)[0], 'FALSIFIED')  # advantage 0
        worse = self.pairs({p: v * 1.2 for p, v in self.E.items()})
        self.assertEqual(e9.verdict_h9b(worse, True)[0], 'FALSIFIED')


class DesignTest(unittest.TestCase):
    def test_seeds(self):
        self.assertEqual({p: e9.train_seed('ON', p) for p in e9.PARENTS}, {48500: 53500, 48600: 54600, 48700: 55700})
        self.assertEqual({p: e9.train_seed('OFF', p) for p in e9.PARENTS}, {48500: 50500, 48600: 51600, 48700: 52700})
        import e8_dagger_finetune as e8
        for p in e9.PARENTS:  # OFF uses exactly E8's training seed sequence
            self.assertEqual(e9.train_seed('OFF', p), e8.train_seed(p))
        for arm in e9.ARMS:
            for p in e9.PARENTS:
                s = e9.train_seed(arm, p)
                self.assertFalse(any(x in e9.FORBIDDEN for x in range(s, s + 1000)))
        self.assertEqual(e9.SEEDS['ON'], list(range(42152, 42168)))
        self.assertEqual(e9.SEEDS['OFF'], list(range(42152, 42160)))
        self.assertFalse(set(e9.SEEDS['ON']) & set(range(43000, 43100)))

    def test_budget(self):
        on, off = e9.ARMS['ON'], e9.ARMS['OFF']
        self.assertEqual((on['iterations'] * on['steps'], on['beta']), (80_000, 0.0))
        self.assertEqual((off['iterations'] * off['steps'], off['beta']), (150_000, 1.0))
        g0_worst = 5_544 + 200 + 15
        self.assertLessEqual(80_000 + 16 * e9.MAX_EPISODE_DECISIONS + g0_worst, e9.BUDGET)
        self.assertLessEqual(150_000 + 8 * e9.MAX_EPISODE_DECISIONS, e9.BUDGET)
        self.assertEqual((e9.LR, e9.BATCH, e9.EPOCHS), (1e-3, 512, 4))
        self.assertEqual((e9.fatal_outward_limit(16), e9.fatal_outward_limit(8)), (2, 1))

    def test_e8_reference_values(self):
        refs = {p: e9.e8_reference(p) for p in e9.PARENTS}
        off = {p: e9.mean(r[s] for s in e9.SEEDS['OFF']) for p, r in refs.items()}
        self.assertEqual(off, {48500: 5085.0, 48600: 5909.375, 48700: 5616.25})
        self.assertAlmostEqual(e9.e8_mechanism()['all'], 0.1098, places=4)


if __name__ == '__main__':
    unittest.main()
