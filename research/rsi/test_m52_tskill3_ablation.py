"""Tests for research/rsi/m52_tskill3_ablation.py (M52). Pure tests need no native library; the field-order test
needs numpy (obs_tskill3 imports it)."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import m52_tskill3_ablation as m52  # noqa: E402

try:
    import numpy as np  # noqa: F401
    from native_rl import obs_tskill3 as T
except ImportError:
    T = None


class Pure(unittest.TestCase):
    def test_verdict_rule(self):
        self.assertEqual(m52.verdict({1: 0.4, 2: 0.5, 3: 0.9}), 'SUPPORTED')
        self.assertEqual(m52.verdict({1: 0.8, 2: 0.95, 3: 0.1}), 'FALSIFIED')
        self.assertEqual(m52.verdict({1: 0.6, 2: 0.7, 3: 0.9}), 'INDETERMINATE')
        self.assertEqual(m52.verdict({1: 0.1, 2: 0.9}), 'INDETERMINATE')
        self.assertEqual(m52.verdict({1: 0.51, 2: 0.79, 3: 0.2}), 'INDETERMINATE')

    def test_references_match_committed(self):
        r = m52.references()
        self.assertEqual(sorted(r), [48500, 48600, 48700])
        self.assertEqual(r[48500]['full_e23_8'], 9937.875)
        self.assertEqual(r[48500]['e22b_8'], 6793.75)
        self.assertEqual(r[48600]['e22b_8'], 6139.5)
        self.assertEqual(r[48700]['full_e23_8'], 9930.375)
        for p in r:
            self.assertGreater(r[p]['g'], 3000)
            self.assertAlmostEqual(m52.fraction(r[p]['full_e23_8'], r[p]), 1.0)
            self.assertAlmostEqual(m52.fraction(r[p]['e22b_8'], r[p]), 0.0)

    def test_seeds(self):
        self.assertFalse(set(m52.MEAN_SEEDS) & m52.DEV_SEALED)
        self.assertTrue(set(m52.EVAL_SEEDS) <= set(range(42152, 42160)))
        self.assertTrue(all(47000 <= s <= 47999 for s in m52.MEAN_SEEDS))

    def test_budget_worst_case(self):
        worst = 3 * len(m52.MEAN_SEEDS) * m52.MAX_EPISODE + 3 * len(m52.ARMS) * len(m52.EVAL_SEEDS) * m52.MAX_EPISODE
        self.assertLessEqual(worst + m52.PART_B_CAP, m52.HARD_STOP + 100_000)
        self.assertLessEqual(worst, m52.HARD_STOP)

    def test_b_select(self):
        eps = [47000, 47001, 47002]
        st = {e: list(range(0, 5000 + e - 47000)) for e in eps}
        a = m52.b_select(eps, lambda e: st[e], 48500)
        b = m52.b_select(eps, lambda e: st[e], 48500)
        self.assertEqual(a, b)
        self.assertEqual(len(a[1]), m52.B_N)
        self.assertEqual(a[1], sorted(set(a[1])))

    @unittest.skipIf(T is None, 'numpy not available')
    def test_arm_ranges_match_fields(self):
        F = T.FIELDS
        name = lambda lo, hi: F[lo - 546:hi - 546]  # noqa: E731
        self.assertEqual(name(*m52.ARMS['ABL_WALL']), ['wall_left', 'wall_right', 'wall_top', 'wall_bottom'])
        self.assertEqual(name(*m52.ARMS['ABL_TTI']), [f'tti_a{a}' for a in range(18)])
        it = name(*m52.ARMS['ABL_ITEM'])
        self.assertEqual(len(it), 40)
        self.assertTrue(all(x.startswith('item') for x in it))
        self.assertEqual(name(*m52.ARMS['ABL_ALL']), list(F))


RUN = HERE / 'evidence' / 'm52_tskill3_ablation_20261201' / 'run'


@unittest.skipIf(T is None, 'numpy not available')
@unittest.skipUnless((RUN / 'result.json').exists(), 'M52 run evidence not committed yet')
class Recompute(unittest.TestCase):
    def test_recompute(self):
        import hashlib
        res = m52.finalize(RUN, write=False)
        self.assertEqual(json.loads(json.dumps(res)), json.loads((RUN / 'result.json').read_text()))
        for line in (RUN / 'SHA256SUMS').read_text().splitlines():
            d, n = line.split('  ', 1)
            self.assertEqual(hashlib.sha256((RUN / n).read_bytes()).hexdigest(), d, n)


if __name__ == '__main__':
    unittest.main()
