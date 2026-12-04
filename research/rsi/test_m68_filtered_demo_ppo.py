"""Pure tests for research/rsi/m68_filtered_demo_ppo.py (no simulator). numpy-dependent tests are skipped without it."""
import importlib.util
import json
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m68_filtered_demo_ppo as m  # noqa: E402
import m67_v4_demo_ppo as m67  # noqa: E402

HAVE_NP = importlib.util.find_spec('numpy') is not None


class FakeRng:
    """Deterministic stand-in for numpy Generator.random / integers."""

    def __init__(self, us, ints):
        self.us, self.ints = list(us), list(ints)

    def random(self):
        return self.us.pop(0)

    def integers(self, lo, hi=None):
        n = lo if hi is None else hi - lo
        v = self.ints.pop(0)
        assert 0 <= v < n, (v, n)
        return v if hi is None else lo + v


class Pins(unittest.TestCase):
    def test_m67_pinned(self):
        self.assertTrue(m.m67_file_ok())
        self.assertTrue(m67.m61_file_ok())
        self.assertTrue(m67.m65_file_ok())

    def test_constants_from_brief(self):
        self.assertEqual((m.S3_WINDOW, m.PRE_DEATH, m.POST_DEATH), (10_000, 120, 240))
        self.assertEqual((m.CP1B_KEEP_MIN, m.CP1B_FATAL_MAX, m.CP1B_SAMPLE), (Fraction(85, 100), 8, 100))
        self.assertEqual(m.CARD_DEMOS_PER_STAGE * m.CARD_STATES_PER_DEMO, 100)
        self.assertEqual((m.CP1B_HARD_STOP, m.CP2_HARD_STOP, m.TOTAL_BUDGET), (1_000_000, 3_500_000, 8_500_000))
        self.assertEqual(m.CP2_LAST_PHASE, m61_lc())
        self.assertEqual(m.ARMS, ('ctrl', 'v4'))
        self.assertEqual(m.cand(48500, 'v4'), 'm68_v4_of_48500')


def m61_lc():
    return m67.m61.LC_PHASE


class Filter(unittest.TestCase):
    def test_window_bounds_inclusive(self):
        d = [1000]
        self.assertTrue(m.in_death_window(880, d))
        self.assertTrue(m.in_death_window(1240, d))
        self.assertFalse(m.in_death_window(879, d))
        self.assertFalse(m.in_death_window(1241, d))

    def test_allowed_local_stage3_window_and_deaths(self):
        al = m.allowed_local(12_000, 3, [500, 11_000])
        self.assertEqual(max(al), 9_999)
        self.assertNotIn(380, al)
        self.assertNotIn(740, al)
        self.assertIn(379, al)
        self.assertIn(741, al)
        self.assertEqual(len(al), 10_000 - 361)

    def test_allowed_local_stage1_full(self):
        self.assertEqual(m.allowed_local(12_345, 1, []), list(range(12_345)))

    def test_late_death_reaches_into_window(self):
        al = m.allowed_local(15_000, 3, [10_050])
        self.assertEqual(max(al), 10_050 - 121)

    def test_allowed_starts(self):
        st = m.allowed_starts(18_000, 3, [5_000])
        self.assertEqual(st[0], 0)
        self.assertEqual(st[-1], 10_000 - 300)
        self.assertNotIn(4_880, st)
        self.assertNotIn(5_240, st)
        self.assertIn(5_241, st)
        st1 = m.allowed_starts(12_000, 1, [])
        self.assertEqual(st1, list(range(0, 12_000 - 300 + 1)))

    def test_filter_counts(self):
        c = m.filter_counts(14_000, 3, [7_000, 13_000])
        self.assertEqual(c['removed_beyond_stage3_window'], 4_000)
        self.assertEqual(c['removed_death_window_total'], 2 * 361)
        self.assertEqual(c['removed_by_both_rules'], 361)
        self.assertEqual(c['removed_death_window_only'], 361)
        self.assertEqual(c['kept'], 10_000 - 361)
        self.assertEqual(c['below_window_states'], 10_000)

    def test_committed_m67_filter(self):
        rows, per, summ = m.committed_filter()
        self.assertEqual(summ['s3e20']['below_window_states'], 200_000)
        self.assertEqual(summ['s3e20']['below_window_kept'], 197_834)
        self.assertEqual(summ['s1n']['kept'], 239_681)
        self.assertEqual(summ['allowed_rows'], 437_515)
        self.assertGreaterEqual(summ['stage3_below_window_kept_fraction'], 0.85)
        self.assertEqual(rows, sorted(rows))
        self.assertEqual(summ['s3e20']['deaths_used'], 39)


class Draw(unittest.TestCase):
    def test_no_demo_start_consumes_only_u(self):
        demos = [{'allowed_starts': [0, 5, 9]}]
        r = FakeRng([0.7], [])
        self.assertEqual(m.draw_start_filtered(r, demos, 3), (0.7, None))

    def test_demo_start_picks_allowed(self):
        demos = [{'allowed_starts': [0, 1, 2]}, {'allowed_starts': [10, 400, 900]}]
        r = FakeRng([0.2], [1, 2])
        self.assertEqual(m.draw_start_filtered(r, demos, 3), (0.2, (1, 900)))

    def test_forced(self):
        demos = [{'allowed_starts': [7]}]
        r = FakeRng([0.99], [0, 0])
        self.assertEqual(m.draw_start_filtered(r, demos, 1, force=True), (0.99, (0, 7)))


class Gate(unittest.TestCase):
    def test_pass_and_fail(self):
        ok = m.cp1b_pass(True, 0.98917, {'s3e20': (8, 97, 100), 's1n': (3, 100, 100)})
        self.assertTrue(ok['pass'])
        self.assertFalse(m.cp1b_pass(True, 0.98917, {'s3e20': (9, 97, 100), 's1n': (3, 100, 100)})['pass'])
        self.assertFalse(m.cp1b_pass(True, 0.98917, {'s3e20': (0, 97, 99), 's1n': (3, 100, 100)})['pass'])
        self.assertFalse(m.cp1b_pass(True, 0.849, {'s3e20': (0, 97, 100), 's1n': (3, 100, 100)})['pass'])
        self.assertFalse(m.cp1b_pass(False, 0.98917, {'s3e20': (0, 97, 100), 's1n': (3, 100, 100)})['pass'])
        self.assertTrue(m.cp1b_pass(True, 0.85, {'s3e20': (0, 97, 100), 's1n': (0, 100, 100)})['pass'])

    def test_fatal_count(self):
        rows = [{'label': 1, 'q': {'nonempty': True, 'alive': {'1': False}}},
                {'label': 2, 'q': {'nonempty': True, 'alive': {'2': True}}},
                {'label': 3, 'q': {'nonempty': False, 'alive': {'3': False}}}]
        self.assertEqual(m.fatal_count(rows), (1, 2, 3))

    def test_card_pick(self):
        passed = {'s3e20': list(range(96000, 96020)), 's1n': list(range(96100, 96120))}
        pools = {(ph, s): list(range(0, 500, 3)) for ph in passed for s in passed[ph]}
        a = m.card_pick_filtered(passed, pools)
        b = m.card_pick_filtered(passed, pools)
        self.assertEqual(a, b)
        for ph in passed:
            ks = [v for (p, _), v in a.items() if p == ph]
            self.assertEqual(len(ks), 10)
            self.assertEqual(sum(len(v) for v in ks), 100)
        for (ph, s), ks in a.items():
            self.assertTrue(set(ks) <= set(pools[(ph, s)]))


@unittest.skipUnless(HAVE_NP, 'numpy')
class View(unittest.TestCase):
    def test_filtered_view(self):
        import numpy as np

        class D:
            X = np.arange(20, dtype=np.float32).reshape(10, 2)
            M = np.arange(10) % 2 == 0
            Y = np.arange(10)
        v = m.FilteredDemo(D, [1, 3, 4, 8])
        self.assertEqual(len(v), 4)
        jx = np.array([0, 2, 3])
        self.assertEqual(v.Y[jx].tolist(), [1, 4, 8])
        self.assertEqual(v.X[jx].tolist(), [[2, 3], [8, 9], [16, 17]])

    def test_committed_filter_sha(self):
        f = m.FILTER_FILE
        if not f.exists():
            self.skipTest('CP1b not committed yet')
        rows, _, summ = m.committed_filter()
        com = json.loads(f.read_text())
        self.assertEqual(m.rows_sha256(rows), com['allowed_rows_sha256'])
        self.assertEqual(json.loads(json.dumps(summ)), com['summary'])


class Committed(unittest.TestCase):
    def test_committed_cp1b_consistent(self):
        p = m.OUT_DIR / 'cp1b' / 'cp1b.json'
        if not p.exists():
            self.skipTest('CP1b not committed yet')
        c = json.loads(p.read_text())
        rows, _ = m.card_rows(m.OUT_DIR)
        again = m.cp1b_pass(c['cp1b']['features_equal_committed'], c['cp1b']['stage3_keep_fraction'],
                            {ph: m.fatal_count(v) for ph, v in rows.items()})
        self.assertEqual(json.loads(json.dumps(again, default=float)), c['cp1b'])


if __name__ == '__main__':
    unittest.main()
