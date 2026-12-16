"""Tests for research/rsi/m74_gate_teacher.py (no simulator, no torch): G1 gate / T_A / T_B scores on M73's committed
fixture states, the CP1 selection rule and checkpoint rules, seeds, pins."""
import math
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m74_gate_teacher as m  # noqa: E402
import m73_poc_teacher as m73  # noqa: E402
import m72_s1_pickup_ppo as m72  # noqa: E402
import m70_pickup_ppo as m70  # noqa: E402

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:          # the first CI test step has no numpy; the torch step runs these
    HAVE_NUMPY = False


def same_kernels():
    """As test_m73_poc_teacher.py (T-20261128-482): M73's fixture was recorded on an AVX-512 CPU and numpy's exp / cos / hypot kernels
    differ in the last bit without it, so bit identity with the recording can only hold on an AVX-512 host (x86-64-v4)."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as f
    except ImportError:
        from numpy.core._multiarray_umath import __cpu_features__ as f
    return bool(f.get('X86_V4') or f.get('AVX512_SKX'))


class Pins(unittest.TestCase):
    def test_m73_pinned(self):
        self.assertTrue(m.m73_file_ok())
        self.assertTrue(m73.m72_file_ok())

    def test_constants(self):
        self.assertEqual(m.PREREGISTRATION, 'T-20261128-225')
        self.assertEqual(m.TASK_ID, 'M74')
        self.assertEqual((m.GATE_MIN_ITEMS, m.GATE_DY_PX, m.N_NEAREST), (1, -28.0, 8))
        self.assertEqual((m.POC_TARGET_Y, m.BASE_TARGET_Y, m.BASE_WEIGHT, m.HORIZON), (140.0, 480.0, .016, 18))
        self.assertEqual(m.VARIANTS, {'ta': .016, 'tb': .048})
        self.assertEqual(m.TEACHERS, ('v3m3', 'ta', 'tb'))
        self.assertEqual(m.CP2_MIN_PICKUPS, math.ceil(1.15 * 12644))
        self.assertEqual(m.M72_CONTROL_VAL, {'pickups': 12644, 'clears': 12, 'deaths': 3})
        self.assertEqual((m.CP1_HARD_STOP, m.CP2_HARD_STOP, m.CP3_HARD_STOP, m.TOTAL_BUDGET),
                         (600_000, 1_300_000, 2_000_000, 3_900_000))
        self.assertEqual(m.ROLLOUT_BLOCK, {48500: 85000, 48600: 100000, 48700: 101000})
        self.assertEqual(m.VAL_SEEDS, [96400, 96401, 96402, 96403])
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))


class Seeds(unittest.TestCase):
    def test_teacher_block(self):
        blk = m.TEACHER_BLOCK
        self.assertEqual(m.TEACHER_SEEDS, list(range(blk[0], blk[0] + 12)))
        self.assertGreaterEqual(blk[0], 103000)
        for u in m.used_ranges():
            self.assertFalse(m.overlaps(blk, u), u)
        self.assertIn(m.M73_BLOCK, m.used_ranges())
        self.assertFalse(set(m.CHECK_SEEDS) & set(m.TEACHER_SEEDS))
        self.assertTrue(all(blk[0] <= s <= blk[1] for s in m.CHECK_SEEDS))
        self.assertFalse(m.allowed_seed('cp1', 43000))
        self.assertFalse(m.allowed_seed('cp1', 42152))
        self.assertFalse(m.allowed_seed('cp1', 102000))
        self.assertTrue(m.allowed_seed('cp1', m.TEACHER_SEEDS[-1]))
        self.assertFalse(m.allowed_seed('cp1', m.TEACHER_SEEDS[-1] + 1))

    def test_choose_rule(self):
        self.assertEqual(m.choose_teacher_block(lambda s: False), 103000)
        self.assertEqual(m.choose_teacher_block(lambda s: s < 105000), 105000)


class Gate(unittest.TestCase):
    def test_gate1_rule(self):
        self.assertTrue(m.gate1(False, [-29]))
        self.assertTrue(m.gate1(False, [5, 5, 5, 5, 5, 5, 5, -29]))
        self.assertFalse(m.gate1(True, [-29] * 8))
        self.assertFalse(m.gate1(False, [-28, 0, 10]))                 # strict dy < -28
        self.assertFalse(m.gate1(False, []))
        self.assertFalse(m.gate1(False, [5] * 8 + [-100] * 4))         # only the 8 nearest count

    def test_features(self):
        f = [0.0] * 40
        self.assertFalse(m.gate1_from_features(0.0, f))
        f[5 * 7 + 1] = -30.0 / 560.0
        self.assertTrue(m.gate1_from_features(0.0, f))
        self.assertFalse(m.gate1_from_features(1.0, f))

    def test_delta(self):
        obs = {'player': [0.5, 0.5], 'boss': [0.0, 0.0], 'bullets': [], 'lasers': []}
        d_a = m.gate_delta(obs, .016)
        old = None
        # T_A's delta = M73's delta (same weight) -- computed with M73's unbound helper
        old = m73.poc_delta(obs)
        self.assertLess(max(abs(x - y) for x, y in zip(d_a, old)), 1e-12)
        d_b = m.gate_delta(obs, .048)
        self.assertGreater(d_b[1] - d_b[0], d_a[1] - d_a[0])            # stronger pull up
        self.assertEqual(m.scores_w([1.0] * 18, obs, False, .048), [1.0] * 18)

    @unittest.skipUnless(HAVE_NUMPY, 'numpy not installed in this CI step')
    def test_delta_only_changes_position_term(self):
        obs = {'player': [0.5, 0.5], 'boss': [0.0, 0.0], 'bullets': [], 'lasers': []}
        ref480 = m73.frozen_scores_target(obs, [], 3.0, 480.0)
        for w in (.016, .048):
            got = m.scores_w(ref480, obs, True, w)
            ref = m.frozen_scores_w(obs, [], 3.0, w)
            self.assertLess(max(abs(a - b) for a, b in zip(got, ref)), 1e-9)
            self.assertEqual(m.first_max(got), 1)                       # up (unfocused) toward y = 140


@unittest.skipUnless(HAVE_NUMPY and list(m.M73_FIXTURES.glob('fixture_*.jsonl.gz')), 'numpy or fixture missing')
class Fixture(unittest.TestCase):
    """Brief tests on >= 200 committed states (M73's fixtures)."""

    @classmethod
    def setUpClass(cls):
        cls.r = m.fixture_check(m.M73_FIXTURES)

    def test_counts(self):
        self.assertGreaterEqual(self.r['gate1_false'], 200)
        self.assertGreaterEqual(self.r['gate1_true'], 200)

    def test_gate1_false_bit_identical_to_v3m3(self):
        # variants == v3-m3 is computed on one host, so it is exact everywhere
        self.assertEqual(self.r['gate1_false_variants_bit_identical_to_v3m3'], self.r['gate1_false'])
        if same_kernels():
            self.assertEqual(self.r['gate1_false_v3m3_recomputed_bit_identical'], self.r['gate1_false'])

    def test_gate1_false_recomputed_within_rounding(self):
        """Every host: each recomputed score within 1e-12 of the recording, and the label unchanged."""
        from risk_aware_teacher import risk_aware_scores_geom
        import m58_oracle_relabel as m58
        n = 0
        for r in m73.fixture_rows(m.M73_FIXTURES):
            if m.gate1(bool(r['obs']['boss'][0]), r['item_dys']):
                continue
            s3 = [float(x) for x in risk_aware_scores_geom(r['obs'], r['raw_bullets'], m58.MARGIN)]
            self.assertEqual(len(s3), len(r['v3m3_scores']))
            self.assertLessEqual(max(abs(x - y) for x, y in zip(s3, r['v3m3_scores'])), 1e-12)
            self.assertEqual(m.first_max(s3), r['v3m3_label'])
            n += 1
        self.assertEqual(n, self.r['gate1_false'])

    def test_gate1_true_equals_frozen(self):
        for t in m.VARIANTS:
            self.assertEqual(self.r['gate1_true_within_1e-9_of_frozen'][t], self.r['gate1_true'])
            self.assertEqual(self.r['gate1_true_label_equals_frozen_label'][t], self.r['gate1_true'])
            self.assertLessEqual(self.r['gate1_true_max_abs_error'][t], 1e-9)

    def test_gate_obs_equals_features(self):
        self.assertEqual(self.r['gate_obs_equals_gate_features'], self.r['states'])
        if same_kernels():                      # 'pass' includes the bit identity with the recording
            self.assertTrue(self.r['pass'])


class Rules(unittest.TestCase):
    def ts(self, p, c, d, above=10, alive=100):
        return {'pickups': p, 'clears': c, 'deaths': d, 'alive_above_poc': above, 'alive': alive}

    def test_selection(self):
        v = self.ts(100, 12, 0)
        self.assertEqual(m.select_teacher({'v3m3': v, 'ta': self.ts(120, 12, 0), 'tb': self.ts(140, 11, 6)}), 'tb')
        self.assertEqual(m.select_teacher({'v3m3': v, 'ta': self.ts(140, 12, 0), 'tb': self.ts(140, 12, 0)}), 'ta')
        self.assertEqual(m.select_teacher({'v3m3': v, 'ta': self.ts(120, 12, 0), 'tb': self.ts(200, 10, 0)}), 'ta')
        self.assertEqual(m.select_teacher({'v3m3': v, 'ta': self.ts(120, 12, 7), 'tb': self.ts(200, 12, 7)}), None)

    def test_cp1(self):
        v = self.ts(100, 12, 0)
        self.assertTrue(m.cp1_pass({'v3m3': v, 'ta': self.ts(120, 12, 0), 'tb': self.ts(130, 11, 6)})['pass'])
        self.assertFalse(m.cp1_pass({'v3m3': v, 'ta': self.ts(120, 12, 0), 'tb': self.ts(129, 11, 6)})['pass'])
        # the higher-pickup teacher is ineligible -> the eligible one is judged
        self.assertFalse(m.cp1_pass({'v3m3': v, 'ta': self.ts(120, 12, 0), 'tb': self.ts(300, 10, 0)})['pass'])
        r = m.cp1_pass({'v3m3': v, 'ta': self.ts(150, 12, 0, above=0), 'tb': self.ts(140, 12, 0)})
        self.assertEqual(r['selected'], 'ta')
        self.assertFalse(r['pass'])
        self.assertFalse(m.cp1_pass({'v3m3': v, 'ta': self.ts(200, 9, 0), 'tb': self.ts(200, 9, 0)})['pass'])

    def test_cp2_is_m73(self):
        self.assertTrue(m.cp2_pass(14541, 11, 9)['pass'])
        self.assertFalse(m.cp2_pass(14540, 12, 0)['pass'])
        self.assertFalse(m.cp2_pass(20000, 10, 0)['pass'])
        self.assertFalse(m.cp2_pass(20000, 12, 10)['pass'])

    def test_final_is_m70(self):
        args = (130, 100, 100, {1: 50, 2: 50, 3: 30}, {1: 40, 2: 40, 3: 20}, 47, 10, 8, 0, 0)
        self.assertEqual(m.final_verdict(*args, complete=True), m70.final_verdict(*args, complete=True))


if __name__ == '__main__':
    unittest.main()
