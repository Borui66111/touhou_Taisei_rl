"""Tests for research/rsi/m73_poc_teacher.py (no simulator, no torch): T_poc gate / scores on the committed fixture
states, checkpoint rules, seeds, pins."""
import math
import pathlib
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m73_poc_teacher as m  # noqa: E402
import m72_s1_pickup_ppo as m72  # noqa: E402
import m70_pickup_ppo as m70  # noqa: E402

FIX = m.OUT_DIR / 'checks'
try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:          # the first CI test step has no numpy; the torch step runs these
    HAVE_NUMPY = False


def same_kernels():
    """The fixture was recorded on an AVX-512 CPU. numpy's exp / cos / hypot kernels differ in the last bit without it, so
    bit identity with the recording can only hold on an AVX-512 host (x86-64-v4)."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as f
    except ImportError:
        from numpy.core._multiarray_umath import __cpu_features__ as f
    return bool(f.get('X86_V4') or f.get('AVX512_SKX'))


def item(t, x, y):
    return types.SimpleNamespace(item_type=t, position=types.SimpleNamespace(x=x, y=y))


class Pins(unittest.TestCase):
    def test_m72_pinned(self):
        self.assertTrue(m.m72_file_ok())

    def test_constants(self):
        self.assertEqual(m.PREREGISTRATION, 'T-20261128-222')
        self.assertEqual(m.TASK_ID, 'M73')
        self.assertEqual((m.GATE_MIN_ITEMS, m.GATE_DY_PX, m.N_NEAREST), (4, -28.0, 8))
        self.assertEqual((m.POC_TARGET_Y, m.BASE_TARGET_Y, m.POS_WEIGHT, m.HORIZON), (140.0, 480.0, .016, 18))
        self.assertEqual(m.POC_TARGET_Y, round(560.0 / 3.5) - 20)
        self.assertEqual(m.CP2_MIN_PICKUPS, math.ceil(1.15 * 12644))
        self.assertEqual(m.M72_CONTROL_VAL, {'pickups': 12644, 'clears': 12, 'deaths': 3})
        self.assertEqual((m.CP1_HARD_STOP, m.CP2_HARD_STOP, m.CP3_HARD_STOP, m.TOTAL_BUDGET),
                         (500_000, 1_300_000, 2_000_000, 3_800_000))
        self.assertEqual(m.ROLLOUT_BLOCK, {48500: 85000, 48600: 100000, 48700: 101000})
        self.assertEqual(m.VAL_SEEDS, [96400, 96401, 96402, 96403])


class Seeds(unittest.TestCase):
    def test_teacher_block(self):
        self.assertEqual(m.TEACHER_SEEDS, list(range(102000, 102012)))
        blk = m.TEACHER_BLOCK
        for u in list(m72.USED_BLOCKS) + list(m72.FORBIDDEN_RANGES) + list(m72.NEW_BLOCKS) + [(42152, 42167),
                                                                                            (43000, 43099)]:
            self.assertFalse(m.overlaps(blk, u), u)
        self.assertFalse(set(m.CHECK_SEEDS) & set(m.TEACHER_SEEDS))
        self.assertTrue(all(blk[0] <= s <= blk[1] for s in m.CHECK_SEEDS))
        self.assertFalse(m.allowed_seed('cp1', 43000))
        self.assertFalse(m.allowed_seed('cp1', 42152))
        self.assertTrue(m.allowed_seed('cp1', 102011))
        self.assertFalse(m.allowed_seed('cp1', 102012))

    def test_choose_rule(self):
        self.assertEqual(m.choose_teacher_block(lambda s: False), 102000)
        self.assertEqual(m.choose_teacher_block(lambda s: s < 104000), 104000)


@unittest.skipUnless(HAVE_NUMPY, 'numpy not installed in this CI step')
class Gate(unittest.TestCase):
    def test_gate_rule(self):  # pure, but kept with the numpy group for simplicity
        self.assertTrue(m.gate(False, [-29, -29, -29, -29]))
        self.assertFalse(m.gate(True, [-29, -29, -29, -29]))
        self.assertFalse(m.gate(False, [-29, -29, -29, -28]))       # strict dy < -28
        self.assertFalse(m.gate(False, [-29, -29, -29]))
        self.assertFalse(m.gate(False, [5] * 8 + [-100] * 4))         # only the 8 nearest count
        self.assertTrue(m.gate(False, [5, 5, 5, 5, -40, -40, -40, -40]))

    def test_nearest_order_equals_item_block(self):
        from native_rl.obs_tskill3 import item_block
        its = [item(t, x, y) for t, x, y in ((1, 100, 100), (2, 240, 400), (3, 250, 420), (4, 260, 380),
                                             (5, 10, 10), (1, 239, 430), (2, 241, 470), (1, 300, 300),
                                             (2, 200, 450), (4, 240, 441))]
        px, py = 240.0, 440.0
        blk = item_block(its, px, py)
        dys = m.nearest_item_dys(its, px, py)
        self.assertEqual(len(dys), 8)
        self.assertEqual([blk[5 * k + 1] for k in range(8)], [d / 560.0 for d in dys])

    def test_delta_only_changes_target(self):
        obs = {'player': [0.5, 0.5], 'boss': [0.0, 0.0], 'bullets': [], 'lasers': []}
        ref480 = m.frozen_scores_target(obs, [], 3.0, 480.0)
        ref140 = m.frozen_scores_target(obs, [], 3.0, 140.0)
        got = m.tpoc_scores(ref480, obs, True)
        self.assertLess(max(abs(a - b) for a, b in zip(got, ref140)), 1e-9)
        self.assertEqual(m.tpoc_scores(ref480, obs, False), ref480)
        self.assertEqual(m.first_max(got), 1)                        # up (unfocused) toward y = 140

    def test_masked_first_max(self):
        self.assertEqual(m.masked_first_max([0, 5, 5, 1], [True, False, True, True]), 2)
        self.assertEqual(m.masked_first_max([0, 5, 5, 1], [False] * 4), 1)


@unittest.skipUnless(HAVE_NUMPY and list(FIX.glob('fixture_*.jsonl.gz')), 'numpy or fixture missing')
class Fixture(unittest.TestCase):
    """Brief tests on >= 200 committed states (two check-seed episodes, v3-m3 and T_poc driving)."""

    @classmethod
    def setUpClass(cls):
        cls.r = m.fixture_check(FIX)

    def test_counts(self):
        self.assertGreaterEqual(self.r['gate_false'], 200)
        self.assertGreaterEqual(self.r['gate_true'], 200)

    def test_gate_false_bit_identical_to_v3m3(self):
        # T_poc == v3-m3 is computed on one host, so it is exact everywhere
        self.assertEqual(self.r['gate_false_tpoc_bit_identical_to_v3m3'], self.r['gate_false'])
        if same_kernels():
            self.assertEqual(self.r['gate_false_v3m3_recomputed_bit_identical'], self.r['gate_false'])

    def test_gate_false_recomputed_within_rounding(self):
        """Every host: each recomputed score within 1e-12 of the recording, and the label unchanged."""
        from risk_aware_teacher import risk_aware_scores_geom
        import m58_oracle_relabel as m58
        n = 0
        for r in m.fixture_rows(FIX):
            if r['gate']:
                continue
            s3 = [float(x) for x in risk_aware_scores_geom(r['obs'], r['raw_bullets'], m58.MARGIN)]
            self.assertEqual(len(s3), len(r['v3m3_scores']))
            self.assertLessEqual(max(abs(x - y) for x, y in zip(s3, r['v3m3_scores'])), 1e-12)
            self.assertEqual(m.first_max(s3), r['v3m3_label'])
            n += 1
        self.assertEqual(n, self.r['gate_false'])

    def test_gate_true_equals_frozen_target_140(self):
        self.assertEqual(self.r['gate_true_within_1e-9_of_frozen_target140'], self.r['gate_true'])
        self.assertEqual(self.r['gate_true_label_reproduced'], self.r['gate_true'])
        self.assertLessEqual(self.r['gate_true_max_abs_error'], 1e-9)

    def test_gate_obs_equals_features(self):
        self.assertEqual(self.r['gate_obs_equals_gate_features'], self.r['states'])
        if same_kernels():                      # 'pass' includes the bit identity with the recording
            self.assertTrue(self.r['pass'])


class Rules(unittest.TestCase):
    def tsum(self, p, c, d, above=10, alive=100):
        return {'pickups': p, 'clears': c, 'deaths': d, 'alive_above_poc': above, 'alive': alive}

    def test_cp1(self):
        self.assertTrue(m.cp1_pass(self.tsum(130, 11, 6), self.tsum(100, 12, 0))['pass'])
        self.assertFalse(m.cp1_pass(self.tsum(129, 12, 0), self.tsum(100, 12, 0))['pass'])
        self.assertFalse(m.cp1_pass(self.tsum(200, 10, 0), self.tsum(100, 12, 0))['pass'])
        self.assertFalse(m.cp1_pass(self.tsum(200, 12, 7), self.tsum(100, 12, 0))['pass'])
        self.assertFalse(m.cp1_pass(self.tsum(200, 12, 0, above=0), self.tsum(100, 12, 0))['pass'])

    def test_cp2(self):
        self.assertTrue(m.cp2_pass(14541, 11, 9)['pass'])
        self.assertFalse(m.cp2_pass(14540, 12, 0)['pass'])
        self.assertFalse(m.cp2_pass(20000, 10, 0)['pass'])
        self.assertFalse(m.cp2_pass(20000, 12, 10)['pass'])

    def test_final_is_m70(self):
        args = (130, 100, 100, {1: 50, 2: 50, 3: 30}, {1: 40, 2: 40, 3: 20}, 47, 10, 8, 0, 0)
        self.assertEqual(m.final_verdict(*args, complete=True), m70.final_verdict(*args, complete=True))


if __name__ == '__main__':
    unittest.main()
