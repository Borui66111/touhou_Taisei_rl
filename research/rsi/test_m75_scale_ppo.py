"""Pure tests for research/rsi/m75_scale_ppo.py (no simulator, no torch)."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m75_scale_ppo as m  # noqa: E402


class Pins(unittest.TestCase):
    def test_pins(self):
        self.assertTrue(m.m68_file_ok())
        self.assertTrue(m.m68.m67_file_ok())
        self.assertTrue(m.m67.m61_file_ok())
        self.assertTrue(m.m67.m65_file_ok())

    def test_recipe_unchanged(self):
        self.assertEqual(m.m61.LR, 1e-4)        # apply() is not called in tests
        self.assertEqual((m.m61.GAMMA, m.m61.GAE_LAMBDA, m.m61.ENTROPY), (0.999, 0.95, 0.01))
        self.assertEqual((m.m61.LAMBDA_AUX, m.m61.AUX_BATCH, m.m61.BUFFER_CAP), (1.0, 64, 200_000))
        self.assertEqual(m.m61.PHASE, 25_088)
        self.assertEqual(m.m61.TRAIN_CAP, {3: 10_000, 1: 20_000})


class Constants(unittest.TestCase):
    def test_brief_constants(self):
        self.assertEqual(m.BLOCK, {48500: 104000, 48600: 105000, 48700: 106000})
        self.assertEqual(m.VAL['s3e'], (3, 1, list(range(107000, 107008))))
        self.assertEqual(m.VAL['s1n'], (1, 2, list(range(107100, 107108))))
        self.assertEqual(m.VAL['s1e'], (1, 1, list(range(107200, 107204))))
        self.assertEqual(m.CP_LAST, {1: 23, 2: 47, 3: 107})
        self.assertEqual(m.START_INDEX, 6)
        self.assertEqual(m.TORCH_SEED_OFFSET, 5_000_000)
        self.assertEqual(m.TOTAL_BUDGET, 16_000_000)
        self.assertEqual((m.CP1_RATIO, m.COLLAPSE, m.GUARD_MARGIN), (Fraction(1), Fraction(8, 10), 2))
        self.assertEqual((m.CP2_RATIO, m.CP2_VS_CP1), (Fraction(105, 100), Fraction(97, 100)))

    def test_budget_lines_cover_worst_cases(self):
        v = 8 * 10_015 + 8 * 20_015 + 4 * 20_015
        self.assertEqual(v, 320_300)
        self.assertGreaterEqual(m.CP0_HARD_STOP, 6 * v + 10_015)
        self.assertGreaterEqual(m.CP1_HARD_STOP, 18 * 25_088 * 3 + 3 * v)
        self.assertGreaterEqual(m.CP2_HARD_STOP, 24 * 25_088 * 3 + 3 * v)
        self.assertGreaterEqual(m.CHECKS_HARD_STOP, 450_000 + 3 * (50_176 + 5 * 25_088) + 2 * 2048)

    def test_stage_schedule_and_seeds(self):
        self.assertEqual([m.stage_of(j) for j in range(6, 12)], [3, 1, 3, 1, 3, 1])
        self.assertEqual(m.stage_of(107), 1)
        self.assertEqual(m.torch_seed(48500, 6), 9_850_006)
        self.assertEqual(m.torch_seed(48700, 107), 9_870_107)
        # M68 CONTROL phases 0-5 used offset 3,000,000 -> no collision with the new seeds
        self.assertNotIn(m.torch_seed(48500, 6), {100 * 48500 + j + 3_000_000 for j in range(12)})

    def test_blocks(self):
        self.assertEqual(m.blocks_ok(), [])
        for lo, hi in m.NEW_BLOCKS:
            self.assertFalse(lo <= 43050 <= hi)
            self.assertTrue(104000 <= lo and hi <= 109999)


class Fifo(unittest.TestCase):
    def test_m54_drop_is_exact(self):
        m54_sizes = [25_000] * 6
        ph = [50_176] + [25_088] * 5                    # M68 phases 0-5 = 175,616
        self.assertFalse(m.m54_droppable(ph))          # index 6 needs 24,384 M54 states
        plan6 = m.m61.buffer_plan(m54_sizes + ph)
        self.assertEqual(plan6[0], (5, 25_000 - 24_384, 25_000))
        ph7 = ph + [25_088]
        self.assertTrue(m.m54_droppable(ph7))
        full = m.m61.buffer_plan(m54_sizes + ph7)
        self.assertTrue(all(i >= 6 for i, _, _ in full))
        dropped = m.m61.buffer_plan(ph7)
        self.assertEqual([(i + 6, a, b) for i, a, b in dropped], full)
        for k in range(8, 40):
            phk = ph + [25_088] * (k - 6)
            self.assertEqual([(i + 6, a, b) for i, a, b in m.m61.buffer_plan(phk)], m.m61.buffer_plan(m54_sizes + phk))


def _v(score, s3, e, bombs=0, fo=0):
    return {'score': Fraction(score), 's3': Fraction(s3), 'e_clears': e, 'bombs': bombs, 'fatal_outward': fo}


REF = {48500: _v('10000', '7000', 4), 48600: _v('9000', '7000', 4), 48700: _v('8000', '6000', 4)}


class CP1(unittest.TestCase):
    def test_pass_unambiguous(self):
        arm = {48500: _v('10500', '7400', 4), 48600: _v('9500', '7100', 4), 48700: _v('8500', '6100', 3)}
        r = m.cp1_check(arm, REF)
        self.assertTrue(r['pass'])
        self.assertTrue(r['unambiguous_pass'])

    def test_score_equal_passes_but_ambiguous(self):
        arm = {48500: _v('10000', '7000', 4), 48600: _v('9000', '7000', 4), 48700: _v('8000', '6000', 4)}
        r = m.cp1_check(arm, REF)
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])        # 0 % margin and guard margin 2 is fine but score is not

    def test_collapse(self):
        arm = {48500: _v('12000', '5599', 4), 48600: _v('9500', '7100', 4), 48700: _v('8500', '6100', 4)}
        r = m.cp1_check(arm, REF)
        self.assertEqual(r['collapsed'], ['48500'])
        self.assertFalse(r['pass'])
        arm[48500] = _v('12000', '5600', 4)
        self.assertTrue(m.cp1_check(arm, REF)['pass'])

    def test_guard(self):
        arm = {48500: _v('10500', '7400', 3), 48600: _v('9500', '7100', 4), 48700: _v('8500', '6100', 3)}
        self.assertTrue(m.cp1_check(arm, REF)['pass'])         # 10 >= 12 - 2
        self.assertFalse(m.cp1_check(arm, REF)['unambiguous_pass'])   # margin 0 counts
        arm[48600] = _v('9500', '7100', 3)
        self.assertFalse(m.cp1_check(arm, REF)['pass'])

    def test_bombs_fatal(self):
        arm = {48500: _v('10500', '7400', 4, bombs=1), 48600: _v('9500', '7100', 4), 48700: _v('8500', '6100', 4)}
        self.assertFalse(m.cp1_check(arm, REF)['pass'])
        arm[48500] = _v('10500', '7400', 4, fo=1)
        self.assertFalse(m.cp1_check(arm, REF)['pass'])


class CP2(unittest.TestCase):
    def test_cp2(self):
        arm = {48500: _v('10600', '7400', 4), 48600: _v('9600', '7100', 4), 48700: _v('8400', '6100', 4)}
        r = m.cp2_check(arm, REF, Fraction('9000'))           # mean 9533.3 vs 1.05 x 9000 = 9450
        self.assertTrue(r['conditions']['score_vs_ref'])
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])               # 0.88 % margin < 2 %
        r = m.cp2_check(arm, REF, Fraction('9900'))           # 0.97 x 9900 = 9603 > 9533
        self.assertFalse(r['conditions']['score_vs_cp1'])
        self.assertFalse(r['pass'])


class Final(unittest.TestCase):
    def test_stage3(self):
        e28 = m.FINAL['e28r_s16']
        self.assertEqual(sum(e28.values(), Fraction(0)) / 3, m.m67.PARENT_S16_ARM)
        hi = {p: Fraction('7500') for p in m.PARENTS}
        self.assertEqual(m.verdict_stage3(hi), 'SUPPORTED')
        self.assertEqual(m.verdict_stage3({p: Fraction('6890.08') for p in m.PARENTS}), 'FALSIFIED')
        self.assertEqual(m.verdict_stage3({p: Fraction('7000') for p in m.PARENTS}), 'INDETERMINATE')
        one_win = {48500: Fraction('9000'), 48600: Fraction('7000'), 48700: Fraction('6200')}   # mean 7400 < 7430.48
        self.assertEqual(m.verdict_stage3(one_win), 'INDETERMINATE')

    def test_normal_guard_h75(self):
        self.assertEqual(m.verdict_normal(34, 79), 'SUPPORTED')
        self.assertEqual(m.verdict_normal(34, 80), 'INDETERMINATE')
        self.assertEqual(m.verdict_normal(29, 50), 'FALSIFIED')
        self.assertTrue(m.guard_final(46, 24, 0, 0))
        self.assertFalse(m.guard_final(45, 24, 0, 0))
        self.assertEqual(m.verdict_h75('SUPPORTED', 'INDETERMINATE', True), 'SUPPORTED')
        self.assertEqual(m.verdict_h75('SUPPORTED', 'INDETERMINATE', False), 'INDETERMINATE')
        self.assertEqual(m.verdict_h75('FALSIFIED', 'FALSIFIED', True), 'FALSIFIED')
        self.assertEqual(m.verdict_h75('SUPPORTED', 'SUPPORTED', True, complete=False), 'INDETERMINATE')


class Resume(unittest.TestCase):
    def test_window_indices(self):
        sizes = [50_176] + [25_088] * 23                   # indices 0..23 -> window for index 24 (CP2 start)
        self.assertEqual(m.window_indices(sizes), list(range(16, 24)))
        self.assertTrue(m.m54_droppable(sizes))
        sizes = [50_176] + [25_088] * 47                   # indices 0..47 -> window for index 48 (CP3 start)
        self.assertEqual(m.window_indices(sizes), list(range(40, 48)))

    def test_resume_budget_covers_window(self):
        self.assertGreaterEqual(m.RESUME_HARD_STOP, 3 * 8 * m.m61.PHASE)

    def test_labels_source(self):
        self.assertIn('m68_ctrl_of_48500', str(m.phase_labels_file(48500, 5)))
        self.assertIn('m75_arm_of_48500', str(m.phase_labels_file(48500, 6)))


class CP3(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(m.CP3_PARTS, ((48, 77), (78, 107)))
        self.assertEqual(m.CP3_PARTS[0][0], m.CP_LAST[2] + 1)
        self.assertEqual(m.CP3_PARTS[-1][1], m.CP_LAST[3])
        self.assertEqual(sum(hi - lo + 1 for lo, hi in m.CP3_PARTS), 60)
        self.assertEqual(m.CP3_TRAIN, 4_515_840)
        self.assertEqual(m.CP3_DEV_WORST, 2_402_160)
        self.assertEqual(m.CP3_VAL_WORST, 960_900)
        self.assertEqual(m.CP3_HARD_STOP, 7_878_900)
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))
        self.assertEqual({k: v[:2] for k, v in m.DEV.items()}, {'s3e': (3, 1), 's1n': (1, 2), 's1e': (1, 1)})
        self.assertEqual(m.cp3_part(77), (48, 77))
        self.assertEqual(m.cp3_part(107), (78, 107))
        with self.assertRaises(SystemExit):
            m.cp3_part(60)

    def test_no_dev_model_before_cp3(self):
        if not (m.OUT_DIR / m.cand(48500) / 'cp3_state_phase107.json').exists():
            self.assertEqual(m.cp3_dev_models(), {})

    def test_task_decisions(self):
        self.assertGreaterEqual(m.task_decisions(m.OUT_DIR), 4_147_844)

    @staticmethod
    def _dev(s3, nc, nd, ec, ed, bombs=0, fo=0):
        return {'s3_mean': Fraction(s3), 'n': {'clears': nc, 'deaths': nd}, 'e': {'clears': ec, 'deaths': ed},
                'bombs': bombs, 'fatal_outward': fo}

    def test_final_supported_stage3(self):
        dev = {48500: self._dev(7500, 10, 30, 16, 5), 48600: self._dev(7400, 10, 30, 16, 5),
               48700: self._dev(7400, 9, 30, 15, 5)}
        f = m.final_from_dev(dev)
        self.assertEqual(f['stage3'], 'SUPPORTED')
        self.assertEqual(f['normal'], 'FALSIFIED')              # 29 clears <= 29
        self.assertTrue(f['guard'])
        self.assertEqual(f['h75'], 'SUPPORTED')

    def test_final_guard_blocks(self):
        dev = {48500: self._dev(7500, 12, 20, 14, 5), 48600: self._dev(7400, 12, 20, 16, 5),
               48700: self._dev(7400, 12, 20, 15, 5)}
        f = m.final_from_dev(dev)
        self.assertEqual((f['stage3'], f['normal']), ('SUPPORTED', 'SUPPORTED'))
        self.assertFalse(f['guard'])                             # Easy 45 < 46
        self.assertEqual(f['h75'], 'INDETERMINATE')

    def test_final_falsified(self):
        dev = {48500: self._dev(6800, 9, 40, 16, 5), 48600: self._dev(6900, 10, 40, 16, 5),
               48700: self._dev(6900, 10, 40, 16, 5)}
        f = m.final_from_dev(dev)
        self.assertEqual((f['stage3'], f['normal'], f['h75']), ('FALSIFIED', 'FALSIFIED', 'FALSIFIED'))


class Fanout(unittest.TestCase):
    def test_wrapper(self):
        sys.path.insert(0, str(HERE / 'fanout'))
        import m75_fanout as w
        import plan
        self.assertIn('research/rsi/m75_fanout.py', plan.ALLOWED_ENTRIES)
        self.assertEqual(w.EVIDENCE, m.OUT_DIR)
        self.assertEqual(w.PART_ENDS, tuple(hi for _, hi in m.CP3_PARTS))
        self.assertEqual(w.changed({'a': '1', 'b': '2'}, {'a': '1', 'b': '3', 'c': '4'}), ['b', 'c'])
        spec = {'job_id': 'm75-cp3a-test', 'entry': 'research/rsi/m75_fanout.py', 'timeout_minutes': 330,
                'matrix': [{'name': f'train-{p}', 'args': ['m75-train', '--parent', str(p), '--upto', '77']}
                           for p in m.PARENTS]}
        self.assertEqual(plan.validate(spec), [])


if __name__ == '__main__':
    unittest.main()
