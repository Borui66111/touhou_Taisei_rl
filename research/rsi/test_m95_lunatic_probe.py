"""Tests for research/rsi/m95_lunatic_probe.py (pure; no simulator): preregistered CP1 / CP2 rules, seed gates,
pinned drivers and the configuration applied to them."""
import pathlib
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m95_lunatic_probe as m95  # noqa: E402
import m93_shield_sweep as m93  # noqa: E402
import m89_hard_probe as m89  # noqa: E402


class Rules(unittest.TestCase):
    def test_cp1(self):
        self.assertTrue(m95.cp1_rule({'clears': 1, 'bombs': 0})['pass'])
        self.assertFalse(m95.cp1_rule({'clears': 0, 'bombs': 0})['pass'])
        self.assertFalse(m95.cp1_rule({'clears': 5, 'bombs': 1})['pass'])
        self.assertEqual(m95.cp1_rule({'clears': 0, 'bombs': 0})['verdict_if_stop'], 'INDETERMINATE')

    def test_cp2(self):
        self.assertEqual(m95.cp2_rule({'clears': 3, 'bombs': 0}), 'SUPPORTED')
        self.assertEqual(m95.cp2_rule({'clears': 2, 'bombs': 0}), 'INDETERMINATE')
        self.assertEqual(m95.cp2_rule({'clears': 0, 'bombs': 0}), 'FALSIFIED')
        self.assertEqual(m95.cp2_rule({'clears': 9, 'bombs': 1}), 'INDETERMINATE')

    def test_value20(self):
        self.assertEqual(m95.value20({'cleared': True, 'alive_frames': 5}), 20000)
        self.assertEqual(m95.value20({'cleared': False, 'alive_frames': 5}), 5)


class Gates(unittest.TestCase):
    def a(self, **k):
        d = dict(seed=134300, stage=1, difficulty=4, arm=m95.SHIELD or 's30', dev=False, identity=False, check=False)
        d.update(k)
        return types.SimpleNamespace(**d)

    def setUp(self):
        self.saved = (m95.prereg_id, m95.cp1_passed, m95.SHIELD)
        m95.SHIELD = 's30f'

    def tearDown(self):
        m95.prereg_id, m95.cp1_passed, m95.SHIELD = self.saved

    def test_combo(self):
        m95.prereg_id, m95.cp1_passed = (lambda: None), (lambda: False)
        self.assertFalse(m95.combo_allowed(self.a(arm='s30f')))
        self.assertTrue(m95.combo_allowed(self.a(seed=134350, check=True, arm='s30')))
        self.assertFalse(m95.combo_allowed(self.a(seed=134300, check=True)))
        m95.prereg_id = lambda: 'T-x'
        self.assertTrue(m95.combo_allowed(self.a(arm='s30f')))
        self.assertFalse(m95.combo_allowed(self.a(arm='s30')))                       # not the preregistered shield
        self.assertFalse(m95.combo_allowed(self.a(arm='s30f', difficulty=3)))
        self.assertFalse(m95.combo_allowed(self.a(arm='s30f', seed=42152, dev=True)))  # CP1 not passed
        m95.cp1_passed = lambda: True
        self.assertTrue(m95.combo_allowed(self.a(arm='s30f', seed=42152, dev=True)))
        self.assertFalse(m95.combo_allowed(self.a(arm='s30f', seed=43016, dev=True)))
        self.assertFalse(m95.combo_allowed(self.a(arm='s30f', seed=43016)))
        self.assertFalse(m95.combo_allowed(self.a(arm='s30f', identity=True)))

    def test_teacher(self):
        m95.prereg_id = lambda: None
        self.assertTrue(m95.teacher_allowed(134350, True))
        self.assertFalse(m95.teacher_allowed(134300, False))
        m95.prereg_id = lambda: 'T-x'
        self.assertTrue(m95.teacher_allowed(134300, False))
        self.assertFalse(m95.teacher_allowed(134300, True))
        self.assertFalse(m95.teacher_allowed(42152, False))


class Config(unittest.TestCase):
    def test_seeds(self):
        self.assertEqual(m95.CP1_SEEDS, list(range(134300, 134308)))
        self.assertEqual(m95.DEV_SEEDS, list(range(42152, 42168)))
        self.assertEqual((m95.STAGE, m95.LUNATIC, m95.CAP), (1, 4, 20000))
        self.assertLessEqual(m95.STEP0_LIMIT + m95.CP1_LIMIT + m95.CP2_LIMIT, m95.M95_HARD_STOP)
        self.assertGreater(m95.V4_CEIL, 87152)

    def test_pins_and_apply(self):
        self.assertEqual(m93.sha256(HERE / 'm93_shield_sweep.py'), m95.M93_SHA)
        self.assertEqual(m93.sha256(HERE / 'm89_hard_probe.py'), m95.M89_SHA)
        s93 = {k: getattr(m93, k) for k in ('TASK_ID', 'PREREG_MARK', 'ARMS', 'ME', 'VAL', 'seed_allowed')}
        s89 = {k: getattr(m89, k) for k in ('TASK_ID', 'PREREG_MARK', 'HARD', 'ME', 'CP1_SEEDS', 'CHECK_SEED',
                                            'DEV_SEEDS', 'V4_CEIL')}
        try:
            m95.apply()
            self.assertEqual((m89.HARD, m89.DEV_SEEDS, m89.CP1_SEEDS), (4, [], m95.CP1_SEEDS))
            self.assertIs(m93.seed_allowed, m95.combo_allowed)
            self.assertEqual(m93.TASK_ID, 'M95')
        finally:
            for k, v in s93.items():
                setattr(m93, k, v)
            for k, v in s89.items():
                setattr(m89, k, v)


if __name__ == '__main__':
    unittest.main()
