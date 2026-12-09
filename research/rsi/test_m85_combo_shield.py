"""Tests for research/rsi/m85_combo_shield.py (pure parts; no simulator, no torch).

M85 (brief 2026-12-10 rank 1 = brief 2026-12-09-f §M85 as amended by -g): COMBO = M75 index-107 model + M81's
ShieldGuard(h* = 30) vs NONE. Checks: pins, preregistered constants, CP1 / CP2 rules incl. the unambiguous reading,
parents' references recomputed from the committed M75 / M81 files, value rules, guard-row consistency, the committed
COMBO fixture replayed through the pure shield rule."""
import ast
import hashlib
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m85_combo_shield as m  # noqa: E402

SRC = (HERE / 'm85_combo_shield.py').read_text()
FIXTURE = m.OUT_DIR / 'checks' / 'fixture_combo.jsonl.gz'


def _vals(none, combo, n=16):
    return {'none': [none] * n, 'combo': [combo] * n}


class Pins(unittest.TestCase):
    def test_tti_shield_pinned(self):
        h = hashlib.sha256((HERE / 'tti_shield.py').read_bytes()).hexdigest()
        self.assertEqual(h, m.TTI_SHIELD_SHA256)

    def test_m81_driver_pinned_when_prereg_written(self):
        if not m.PIN_FILE.exists():
            self.skipTest('pins.json not written yet')
        import json
        want = json.loads(m.PIN_FILE.read_text())
        self.assertEqual(m.pins()['m81_tti_shield.py'], want['m81_tti_shield.py'])

    def test_combo_uses_m81_shieldguard_unchanged(self):
        f = next(n for n in ast.walk(ast.parse(SRC)) if isinstance(n, ast.FunctionDef) and n.name == 'cmd_episode')
        names = {n.attr for n in ast.walk(f) if isinstance(n, ast.Attribute)}
        self.assertIn('ShieldGuard', names)
        self.assertIn('Capture', names)
        self.assertNotIn('ShieldGuardV13', SRC)


class Constants(unittest.TestCase):
    def test_seeds(self):
        self.assertEqual(m.CP1_S3, list(range(108000, 108016)))
        self.assertEqual(m.CP1_N, list(range(108100, 108108)))
        self.assertEqual(m.CP2_DEV, list(range(42152, 42168)))
        self.assertEqual(m.CP2_SPLIT, list(range(42160, 42168)))
        for s in m.CP1_S3 + m.CP1_N + [m.CHECK_SEED]:
            self.assertTrue(m.BLOCK[0] <= s <= m.BLOCK[1])
        self.assertTrue(m.LANE_A[0] <= m.BLOCK[0] and m.BLOCK[1] <= m.LANE_A[1])
        self.assertFalse(set(m.CP1_S3 + m.CP1_N + m.CP2_DEV) & m.SEALED)

    def test_thresholds_and_budget(self):
        self.assertEqual(m.CP1_RATIO, Fraction(108, 100))
        self.assertEqual(m.CP1_FLOOR, Fraction(97, 100))
        self.assertEqual(m.CP2_RATIO, Fraction(103, 100))
        self.assertEqual(m.EASY_MIN_CLEARS, 46)
        self.assertEqual(m.H_STAR, 30)
        self.assertEqual((m.CP1_HARD_STOP, m.CP2_HARD_STOP, m.M85_HARD_STOP), (2_000_000, 2_900_000, 6_000_000))
        self.assertLessEqual(m.CHECKS_LIMIT + m.CP1_HARD_STOP + m.CP2_HARD_STOP, m.M85_HARD_STOP)

    def test_criterion_episodes_never_cut(self):
        w = m.CAP + m.EP_SLACK
        self.assertLessEqual(len([s for s in m.cp1_specs('x') if s[0] == 's3']) * w, m.CP1_HARD_STOP // 3)
        self.assertLessEqual(len(m.cp2_specs('x')) * w, m.CP2_HARD_STOP // 3)
        sp = m.cp1_specs('x')
        self.assertEqual([g for g, *_ in sp][:32], ['s3'] * 32)          # criterion episodes reserved first
        self.assertTrue(all(s[5] == 'combo' and s[6] for s in m.cp2_specs('x')))


class Values(unittest.TestCase):
    def test_value20(self):
        self.assertEqual(m.value20({'cleared': True, 'alive_frames': 17000}), 20000)
        self.assertEqual(m.value20({'cleared': False, 'alive_frames': 12345}), 12345)

    def test_value10(self):
        self.assertEqual(m.value10({'decisions': 10000, 'report': {'alive_frames': 9800}}), 10000)
        self.assertEqual(m.value10({'decisions': 9999, 'report': {'alive_frames': 9800}}), 9800)


class CP1(unittest.TestCase):
    def test_pass_and_unambiguous(self):
        v = {c: _vals(10000, 12000) for c in m.CANDS}
        r = m.cp1_rule(v, 0)
        self.assertTrue(r['pass'])
        self.assertTrue(r['unambiguous_pass'])

    def test_borderline_not_unambiguous(self):
        v = {c: _vals(10000, 10850) for c in m.CANDS}       # 1.085 < 1.08 x 1.02 = 1.1016
        r = m.cp1_rule(v, 0)
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])

    def test_fail_ratio_floor_improved_bombs(self):
        v = {c: _vals(10000, 10700) for c in m.CANDS}
        self.assertFalse(m.cp1_rule(v, 0)['conditions']['arm_ratio'])
        v = {m.CANDS[0]: _vals(10000, 16000), m.CANDS[1]: _vals(10000, 9600), m.CANDS[2]: _vals(10000, 9600)}
        r = m.cp1_rule(v, 0)
        self.assertTrue(r['conditions']['arm_ratio'])
        self.assertFalse(r['conditions']['improved'])
        self.assertFalse(r['conditions']['floor'])
        v = {c: _vals(10000, 12000) for c in m.CANDS}
        self.assertFalse(m.cp1_rule(v, 1)['pass'])


class CP2(unittest.TestCase):
    REF = {'s3_max': Fraction(38005, 4), 'normal_max': 48}

    def test_parents_reference_from_committed_files(self):
        r = m.parents_reference()
        self.assertEqual(r['m81_s3'], Fraction(38005, 4))
        self.assertEqual(r['m75_s3'], (Fraction('8920.25') + Fraction('8204.625') + Fraction('8063.5625')) / 3)
        self.assertEqual((r['m75_normal_clears'], r['m81_normal_clears']), (41, 48))
        self.assertEqual((r['s3_max'], r['normal_max']), (Fraction(38005, 4), 48))

    def test_verdicts(self):
        hi = {c: [10000] * 16 for c in m.CANDS}
        self.assertEqual(m.cp2_rule(hi, 48, 48, True, self.REF)['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(hi, 47, 48, True, self.REF)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(hi, 48, 45, True, self.REF)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(hi, 48, 48, False, self.REF)['verdict'], 'FALSIFIED')
        lo = {c: [9500] * 16 for c in m.CANDS}                 # < 9,501.25
        self.assertEqual(m.cp2_rule(lo, 48, 48, True, self.REF)['verdict'], 'FALSIFIED')
        mid = {c: [9700] * 16 for c in m.CANDS}                # >= 9,501.25 but < 1.03 x = 9,786.2875
        self.assertEqual(m.cp2_rule(mid, 48, 48, True, self.REF)['verdict'], 'INDETERMINATE')


class Guard(unittest.TestCase):
    def test_guard_rows(self):
        self.assertTrue(m.guard_rows_ok([[1, 1, 0, None, None], [2, 5, 1, 3, 40]])['pass'])
        self.assertFalse(m.guard_rows_ok([[1, 2, 0, None, None]])['pass'])
        self.assertFalse(m.guard_rows_ok([[1, 1, 1, 3, 40]])['pass'])

    def test_fixture_replay(self):
        if not FIXTURE.exists():
            self.skipTest('fixture not committed yet')
        rows = m.read_gz(FIXTURE)
        self.assertTrue(rows)
        self.assertTrue(any(f['a'] != f['chosen'] for f in rows))
        for f in rows:
            self.assertEqual(m.shield_replay(f), f['a'])


if __name__ == '__main__':
    unittest.main()
