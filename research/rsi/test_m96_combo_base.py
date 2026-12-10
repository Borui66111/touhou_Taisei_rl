"""Tests for research/rsi/m96_combo_base.py (pure parts; no simulator, no torch)."""
import hashlib
import json
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m96_combo_base as m  # noqa: E402


def _st(v, n_clears=12, bombs=0):
    return {g: {'episodes': 24, 'clears': n_clears if g == 's1n' else 0, 'mean_value20': Fraction(v[g]),
                'deaths': 0, 'bombs': bombs} for g in ('s3e', 's1h', 's1n')}


class Seeds(unittest.TestCase):
    def test_val_blocks(self):
        seeds = [s for _, _, ss in m.VAL.values() for s in ss]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertEqual(len(seeds), 20)
        for s in seeds + [m.CHECK_SEED]:
            self.assertTrue(m.SCAN_BLOCK[0] <= s <= m.SCAN_BLOCK[1])
            self.assertTrue(m.LANE_B[0] <= s <= m.LANE_B[1])
            self.assertFalse(104000 <= s <= 109999 or 130000 <= s <= 139999 or 43000 <= s <= 43099)
            self.assertFalse(122000 <= s <= 122999)                   # M92
        self.assertNotIn(m.CHECK_SEED, seeds)
        self.assertEqual({k: v[:2] for k, v in m.VAL.items()}, {'s1h': (1, 3), 's3e': (3, 1), 's1n': (1, 2)})

    def test_cands(self):
        self.assertEqual(len(m.ALL_CANDS), 6)
        self.assertEqual(m.base_of('m75_arm_of_48600'), 'c107')
        self.assertEqual(m.base_of('m87_shield_of_48700'), 'c71')
        self.assertEqual(m.lineage_of('m87_shield_of_48700'), 48700)
        self.assertEqual(m.IDENTITY[0], 'm75_arm_of_48500')

    def test_budget(self):
        self.assertGreaterEqual(m.CP1_JOB_HARD_STOP, 2 * 20 * 20_015)
        self.assertEqual(m.CP2_JOB_MAX, 64 * 20_015)
        self.assertLessEqual(3 * m.CP1_JOB_HARD_STOP + m.CHECKS_LIMIT, m.TOTAL_HARD_STOP)

    def test_m93_pin(self):
        self.assertEqual(hashlib.sha256((HERE / 'm93_shield_sweep.py').read_bytes()).hexdigest(), m.M93_SHA256)

    def test_cp2_refs_match_m93(self):
        c = json.loads((HERE / 'evidence' / 'm93_shield_sweep_20261210' / 'cp2' / 'cp2.json').read_text())
        self.assertEqual(Fraction(c['stats']['s3e']['mean_value20']), m.M93_S3_DEV)
        self.assertEqual(Fraction(c['stats']['s1h']['mean_value20']), m.M93_HARD_DEV)


class CP1(unittest.TestCase):
    def test_pass_and_unambiguous(self):
        r = m.cp1_rule({'c107': _st({'s3e': 10000, 's1h': 10000, 's1n': 0}),
                        'c71': _st({'s3e': 11000, 's1h': 11000, 's1n': 0})})
        self.assertTrue(r['pass'])
        self.assertTrue(r['unambiguous_pass'])

    def test_score_boundary(self):
        r = m.cp1_rule({'c107': _st({'s3e': 10000, 's1h': 10000, 's1n': 0}),
                        'c71': _st({'s3e': 10400, 's1h': 10400, 's1n': 0})})
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])
        r = m.cp1_rule({'c107': _st({'s3e': 10000, 's1h': 10000, 's1n': 0}),
                        'c71': _st({'s3e': 11000, 's1h': 9999, 's1n': 0})})
        self.assertFalse(r['conditions']['hard'])
        self.assertFalse(r['pass'])

    def test_normal_and_bombs(self):
        r = m.cp1_rule({'c107': _st({'s3e': 10000, 's1h': 10000, 's1n': 0}, n_clears=12),
                        'c71': _st({'s3e': 11000, 's1h': 11000, 's1n': 0}, n_clears=11)})
        self.assertTrue(r['conditions']['normal'])
        self.assertFalse(r['unambiguous_pass'])
        r = m.cp1_rule({'c107': _st({'s3e': 10000, 's1h': 10000, 's1n': 0}),
                        'c71': _st({'s3e': 11000, 's1h': 11000, 's1n': 0}, bombs=1)})
        self.assertFalse(r['pass'])


class CP2(unittest.TestCase):
    def _st(self, s3, hard, n=48, e=48, ed=0, bombs=0):
        return {'s3e': {'mean_value20': Fraction(s3), 'clears': 0, 'deaths': 0, 'bombs': bombs},
                's1h': {'mean_value20': Fraction(hard), 'clears': 0, 'deaths': 0, 'bombs': 0},
                's1n': {'mean_value20': None, 'clears': n, 'deaths': 0, 'bombs': 0},
                's1e': {'mean_value20': None, 'clears': e, 'deaths': ed, 'bombs': 0}}

    def test_thresholds(self):
        self.assertEqual(m.CP2_RATIO * m.M93_S3_DEV, Fraction(103, 100) * Fraction(218887, 16))
        self.assertAlmostEqual(float(m.CP2_RATIO * m.M93_S3_DEV), 14090.850625)
        self.assertAlmostEqual(float(m.CP2_RATIO * m.M93_HARD_DEV), 16435.02333, places=4)

    def test_verdicts(self):
        self.assertEqual(m.cp2_rule(self._st(14100, 16500))['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(self._st(14000, 16500))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(self._st(13000, 15000))['verdict'], 'FALSIFIED')
        self.assertEqual(m.cp2_rule(self._st(13000, 16500))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(self._st(14100, 16500, e=48, ed=13))['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(self._st(14100, 16500), cp1_pass=False)['verdict'], 'FALSIFIED')


class Spec(unittest.TestCase):
    def test_job_specs_valid(self):
        sys.path.insert(0, str(HERE / 'fanout'))
        import plan
        self.assertIn('research/rsi/m96_combo_base.py', plan.ALLOWED_ENTRIES)
        self.assertTrue({'m96-cp1', 'm96-cp2'} <= plan.ALLOWED_MODES)
        for f in sorted((HERE / 'fanout' / 'jobs').glob('m96-*.json')):
            self.assertEqual(plan.validate(json.loads(f.read_text())), [], f.name)


if __name__ == '__main__':
    unittest.main()
