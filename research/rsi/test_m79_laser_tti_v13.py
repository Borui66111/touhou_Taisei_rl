"""Tests for research/rsi/m79_laser_tti_v13.py and obs_tskill3 SCHEMA_V13 (needs numpy; no simulator, no torch):
v1 / v1.1 / v1.2 bit-identical on the committed fixtures, v1.3 synthetic sliding-laser cases, the selection rule,
and the committed development evaluation (recomputed from the committed dumps when present)."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m79_laser_tti_v13 as m  # noqa: E402
import m77_laser_tti as m77  # noqa: E402
from native_rl import obs_tskill3 as T  # noqa: E402

DEV = m.OUT_DIR / 'dev' / 'dev_eval.json'
FIX12 = m.OUT_DIR / 'checks' / 'fixture_v12.json'


class Schemas(unittest.TestCase):
    def test_options(self):
        self.assertEqual(T.SCHEMA_OPTIONS[T.SCHEMA_V13], {'velocity_mode': 'fd_nomove', 'laser_radius': 'collision'})
        self.assertEqual(T.LASER_MOTION[T.SCHEMA_V13], 'sliding')
        self.assertEqual(T.LASER_MOTION[T.SCHEMA_V12], 'fd')

    def test_older_schemas_unchanged(self):
        self.assertTrue(m77.fixture_check()['pass'])

    @unittest.skipUnless(FIX12.exists(), 'v1.2 fixture not committed')
    def test_v12_unchanged(self):
        self.assertTrue(m.fixture_v12_check(FIX12)['pass'])

    def test_synthetic(self):
        r = m.synthetic_v13()
        self.assertTrue(r['pass'], r)
        self.assertEqual(r['advancing']['v13_first'], 28)
        self.assertEqual(r['advancing']['v11_first'], 0)

    def test_no_laser(self):
        st, arr = m.sliding_spec()
        self.assertIsNone(T.sliding_laser_hazard(dict(arr, lasers=[])))


class Selection(unittest.TestCase):
    def test_rule(self):
        res = {'v11': {'false_alarms': 100}, 'phys_fd': {'false_alarms': 120, 'misses_plus_false_alarms': 50},
               'snake': {'false_alarms': 90, 'misses_plus_false_alarms': 200},
               'snake_move': {'false_alarms': 100, 'misses_plus_false_alarms': 150}}
        self.assertEqual(m.select_variant(res), 'snake_move')
        res['snake_move']['false_alarms'] = 101
        self.assertEqual(m.select_variant(res), 'snake')
        res['snake']['false_alarms'] = 101
        self.assertIsNone(m.select_variant(res))

    def test_cp1_rule_reused(self):
        g = m77.cp1_pass({'misses': 744, 'false_alarms': 614}, {'misses': 372, 'false_alarms': 675})
        self.assertTrue(g['pass'])
        g = m77.cp1_pass({'misses': 744, 'false_alarms': 614}, {'misses': 373, 'false_alarms': 600})
        self.assertFalse(g['pass'])


@unittest.skipUnless(DEV.exists(), 'development evaluation not committed')
class Dev(unittest.TestCase):
    def test_committed(self):
        d = json.loads(DEV.read_text())
        self.assertEqual(d['states'], 400)
        self.assertEqual(d['recomputed_equals_m77_committed'], {'v11': True, 'v12': True})
        self.assertEqual(d['selected'], m.select_variant(d['results']))
        self.assertEqual((d['results']['v11']['misses'], d['results']['v11']['false_alarms']), (744, 614))


if __name__ == '__main__':
    unittest.main()
